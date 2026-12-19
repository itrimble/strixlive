# SPDX-License-Identifier: Apache-2.0
"""Bring-Your-Own-Subject Tutor Mode: subjects, grounded lessons, slides, speaker notes, and quizzes."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from halolive.mind.capabilities import load_capabilities
from halolive.mind.narration import set_stage_card
from halolive.mind.projects_index import search_shared_fts

DEFAULT_TUTOR_DB = Path.home() / ".local" / "share" / "halolive" / "tutor.sqlite"
_DB_LOCK = threading.RLock()


def tutor_db_path() -> Path:
    raw = os.environ.get("HALOLIVE_TUTOR_DB", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_TUTOR_DB


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or tutor_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS subjects ("
        "id TEXT PRIMARY KEY, "
        "name TEXT NOT NULL, "
        "description TEXT NOT NULL DEFAULT '', "
        "folder_ids_json TEXT NOT NULL DEFAULT '[]', "
        "created_at REAL NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS lessons ("
        "id TEXT PRIMARY KEY, "
        "subject_id TEXT NOT NULL, "
        "topic TEXT NOT NULL, "
        "mode TEXT NOT NULL DEFAULT 'lesson', "
        "slides_json TEXT NOT NULL DEFAULT '[]', "
        "quiz_json TEXT NOT NULL DEFAULT '[]', "
        "current_slide INTEGER NOT NULL DEFAULT 0, "
        "created_at REAL NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS quiz_attempts ("
        "id TEXT PRIMARY KEY, "
        "lesson_id TEXT NOT NULL, "
        "q_idx INTEGER NOT NULL, "
        "user_answer TEXT NOT NULL, "
        "correct INTEGER NOT NULL, "
        "created_at REAL NOT NULL)"
    )
    conn.commit()
    return conn


def _slugify(raw: str, fallback: str = "subject") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (raw or "").strip().lower()).strip("-")
    return slug[:48] or fallback


def create_subject(
    name: str,
    description: str = "",
    folder_ids: list[str] | None = None,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    clean_name = str(name or "").strip()[:100]
    if not clean_name:
        return {"ok": False, "error": "subject name is required"}
    sid = _slugify(clean_name)
    fids = [str(f).strip() for f in (folder_ids or []) if str(f).strip()][:12]
    now = round(time.time(), 2)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            conn.execute(
                "INSERT INTO subjects(id, name, description, folder_ids_json, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, description=excluded.description, folder_ids_json=excluded.folder_ids_json",
                (sid, clean_name, str(description or "").strip()[:400], json.dumps(fids), now),
            )
            conn.commit()
        finally:
            conn.close()
    return {"ok": True, "subject": {"id": sid, "name": clean_name, "description": str(description or "").strip()[:400], "folder_ids": fids, "created_at": now}}


def list_subjects(*, db_path: Path | None = None) -> dict[str, Any]:
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute("SELECT id, name, description, folder_ids_json, created_at FROM subjects ORDER BY created_at DESC").fetchall()
            subjects = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "description": r["description"],
                    "folder_ids": json.loads(r["folder_ids_json"] or "[]"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        finally:
            conn.close()
    return {"ok": True, "count": len(subjects), "subjects": subjects}


def _gather_subject_context(topic: str, folder_ids: list[str]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if folder_ids:
        for fid in folder_ids[:4]:
            hits.extend(search_shared_fts(topic, folder_id=fid, max_hits=4))
    else:
        hits.extend(search_shared_fts(topic, folder_id="", max_hits=4))
    return hits[:6]


def _call_llm_json(prompt: str, *, timeout_s: float = 18.0) -> dict[str, Any] | None:
    mind_url = os.environ.get("HALOLIVE_MIND_URL", "").strip().rstrip("/")
    mind_model = os.environ.get("HALOLIVE_MIND_MODEL", "").strip()
    if not mind_url or not mind_model:
        return None
    if os.environ.get("HALOLIVE_TUTOR_OFFLINE") == "1":
        return None
    payload = {
        "model": mind_model,
        "messages": [
            {"role": "system", "content": "Output valid JSON only with keys 'slides' and 'quiz'. Keep bullets crisp and speaker_notes conversational."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": 1200,
    }
    req = urllib.request.Request(
        f"{mind_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('HALOLIVE_MIND_API_KEY', 'local')}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _fallback_lesson(subject_name: str, topic: str, context_hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    refs = [f"{h.get('path')}: {h.get('text')}" for h in context_hits[:3] if h.get("path")]
    slides = [
        {
            "title": f"{subject_name}: {topic} — Overview",
            "bullets": [
                f"Core mental model for {topic} in {subject_name}.",
                "Why it matters in real workflows and what breaks first if skipped.",
                *(refs[:1] or ["Hands-on verification beats memorizing commands."]),
            ],
            "code": "",
            "speaker_notes": f"Let's walk through {topic} inside {subject_name}. Keep an eye on how the pieces fit together rather than memorizing every flag.",
        },
        {
            "title": f"{topic}: Practical Walkthrough",
            "bullets": [
                "Inspect live state first before making changes.",
                "Test one small change at a time and check the exact output.",
                *(refs[1:2] or ["Keep rollback or read-only checks handy."]),
            ],
            "code": f"# Quick check pattern for {topic}\necho \"verify -> change -> re-verify\"",
            "speaker_notes": f"In practice for {topic}, always inspect current state before editing anything, change one variable at a time, and confirm the result.",
        },
        {
            "title": f"{topic}: Pitfalls & Check",
            "bullets": [
                "Common failure mode: assuming defaults without checking live status.",
                "Ready for a quick knowledge check whenever you want.",
            ],
            "code": "",
            "speaker_notes": "Before we wrap this lesson, watch out for silent defaults, and say quiz me when you want to test yourself.",
        },
    ]
    quiz = [
        {
            "question": f"When working on {topic} in {subject_name}, what is the safest first step?",
            "options": [
                "Inspect current live state before modifying anything",
                "Overwrite configuration immediately",
                "Skip verification checks",
            ],
            "answer_index": 0,
            "explanation": "Inspecting current state gives you a clean baseline and catches stale assumptions early.",
        },
        {
            "question": f"How should you apply changes while practicing {topic}?",
            "options": [
                "Change everything at once",
                "Make one focused change and verify the exact output",
                "Disable logs and checks",
            ],
            "answer_index": 1,
            "explanation": "Single small changes isolate root causes cleanly.",
        },
    ]
    return slides, quiz


def generate_lesson(
    subject_id: str,
    topic: str,
    *,
    mode: str = "lesson",
    use_llm: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    clean_sid = _slugify(subject_id, fallback="general")
    clean_topic = str(topic or "").strip()[:140]
    if not clean_topic:
        return {"ok": False, "error": "topic is required"}

    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            row = conn.execute("SELECT id, name, folder_ids_json FROM subjects WHERE id = ?", (clean_sid,)).fetchone()
            if row is None:
                # Auto-create subject cleanly so any user topic works immediately.
                sub_name = subject_id.strip()[:100] or "General Study"
                fids: list[str] = []
                conn.execute(
                    "INSERT INTO subjects(id, name, description, folder_ids_json, created_at) VALUES (?, ?, '', '[]', ?)",
                    (clean_sid, sub_name, round(time.time(), 2)),
                )
                conn.commit()
            else:
                sub_name = str(row["name"])
                fids = json.loads(row["folder_ids_json"] or "[]")
        finally:
            conn.close()

    ctx = _gather_subject_context(clean_topic, fids)
    slides: list[dict[str, Any]] | None = None
    quiz: list[dict[str, Any]] | None = None
    if use_llm:
        ctx_text = "\n".join(f"- {h['path']}: {h['text']}" for h in ctx) or "None provided."
        prompt = (
            f"Create a 3-slide interactive tutoring deck and 2-question multiple-choice quiz for subject '{sub_name}' on topic '{clean_topic}' (mode={mode}).\n"
            f"Ground with these notes when relevant:\n{ctx_text}\n"
            "Return JSON: {\"slides\": [{\"title\": str, \"bullets\": [str], \"code\": str, \"speaker_notes\": str}], "
            "\"quiz\": [{\"question\": str, \"options\": [str, str, str], \"answer_index\": int, \"explanation\": str}]}"
        )
        llm_out = _call_llm_json(prompt)
        if llm_out and isinstance(llm_out.get("slides"), list) and llm_out["slides"]:
            slides = [
                {
                    "title": str(s.get("title") or clean_topic)[:120],
                    "bullets": [str(b)[:200] for b in (s.get("bullets") or [])[:5]],
                    "code": str(s.get("code") or "")[:1200],
                    "speaker_notes": str(s.get("speaker_notes") or "")[:600],
                }
                for s in llm_out["slides"][:8]
                if isinstance(s, dict)
            ]
            if isinstance(llm_out.get("quiz"), list):
                quiz = [
                    {
                        "question": str(q.get("question") or "")[:240],
                        "options": [str(o)[:140] for o in (q.get("options") or [])[:4]],
                        "answer_index": int(q.get("answer_index") or 0),
                        "explanation": str(q.get("explanation") or "")[:280],
                    }
                    for q in llm_out["quiz"][:6]
                    if isinstance(q, dict) and q.get("question")
                ]

    if not slides:
        slides, fallback_quiz = _fallback_lesson(sub_name, clean_topic, ctx)
        if not quiz:
            quiz = fallback_quiz
    elif quiz is None:
        quiz = []

    lid = f"les_{uuid.uuid4().hex[:8]}"
    now = round(time.time(), 2)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            conn.execute(
                "INSERT INTO lessons(id, subject_id, topic, mode, slides_json, quiz_json, current_slide, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                (lid, clean_sid, clean_topic, str(mode or "lesson")[:24], json.dumps(slides), json.dumps(quiz), now),
            )
            conn.commit()
        finally:
            conn.close()

    present_slide(lid, 0, db_path=db_path)
    return {
        "ok": True,
        "lesson_id": lid,
        "subject_id": clean_sid,
        "subject_name": sub_name,
        "topic": clean_topic,
        "slide_count": len(slides),
        "quiz_count": len(quiz),
        "slides": slides,
        "quiz": quiz,
        "grounded_sources": [h.get("path") for h in ctx if h.get("path")],
    }


def list_lessons(subject_id: str = "", *, db_path: Path | None = None) -> dict[str, Any]:
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            if subject_id.strip():
                rows = conn.execute(
                    "SELECT id, subject_id, topic, mode, slides_json, quiz_json, current_slide, created_at "
                    "FROM lessons WHERE subject_id = ? ORDER BY created_at DESC LIMIT 30",
                    (_slugify(subject_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, subject_id, topic, mode, slides_json, quiz_json, current_slide, created_at "
                    "FROM lessons ORDER BY created_at DESC LIMIT 30"
                ).fetchall()
            lessons = []
            for r in rows:
                slides = json.loads(r["slides_json"] or "[]")
                quiz = json.loads(r["quiz_json"] or "[]")
                lessons.append(
                    {
                        "id": r["id"],
                        "subject_id": r["subject_id"],
                        "topic": r["topic"],
                        "mode": r["mode"],
                        "slide_count": len(slides),
                        "quiz_count": len(quiz),
                        "current_slide": int(r["current_slide"] or 0),
                        "slides": slides,
                        "quiz": quiz,
                        "created_at": r["created_at"],
                    }
                )
        finally:
            conn.close()
    return {"ok": True, "count": len(lessons), "lessons": lessons}


def present_slide(lesson_id: str, slide_index: int = 0, *, db_path: Path | None = None) -> dict[str, Any]:
    lid = str(lesson_id or "").strip()
    if not lid:
        return {"ok": False, "error": "lesson_id is required"}
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            row = conn.execute("SELECT id, subject_id, topic, slides_json, quiz_json FROM lessons WHERE id = ?", (lid,)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Unknown lesson {lid!r}"}
            slides = json.loads(row["slides_json"] or "[]")
            quiz = json.loads(row["quiz_json"] or "[]")
            if not slides:
                return {"ok": False, "error": "Lesson has no slides"}
            idx = max(0, min(len(slides) - 1, int(slide_index or 0)))
            conn.execute("UPDATE lessons SET current_slide = ? WHERE id = ?", (idx, lid))
            conn.commit()
        finally:
            conn.close()

    slide = slides[idx]
    lines = [f"### {slide.get('title') or row['topic']}"]
    for b in slide.get("bullets") or []:
        lines.append(f"- {b}")
    if slide.get("code"):
        lines.append(f"\n```\n{slide['code']}\n```")
    if slide.get("speaker_notes"):
        lines.append(f"\n**Speaker Notes:** {slide['speaker_notes']}")

    card = set_stage_card(
        "slide",
        f"{row['topic']} ({idx + 1}/{len(slides)})",
        "\n".join(lines),
        spoken_summary=str(slide.get("speaker_notes") or ""),
        metadata={
            "lesson_id": lid,
            "subject_id": row["subject_id"],
            "slide_index": idx,
            "slide_count": len(slides),
            "quiz_count": len(quiz),
            "quiz": quiz,
        },
    )
    return {
        "ok": True,
        "lesson_id": lid,
        "slide_index": idx,
        "slide_count": len(slides),
        "slide": slide,
        "card": card,
    }


def check_quiz_answer(lesson_id: str, q_idx: int, answer_index: int, *, db_path: Path | None = None) -> dict[str, Any]:
    lid = str(lesson_id or "").strip()
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            row = conn.execute("SELECT quiz_json FROM lessons WHERE id = ?", (lid,)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Unknown lesson {lid!r}"}
            quiz = json.loads(row["quiz_json"] or "[]")
            if not quiz or q_idx < 0 or q_idx >= len(quiz):
                return {"ok": False, "error": "Quiz question index out of range"}
            q = quiz[q_idx]
            expected = int(q.get("answer_index") or 0)
            chosen = int(answer_index)
            correct = chosen == expected
            conn.execute(
                "INSERT INTO quiz_attempts(id, lesson_id, q_idx, user_answer, correct, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (f"qa_{uuid.uuid4().hex[:8]}", lid, int(q_idx), str(chosen), 1 if correct else 0, round(time.time(), 2)),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "ok": True,
        "lesson_id": lid,
        "q_idx": int(q_idx),
        "correct": correct,
        "expected_index": expected,
        "explanation": q.get("explanation") or "",
    }
