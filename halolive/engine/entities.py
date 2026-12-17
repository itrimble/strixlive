# SPDX-License-Identifier: Apache-2.0
"""Persona entity discovery for StrixLive (`~/.config/halolive/entities/<slug>/`)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def entities_dir() -> Path:
    raw = os.environ.get("HALOLIVE_ENTITIES_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return Path.home() / ".config" / "halolive" / "entities"


def _find_portrait(folder: Path) -> str | None:
    for name in ("portrait.png", "portrait.jpg", "portrait.jpeg"):
        candidate = folder / name
        if candidate.is_file():
            return str(candidate)
    return None


def list_entities() -> list[str]:
    """Return available persona slugs, always starting with 'default'."""
    slugs = ["default"]
    root = entities_dir()
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and entry.name != "default" and _find_portrait(entry):
                slugs.append(entry.name)
    return slugs


def resolve_entity(slug: str) -> dict[str, str | None] | None:
    """Resolve an entity slug to optional portrait, voice_ref, and persona paths."""
    clean = (slug or "default").strip().lower() or "default"
    if clean == "default":
        avatar = os.environ.get("HALOLIVE_AVATAR_IMAGE", "").strip() or None
        vref = os.environ.get("HALOLIVE_VOICE_REF", "").strip() or None
        return {
            "entity": "default",
            "portrait": avatar,
            "voice_ref": vref,
            "persona": None,
            "kokoro_voice": None,
            "tts": None,
        }
    folder = entities_dir() / clean
    if not folder.is_dir():
        return None
    portrait = _find_portrait(folder)
    if not portrait:
        return None
    vref_path = folder / "voice_ref.wav"
    persona_path = folder / "persona.md"
    kvoice_path = folder / "kokoro_voice.txt"
    kvoice: str | None = None
    if kvoice_path.is_file():
        try:
            kvoice = kvoice_path.read_text(encoding="utf-8").strip() or None
        except OSError:
            kvoice = None
    tts_path = folder / "tts.txt"
    tts_pref: str | None = None
    if tts_path.is_file():
        try:
            tts_pref = tts_path.read_text(encoding="utf-8").strip().lower() or None
        except OSError:
            tts_pref = None
    return {
        "entity": clean,
        "portrait": portrait,
        "voice_ref": str(vref_path) if vref_path.is_file() else None,
        "persona": str(persona_path) if persona_path.is_file() else None,
        "kokoro_voice": kvoice,
        "tts": tts_pref,
    }


def sync_entity_portraits_for_gateway(assets_dir: Path | None = None) -> dict[str, str]:
    """Copy entity portraits into SparkLive's avatar home.png layout so thumbnails & motion forge find them."""
    from PIL import Image, ImageOps

    root = assets_dir
    if root is None:
        raw = os.environ.get("SPARKLIVE_ASSETS_DIR", "").strip()
        root = Path(os.path.expanduser(raw)) if raw else (Path.home() / ".cache" / "halolive-sparklive")
    avatars_dir = root / "avatars"

    synced: dict[str, str] = {}
    for slug in list_entities():
        info = resolve_entity(slug)
        if not info or not info.get("portrait"):
            continue
        src = Path(str(info["portrait"]))
        if not src.is_file():
            continue
        dst = avatars_dir / f"{slug}-avatar" / "identity" / "home.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        sha_file = dst.with_suffix(".sha256")
        try:
            src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        except OSError:
            continue
        try:
            existing_sha = sha_file.read_text(encoding="utf-8").strip() if sha_file.is_file() else ""
            need_write = (
                (not dst.is_file())
                or (dst.stat().st_size < 4096)
                or (existing_sha != src_sha)
            )
        except OSError:
            need_write = True
        if need_write:
            try:
                with Image.open(src) as img:
                    fitted = ImageOps.fit(img.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS)
                    fitted.save(dst, format="PNG")
                sha_file.write_text(src_sha + "\n", encoding="utf-8")
            except Exception:
                continue
        synced[slug] = str(dst)
    return synced
