# SPDX-License-Identifier: Apache-2.0
"""The mind client against a local fake OpenAI-compatible server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from halolive.engine.backends import MockBackend
from halolive.engine.interface import unpack_sal1
from halolive.engine.server import serve
from halolive.mind.openai_compatible import (
    MindError,
    chat_completions_url,
    complete_chat,
    iter_content_deltas,
    iter_sentences,
)


class _MindHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode())
        assert payload["model"] == "local-test"
        assert payload["stream"] is True
        assert self.headers.get("Authorization") == "Bearer secret"
        body = (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" there"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_chat_url_accepts_v1_and_full_path():
    assert chat_completions_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1/chat/completions"
    assert (
        chat_completions_url("http://127.0.0.1:8080/v1/chat/completions")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    try:
        chat_completions_url("  ")
        raise AssertionError("empty url should fail")
    except MindError:
        pass


def test_complete_chat_reads_sse_deltas():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MindHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    try:
        text = complete_chat(
            f"http://127.0.0.1:{port}/v1",
            "local-test",
            [{"role": "user", "content": "Hi"}],
            api_key="secret",
        )
        assert text == "Hello there"
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_mind_turn_queues_synthetic_speech():
    mind = ThreadingHTTPServer(("127.0.0.1", 0), _MindHandler)
    mind_thread = threading.Thread(target=mind.serve_forever, daemon=True)
    mind_thread.start()
    engine = serve(MockBackend(), "127.0.0.1", 0)
    engine_thread = threading.Thread(target=engine.serve_forever, daemon=True)
    engine_thread.start()
    try:
        from urllib.request import Request, urlopen

        body = json.dumps(
            {
                "text": "Hi",
                "base_url": f"http://127.0.0.1:{mind.server_address[1]}/v1",
                "model": "local-test",
                "api_key": "secret",
                "mood": "playful",
            }
        ).encode()
        req = Request(
            f"http://127.0.0.1:{engine.server_address[1]}/v1/mind/turn",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=5) as resp:
            turn = json.loads(resp.read().decode())
        assert turn["reply"] == "Hello there"
        assert turn["lip_sync"] is False
        assert turn["amd_verified"] is False
        with urlopen(f"http://127.0.0.1:{engine.server_address[1]}/v1/live/next_chunk", timeout=5) as resp:
            blob = resp.read()
        flags, _rgb, _pcm = unpack_sal1(blob)
        assert flags == 1
    finally:
        engine.shutdown()
        mind.shutdown()
        engine_thread.join(timeout=5)
        mind_thread.join(timeout=5)
        engine.server_close()
        mind.server_close()


def test_iter_content_deltas_streams_incrementally():
    second_gate = threading.Event()

    class _StreamingHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"First."}}]}\n\n')
            self.wfile.flush()
            second_gate.wait(timeout=5.0)
            self.wfile.write(b'data: {"choices":[{"delta":{"content":" Second!"}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        it = iter_content_deltas(
            f"http://127.0.0.1:{httpd.server_address[1]}/v1",
            "local-test",
            [{"role": "user", "content": "Hi"}],
        )
        first = next(it)
        assert first == "First."
        second_gate.set()
        rest = "".join(it)
        assert rest == " Second!"
    finally:
        second_gate.set()
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_iter_sentences_splits_clauses_without_breaking_decimals():
    deltas = ["The latency is 3.5 ms", " per frame. ", "That is ", "fast! Next line\nDone"]
    got = list(iter_sentences(iter(deltas), min_chars=12))
    assert got == [
        "The latency is 3.5 ms per frame.",
        "That is fast!",
        "Next line",
        "Done",
    ]
