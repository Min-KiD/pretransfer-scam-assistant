"""fake_server: a fake HTTP server standing in for every provider (Gemini, Anthropic, OpenAI-style /chat/completions),
with core.llm pointed at it. Every test writes the app's usage log to its own temporary file."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core import llm, settings


@pytest.fixture(autouse=True)
def usage_log(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "USAGE_LOG", str(tmp_path / "usage.jsonl"))


def canned(path: str, body: dict, text: str) -> dict:
    if path.endswith("/chat/completions"):
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}
    if path.endswith("/messages"):
        return {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 3}}
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "thoughtsTokenCount": 2,
                              "totalTokenCount": 10}}


@pytest.fixture
def fake_server(monkeypatch):
    """Records (path, body, headers) of every request in box["seen"]; replies with box["replies"] in turn
    (box["default"] when empty). A reply is the text the model says, or (status, error body) for an HTTP error.
    box["hang"]: seconds of sleep before each reply."""
    box = {"seen": [], "headers": [], "replies": [], "hang": 0, "default": "{}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            box["seen"].append((self.path, body))
            box["headers"].append(dict(self.headers))
            reply = box["replies"].pop(0) if box["replies"] else box["default"]
            time.sleep(box["hang"])
            status, payload = reply if isinstance(reply, tuple) else (200, canned(self.path, body, reply))
            data = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:  # the client gave up (timeout)
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    box["url"] = url
    for k in ("GEMINI_API_KEY", "CLAUDE_API_KEY"):
        monkeypatch.setenv(k, "fake")
    monkeypatch.setenv("LOCAL_LLM_URL", url + "/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.delenv("LOCAL_LLM_SCHEMA", raising=False)
    new = llm._new_chat_model

    def at_fake_server(model, temperature, max_tokens, timeout):
        chat = new(model, temperature, max_tokens, timeout)
        if llm.provider_of(model)[0] == "gemini":  # the Gemini wrapper takes its URL as a field
            chat = type(chat)(**{**chat.model_dump(include={"model", "reasoning_effort", "timeout"}, exclude_none=True),
                                 "google_api_key": "fake", "max_retries": 0, "base_url": url})
        return chat

    monkeypatch.setattr(llm, "_new_chat_model", at_fake_server)
    monkeypatch.setattr(llm, "_chat_models", {})
    monkeypatch.setattr(llm, "_sleep_before_retry", lambda attempt: None)
    yield box
    srv.shutdown()
