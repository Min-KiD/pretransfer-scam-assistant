"""core.llm against a fake HTTP server standing in for each provider: what each request carries, and the parsing."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Literal

import pytest
from pydantic import BaseModel

from core import llm

REPLY = '{"side": "left", "bubbles": [{"text": "hi"}]}'
PNG = b"\x89PNG" + b"0" * 20


class Bubble(BaseModel):
    text: str


class Out(BaseModel):
    side: Literal["left", "right"]
    bubbles: list[Bubble]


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
def server(monkeypatch):
    """Records (path, body) of every request; replies with box["replies"] in turn (REPLY when empty)."""
    box = {"seen": [], "replies": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            box["seen"].append((self.path, body))
            data = json.dumps(canned(self.path, body, box["replies"].pop(0) if box["replies"] else REPLY)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    for k in ("GEMINI_API_KEY", "CLAUDE_API_KEY"):
        monkeypatch.setenv(k, "fake")
    monkeypatch.setenv("LOCAL_LLM_URL", url + "/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.delenv("LOCAL_LLM_SCHEMA", raising=False)
    new = llm._new_chat_model

    def at_fake_server(model, temperature, max_tokens):
        chat = new(model, temperature, max_tokens)
        if llm.provider_of(model)[0] == "gemini":  # the Gemini wrapper takes its URL as a field
            chat = type(chat)(**{**chat.model_dump(include={"model", "reasoning_effort"}, exclude_none=True),
                                 "google_api_key": "fake", "max_retries": 0, "base_url": url})
        return chat

    monkeypatch.setattr(llm, "_new_chat_model", at_fake_server)
    monkeypatch.setattr(llm, "_chat_models", {})
    monkeypatch.setattr(llm, "_sleep_before_retry", lambda attempt: None)
    yield box
    srv.shutdown()


def test_gemini_pydantic_output_image_and_tokens(server):
    r = llm.generate("đọc ảnh", image=PNG, output=Out, model="gemini-3.5-flash-lite", retries=0)
    assert r.parsed == Out(side="left", bubbles=[Bubble(text="hi")]) and r.output == json.loads(REPLY)
    assert (r.tokens_in, r.tokens_out, r.tokens_thought) == (5, 5, 2)  # output includes thinking
    path, body = server["seen"][0]
    assert path.endswith("/models/gemini-3.5-flash-lite:generateContent")
    parts = body["contents"][0]["parts"]
    assert parts[0]["inlineData"]["mime_type"] == "image/png" and parts[1] == {"text": "đọc ảnh"}
    cfg = body["generationConfig"]
    assert cfg["responseMimeType"] == "application/json" and cfg["responseJsonSchema"]["title"] == "Out"
    assert "temperature" not in cfg and "thinkingConfig" not in cfg


def test_gemini_thinking_suffix(server):
    llm.generate("x", model="gemini-3.8-flash@low", retries=0)
    path, body = server["seen"][0]
    assert path.endswith("/models/gemini-3.8-flash:generateContent")
    assert body["generationConfig"]["thinkingConfig"] == {"thinking_level": "LOW"}


def test_local_dict_schema_greedy_thinking_off(server):
    schema = {"type": "object", "properties": {"side": {"type": "string"}}, "required": ["side"]}
    r = llm.generate("p", schema=schema, model="local:qwen3-4b", retries=0)
    assert r.output == json.loads(REPLY) and r.parsed is None
    body = server["seen"][0][1]
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    assert body["temperature"] == 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "p"}]}]


def test_invalid_reply_is_retried_and_counted(server):
    server["replies"] = ['{"side": "middle", "bubbles": []}']  # outside the enum: fails validation
    r = llm.generate("p", output=Out, model="local:qwen3-4b", retries=1)
    assert r.retries == 1 and r.parsed.side == "left"
    assert [b["temperature"] for _, b in server["seen"]] == [0, 0.7]  # the retry samples
    assert llm.USAGE.calls >= 2  # the failed reply is billed too


def test_local_schema_in_prompt_when_constrained_decoding_is_off(server, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_SCHEMA", "0")
    server["replies"] = ["Đây: ```json\n" + REPLY + "\n```"]
    r = llm.generate("p", output=Out, model="local:qwen3-4b", retries=0)
    body = server["seen"][0][1]
    assert "response_format" not in body and llm.SCHEMA_IN_PROMPT in body["messages"][0]["content"][-1]["text"]
    assert r.parsed.bubbles == [Bubble(text="hi")]


def test_anthropic_output_config_and_image(server):
    r = llm.generate("p", image=PNG, output=Out, model="anthropic:claude-haiku-5-5", retries=0)
    assert r.parsed.side == "left"
    body = server["seen"][0][1]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert body["messages"][0]["content"][0]["source"]["media_type"] == "image/png"
    assert "temperature" not in body and "tools" not in body


def test_plain_text(server):
    r = llm.generate("p", model="local:qwen3-4b", retries=0)
    assert r.text == REPLY and r.output is None and "response_format" not in server["seen"][0][1]
