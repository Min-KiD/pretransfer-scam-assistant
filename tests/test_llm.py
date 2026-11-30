"""core.llm against a fake HTTP server standing in for each provider: what each request carries, and the parsing."""
import json
import time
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


@pytest.fixture
def server(fake_server):
    fake_server["default"] = REPLY
    return fake_server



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
    before = (llm.USAGE.calls, llm.USAGE.failed)
    server["replies"] = ['{"side": "middle", "bubbles": []}']  # outside the enum: fails validation
    r = llm.generate("p", output=Out, model="local:qwen3-4b", retries=1)
    assert r.retries == 1 and r.parsed.side == "left"
    assert [b["temperature"] for _, b in server["seen"]] == [0, 0.7]  # the retry samples
    assert (llm.USAGE.calls - before[0], llm.USAGE.failed - before[1]) == (2, 1)  # the failed reply is billed too


def test_local_retry_after_a_server_error_stays_greedy(server):
    before = (llm.USAGE.calls, llm.USAGE.failed)
    server["replies"] = [(500, {"error": {"message": "boom"}})]
    r = llm.generate("p", output=Out, model="local:qwen3-4b", retries=1)
    assert r.retries == 1 and [b["temperature"] for _, b in server["seen"]] == [0, 0]
    assert (llm.USAGE.calls - before[0], llm.USAGE.failed - before[1]) == (1, 1)


@pytest.mark.parametrize("model", ["local:qwen3-4b", "gemini-3.5-flash-lite", "anthropic:claude-haiku-5-5"])
def test_timeout_is_per_attempt_for_every_provider(server, model):
    llm.generate("p", output=Out, model=model, retries=0, timeout=0.5)  # provider module imported before timing
    server["seen"].clear()
    server["hang"] = 3
    t0 = time.perf_counter()
    with pytest.raises(llm.LLMError) as e:
        llm.generate("p", output=Out, model=model, retries=1, timeout=0.5)
    assert time.perf_counter() - t0 < 2 and len(server["seen"]) == 2 and e.value.reason == "timeout"


@pytest.mark.parametrize("status", [400, 401, 404])
def test_gemini_4xx_fails_at_once(server, status):
    server["replies"] = [(status, {"error": {"code": status, "message": "bad", "status": "INVALID_ARGUMENT"}})] * 3
    with pytest.raises(llm.LLMError):
        llm.generate("p", model="gemini-3.5-flash-lite", retries=2)
    assert len(server["seen"]) == 1


def test_gemini_quota_429_is_retried(server):
    msg = "You exceeded your current quota, please check your plan and billing details."
    server["replies"] = [(429, {"error": {"code": 429, "message": msg, "status": "RESOURCE_EXHAUSTED"}})]
    assert llm.generate("p", model="gemini-3.5-flash-lite", retries=1).text == REPLY
    assert len(server["seen"]) == 2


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


# The two dict schemas the harness sends that LangChain's Anthropic structured output refuses (review: ValueError
# "Unsupported function" for free_schema, AssertionError for a ["string", "null"] type).
NULLABLE = {"type": "object", "properties": {"side": {"type": "string"}, "bank": {"type": ["string", "null"]}},
            "required": ["side", "bank"]}


@pytest.mark.parametrize("schema", [NULLABLE, "free"])
def test_anthropic_dict_schema_is_the_old_body(server, schema):
    from core.chat import free_schema
    schema = free_schema(["ship", "ban"]) if schema == "free" else schema
    server["default"] = '{"side": "left", "bank": null}' if schema is NULLABLE else '{"du_doan": "ship", "cau_hoi": ""}'
    r = llm.generate("p", schema=schema, system="s", model="anthropic:claude-haiku-5-5", retries=0)
    assert r.output == json.loads(server["default"]) and r.parsed is None
    path, body = server["seen"][0]
    assert path.endswith("/v1/messages") and "tools" not in body and "tool_choice" not in body
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": llm.anthropic_schema(schema)}}
    assert body["system"] == "s" and body["max_tokens"] == 8192 and "temperature" not in body
    headers = {k.lower(): v for k, v in server["headers"][0].items()}
    assert "anthropic-version" in headers and ("x-api-key" in headers or "authorization" in headers)


def test_anthropic_chat_turn_sends_the_dict_and_validates(server):
    from core import chat
    from core.scenarios import load
    scen = load()[0]
    sid = next(iter(scen))
    server["default"] = json.dumps({"du_doan": sid, "cau_hoi": "Ai nhắn trước?"})
    r = chat.ask_next([{"role": "user", "text": "x"}], scen, "Tra cứu: mới.", 0, model="anthropic:claude-haiku-5-5",
                      retries=0)
    assert r.parsed.du_doan == sid
    sent = server["seen"][0][1]["output_config"]["format"]["schema"]
    assert sent == llm.anthropic_schema(chat.free_schema(list(scen)))


def test_plain_text(server):
    r = llm.generate("p", model="local:qwen3-4b", retries=0)
    assert r.text == REPLY and r.output is None and "response_format" not in server["seen"][0][1]


def test_env_file_forms(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("export CHAT_MODEL=local:qwen3-4b-e13c  # the LoRA\n"
                                   " READER_MODEL = gemini-3.5-flash-lite\n"
                                   'LLM_MODEL="gemini#3"  # quoted keeps its #\n'
                                   "EMPTY= # nothing\n"
                                   "LOCAL_LLM_URL=http://h:8000/v1#frag\n")
    monkeypatch.setattr(llm, "ROOT", tmp_path)
    for k in ("CHAT_MODEL", "READER_MODEL", "LLM_MODEL", "EMPTY", "LOCAL_LLM_URL"):
        monkeypatch.delenv(k, raising=False)
    assert llm.env_value("CHAT_MODEL") == "local:qwen3-4b-e13c"
    assert llm.env_value("READER_MODEL") == "gemini-3.5-flash-lite"
    assert llm.env_value("LLM_MODEL") == "gemini#3"
    assert llm.env_value("EMPTY") is None
    assert llm.env_value("LOCAL_LLM_URL") == "http://h:8000/v1#frag"  # a # without a space before it stays
