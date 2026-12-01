"""The only place the app calls an LLM provider; every such call goes through LangChain chat models, and no other app
module imports a provider SDK or LangChain. Jev and the OCR service are plain HTTP calls in core/jev.py and
core/ocr_check.py; the e1/ experiments keep their own Gemini client.

    generate(prompt, image=None, output=None, schema=None, system=None, model=None, retries=5, timeout=600) -> Result
output: a Pydantic class. The reply is decoded under its JSON schema and validated into it: Result.parsed is the
instance, Result.output the same as a dict. schema: a JSON schema dict instead (Result.output only); given together
with output, the dict is what the provider gets and output only validates the reply. Neither: plain text in
Result.text. Token counts, seconds and USD (list prices in core.prices) come with every result, and every reply is
added to USAGE so callers can enforce a budget (USAGE.failed counts attempts that gave no usable reply). Result.retries
counts failed attempts before the one returned (errors and replies that do not parse or validate). timeout is per
attempt; the app's calls use short ones (core.settings).

Structured output always uses the provider's own constrained decoding (LangChain `with_structured_output` with
method="json_schema"; for Anthropic with a dict schema, `output_config.format` bound on the request, since LangChain
refuses the harness schemas), never tool calling: tool calling changes what the model sees compared with the
experiments.

Model names (default from $LLM_MODEL):
- "gemini-..." goes to Gemini; a suffix "@low" / "@medium" ... sets the thinking level (e.g. "gemini-3.8-flash@low").
  Temperature stays unset (the wrapper sends none for Gemini 3+, as Google advises; same as E1).
- "anthropic:<model>" goes to Anthropic's Messages API, the schema as `output_config.format`. No temperature, thinking
  at the model's default.
- "<provider>:<model>" otherwise goes to an OpenAI-style /chat/completions endpoint (PROVIDERS): "local:<name>" is a
  vLLM server on the GPU box at $LOCAL_LLM_URL (greedy, thinking off in the chat template; a retry after a reply that
  does not parse or validate samples at 0.7, a retry after a network or server error stays greedy);
  "openai:" needs a key in the environment or .env. $LOCAL_LLM_SCHEMA=0 turns constrained decoding off for the local
  server: the schema goes into the prompt as text and a reply that does not parse is asked again.
A 4xx error other than 408/409/429, or a provider saying the account has no credit, fails at once; other errors are
retried with backoff.
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .prices import PRICES
from .scenarios import ROOT

MIME = {b"\x89PNG": "image/png", b"\xff\xd8\xff": "image/jpeg", b"RIFF": "image/webp"}
GEMINI_KEY_VARS = ("GEMINI_API_KEY",)
# provider -> (base URL or the env var holding it, env vars that may hold the key; empty = no key)
PROVIDERS = {
    "local": ("LOCAL_LLM_URL", ()),
    "openai": ("https://api.openai.com/v1", ("OPENAI_API_KEY",)),
    "anthropic": (None, ("CLAUDE_API_KEY", "ANTHROPIC_API_KEY")),  # the SDK's default base URL
}
LOCAL_DEFAULT_URL = "http://127.0.0.1:8000/v1"
LOCAL_CONNECT_TIMEOUT = 3.0  # seconds to open a connection to a local: server (ours is near: a slow connect means down)
NO_CREDIT = ("insufficient_quota", "credit balance")  # out of money: fail at once, never retry (Gemini's ordinary 429
# says "check your plan and billing details", so "billing" alone would stop every rate-limited call)
RETRYABLE_4XX = (408, 409, 429)
SCHEMA_IN_PROMPT = "\n\nTrả về đúng một đối tượng JSON hợp lệ theo JSON Schema dưới đây, không thêm chữ nào khác:\n"


@dataclass
class Result:
    output: dict | None
    text: str
    tokens_in: int
    tokens_out: int  # includes thinking tokens
    seconds: float
    usd: float
    model: str
    retries: int = 0  # failed attempts before this one (API errors, replies that do not parse or validate)
    tokens_thought: int = 0  # the thinking part of tokens_out, where the provider reports it (Gemini)
    parsed: Any = None  # the Pydantic instance when generate() was given output=


@dataclass
class Usage:
    calls: int = 0  # replies received (billed), usable or not
    failed: int = 0  # attempts that gave no usable reply: errors, timeouts, replies that do not parse or validate
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    usd_by_model: dict = field(default_factory=dict)  # model name as called -> USD
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, r: Result):
        with self.lock:
            self.calls += 1
            self.tokens_in += r.tokens_in
            self.tokens_out += r.tokens_out
            self.usd += r.usd
            self.usd_by_model[r.model] = self.usd_by_model.get(r.model, 0.0) + r.usd

    def fail(self):
        with self.lock:
            self.failed += 1


USAGE = Usage()


class LLMError(RuntimeError):
    """No usable reply. reason: timeout, refused, http <status>, invalid (the reply did not parse or validate), error."""

    def __init__(self, message: str, reason: str = "error"):
        super().__init__(message)
        self.reason = reason


def env_value(name: str) -> str | None:
    """The environment, else the repo's .env: `K=v`, `export K=v`, spaces around `=`; an unquoted value ends at
    ` #` (an inline comment); a quoted value is taken as is."""
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        key, eq, value = line.strip().removeprefix("export ").partition("=")
        if not eq or key.strip() != name:
            continue
        value = value.strip()
        if value[:1] in ("'", '"') and value[0] in value[1:]:
            value = value[1:value.index(value[0], 1)]
        else:
            value = re.split(r"\s#", value, maxsplit=1)[0].strip() if not value.startswith("#") else ""
        return value or None
    return None


DEFAULT_MODEL = env_value("LLM_MODEL") or "gemini-3.5-flash-lite"


def provider_of(model: str) -> tuple[str, str]:
    """("gemini", "gemini-3.8-flash@low"), ("local", "qwen3-4b"), ("anthropic", "claude-haiku-5-5"), ..."""
    return tuple(model.split(":", 1)) if ":" in model else ("gemini", model)


def _key_vars(provider: str) -> tuple[str, ...]:
    return GEMINI_KEY_VARS if provider == "gemini" else PROVIDERS[provider][1]


def has_key(model: str) -> bool:
    """False for a provider whose key is missing (the run is skipped and reported as "chưa có key")."""
    key_vars = _key_vars(provider_of(model)[0])
    return not key_vars or any(env_value(v) for v in key_vars)


def _api_key(provider: str) -> str:
    key_vars = _key_vars(provider)
    if not key_vars:
        return "none"
    key = next((env_value(v) for v in key_vars if env_value(v)), None)
    if not key:
        raise LLMError(f"{' / '.join(key_vars)} missing from environment and .env")
    return key


def mime_of(image: bytes) -> str:
    return next((m for sig, m in MIME.items() if image.startswith(sig)), "image/jpeg")


def parse_json(text: str, schema: dict) -> dict:
    """The JSON object in a free-text reply (code fences and chatter around it are dropped). Raises ValueError."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < i:
        raise ValueError("no JSON object")
    obj = json.loads(t[i:j + 1])
    missing = [k for k in schema.get("required", []) if k not in obj]
    if missing:
        raise ValueError(f"missing keys {missing}")
    return obj


def anthropic_schema(schema: dict) -> dict:
    """Our JSON schemas in the subset Anthropic's constrained decoding accepts: every object closed with
    additionalProperties false; numeric/string-length constraints and minItems above 1 dropped (400 otherwise)."""
    if isinstance(schema, list):
        return [anthropic_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: anthropic_schema(v) for k, v in schema.items()
           if k not in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
                        "maxLength", "maxItems")}
    if out.get("minItems", 0) > 1:
        out["minItems"] = 1
    t = out.get("type")
    if t == "object" or (isinstance(t, list) and "object" in t) or "properties" in out:
        out["additionalProperties"] = False
    return out


# ---------------------------------------------------------------- LangChain chat models
_chat_models: dict[tuple, Any] = {}
_chat_models_lock = threading.Lock()


def _chat_model(model: str, temperature: float | None, max_tokens: int | None, timeout: float):
    """One LangChain chat model per (model name, temperature, max_tokens, timeout), built on first use. Their own
    retries are off: generate() retries, so Result.retries counts every failed attempt."""
    key = (model, temperature, max_tokens, timeout)
    with _chat_models_lock:
        if key not in _chat_models:
            _chat_models[key] = _new_chat_model(model, temperature, max_tokens, timeout)
        return _chat_models[key]


def _new_chat_model(model: str, temperature: float | None, max_tokens: int | None, timeout: float):
    provider, name = provider_of(model)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        name, _, level = name.partition("@")
        return ChatGoogleGenerativeAI(model=name, google_api_key=_api_key(provider), max_retries=0, timeout=timeout,
                                      max_output_tokens=max_tokens, **({"thinking_level": level} if level else {}))
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=name, api_key=_api_key(provider), max_tokens=max_tokens or 8192, max_retries=0,
                             default_request_timeout=timeout)
    from langchain_openai import ChatOpenAI
    base = PROVIDERS[provider][0]
    url = (env_value(base) or LOCAL_DEFAULT_URL) if provider == "local" else base
    extra = {}
    if provider == "local":
        import httpx
        # Thinking off for models whose chat template reads enable_thinking (Qwen3's hybrid models, e.g. Qwen/Qwen3-4B).
        # The deployed base, Qwen/Qwen3-4B-Instruct-2507, has no thinking mode: its chat template (tokenizer_config.json
        # on the Hugging Face Hub, read 2026-12-01) does not read the flag, so it changes nothing there.
        extra = {"temperature": temperature, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        timeout = httpx.Timeout(timeout, connect=min(timeout, LOCAL_CONNECT_TIMEOUT))
    return ChatOpenAI(model=name, base_url=url, api_key=_api_key(provider), max_retries=0, timeout=timeout,
                      use_responses_api=False, max_tokens=max_tokens, **extra)


def _structured_target(output, schema: dict, provider: str):
    """What with_structured_output gets: the Pydantic class (Gemini; Anthropic when no dict schema is given), or the
    dict schema in the form each provider takes (OpenAI-style: named "out" and not strict, as before LangChain, also
    for a Pydantic class, which generate() then validates itself). An Anthropic dict schema does not come here: see
    _anthropic_dict."""
    if output is not None and provider in ("gemini", "anthropic"):
        return output
    if provider == "gemini":
        return schema
    return {"name": "out", "schema": schema}


def _anthropic_dict(chat, schema: dict):
    """Anthropic with a dict schema: LangChain's structured output refuses the harness schemas (no title; a
    ["string", "null"] type), so the schema goes on the request as output_config.format, our closed subset, as the
    SDK call did before LangChain; generate() parses the text."""
    return chat.bind(output_config={"format": {"type": "json_schema", "schema": anthropic_schema(schema)}})


def _content(text: str, image: bytes | None) -> list[dict]:
    blocks = ([{"type": "image", "base64": base64.b64encode(image).decode(), "mime_type": mime_of(image)}]
              if image else [])
    return blocks + [{"type": "text", "text": text}]


def _causes(e: BaseException):
    """The exception and its chain of causes (LangChain wraps the SDK error; the HTTP status sits on the cause)."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__ or e.__context__


def _status_of(e: Exception) -> int | None:
    for x in _causes(e):
        s = getattr(x, "status_code", None) or getattr(x, "code", None)
        if isinstance(s, int) and 100 <= s < 600:
            return s
    return None


def _fails_at_once(e: Exception) -> bool:
    s = _status_of(e)
    if s is not None and 400 <= s < 500 and any(m in str(e).lower() for m in NO_CREDIT):
        return True
    return s is not None and 400 <= s < 500 and s not in RETRYABLE_4XX


def reason_of(e: BaseException) -> str:
    """Why a call failed, for the usage log: timeout, refused (no connection), http <status>, or error."""
    s = _status_of(e)
    if s is not None:
        return f"http {s}"
    names = [type(x).__name__ for x in _causes(e)]
    if any("Timeout" in n for n in names):
        return "timeout"
    if any("Connect" in n or n == "ConnectionRefusedError" for n in names):
        return "refused"
    return "error"


def _result(message, model: str, seconds: float, attempt: int) -> Result:
    u = message.usage_metadata or {}
    tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)  # output includes thinking
    thought = (u.get("output_token_details") or {}).get("reasoning", 0) or 0
    pin, pout = PRICES.get(provider_of(model)[1].partition("@")[0], (0.0, 0.0))
    return Result(None, message.text, tin, tout, round(seconds, 3), (tin * pin + tout * pout) / 1e6, model, attempt,
                  thought)


def _check_finished(message):
    reason = (message.response_metadata or {}).get("stop_reason")
    if reason in ("refusal", "max_tokens"):
        raise ValueError(f"stop_reason {reason}")


def _sleep_before_retry(attempt: int):
    time.sleep(min(30, 2 ** attempt * 2) + random.random())


def generate(prompt: str, image: bytes | None = None, schema: dict | None = None, system: str | None = None,
             model: str | None = None, retries: int = 5, max_tokens: int | None = None, output=None,
             timeout: float = 600) -> Result:
    """timeout: seconds per attempt; retries: attempts after the first (each failed attempt waits a backoff, so an app
    call costs at most about (retries + 1) * timeout + 3 s). Raises LLMError, its .reason the last attempt's."""
    from langchain_core.messages import HumanMessage, SystemMessage

    model = model or DEFAULT_MODEL
    provider = provider_of(model)[0]
    json_schema = schema if schema is not None else output.model_json_schema() if output is not None else None
    structured = json_schema is not None
    native = structured and not (provider == "local" and os.environ.get("LOCAL_LLM_SCHEMA") == "0")
    bound = native and provider == "anthropic" and (schema is not None or output is None)  # reply parsed from text
    text = prompt + (SCHEMA_IN_PROMPT + json.dumps(json_schema, ensure_ascii=False) if structured and not native else "")
    messages = ([SystemMessage(system)] if system else []) + [HumanMessage(content=_content(text, image))]
    last, reason, sample = "", "error", False
    for attempt in range(retries + 1):
        # Local: greedy; a retry after a malformed or invalid reply samples, since greedy would only repeat it. A retry
        # after a network or server error stays greedy.
        temperature = (0.7 if sample else 0) if provider == "local" else None
        chat = _chat_model(model, temperature, max_tokens, timeout)
        if bound:
            chat = _anthropic_dict(chat, json_schema)
        elif native:
            chat = chat.with_structured_output(_structured_target(output if schema is None else None, json_schema,
                                                                  provider), method="json_schema", include_raw=True)
        t0 = time.perf_counter()
        try:
            reply = chat.invoke(messages)
        except Exception as e:  # rate limits, 5xx, timeouts
            USAGE.fail()
            last, reason = f"{type(e).__name__}: {str(e)[:200]}", reason_of(e)
            if _fails_at_once(e):
                raise LLMError(last, reason) from e
            if attempt < retries:
                _sleep_before_retry(attempt)
            continue
        message = reply["raw"] if native and not bound else reply
        r = _result(message, model, time.perf_counter() - t0, attempt)
        USAGE.add(r)  # billed even if the reply below is unusable
        try:
            _check_finished(message)
            if native and not bound:
                if reply["parsing_error"] is not None:
                    raise reply["parsing_error"]
                parsed = reply["parsed"]
            elif structured:
                parsed = parse_json(r.text, json_schema)
            else:
                return r
            if output is not None and not isinstance(parsed, output):
                parsed = output.model_validate(parsed)
        except Exception as e:  # malformed or invalid reply, refusal, cut off
            USAGE.fail()
            last, reason, sample = f"{type(e).__name__}: {str(e)[:200]}", "invalid", True
            if attempt < retries:
                _sleep_before_retry(attempt)
            continue
        if output is not None:
            r.parsed, r.output = parsed, parsed.model_dump(mode="json")
        else:
            r.output = parsed
        return r
    raise LLMError(last, reason)
