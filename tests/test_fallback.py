"""core.session's fallback chain per call kind (settings.MODELS) against fake servers: a local: model that is down or
hangs hands the turn to the next model in the same request, is skipped for settings.LOCAL_SKIP_SECONDS after a
failure, and is tried again after that."""
import json
import socket
import time

import pytest

from core import llm, session, settings
from core.scenarios import load

SCEN = load()[0]
SID = next(k for k, s in SCEN.items() if s.nhom == "lua_dao")
LOCAL, CLOUD = "local:qwen3-4b-e13c", "gemini-3.5-flash-lite"


@pytest.fixture
def chain(fake_server, monkeypatch):
    fake_server["default"] = json.dumps({"du_doan": SID, "cau_hoi": "Ai nhắn cho bạn trước?"})
    monkeypatch.setitem(settings.MODELS, "chat", [LOCAL, CLOUD])
    monkeypatch.setitem(settings.TIMEOUT, "chat", 1.0)
    monkeypatch.setattr(session, "LOCAL", {"down_until": 0.0})
    return fake_server


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def silent(monkeypatch):
    """A server that accepts the connection and never answers."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(16)
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{s.getsockname()[1]}/v1")
    yield
    s.close()


def turn(state=None):
    state = state or session.new_state("moi", "ca_nhan")
    t = session.start(state, SCEN, "có người nhắn mình chuyển tiền")
    return t, state["calls"][-1]


def gemini_calls(box):
    return sum(":generateContent" in p for p, _ in box["seen"])


def test_local_down_falls_back_in_the_same_turn(chain, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{closed_port()}/v1")
    t, call = turn()
    assert t["kind"] == "cau_hoi" and t["text"] == "Ai nhắn cho bạn trước?"
    assert call["ok"] and call["model"] == CLOUD and call["failed"] == [{"model": LOCAL, "reason": "refused"}]
    assert session.local_skipped_until() > time.time()


def test_local_hanging_past_the_timeout_falls_back(chain, silent):
    """A port that accepts the connection and never answers: local: gets settings.LOCAL_CHAT_TIMEOUT (8 s), not the
    chat timeout of the cloud models, once and without a retry, then the next model answers in the same turn."""
    t0 = time.perf_counter()
    t, call = turn()
    assert t["kind"] == "cau_hoi" and call["model"] == CLOUD
    assert call["failed"] == [{"model": LOCAL, "reason": "timeout"}]
    assert 8.0 <= time.perf_counter() - t0 < 8.0 + 1.5


def test_local_connect_hanging_falls_back_after_the_connect_timeout(chain, monkeypatch):
    """A server whose accept queue is full drops the handshake: the connect gives up after llm.LOCAL_CONNECT_TIMEOUT
    (3 s), well before the 8 s turn limit."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(0)
    fill = []
    for _ in range(3):  # fill the accept queue; later SYNs are dropped
        c = socket.socket()
        c.setblocking(False)
        c.connect_ex(srv.getsockname())
        fill.append(c)
    time.sleep(0.2)
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{srv.getsockname()[1]}/v1")
    try:
        t0 = time.perf_counter()
        t, call = turn()
        seconds = time.perf_counter() - t0
    finally:
        for c in fill + [srv]:
            c.close()
    assert t["kind"] == "cau_hoi" and call["model"] == CLOUD
    assert call["failed"] == [{"model": LOCAL, "reason": "timeout"}]
    assert 3.0 <= seconds < 3.0 + 1.5


def test_local_is_skipped_in_the_window_then_tried_again(chain, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{closed_port()}/v1")
    turn()
    _, call = turn()  # inside the window: not tried
    assert call["model"] == CLOUD and call["failed"] == [{"model": LOCAL, "reason": "skipped"}]
    monkeypatch.setenv("LOCAL_LLM_URL", chain["url"] + "/v1")  # the GPU is back (a new URL: drop the cached client)
    monkeypatch.setattr(llm, "_chat_models", {})
    session.LOCAL["down_until"] = time.time() - 1  # the window is over
    _, call = turn()
    assert call["model"] == LOCAL and call["failed"] == [] and session.local_skipped_until() is None


def test_every_model_down_ends_the_session_without_a_guess(chain, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{closed_port()}/v1")
    chain["default"] = (503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
    monkeypatch.setitem(settings.MODELS, "ket_luan", [CLOUD])
    monkeypatch.setitem(settings.MODELS, "dien_bang", [CLOUD])
    state = session.new_state("moi", "ca_nhan")
    t = session.start(state, SCEN, "có người nhắn mình chuyển tiền")
    assert t["kind"] == "ket_luan" and state["conclusion"]["muc"] == "chua_du_can_cu"
    chat_call = next(c for c in state["calls"] if c["kind"] == "chat")
    assert not chat_call["ok"] and [f["model"] for f in chat_call["failed"]] == [LOCAL, CLOUD]
    assert chat_call["failed"][1]["reason"] == "http 503"


def test_only_the_last_model_of_a_chain_retries(chain, monkeypatch):
    chain["replies"] = [(500, {"error": {"message": "x"}})]
    monkeypatch.setenv("LOCAL_LLM_URL", chain["url"] + "/v1")
    _, call = turn()
    assert call["model"] == CLOUD and call["failed"] == [{"model": LOCAL, "reason": "http 500"}]
    assert gemini_calls(chain) == 1
