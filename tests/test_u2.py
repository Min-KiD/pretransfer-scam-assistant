"""U2 (docs/tasks/U2-report-early-stop-light-yellow.md): the report is saved at the conclusion and the button only
records the choice; the early-stop button; abandoned sessions in the staff view; a file made before U2 keeps its
reports."""
import importlib
import sqlite3

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings
from core import session as S

ACC = "000123450004"  # moi, ca_nhan
CALLS = []


def fake(text="", output=None):
    return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    """Stub chat model: always asks while it may; its guess follows the last user message (shipper: a scam
    scenario, người thân: an ordinary one, else chua_du)."""
    CALLS.append(len(history))
    last = next(m["text"] for m in reversed(history) if m["role"] == "user")
    du_doan = ("gia_shipper" if "shipper" in last else "bt_chuyen_cho_nguoi_than" if "người thân" in last
               else chat.CHUA_DU)
    r = fake()
    r.parsed = chat.ChatTurn(du_doan=du_doan, cau_hoi=f"hỏi {asked + 1}?")
    return r


@pytest.fixture
def client(tmp_path, monkeypatch):
    CALLS.clear()
    monkeypatch.setenv("APP_DB", str(tmp_path / "u2.sqlite"))
    monkeypatch.setattr(dialog, "dien_bang", lambda text, f, h, **k: (dialog.clean_fills([]), fake(), 0))
    monkeypatch.setattr(chat, "ask_next", ask_next)
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table, **k: fake(f"kết luận {c.muc}"))
    for kind in ("chat", "reader", "dien_bang", "ket_luan"):
        monkeypatch.setitem(settings.MODELS, kind, [f"stub-{kind}"])
    import app.db
    import app.main
    importlib.reload(app.db)
    importlib.reload(app.main)
    return TestClient(app.main.app)


@pytest.fixture
def db(client):
    import app.main
    return app.main.db


def start(client, opening=None, so_tk=ACC):
    body = {"so_tk": so_tk, "so_tien": 30000} | ({"tin_mo_dau": opening} if opening else {})
    return client.post("/sessions", json=body).json()


def say(client, sid, text):
    return client.post(f"/sessions/{sid}/messages", data={"text": text}).json()


def stop(client, sid):
    return client.post(f"/sessions/{sid}/stop", json={})


def test_report_exists_at_the_conclusion_and_the_button_only_records_the_choice(client, db):
    s = start(client, "shipper lạ nhắn trước")
    sid = s["session_id"]
    for _ in range(3):
        t = say(client, sid, "shipper bảo đơn lỗi")
    assert t["done"] and t["ket_luan"]["muc"] == "giong_chieu_lua"
    rep, = db.reports()  # saved without any button
    assert rep["session_id"] == sid and rep["nut"] is None and rep["muc"] == "giong_chieu_lua"
    assert db.account(ACC)["nhan"] == "dang_bi_bao_cao"
    assert client.get("/staff/queue").json()[0]["nut"] is None
    d1 = client.post(f"/sessions/{sid}/decision", json={"nut": "kiem_tra_them"}).json()
    d2 = client.post(f"/sessions/{sid}/decision", json={"nut": "van_chuyen"})
    assert d2.status_code == 200 and d2.json()["report_id"] == d1["report_id"] == rep["id"]
    rep, = db.reports()
    assert rep["nut"] == "van_chuyen"


def test_first_stop_only_asks_then_the_next_press_concludes(client, db):
    s = start(client, "shipper lạ nhắn trước")
    sid = s["session_id"]
    calls, history = len(CALLS), list(db.session(sid)["state"]["history"])
    first = stop(client, sid).json()
    assert (first["kind"], first["text"], first["done"]) == ("xin_them", S.STOP_ASK, False)
    assert len(CALLS) == calls and db.session(sid)["state"]["history"] == history  # no call; the model never sees it
    assert db.reports() == []
    t = stop(client, sid).json()
    assert len(CALLS) == calls  # concluded from the guess already given
    assert t["done"] and t["ket_luan"]["muc"] == "giong_chieu_lua" and t["text"].startswith(S.STOP_TEXT)
    rep, = db.reports()
    assert rep["dung_som"] == 1 and rep["noi_dung"]["ket_luan"]["dung_som"] is True
    q, = client.get("/staff/queue").json()
    assert q["dung_som"] is True and q["nut"] is None
    assert stop(client, sid).status_code == 409


def test_stop_after_answering_the_request_concludes_and_an_ordinary_guess_is_not_enough(client, db):
    s = start(client, "chuyển tiền cho người thân")
    sid = s["session_id"]
    stop(client, sid)
    t = say(client, sid, "người thân nhờ, mình gặp rồi")  # the answer asked for; the chat goes on as usual
    assert t["kind"] == "cau_hoi" and not t["done"]
    t = stop(client, sid).json()
    assert t["done"] and t["ket_luan"]["muc"] == "chua_du_can_cu"  # never giong_binh_thuong on an early stop
    assert db.account(ACC)["nhan"] == "moi"


def test_stop_before_any_guess_is_not_enough(client, db):
    s = start(client)  # the fixed opening question: no chat call, no guess yet
    assert stop(client, s["session_id"]).json()["kind"] == "xin_them"
    t = stop(client, s["session_id"]).json()
    assert t["done"] and t["ket_luan"]["muc"] == "chua_du_can_cu" and CALLS == []
    assert db.reports()[0]["dung_som"] == 1


def test_early_verdict():
    from core.scenarios import load
    scen = load()[0]
    assert S.early_verdict(["bt_chuyen_cho_nguoi_than", "gia_shipper"], scen) == "giong_chieu_lua"
    assert S.early_verdict(["gia_shipper", "bt_chuyen_cho_nguoi_than"], scen) == "chua_du_can_cu"
    assert S.early_verdict(["gia_shipper", chat.CHUA_DU], scen) == "chua_du_can_cu"
    assert S.early_verdict([], scen) == "chua_du_can_cu"


def test_abandoned_after_ten_minutes_only(client, db, monkeypatch):
    import time

    import app.main
    left = start(client, "có người nhắn mình")["session_id"]  # a customer message, then nothing
    start(client)  # no customer message: not abandoned
    done = start(client, "không biết nữa")["session_id"]
    stop(client, done)
    stop(client, done)  # concluded: not abandoned
    now = time.time()
    monkeypatch.setattr(app.main, "clock", lambda: now + 9 * 60)
    assert client.get("/staff/abandoned").json() == []
    monkeypatch.setattr(app.main, "clock", lambda: now + 11 * 60)
    a, = client.get("/staff/abandoned").json()
    assert (a["session_id"], a["so_tk"], a["tin_khach"]) == (left, ACC, ["có người nhắn mình"])
    assert db.account(ACC)["nhan"] == "moi"


def test_a_file_made_before_u2_keeps_its_reports(tmp_path):
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
CREATE TABLE reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL UNIQUE, so_tk TEXT NOT NULL, muc TEXT NOT NULL,
  kich_ban TEXT, nut TEXT NOT NULL, sdt TEXT NOT NULL, link TEXT NOT NULL, noi_dung TEXT NOT NULL, tao_luc REAL NOT NULL,
  jev_diem REAL, jev_chon TEXT, jev_p REAL, jev_model TEXT);
INSERT INTO reports (session_id, so_tk, muc, kich_ban, nut, sdt, link, noi_dung, tao_luc, jev_diem)
  VALUES ('s1', '000123450004', 'giong_chieu_lua', 'gia_shipper', 'dung_lai', '[]', '[]', '{}', 1.0, 0.7);""")
    con.commit()
    con.close()
    from app.db import DB
    d = DB(path)
    old, = d.reports()
    assert (old["session_id"], old["nut"], old["jev_diem"], old["dung_som"]) == ("s1", "dung_lai", 0.7, 0)
    rid = d.add_report("s2", "000123450004", "chua_du_can_cu", None, None, [], [], {}, True)
    assert d.add_report("s2", "000123450004", "chua_du_can_cu", None, None, [], [], {}) == rid
    assert [r["nut"] for r in d.reports()] == ["dung_lai", None]
