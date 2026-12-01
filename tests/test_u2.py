"""U2 (docs/tasks/U2-report-early-stop-light-yellow.md): the report is saved at the conclusion and the button only
records the choice; the early-stop button; abandoned sessions in the staff view; a file made before U2 keeps its
reports; light yellow (one customer) and yellow for everyone (two customers)."""
import importlib
import sqlite3

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings
from core import session as S

ACC = "000123450004"  # moi, ca_nhan
CALLS = []
PASSWORD = "mat-khau-cua-bai-test"  # test values, never the real ones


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
    monkeypatch.setenv("DEMO_PASSWORD", PASSWORD)
    monkeypatch.setenv("SESSION_SECRET", "khoa-ky-cookie-cua-bai-test")
    monkeypatch.setattr(dialog, "dien_bang", lambda text, f, h, **k: (dialog.clean_fills([]), fake(), 0))
    monkeypatch.setattr(chat, "ask_next", ask_next)
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table, **k: fake(f"kết luận {c.muc}"))
    for kind in ("chat", "reader", "dien_bang", "ket_luan"):
        monkeypatch.setitem(settings.MODELS, kind, [f"stub-{kind}"])
    import app.auth
    import app.db
    import app.main
    importlib.reload(app.auth)
    importlib.reload(app.db)
    importlib.reload(app.main)
    return as_user(TestClient(app.main.app), "admin")  # staff may use the customer routes too


def as_user(client, ten):
    c = TestClient(client.app)
    assert c.post("/login", json={"ten": ten, "mat_khau": PASSWORD}).status_code == 200
    return c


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
    assert db.account(ACC)["nhan"] == "moi" and rep["khach"] == "admin"  # one customer: light yellow only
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


def scam_session(client):
    """A session that ends giong_chieu_lua (the early stop, from the shipper guess)."""
    sid = start(client, "shipper lạ nhắn trước")["session_id"]
    stop(client, sid)
    assert stop(client, sid).json()["ket_luan"]["muc"] == "giong_chieu_lua"


def check(client, so_tk=ACC):
    return client.post("/transfer/check", json={"so_tk": so_tk, "so_tien": 30000}).json()


def light(client):
    return {a["so_tk"]: a for a in client.get("/staff/clusters").json()["cho_duyet_vang_nhat"]}


def test_one_customer_light_yellow_two_customers_yellow_for_everyone(client, db):
    import app.main
    from e7.service import is_light_yellow_for
    u1, u2, u3 = (as_user(client, f"user{i}") for i in (1, 2, 3))
    scam_session(u1)
    assert db.account(ACC)["nhan"] == "moi"
    c = check(u1)  # the customer who made the report gets their own sentence, a light band and the chat
    assert (c["vang_nhat"], c["khach_da_bao"], c["canh_bao"], c["tro_chuyen"], c["loi_vang_nhat"]) == (
        True, True, "vang_nhat", "bat_luon", app.main.LIGHT_YELLOW_TEXT)
    c = check(u2)  # another customer: a neutral reminder and the chat, no band, never "being reported"
    assert (c["vang_nhat"], c["khach_da_bao"], c["canh_bao"], c["tro_chuyen"], c["loi_vang_nhat"], c["nhan"]) == (
        True, False, None, "bat_luon", app.main.LIGHT_YELLOW_OTHERS_TEXT, "moi")
    assert is_light_yellow_for(db, ACC, "user1") and not is_light_yellow_for(db, ACC, "user2")
    assert not is_light_yellow_for(db, ACC, None)
    a = light(client)[ACC]  # staff see it, with the reason
    assert (a["so_khach"], a["khach"]) == (1, ["user1"]) and "1 khách" in a["ly_do"]
    scam_session(u1)  # the same customer again: still one customer
    assert db.account(ACC)["nhan"] == "moi" and light(client)[ACC]["so_khach"] == 1
    scam_session(u2)  # a second customer: yellow for everyone
    acc = db.account(ACC)
    assert (acc["nhan"], acc["dat_boi"]) == ("dang_bi_bao_cao", "bao_cao_tu_dong")
    c = check(u3)
    assert (c["canh_bao"], c["tro_chuyen"], c["vang_nhat"], c["khach_da_bao"]) == ("vang", "bat_luon", False, False)
    assert ACC not in light(client) and not is_light_yellow_for(db, ACC, "user1")


def test_setting_khong_shows_other_customers_nothing(client, db, monkeypatch):
    monkeypatch.setattr(settings, "LIGHT_YELLOW_OTHERS", "khong")
    u1, u2 = as_user(client, "user1"), as_user(client, "user2")
    scam_session(u1)
    assert check(u1)["khach_da_bao"] is True
    c = check(u2)
    assert (c["vang_nhat"], c["canh_bao"], c["tro_chuyen"], c.get("loi_vang_nhat")) == (
        False, None, "moi_kiem_tra", None)


def test_staff_clear_resets_the_count_and_reports_never_raise_it_again(client, db):
    from e7.service import is_light_yellow_for
    u1, u2, u3 = (as_user(client, f"user{i}") for i in (1, 2, 3))
    scam_session(u1)
    assert client.post(f"/staff/accounts/{ACC}/label", json={"hanh_dong": "go"}).status_code == 200
    assert check(u1)["vang_nhat"] is False and ACC not in light(client)  # the count starts again
    assert check(u2)["vang_nhat"] is False  # and the others' reminder is gone too
    scam_session(u2)
    scam_session(u3)  # two customers after the clear: no yellow for everyone
    acc = db.account(ACC)
    assert (acc["nhan"], acc["dat_boi"]) == ("moi", "nhan_vien_go")
    c1, c2 = check(u1), check(u2)
    assert (c2["vang_nhat"], c2["khach_da_bao"]) == (True, True) and (c1["vang_nhat"], c1["khach_da_bao"]) == (
        True, False)  # user1's old report was before the clear: now only the others' reminder
    assert is_light_yellow_for(db, ACC, "user3")
    a = light(client)[ACC]
    assert (a["so_khach"], a["khach"]) == (2, ["user2", "user3"]) and "đã gỡ" in a["ly_do"]


def skip(client, khong_nhac):
    return client.post("/transfer/skip", json={"so_tk": ACC, "so_tien": 30000, "khong_nhac": khong_nhac}).json()


def test_do_not_remind_ranks_light_yellow_between_new_and_yellow(client, db):
    u1, u2 = as_user(client, "user1"), as_user(client, "user2")
    assert skip(u1, True)["khong_nhac"] is True  # ticked while the account was new (0)
    assert check(u1)["quen_voi_khach"] is True  # the skip paid it (U3b): familiar for user1 while it stays new
    scam_session(u1)
    c = check(u1)  # light yellow (1) is worse than new: the mark ends
    assert (c["vang_nhat"], c["khong_nhac"]) == (True, False)
    assert skip(u1, True)["khong_nhac"] is True  # ticked again at light yellow
    assert check(u1)["khong_nhac"] is True
    scam_session(u2)  # yellow for everyone (2): worse again
    c = check(u1)
    assert (c["canh_bao"], c["vang_nhat"], c["khong_nhac"]) == ("vang", False, False)


def test_staff_reset_puts_light_yellow_back_to_the_seed(client, db):
    u1 = as_user(client, "user1")
    from app import seed
    seed.seed(db)  # the demo world brings light yellows of its own
    before = light(client)
    sid = start(u1, "shipper lạ nhắn trước")["session_id"]
    stop(u1, sid)
    stop(u1, sid)
    assert check(u1)["vang_nhat"] is True and ACC in light(client)
    assert client.post("/staff/reset").status_code == 200
    assert check(u1)["vang_nhat"] is False and light(client) == before
    u1.post(f"/sessions/{sid}/decision", json={"nut": "van_chuyen"})  # the button after the reset
    assert check(u1)["vang_nhat"] is False and light(client) == before  # brings no report back
