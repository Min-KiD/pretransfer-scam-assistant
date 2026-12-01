"""The account-graph floor: while the M4 graph warning holds for a session (its clues shared with a staff-confirmed
account, at any turn, or the receiver yellow from the account graph), an ordinary guess ends chưa đủ căn cứ with one
fixed sentence; staff keep the model's guess and a flag. Yellow from customers' reports and light yellow do not
floor; a scam guess is never touched."""
import importlib

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings
from core.session import GRAPH_FLOOR_CHECKS, GRAPH_FLOOR_TEXT, GRAPH_YELLOW_FLOOR_TEXT

PASSWORD = "mat-khau-cua-bai-test"  # test values, never the real ones
RED, REPORT_YELLOW = "000123450010", "000123450007"  # hand-made demo accounts (core.lookup)
P1 = "0987654321"
ORDINARY = "bt_chuyen_cho_nguoi_than"


def fake(text=""):
    return llm.Result(None, text, 1, 1, 0.0, 0.0, "stub")


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    """Stub chat model: one question, then it concludes on the next message; a shipper story is the shipper scam,
    anything else an ordinary transfer to a relative."""
    last = next(m["text"] for m in reversed(history) if m["role"] == "user")
    r = fake()
    r.parsed = chat.ChatTurn(du_doan="gia_shipper" if "shipper" in last else ORDINARY,
                             cau_hoi="hỏi thêm?" if asked == 0 else "")
    return r


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Logged in as staff, who may use the customer routes too."""
    monkeypatch.setenv("APP_DB", str(tmp_path / "san.sqlite"))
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
    c = TestClient(app.main.app)
    assert c.post("/login", json={"ten": "admin", "mat_khau": PASSWORD}).status_code == 200
    return c


@pytest.fixture
def db(client):
    import app.main
    db = app.main.db
    db.add_report("r1", RED, "giong_chieu_lua", "gia_shipper", "dung_lai", [P1], [], {})  # P1 on a red account
    return db


def as_user(client, ten):
    c = TestClient(client.app)
    assert c.post("/login", json={"ten": ten, "mat_khau": PASSWORD}).status_code == 200
    return c


def session(c, so_tk, opening, answer):
    """Opening message, one question, the answer concludes: (session id, the last turn's customer JSON)."""
    s = c.post("/sessions", json={"so_tk": so_tk, "so_tien": 30000, "tin_mo_dau": opening}).json()
    assert s["kind"] == "cau_hoi"
    t = c.post(f"/sessions/{s['session_id']}/messages", data={"text": answer}).json()
    assert t["done"]
    return s["session_id"], t


def queued(client, sid):
    import app.main
    rid = app.main.db.report_id(sid)
    return next(r for r in client.get("/staff/queue").json() if r["id"] == rid)


def kinds(t):
    """The model calls of this turn ("Xem chi tiết kỹ thuật")."""
    return [c["loai"] for c in t["ky_thuat"]]


def assert_floored(client, sid, t, text=GRAPH_FLOOR_TEXT):
    k = t["ket_luan"]
    assert k["muc"] == "chua_du_can_cu"
    assert (k["san_do_thi"], k["du_doan"]) == (True, ORDINARY)  # "Xem chi tiết kỹ thuật"
    # fixed words only: the sentence and the checks that fit the reason, no signs, no wording call
    assert t["text"] == text and (k["dau_hieu"], k["viec_can_kiem_tra"]) == ([], list(GRAPH_FLOOR_CHECKS))
    assert "ket_luan" not in kinds(t) and "dien_bang" in kinds(t)  # the story table is still filled for staff
    q = queued(client, sid)
    assert (q["muc"], q["san_do_thi"], q["du_doan"]) == ("chua_du_can_cu", True, ORDINARY)


def assert_not_floored(client, sid, t, muc="giong_binh_thuong"):
    assert t["ket_luan"]["muc"] == muc and "ket_luan" in kinds(t)
    assert GRAPH_FLOOR_TEXT not in t["text"] and GRAPH_YELLOW_FLOOR_TEXT not in t["text"]
    assert t["ket_luan"]["san_do_thi"] is False
    assert queued(client, sid)["san_do_thi"] is False


def test_clue_shared_with_red_floors_an_ordinary_guess(client, db):
    sid, t = session(client, "999000111222", f"chuyển cho em họ, nó dùng số {P1}", "đúng rồi")
    assert t["canh_bao_do_thi"] is True
    assert_floored(client, sid, t)
    rep = next(r for r in db.reports() if r["session_id"] == sid)
    assert rep["noi_dung"]["ket_luan"]["du_doan"] == ORDINARY  # the staff report keeps the model's guess


def test_clue_only_in_the_last_message_counts(client, db):
    sid, t = session(client, "999000111333", "chuyển cho em họ", f"số của nó là {P1}")
    assert_floored(client, sid, t)


def test_graph_yellow_receiver_floors_without_a_clue(client, db):
    from e7.service import BY_GRAPH
    db.set_label("999000111444", "dang_bi_bao_cao", BY_GRAPH)
    sid, t = session(client, "999000111444", "chuyển cho em họ", "đúng rồi")
    assert t["canh_bao_do_thi"] is False
    assert_floored(client, sid, t, GRAPH_YELLOW_FLOOR_TEXT)  # the account's own saved reports: the account's sentence


def test_report_yellow_and_light_yellow_do_not_floor(client, db):
    from e7.service import BY_REPORTS
    db.set_label("999000111555", "dang_bi_bao_cao", BY_REPORTS)
    db.add_report("r2", "999000111666", "giong_chieu_lua", "gia_shipper", "dung_lai", [], [], {})  # one customer
    assert client.post("/transfer/check", json={"so_tk": "999000111666", "so_tien": 1}).json()["vang_nhat"]
    for so_tk in (REPORT_YELLOW, "999000111555", "999000111666"):
        sid, t = session(client, so_tk, "chuyển cho em họ", "đúng rồi")
        assert_not_floored(client, sid, t)


def test_a_scam_guess_is_unchanged(client, db):
    sid, t = session(client, "999000111777", f"shipper gọi từ số {P1}", "shipper bảo đơn lỗi")
    assert t["canh_bao_do_thi"] is True
    assert_not_floored(client, sid, t, "giong_chieu_lua")
    assert queued(client, sid)["du_doan"] == "gia_shipper"


def test_a_floored_session_never_makes_the_receiver_familiar(client, db):
    u1 = as_user(client, "user1")
    sid, t = session(u1, "999000111888", f"chuyển cho em họ, số {P1}", "đúng rồi")
    assert t["ket_luan"]["muc"] == "chua_du_can_cu"
    assert u1.post(f"/sessions/{sid}/decision", json={"nut": "van_chuyen"}).status_code == 200
    r = u1.post("/transfer/done", json={"so_tk": "999000111888", "so_tien": 30000}).json()
    assert r["nguon"] == "sau_canh_bao"
    c = u1.post("/transfer/check", json={"so_tk": "999000111888", "so_tien": 30000}).json()
    assert (c["quen_voi_khach"], c["tro_chuyen"]) == (False, "moi_kiem_tra")
