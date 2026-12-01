"""The account graph in the app (EXPERIMENTS.md, M4): live clues warn only this session and write nothing; a graph
yellow needs saved reports of 2 customers sharing a rare clue directly with a red account; never through an
unconfirmed account; staff actions; what the customer sees; the staff view."""
import importlib
import json
import re

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings

RED = "000123450010"  # seed account, da_xac_nhan
P1, P2 = "0987654321", "0971112223"


def fake(text="", output=None):
    return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    """Stub chat model: keeps asking, says chua_du at the end (the opening question, then 3)."""
    r = fake()
    r.parsed = chat.ChatTurn(du_doan=chat.CHUA_DU, cau_hoi=f"hỏi {asked + 1}?")
    return r


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Logged in as staff (U1 login), who may use the customer routes too."""
    monkeypatch.setenv("APP_DB", str(tmp_path / "m4.sqlite"))
    monkeypatch.setenv("DEMO_PASSWORD", "mat-khau-cua-bai-test")  # test values, never the real ones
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
    assert c.post("/login", json={"ten": "admin", "mat_khau": "mat-khau-cua-bai-test"}).status_code == 200
    return c


@pytest.fixture
def db(client):
    import app.main
    return app.main.db


def report(db, sid, so_tk, phones, muc="giong_binh_thuong"):
    db.add_report(sid, so_tk, muc, "bt_mua_online_nguoi_ban_moi", "van_chuyen", phones, [], {})


def promote(db):
    from e7.service import promote_related_accounts
    return promote_related_accounts(db)


def label(client, so_tk, act):
    return client.post(f"/staff/accounts/{so_tk}/label", json={"hanh_dong": act}).json()


def as_user(client, ten):
    """Another logged-in client of the same app (U1 login)."""
    c = TestClient(client.app)
    assert c.post("/login", json={"ten": ten, "mat_khau": "mat-khau-cua-bai-test"}).status_code == 200
    return c


def session(client, so_tk, text):
    """A whole session through the API that ends in chua_du_can_cu, every answer `text`; all customer JSON."""
    out = [client.post("/transfer/check", json={"so_tk": so_tk, "so_tien": 30000}).json()]
    s = client.post("/sessions", json={"so_tk": so_tk, "so_tien": 30000, "tin_mo_dau": text}).json()
    out.append(s)
    while not out[-1]["done"]:
        out.append(client.post(f"/sessions/{s['session_id']}/messages", data={"text": text}).json())
    out.append(client.post(f"/sessions/{s['session_id']}/decision", json={"nut": "kiem_tra_them"}).json())
    return out


def test_live_clue_warns_this_session_only_and_writes_nothing(client, db):
    from e7.service import SESSION_GRAPH_WARNING
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    for so_tk in ("999000111222", "000123450005"):  # a new account; the delivery company's seed account
        s = client.post("/sessions", json={"so_tk": so_tk, "so_tien": 1000, "tin_mo_dau": f"nó gọi số {P1}"}).json()
        assert s["canh_bao_do_thi"] is True and s["loi_do_thi"] == SESSION_GRAPH_WARNING
        t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "không biết"}).json()
        assert t["canh_bao_do_thi"] is True  # earlier messages of the session still count
        c = client.post("/transfer/check", json={"so_tk": so_tk, "so_tien": 1000}).json()  # a second user
        assert (c["nhan"], c["canh_bao"], c["do_thi"], c["loi_do_thi"]) == ("moi", None, False, None)
    assert db.account("999000111222") is None and db.account("000123450005")["dat_boi"] == "du_lieu_mau"
    assert db.graph_alerts() == []
    # the check no longer takes clues: extra fields are ignored and write nothing
    c = client.post("/transfer/check", json={"so_tk": "999000111333", "so_tien": 1, "sdt": [P1]}).json()
    assert c["nhan"] == "moi" and db.account("999000111333") is None
    # without a red neighbour, or with only public clues, no warning
    s = client.post("/sessions", json={"so_tk": "999000111444", "so_tien": 1,
                                       "tin_mo_dau": f"số {P2}, link m.shopee.vn"}).json()
    assert s["canh_bao_do_thi"] is False and s["loi_do_thi"] is None


def test_screenshot_strings_warn_this_session_only(client, db, monkeypatch):
    from core import reader
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    rd = reader.Reading("vlm", {"kenh": "zalo"}, result=fake())
    rd.strings["phone"] = [P1]
    monkeypatch.setattr(reader, "READERS", [lambda img, model=None, **k: rd])
    s = client.post("/sessions", json={"so_tk": "999000333444", "so_tien": 1000}).json()
    assert s["canh_bao_do_thi"] is False
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 8  # the app refuses uploads without an image signature
    t = client.post(f"/sessions/{s['session_id']}/messages", files={"image": ("a.png", png, "image/png")}).json()
    assert t["canh_bao_do_thi"] is True
    assert db.account("999000333444") is None and db.graph_alerts() == []


def test_persistent_yellow_needs_saved_reports_of_two_customers(client, db):
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    x = "999000555222"
    first = session(client, x, f"không biết, nó gọi số {P1}")
    assert any(o.get("canh_bao_do_thi") for o in first)
    assert db.account(x) is None and db.graph_alerts() == []  # one session: not enough
    session(client, x, f"vẫn số {P1}")
    assert db.account(x) is None and db.graph_alerts() == []  # the same customer again: still one (U2)
    session(as_user(client, "user1"), x, f"nó gọi từ số {P1.replace('0987', '0987 ')}")
    acc = db.account(x)
    assert (acc["nhan"], acc["dat_boi"]) == ("dang_bi_bao_cao", "do_thi_tu_dong")
    c = client.post("/transfer/check", json={"so_tk": x, "so_tien": 1}).json()
    assert (c["canh_bao"], c["tro_chuyen"], c["do_thi"]) == ("vang", "bat_luon", True)
    # the yellow of users' reports keeps its own wording
    c7 = client.post("/transfer/check", json={"so_tk": "000123450007", "so_tien": 1}).json()
    assert (c7["canh_bao"], c7["do_thi"], c7["loi_do_thi"]) == ("vang", False, None)


def test_two_step_chain_gives_nothing(client, db):
    from e7.service import session_warning
    y, x = "999000600001", "999000600002"
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    report(db, "y1", y, [P1, P2])
    report(db, "y2", y, [P1, P2])
    report(db, "x1", x, [P2])
    report(db, "x2", x, [P2])
    assert promote(db) == [y]
    assert db.account(x) is None
    assert session_warning(db, x, [P2], []) is False
    assert session_warning(db, "999000600003", [P2], []) is False


def test_staff_remove_recalls_direct_dependants(client, db):
    y = "999000700001"
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    report(db, "y1", y, [P1])
    report(db, "y2", y, [P1])
    assert promote(db) == [y]
    out = label(client, RED, "go")
    assert out["do_thi_go_vang"] == [y]
    assert (db.account(y)["nhan"], db.account(y)["dat_boi"]) == ("moi", "do_thi_go_tu_dong")
    assert db.graph_alert(y) is None


def test_mid_chain_confirm_then_remove_and_cleared_never_promoted_again(client, db):
    y, x = "999000800001", "999000800002"
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    for sid in ("y1", "y2"):
        report(db, sid, y, [P1, P2])
    for sid in ("x1", "x2"):
        report(db, sid, x, [P2])
    assert promote(db) == [y]
    out = label(client, y, "duyet")  # staff confirm the middle account: now X is one step from red
    assert out["nhan"] == "da_xac_nhan" and out["do_thi_chuyen_vang"] == [x]
    out = label(client, y, "go")  # staff remove it again: X is recalled, Y is cleared
    assert out["do_thi_go_vang"] == [x] and db.account(x)["nhan"] == "moi"
    assert (db.account(y)["nhan"], db.account(y)["dat_boi"]) == ("moi", "nhan_vien_go")
    report(db, "y3", y, [P1])
    assert promote(db) == [] and db.account(y)["dat_boi"] == "nhan_vien_go"
    from e7.service import session_warning
    assert session_warning(db, y, [P1], []) is False


def test_quen_account_is_never_touched(client, db):
    quen = "000123450001"
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    report(db, "q1", quen, [P1])
    report(db, "q2", quen, [P1])
    assert promote(db) == [] and db.account(quen)["nhan"] == "quen"
    from e7.service import session_warning
    assert session_warning(db, quen, [P1], []) is False


DIGITS = re.compile(r"\d{6,}")
INTERNAL = ("đồ thị", "PPR", "bước", "do_thi_chuyen_vang", "bang_chung", "diem")


def test_customer_json_has_no_other_number_and_no_internal_word(client, db):
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    x = "999000900001"
    outs = session(client, x, f"nó gọi số {P1}, gửi link https://crypto-vip.site/a") + \
        session(as_user(client, "user1"), x, f"số {P1}")
    assert db.account(x)["dat_boi"] == "do_thi_tu_dong"  # the second check below is a graph yellow
    outs.append(client.post("/transfer/check", json={"so_tk": x, "so_tien": 1}).json())
    assert any(o.get("canh_bao_do_thi") for o in outs) and outs[-1]["do_thi"] is True
    for o in outs:
        text = json.dumps({k: v for k, v in o.items() if k != "session_id"}, ensure_ascii=False).replace(x, "")
        assert not DIGITS.search(text), text
        assert not any(w in text for w in INTERNAL), text
        assert "crypto-vip" not in text


def test_every_graph_yellow_is_in_the_staff_view_until_staff_act(client, db):
    y, z = "999000950001", "999000950002"
    report(db, "r1", RED, [P1], "giong_chieu_lua")
    for sid in ("y1", "y2"):
        report(db, sid, y, [P1])  # has reports: the old view dropped it
    for sid in ("z1", "z2"):
        report(db, sid, z, [P1])
    assert sorted(promote(db)) == [y, z]
    db.delete_graph_alert(z)  # even without its alert row
    pending = client.get("/staff/clusters").json()["cho_duyet_tu_do_thi"]
    assert {a["so_tk"] for a in pending} == {y, z}
    assert next(a for a in pending if a["so_tk"] == y)["bang_chung_do_thi"]
    label(client, y, "duyet")
    assert {a["so_tk"] for a in client.get("/staff/clusters").json()["cho_duyet_tu_do_thi"]} == {z}


def test_link_regex_needs_a_boundary_after_the_domain():
    from e7.service import extract_clues_from_text
    for text in ("xong roi.co gi khong", "roi.cong viec", "abc.comment", "ok.vnd", "roi.me oi"):
        assert extract_clues_from_text(text)[1] == [], text
    ph, dm = extract_clues_from_text(
        "Chuyển 5000000đ tới 999000777888, nó gọi số 0987.654.321 gửi link https://crypto-vip.site/login và "
        "m.shopee.vn, www.abc.co, https://x.me/a",
        exclude_account="999000777888")
    assert ph == ["0987654321"]
    assert dm == ["abc.co", "crypto-vip.site", "m.shopee.vn", "x.me"]
