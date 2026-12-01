"""The look-alike floor: an ordinary guess of a scenario that cannot be told apart from a scam from the story alone
(`kho_phan_biet_voi`) ends chưa đủ căn cứ with a fixed sentence and that scenario's own checks; staff keep the model's
pick, see the floor, and do not get it as a possible new trick. The red and graph floors come first; an early stop
and every other guess are untouched. Also the invitation to check a receiver the customer already paid (a skip).
Models stubbed as in test_graph_floor."""
import pytest

import test_graph_floor as gf
from core import chat, dialog
from core.infer import GENERIC_CHECKS
from core.session import FLOOR_TEXT, GRAPH_FLOOR_TEXT, LOOK_ALIKE_TEXT, STOP_TEXT

SHOP, DEPOSIT, ORDINARY = "bt_mua_online_nguoi_ban_moi", "dat_coc_gia_re", gf.ORDINARY
client, db, session, queued, kinds = gf.client, gf.db, gf.session, gf.queued, gf.kinds


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    """Stub chat model: one question, then it concludes; a shop story is the new-seller purchase, a deposit story the
    deposit scam, anything else an ordinary transfer to a relative."""
    said = " ".join(m["text"] for m in history if m["role"] == "user")
    r = gf.fake()
    r.parsed = chat.ChatTurn(du_doan=DEPOSIT if "cọc" in said else SHOP if "shop" in said else ORDINARY,
                             cau_hoi="hỏi thêm?" if asked == 0 else "")
    return r


@pytest.fixture(autouse=True)
def look_alike_model(client, monkeypatch):
    monkeypatch.setattr(chat, "ask_next", ask_next)


def scen():
    import app.main
    return app.main.SCEN


def test_every_look_alike_scenario_has_its_floor_sentence():
    import app.main
    assert {k for k, s in app.main.SCEN.items() if s.kho_phan_biet_voi} == set(LOOK_ALIKE_TEXT)


def test_a_look_alike_guess_makes_no_wording_call(client, db, monkeypatch):
    """Counted at the writer: none for the look-alike guess, which returns the fixed sentence; one for another
    ordinary guess, whose text is the writer's."""
    calls = []
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table, **k: calls.append(c.muc) or gf.fake("lời viết"))
    _, t = session(client, "999000222666", "mua áo của shop", "đúng rồi")
    assert (calls, t["text"], t["ket_luan"]["du_doan"]) == ([], LOOK_ALIKE_TEXT[SHOP], SHOP)
    _, t = session(client, "999000222777", "chuyển cho em họ", "đúng rồi")
    assert (calls, t["text"]) == (["giong_binh_thuong"], "lời viết")


def test_a_look_alike_guess_ends_not_enough_with_its_own_sentence(client, db):
    import app.main
    u1 = gf.as_user(client, "user1")
    sid, t = session(u1, "999000222111", "mua áo của shop trên facebook", "shop bảo chuyển trước")
    k, s = t["ket_luan"], scen()[SHOP]
    assert (k["muc"], k["top"], k["du_doan"], k["san_kho_phan_biet"], k["san_do_thi"]) == (
        "chua_du_can_cu", SHOP, SHOP, DEPOSIT, False)
    assert t["text"] == LOOK_ALIKE_TEXT[SHOP] and (k["dau_hieu"], k["viec_can_kiem_tra"]) == ([], s.viec_can_kiem_tra)
    assert "ket_luan" not in kinds(t) and "dien_bang" in kinds(t)  # fixed words; the story table is still filled
    q = queued(client, sid)  # staff: the model's pick, with the floor and the scam it looks like
    assert (q["muc"], q["kich_ban"], q["kich_ban_tu"], q["du_doan"], q["san_kho_phan_biet"]) == (
        "chua_du_can_cu", s.ten, "mo_hinh", SHOP, scen()[DEPOSIT].ten)
    assert q["id"] not in [b["id"] for b in client.get("/staff/clusters").json()["co_the_la_chieu_moi"]]
    # paying after it does not make the shop familiar: the next transfer is offered a check again
    assert u1.post(f"/sessions/{sid}/decision", json={"nut": "van_chuyen"}).status_code == 200
    assert u1.post("/transfer/done", json={"so_tk": "999000222111", "so_tien": 30000}).json()["nguon"] == "sau_canh_bao"
    c = u1.post("/transfer/check", json={"so_tk": "999000222111", "so_tien": 30000}).json()
    assert (c["quen_voi_khach"], c["tro_chuyen"], c["loi_moi"]) == (False, "moi_kiem_tra", app.main.INVITE)


def test_a_scam_guess_and_another_ordinary_guess_are_untouched(client, db):
    for opening, muc, top in (("shop đòi đặt cọc trước", "giong_chieu_lua", DEPOSIT),
                              ("chuyển cho em họ", "giong_binh_thuong", ORDINARY)):
        sid, t = session(client, "999000222222", opening, "đúng rồi")
        k = t["ket_luan"]
        assert (k["muc"], k["top"], k["san_kho_phan_biet"]) == (muc, top, None) and "ket_luan" in kinds(t)
        assert t["text"] == f"kết luận {muc}" and queued(client, sid)["san_kho_phan_biet"] is None


def test_the_red_and_graph_floors_come_first(client, db):
    sid, t = session(client, gf.RED, "mua áo của shop", "đúng rồi")  # staff-confirmed receiver
    k = t["ket_luan"]
    assert (k["muc"], k["san_kho_phan_biet"]) == ("chua_du_can_cu", None) and t["text"].startswith(FLOOR_TEXT)
    assert LOOK_ALIKE_TEXT[SHOP] not in t["text"] and k["viec_can_kiem_tra"] == list(GENERIC_CHECKS)
    sid, t = session(client, "999000222333", f"mua áo của shop, số {gf.P1}", "đúng rồi")  # a clue of a red account
    k = t["ket_luan"]
    assert (k["muc"], k["san_do_thi"], k["san_kho_phan_biet"], t["text"]) == (
        "chua_du_can_cu", True, None, GRAPH_FLOOR_TEXT)
    assert queued(client, sid)["san_kho_phan_biet"] is None


def test_an_early_stop_still_wins(client, db):
    s = client.post("/sessions", json={"so_tk": "999000222444", "so_tien": 30000,
                                       "tin_mo_dau": "mua áo của shop"}).json()
    assert s["kind"] == "cau_hoi"
    client.post(f"/sessions/{s['session_id']}/stop", json={})
    t = client.post(f"/sessions/{s['session_id']}/stop", json={}).json()
    k = t["ket_luan"]
    assert (k["muc"], k["du_doan"], k["san_kho_phan_biet"]) == ("chua_du_can_cu", SHOP, None)
    assert t["text"].startswith(STOP_TEXT) and LOOK_ALIKE_TEXT[SHOP] not in t["text"]
    assert k["viec_can_kiem_tra"] == list(GENERIC_CHECKS)


def test_the_invitation_says_first_time_only_before_any_payment(client):
    import app.main
    u1, u2 = gf.as_user(client, "user1"), gf.as_user(client, "user2")
    so_tk = "999000222555"
    check = lambda c: c.post("/transfer/check", json={"so_tk": so_tk, "so_tien": 30000}).json()  # noqa: E731
    assert check(u1)["loi_moi"] == app.main.INVITE_FIRST
    assert u1.post("/transfer/skip", json={"so_tk": so_tk, "so_tien": 30000}).status_code == 200
    c = check(u1)
    assert (c["tro_chuyen"], c["loi_moi"]) == ("moi_kiem_tra", app.main.INVITE)
    assert "Bạn đã chuyển cho tài khoản này 1 lần." in c["ho_so"]["cau"]
    assert check(u2)["loi_moi"] == app.main.INVITE_FIRST
