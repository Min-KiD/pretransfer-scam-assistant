"""U3b: the demo world (app/demo_world.json, app/build_world.py) loaded by the seed, the receiver's profile shown at
the transfer, and "familiar" per customer (a receiver this customer has paid before)."""
import fnmatch
import importlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
PASSWORD = "mat-khau-cua-bai-test"  # test values, never the real ones
NEW, YELLOW, RED = "000123450004", "000123450007", "000123450010"  # hand-made demo accounts (core.lookup)
OWN1, OWN2, SHOP, YOUNG, REDW, LIGHT, YELW, PAYEE = (f"00090000000{i}" for i in range(1, 9))


def acc(so_tk, mo, loai="ca_nhan"):
    return {"so_tk": so_tk, "ngan_hang": "Vietcombank", "chu_tk": f"CHU {so_tk[-1]}", "loai": loai, "mo": mo}


def rep(sid, so_tk, t, muc="giong_chieu_lua", sdt=()):
    return {"session_id": f"the-gioi-{sid}", "so_tk": so_tk, "t": t, "muc": muc, "kich_ban": "gia_shipper",
            "nut": "dung_lai", "sdt": list(sdt), "link": [], "so_tien": 500000, "phan_phoi": {"gia_shipper": 0.9}}


# A small world: day 70 ends at the moment it is loaded. Into SHOP in the last 30 days: user1 once, user2 twice (one
# older payment from PAYEE is outside). LIGHT: one scam report (light yellow); YELW: two (yellow for everyone);
# user1 paid both before, and paid PAYEE twice.
WORLD = {
    "ghi_chu": "test", "ngay_cuoi": 70,
    "tai_khoan": [acc(OWN1, 10), acc(OWN2, 12), acc(SHOP, 2, "to_chuc"), acc(YOUNG, 67.5), acc(REDW, 30),
                  acc(LIGHT, 20), acc(YELW, 20), acc(PAYEE, 15)],
    "do": [[REDW, 60.0]],
    "giao_dich": [[OWN1, SHOP, 100000, 45.0], [OWN2, SHOP, 200000, 50.0], [OWN2, SHOP, 300000, 60.0],
                  [PAYEE, SHOP, 50000, 20.0], [OWN1, LIGHT, 1000000, 50.0], [OWN1, YELW, 1000000, 55.0],
                  [OWN1, PAYEE, 400000, 40.0], [OWN1, PAYEE, 400000, 65.0], [SHOP, REDW, 10000, 61.0]],
    "bao_cao": [rep(1, LIGHT, 69.0, sdt=["0399000001"]), rep(2, YELW, 66.0), rep(3, YELW, 68.0),
                rep(4, SHOP, 64.0, muc="giong_binh_thuong")],
    "khach": {"user1": OWN1, "user2": OWN2},
    "vi_du": [{"so_tk": SHOP, "mo_ta": "cửa hàng"}],
}


@pytest.fixture
def app_db(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DB", str(tmp_path / "u3b.sqlite"))
    monkeypatch.setenv("DEMO_PASSWORD", PASSWORD)
    monkeypatch.setenv("SESSION_SECRET", "khoa-ky-cookie-cua-bai-test")
    import app.auth
    import app.db
    import app.main
    importlib.reload(app.auth)
    importlib.reload(app.db)
    importlib.reload(app.main)
    return app.main.app, app.main.db


@pytest.fixture
def small(app_db, monkeypatch):
    """The app with the small world seeded (also what a staff reset loads)."""
    from app import seed
    from app import world as W
    monkeypatch.setattr(W, "read_world", lambda *a: WORLD)
    seed.seed(app_db[1])
    return app_db


def login(app, ten):
    c = TestClient(app)
    assert c.post("/login", json={"ten": ten, "mat_khau": PASSWORD}).status_code == 200
    return c


def check(c, so_tk):
    return c.post("/transfer/check", json={"so_tk": so_tk, "so_tien": 30000}).json()


def done(c, so_tk):
    assert c.post("/transfer/done", json={"so_tk": so_tk, "so_tien": 30000}).json() == {"da_ghi": True}


def test_profile_counts_the_last_30_days_and_this_customers_payments(small):
    app, db = small
    u1, u2, u3 = (login(app, u) for u in ("user1", "user2", "user3"))
    h = check(u1, SHOP)["ho_so"]
    assert (h["mo_ngay_truoc"], h["nhan_30_ngay"], h["nguoi_gui_30_ngay"], h["ban_da_chuyen"]) == (68, 3, 2, 1)
    assert h["cau"] == ["Tài khoản mở 68 ngày trước.", "30 ngày qua nhận tiền 3 lần từ 2 người.",
                        "Bạn đã chuyển cho tài khoản này 1 lần."]
    assert check(u2, SHOP)["ho_so"]["ban_da_chuyen"] == 2
    assert check(u3, SHOP)["ho_so"]["cau"] == h["cau"][:2]  # user3 never paid it
    assert check(u3, YOUNG)["ho_so"]["cau"] == ["Tài khoản mở 2 ngày trước.", "30 ngày qua chưa nhận tiền lần nào."]


def test_unknown_account_says_so(small):
    from app import world as W
    app, _ = small
    u1 = login(app, "user1")
    assert check(u1, "999000111222")["ho_so"]["cau"] == [W.UNKNOWN]
    assert check(u1, NEW)["ho_so"]["cau"] == [W.UNKNOWN]  # hand-made: no opening date, no transfer
    done(u1, NEW)
    assert check(u1, NEW)["ho_so"]["cau"] == ["30 ngày qua nhận tiền 1 lần từ 1 người.",
                                              "Bạn đã chuyển cho tài khoản này 1 lần."]


def test_familiar_after_a_completed_transfer_is_per_customer(small):
    app, _ = small
    u1, u2 = login(app, "user1"), login(app, "user2")
    c = check(u1, PAYEE)  # paid twice in the world
    assert (c["quen_voi_khach"], c["tro_chuyen"], c["loi_moi"], c["canh_bao"]) == (True, "khong", None, None)
    assert u1.post("/transfer/skip", json={"so_tk": PAYEE, "so_tien": 1000}).status_code == 400  # nothing to skip
    assert check(u2, PAYEE)["tro_chuyen"] == "moi_kiem_tra"
    assert check(u1, NEW)["tro_chuyen"] == "moi_kiem_tra"
    done(u1, NEW)
    assert check(u1, NEW)["quen_voi_khach"] and check(u1, NEW)["tro_chuyen"] == "khong"
    c = check(u2, NEW)
    assert (c["quen_voi_khach"], c["tro_chuyen"]) == (False, "moi_kiem_tra")
    u2.post("/transfer/skip", json={"so_tk": NEW, "so_tien": 1000})  # a skip is a completed transfer too
    assert check(u2, NEW)["quen_voi_khach"]


def test_red_yellow_and_light_yellow_override_familiar(small):
    app, db = small
    u1 = login(app, "user1")
    for so_tk in (YELLOW, RED, REDW):
        done(u1, so_tk)
    assert db.account(YELW)["nhan"] == "dang_bi_bao_cao"  # two world reports: the rule of two customers
    for so_tk, warn in ((YELLOW, "vang"), (RED, "do"), (REDW, "do"), (YELW, "vang")):
        c = check(u1, so_tk)
        assert c["ho_so"]["ban_da_chuyen"] >= 1
        assert (c["quen_voi_khach"], c["canh_bao"], c["tro_chuyen"]) == (False, warn, "bat_luon")
    c = check(u1, LIGHT)  # one world report: light yellow, user1 paid it in the world
    assert c["ho_so"]["ban_da_chuyen"] == 1
    assert (c["quen_voi_khach"], c["vang_nhat"], c["tro_chuyen"]) == (False, True, "bat_luon")


def test_profile_never_changes_the_warning_or_the_chat(small):
    app, db = small
    u3 = login(app, "user3")
    strip = ("ho_so",)
    before = {k: {f: v for f, v in check(u3, k).items() if f not in strip} for k in (NEW, YOUNG, SHOP, RED, YELLOW)}
    for i in range(40):  # many payments from many people: an old, busy account still gets the same view
        for k in before:
            db.add_transfer(f"khac-{i}", k, 100000, "the_gioi")
    after = {k: check(u3, k) for k in before}
    assert all(after[k]["ho_so"]["nhan_30_ngay"] >= 40 for k in before)
    assert {k: {f: v for f, v in a.items() if f not in strip} for k, a in after.items()} == before
    assert before[SHOP]["tro_chuyen"] == before[YOUNG]["tro_chuyen"] == "moi_kiem_tra"


def test_seed_is_idempotent_and_reset_gives_the_same_state_twice(app_db):
    from app import seed
    app, db = app_db

    def state():
        return ({a["so_tk"]: (a["nhan"], a["dat_boi"]) for a in db.accounts()},
                db.q("SELECT loai, COUNT(*) AS n FROM transfers GROUP BY loai ORDER BY loai"),
                len(db.reports()), sorted(r["so_tk"] for r in db.q("SELECT so_tk FROM graph_alerts")),
                db.q("SELECT * FROM khach_tk ORDER BY khach"))

    n = seed.seed(db)
    first = state()
    assert len(first[0]) > 250 and first[1] and first[4]
    assert seed.seed(db) == 0 and state() == first  # a second run adds nothing
    staff, u1 = login(app, "admin"), login(app, "user1")
    done(u1, NEW)
    staff.post(f"/staff/accounts/{NEW}/label", json={"hanh_dong": "duyet"})
    assert state() != first
    for _ in range(2):
        assert staff.post("/staff/reset").json() == {"bao_cao_mau": n}
        assert state() == first


def test_world_file_has_no_ground_truth_and_no_local_path():
    from app import world as W
    text = W.WORLD_FILE.read_text(encoding="utf-8")

    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from keys(v)
        elif isinstance(x, list):
            for v in x:
                yield from keys(v)

    assert not [k for k in keys(json.loads(text)) if k.startswith("gt_")]
    assert "gt_" not in text and str(Path.home()) not in text and str(ROOT) not in text


def test_every_data_file_the_seed_reads_goes_into_the_image():
    """.dockerignore is an allow-list (last matching line wins)."""
    from app import seed
    from app import world as W
    lines = [x.strip() for x in (ROOT / ".dockerignore").read_text().splitlines() if x.strip()
             and not x.startswith("#")]

    def allowed(rel):
        ok = True
        for line in lines:
            if fnmatch.fnmatch(rel, line.lstrip("!")):
                ok = line.startswith("!")
        return ok

    for f in (seed.DEMO_FILE, W.WORLD_FILE):
        assert f.exists() and allowed(f.relative_to(ROOT).as_posix()), f


def test_demo_accounts_list_behaves_as_it_says(app_db):
    from app import seed
    from app import world as W
    from e7.service import session_warning
    app, db = app_db
    seed.seed(db)
    staff = login(app, "admin")  # no account in the world: familiar with nobody
    ex = staff.get("/demo/accounts").json()
    assert [x["so_tk"] for x in ex[:2]] == [YELLOW, RED] and len(ex) >= 5
    have = {a["so_tk"] for a in db.accounts()}
    assert all(x["so_tk"] in have and x["mo_ta"] for x in ex)
    views = {x["so_tk"]: check(staff, x["so_tk"]) for x in ex}
    assert views[YELLOW]["canh_bao"] == "vang" and views[RED]["canh_bao"] == "do"
    world = ex[2:]
    assert sum(views[x["so_tk"]]["do_thi"] for x in world) == 1  # the account-graph example
    for x in world:
        v = views[x["so_tk"]]
        if not v["do_thi"]:
            assert (v["canh_bao"], v["tro_chuyen"], v["vang_nhat"]) == (None, "moi_kiem_tra", False), x
        if "sdt" in x:
            assert session_warning(db, x["so_tk"], [x["sdt"]], [])
        if "dang_nhap" in x:
            assert check(login(app, x["dang_nhap"]), x["so_tk"])["quen_voi_khach"]
            assert not any(check(login(app, u), x["so_tk"])["quen_voi_khach"]
                           for u in ("user1", "user2", "user3") if u != x["dang_nhap"])
    world_accounts = [a["so_tk"] for a in W.read_world()["tai_khoan"]]
    assert min(W.profile(db, k)["mo_ngay_truoc"] for k in world_accounts) >= 0
