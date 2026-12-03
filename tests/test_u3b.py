"""U3b: the demo world (app/demo_world.json, app/build_world.py) loaded by the seed, the receiver's profile shown at
the transfer, and "familiar" per customer (paid in the world's history, or after the customer's own clean check)."""
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings

ROOT = Path(__file__).resolve().parent.parent
PASSWORD = "mat-khau-cua-bai-test"  # test values, never the real ones
NEW, MID, NEW2, YELLOW, RED = "000123450004", "000123450005", "000123450006", "000123450007", "000123450010"
OWN1, OWN2, SHOP, YOUNG, REDW, LIGHT, YELW, PAYEE = (f"00090000000{i}" for i in range(1, 9))


def acc(so_tk, mo, loai="ca_nhan"):
    return {"so_tk": so_tk, "ngan_hang": "Vietcombank", "chu_tk": f"CHU {so_tk[-1]}", "loai": loai, "mo": mo}


def rep(sid, so_tk, t, muc="giong_chieu_lua", sdt=()):
    return {"session_id": f"the-gioi-{sid}", "so_tk": so_tk, "t": t, "muc": muc, "kich_ban": "gia_shipper",
            "nut": "dung_lai", "sdt": list(sdt), "link": [], "so_tien": 500000, "phan_phoi": {"gia_shipper": 0.9}}


# A small world: day 70 ends at the moment it is loaded. Into SHOP in the last 30 days: user1 once, user2 twice (one
# older payment from PAYEE is outside). LIGHT: one scam report (light yellow); YELW: two (yellow for everyone);
# user1 paid both before, and paid PAYEE twice and REDW once.
WORLD = {
    "ghi_chu": "test", "ngay_cuoi": 70,
    "tai_khoan": [acc(OWN1, 10), acc(OWN2, 12), acc(SHOP, 2, "to_chuc"), acc(YOUNG, 67.5), acc(REDW, 30),
                  acc(LIGHT, 20), acc(YELW, 20), acc(PAYEE, 15)],
    "do": [[REDW, 60.0]],
    "giao_dich": [[OWN1, SHOP, 100000, 45.0], [OWN2, SHOP, 200000, 50.0], [OWN2, SHOP, 300000, 60.0],
                  [PAYEE, SHOP, 50000, 20.0], [OWN1, LIGHT, 1000000, 50.0], [OWN1, YELW, 1000000, 55.0],
                  [OWN1, PAYEE, 400000, 40.0], [OWN1, PAYEE, 400000, 65.0], [SHOP, REDW, 10000, 61.0],
                  [OWN1, REDW, 20000, 58.0]],
    "bao_cao": [rep(1, LIGHT, 69.0, sdt=["0399000001"]), rep(2, YELW, 66.0), rep(3, YELW, 68.0),
                rep(4, SHOP, 64.0, muc="giong_binh_thuong")],
    "khach": {"user1": OWN1, "user2": OWN2},
    "vi_du": [{"so_tk": SHOP, "mo_ta": "cửa hàng"}],
}


def fake(text=""):
    return llm.Result(None, text, 1, 1, 0.0, 0.0, "stub")


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    """Stub chat model: a shipper story is the shipper scam, anything else not enough to tell."""
    last = next(m["text"] for m in reversed(history) if m["role"] == "user")
    r = fake()
    r.parsed = chat.ChatTurn(du_doan="gia_shipper" if "shipper" in last else chat.CHUA_DU, cau_hoi=f"hỏi {asked + 1}?")
    return r


@pytest.fixture
def app_db(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DB", str(tmp_path / "u3b.sqlite"))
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
    """A completed (mock) transfer from the page; returns where the server says it came from."""
    r = c.post("/transfer/done", json={"so_tk": so_tk, "so_tien": 30000}).json()
    assert r["da_ghi"] is True
    return r["nguon"]


def concluded(c, so_tk, opening):
    """A check about so_tk ended with the early stop (two presses): (session id, verdict)."""
    sid = c.post("/sessions", json={"so_tk": so_tk, "so_tien": 30000, "tin_mo_dau": opening}).json()["session_id"]
    c.post(f"/sessions/{sid}/stop", json={})
    muc = c.post(f"/sessions/{sid}/stop", json={}).json()["ket_luan"]["muc"]
    return sid, muc


def go_ahead(c, sid):
    assert c.post(f"/sessions/{sid}/decision", json={"nut": "van_chuyen"}).status_code == 200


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


def test_profile_without_history_says_unknown_only_when_the_app_knows_nothing(small):
    from app import world as W
    app, db = small
    u1 = login(app, "user1")
    assert check(u1, "999000111222")["ho_so"]["cau"] == [W.UNKNOWN]
    db.set_label("999000111333", "dang_bi_bao_cao", "do_thi_tu_dong")  # a label only: no holder, no bank
    assert check(u1, "999000111333")["ho_so"]["cau"] == [W.UNKNOWN]
    # hand-made: holder and bank shown above the profile, but no opening date and no transfer
    for so_tk in (NEW, YELLOW, RED):
        c = check(u1, so_tk)
        assert c["chu_tk"] and c["ho_so"]["cau"] == [W.NO_HISTORY]
    assert done(u1, NEW) == "khac"  # no check behind it
    assert check(u1, NEW)["ho_so"]["cau"] == ["30 ngày qua nhận tiền 1 lần từ 1 người.",
                                              "Bạn đã chuyển cho tài khoản này 1 lần."]


def test_familiar_comes_from_world_history_or_a_clean_check_only(small):
    app, db = small
    u1, u2, staff = login(app, "user1"), login(app, "user2"), login(app, "admin")
    c = check(u1, PAYEE)  # paid twice in the world's history
    assert (c["quen_voi_khach"], c["tro_chuyen"], c["loi_moi"], c["canh_bao"]) == (True, "khong", None, None)
    assert u1.post("/transfer/skip", json={"so_tk": PAYEE, "so_tien": 1000}).status_code == 400  # nothing to skip
    assert done(u1, PAYEE) == "quen" and check(u2, PAYEE)["tro_chuyen"] == "moi_kiem_tra"

    # a skip is recorded (the profile counts it), the next check still invites
    assert u1.post("/transfer/skip", json={"so_tk": NEW2, "so_tien": 1000}).status_code == 200
    c = check(u1, NEW2)
    assert (c["quen_voi_khach"], c["tro_chuyen"], c["ho_so"]["ban_da_chuyen"]) == (False, "moi_kiem_tra", 1)
    assert done(u1, NEW2) == "khac" and not check(u1, NEW2)["quen_voi_khach"]  # a transfer with no check behind it

    # "Vẫn chuyển" after chua_du_can_cu (early stop): never familiar; one transfer per "Vẫn chuyển"
    sid, muc = concluded(u1, YOUNG, "mình chuyển tiền")
    assert muc == "chua_du_can_cu"
    go_ahead(u1, sid)
    assert done(u1, YOUNG) == "sau_canh_bao" and done(u1, YOUNG) == "khac"
    assert check(u1, YOUNG)["tro_chuyen"] == "moi_kiem_tra"

    # after giong_chieu_lua: never familiar, even once staff clears the light yellow it brought
    sid, muc = concluded(u1, MID, "shipper lạ nhắn trước")
    assert muc == "giong_chieu_lua"
    go_ahead(u1, sid)
    assert done(u1, MID) == "sau_canh_bao"
    staff.post(f"/staff/accounts/{MID}/label", json={"hanh_dong": "go"})
    c = check(u1, MID)
    assert (c["vang_nhat"], c["quen_voi_khach"], c["tro_chuyen"]) == (False, False, "moi_kiem_tra")

    # after giong_binh_thuong: familiar next time, for this customer only. The stub models cannot reach that verdict
    # (an early stop never gives it), so the saved verdict is set here, as the session's conclusion would have.
    sid, _ = concluded(u1, NEW, "mình chuyển tiền")
    db.x("UPDATE reports SET muc='giong_binh_thuong' WHERE session_id=?", (sid,))
    go_ahead(u1, sid)
    assert done(u1, NEW) == "sau_binh_thuong"
    c = check(u1, NEW)
    assert (c["quen_voi_khach"], c["tro_chuyen"], c["loi_moi"]) == (True, "khong", None)
    assert check(u2, NEW)["tro_chuyen"] == "moi_kiem_tra"

    # the staff reset puts the seed back: the world's history stays, the app's transfers are gone
    assert staff.post("/staff/reset").status_code == 200
    assert check(u1, NEW)["tro_chuyen"] == "moi_kiem_tra" and check(u1, PAYEE)["quen_voi_khach"]


def test_red_yellow_and_light_yellow_override_familiar(small):
    app, db = small
    u1, staff = login(app, "user1"), login(app, "admin")
    assert db.account(YELW)["nhan"] == "dang_bi_bao_cao"  # two world reports: the rule of two customers
    for so_tk, warn in ((REDW, "do"), (YELW, "vang")):  # both paid by user1 in the world
        c = check(u1, so_tk)
        assert c["ho_so"]["ban_da_chuyen"] == 1
        assert (c["quen_voi_khach"], c["canh_bao"], c["tro_chuyen"]) == (False, warn, "bat_luon")
    c = check(u1, LIGHT)  # one world report: light yellow, user1 paid it in the world
    assert c["ho_so"]["ban_da_chuyen"] == 1
    assert (c["quen_voi_khach"], c["vang_nhat"], c["tro_chuyen"]) == (False, True, "bat_luon")
    staff.post(f"/staff/accounts/{YELW}/label", json={"hanh_dong": "go"})  # cleared by staff: familiar again
    assert check(u1, YELW)["quen_voi_khach"]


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


def test_demo_world_has_nothing_after_the_load_and_a_clear_takes_light_yellow_off(app_db):
    """The shipped world: no report, transfer or opening time after the load (the first file's report times were a
    day count too large, so a staff clear looked older than the seed reports), no account opened after its first
    report or transfer, and "Không phải lừa đảo" on each light-yellow seed account takes it out of the staff list."""
    import time

    from app import seed
    from e7.service import light_yellow_pending
    app, db = app_db
    seed.seed(db)
    loaded = time.time()
    for table, col in (("reports", "tao_luc"), ("transfers", "tao_luc"), ("account_labels", "mo_luc")):
        assert db.q(f"SELECT MAX({col}) AS t FROM {table}")[0]["t"] <= loaded, table
    late = db.q("SELECT a.so_tk FROM account_labels a JOIN (SELECT so_tk AS k, tao_luc AS t FROM reports UNION ALL "
                "SELECT tu, tao_luc FROM transfers UNION ALL SELECT den, tao_luc FROM transfers) f ON f.k = a.so_tk "
                "WHERE a.mo_luc IS NOT NULL GROUP BY a.so_tk HAVING MAX(a.mo_luc) > MIN(f.t)")
    assert late == []
    light = [x["so_tk"] for x in light_yellow_pending(db)]
    assert light
    staff = login(app, "admin")
    for so_tk in light:
        assert staff.post(f"/staff/accounts/{so_tk}/label", json={"hanh_dong": "go"}).status_code == 200
    assert staff.get("/staff/clusters").json()["cho_duyet_vang_nhat"] == []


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


def _image_lets_in():
    """.dockerignore as Docker reads it: an allow-list, the last matching line wins, a line that matches a parent
    directory matches every file under it, and * stops at /."""
    rules = []
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rx = re.escape(line.lstrip("!").strip("/")).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
            rules.append((line.startswith("!"), re.compile(rx.replace(r"\?", "[^/]"))))

    def lets_in(rel):
        parts = rel.split("/")
        heads = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
        ok = True
        for keep, rx in rules:
            if any(rx.fullmatch(h) for h in heads):
                ok = keep
        return ok
    return lets_in


def test_every_data_file_the_seed_reads_goes_into_the_image():
    from app import seed
    from app import world as W
    lets_in = _image_lets_in()
    for f in (seed.DEMO_FILE, W.WORLD_FILE):
        assert f.exists() and lets_in(f.relative_to(ROOT).as_posix()), f


def test_every_file_the_app_needs_at_run_time_goes_into_the_image(tmp_path):
    """Checks run on the source tree, where every file is there; in the image only what .dockerignore lets in is.
    Every file a page loads (script src, link href, img src, fetch, the try-outs' samples, style.css's fonts), every
    project module the app and the seed import, the scenarios and the watcher must be let in, and every Dockerfile
    COPY source must bring at least one file."""
    from core.scenarios import SCENARIO_DIR
    lets_in = _image_lets_in()
    web = ROOT / "web"
    need = {*web.glob("*.html"), web / "style.css", ROOT / "deploy" / "watcher.py", *SCENARIO_DIR.glob("*.yaml")}
    for page in sorted(web.glob("*.html")):
        text = page.read_text()
        for ref in re.findall(r'(?:src|href)="([^"]+)"', text) + re.findall(r'fetch\(["`]([^"`]+)["`]', text):
            ref = ref.split("#")[0].split("?")[0]
            if ref and "${" not in ref and not ref.startswith(("/", "http:", "https:", "mailto:", "data:")):
                need.add(web / ref)
    for ref in re.findall(r'url\(["\']?([^"\')]+)', (web / "style.css").read_text()):
        if not ref.startswith(("data:", "http:", "https:")):
            need.add(web / ref)
    for t in json.loads((web / "samples" / "tryouts.json").read_text()):
        if t.get("anh"):
            need.add(web / "samples" / t["anh"])
    code = ("import sys, app.main, app.seed\n"
            "print('\\n'.join(m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "APP_DB": str(tmp_path / "app.sqlite")}).stdout
    for f in out.splitlines():
        p = Path(f).resolve()
        if p.is_relative_to(ROOT) and "site-packages" not in p.parts:
            need.add(p)
    from e7.scorer import DEFAULT_MODEL_PATH  # the trained graph model is loaded at run time, not imported
    need.add(Path(DEFAULT_MODEL_PATH))
    rels = sorted(p.resolve().relative_to(ROOT).as_posix() for p in need)
    assert "web/staff.js" in rels and "core/session.py" in rels  # the scan found the pages' script and the modules
    assert {"e7/multigraph.py", "e7/scorer.py", "e7/worker.py", "e7/artifacts/graph_gbdt.joblib"} <= set(rels)
    assert [r for r in rels if not (ROOT / r).is_file()] == []
    assert [r for r in rels if not lets_in(r)] == []
    for src in re.findall(r"^COPY\s+(\S+)\s+\S+\s*$", (ROOT / "Dockerfile").read_text(), re.M):
        files = [ROOT / src] if (ROOT / src).is_file() else [p for p in (ROOT / src).rglob("*") if p.is_file()]
        assert any(lets_in(p.relative_to(ROOT).as_posix()) for p in files), src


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
