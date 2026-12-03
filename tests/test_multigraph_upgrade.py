"""Comprehensive tests for the upgraded multi-relation account graph:
1. 4 edge types (phone, domain, backup_acc `tk_phu`, directed net transfer + co-collector) & victim safety.
2. Bounded BFS local incremental neighborhood updates (never recomputing unrelated disconnected accounts).
3. Single HistGradientBoosting GBDT scorer (monotonicity, cold-start graph lift, Graph+Report attribution).
4. Persistent SQLite tables (`graph_edges`, `graph_node_scores`, `graph_clusters`, `reports.tk_phu`) & worker flow.
5. End-to-end FastAPI hot-path backup-account warning, 2-customer promotion, multi-layer Louvain staff view,
   and .dockerignore packaging check.
"""
import fnmatch
import importlib
import json
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings
from e7.multigraph import (
    FEATURE_NAMES,
    MultiGraphConfig,
    MultiRelationGraph,
    extract_backup_accounts_from_text,
)
from e7.scorer import DEFAULT_MODEL_PATH, GraphScorer
from e7.service import (
    on_transfer_recorded,
    PUBLIC,
    flush_graph_runtime,
    promote_related_accounts,
    start_graph_runtime,
    stop_graph_runtime,
)

ROOT = Path(__file__).resolve().parent.parent
PASSWORD = "mat-khau-cua-bai-test"
RED = "000123450010"


def fake(text="", output=None):
    return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    r = fake()
    r.parsed = chat.ChatTurn(du_doan="bt_chuyen_cho_nguoi_than", cau_hoi="hỏi thêm?" if asked == 0 else "")
    return r


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DB", str(tmp_path / "mg.sqlite"))
    monkeypatch.setenv("DEMO_PASSWORD", PASSWORD)
    monkeypatch.setenv("SESSION_SECRET", "khoa-ky-cookie-cua-bai-test")
    monkeypatch.setenv("GRAPH_PERIODIC_SECONDS", "0")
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
    start_graph_runtime(app.main.db)
    c = TestClient(app.main.app)
    assert c.post("/login", json={"ten": "admin", "mat_khau": PASSWORD}).status_code == 200
    yield c, app.main.db
    stop_graph_runtime(app.main.db)


def as_user(client, ten):
    c = TestClient(client.app)
    assert c.post("/login", json={"ten": ten, "mat_khau": PASSWORD}).status_code == 200
    return c


# ------------------------------------------------------------------ 1. Backup extraction & 4-relation directionality
def test_extract_backup_accounts_ignores_money_and_phones():
    text = (
        "Chuyển 5000000đ tới 999000111222, nó gọi số 0987654321, "
        "bảo lỗi nên chuyển sang stk: 000888777666 hoặc tk dự phòng 111222333444."
    )
    out = extract_backup_accounts_from_text(text, exclude_account="999000111222", exclude_phones=["0987654321"])
    assert out == ["000888777666", "111222333444"]


def test_directed_money_flow_protects_victims_and_catches_mules_and_co_collectors():
    now = 100.0
    mg = MultiRelationGraph(PUBLIC, config=MultiGraphConfig(day_seconds=1.0))
    red = "000900000001"
    victim = "000900000002"
    mule1 = "000900000003"
    mule2 = "000900000004"
    collector = "000900000005"
    coffee_shop = "000900000006"
    big_merchant = "000900000007"
    normal_buyer = "000900000008"

    mg.set_account_label(red, "da_xac_nhan", "nhan_vien", cap_nhat=50.0)
    # Victim sends 15M TO red -> victim must NEVER get risk from red!
    mg.add_transfer(victim, red, 15_000_000, 99.0)
    # Red forwards 12M TO mule1 (scam forwarding) -> mule1 MUST get ppr_transfer_out > 0
    mg.add_transfer(red, mule1, 12_000_000, 99.0)
    # Red pays 50k to coffee shop -> below min_transfer_amount (1M), coffee_shop gets 0
    mg.add_transfer(red, coffee_shop, 50_000, 99.0)
    # Red AND mule2 both forward 5M to non-hub collector -> mule2 gets ppr_co_collector > 0
    mg.add_transfer(red, collector, 5_000_000, 99.0)
    mg.add_transfer(mule2, collector, 5_000_000, 99.0)
    # Big merchant receives from 20 senders including red & normal_buyer -> hub cap cuts co_collector!
    mg.add_transfer(red, big_merchant, 3_000_000, 99.0)
    mg.add_transfer(normal_buyer, big_merchant, 3_000_000, 99.0)
    for i in range(18):
        mg.add_transfer(f"000910000{i:03d}", big_merchant, 3_000_000, 99.0)

    targets = [victim, mule1, mule2, collector, coffee_shop, normal_buyer]
    feats, ev = mg.compute_subgraph_features_and_evidence(targets, now)

    assert feats[victim]["ppr_transfer_out"] == 0.0
    assert feats[victim]["red_1hop_count"] == 0.0
    assert feats[coffee_shop]["ppr_transfer_out"] == 0.0
    assert feats[mule1]["ppr_transfer_out"] > 0.25
    assert feats[mule1]["red_1hop_count"] >= 1.0
    assert ev[mule1] and "Chuyển tiền" in ev[mule1][0]
    assert feats[collector]["ppr_transfer_out"] > 0.20
    assert feats[mule2]["ppr_co_collector"] > 0.10
    assert feats[normal_buyer]["ppr_co_collector"] == 0.0


def test_cleared_account_acts_as_hard_zero_barrier():
    now = 100.0
    mg = MultiRelationGraph(PUBLIC, config=MultiGraphConfig(day_seconds=1.0))
    red, cleared, downstream = "000900001001", "000900001002", "000900001003"
    mg.set_account_label(red, "da_xac_nhan", "nhan_vien", cap_nhat=50.0)
    mg.set_account_label(cleared, "moi", "nhan_vien_go", cap_nhat=60.0)
    mg.add_transfer(red, cleared, 10_000_000, 99.0)
    mg.add_transfer(cleared, downstream, 9_000_000, 99.5)
    feats, _ = mg.compute_subgraph_features_and_evidence([cleared, downstream], now)
    assert feats[cleared]["ppr_transfer_out"] == 0.0
    assert feats[downstream]["ppr_transfer_out"] == 0.0


# ------------------------------------------------------------------ 2. Bounded BFS locality
def test_bounded_bfs_updates_only_local_neighborhood():
    now = 100.0
    mg = MultiRelationGraph(PUBLIC, config=MultiGraphConfig(day_seconds=1.0, max_hops=2))
    # Component 1: red -> a1 -> a2 -> a3 (a3 is 3 hops away, outside max_hops=2)
    # Component 2: distant_x <-> distant_y (completely disconnected)
    mg.set_account_label("000800000001", "da_xac_nhan", "nhan_vien", cap_nhat=50.0)
    mg.add_transfer("000800000001", "000800000002", 8_000_000, 99.0)
    mg.add_transfer("000800000002", "000800000003", 7_000_000, 99.1)
    mg.add_transfer("000800000003", "000800000004", 6_000_000, 99.2)
    mg.add_transfer("000800009999", "000800000001", 10_000_000, 98.0)  # victim paying red
    mg.add_transfer("000800005001", "000800005002", 5_000_000, 99.0)  # unrelated component

    hood = mg.affected_neighborhood(["000800000001"], now, max_hops=2)
    assert hood == {"000800000001", "000800000002", "000800000003"}
    assert "000800000004" not in hood  # beyond max_hops=2
    assert "000800009999" not in hood  # victim excluded
    assert "000800005001" not in hood  # disconnected component excluded


# ------------------------------------------------------------------ 3. Single GBDT Scorer properties
def test_gbdt_scorer_trained_monotonic_and_cold_start_strong():
    assert DEFAULT_MODEL_PATH.exists(), "Expected trained e7/artifacts/graph_gbdt.joblib"
    scorer = GraphScorer(DEFAULT_MODEL_PATH)
    assert scorer.is_trained_model is True
    assert scorer.feature_names == FEATURE_NAMES

    zero = {k: 0.0 for k in FEATURE_NAMES}
    s0 = scorer.score_one(zero).risk_score

    # Cold-start (0 prior reports!): strong phone / backup / transfer signal MUST lift risk monotonically
    for col in ("ppr_phone", "ppr_backup", "ppr_transfer_out"):
        prev = s0
        for val in (0.15, 0.40, 0.70):
            f = {**zero, col: val, "red_1hop_count": 1.0, "distinct_clue_types_to_red": 1.0}
            cur = scorer.score_one(f).risk_score
            assert cur >= prev - 1e-6, f"Monotonicity violated on {col}={val}: {cur} < {prev}"
            prev = cur
        assert prev > s0 + 0.15, f"Cold-start graph signal {col} did not meaningfully lift risk ({s0} -> {prev})"

    # Adding scam report features on top of graph signal further lifts or maintains score & provides both attributions
    combined = {
        **zero,
        "ppr_backup": 0.65,
        "ppr_transfer_out": 0.50,
        "red_1hop_count": 1.0,
        "distinct_clue_types_to_red": 2.0,
        "rep_unique_customers": 2.0,
        "rep_scam_count": 2.0,
        "rep_scam_ratio": 1.0,
        "rep_stop_ratio": 1.0,
    }
    out = scorer.score_one(combined)
    assert out.risk_score >= scorer.score_one({**combined, "rep_scam_count": 0.0, "rep_scam_ratio": 0.0}).risk_score - 1e-6
    assert out.contributions.get("do_thi_tong", 0.0) > 0.0


# ------------------------------------------------------------------ 4. End-to-end FastAPI, SQLite persistence & worker
def test_live_backup_account_warns_floors_and_promotes_with_two_customers(app_client):
    client, db = app_client
    target = "999001122334"

    # Customer 1 mentions RED as backup account in chat -> live session warning fires + floors ordinary guess,
    # writes nothing to account_labels yet (only 1 customer so far)
    s1 = client.post(
        "/sessions",
        json={"so_tk": target, "so_tien": 2_000_000, "tin_mo_dau": f"shop bảo chuyển sang stk {RED} nếu lỗi"},
    ).json()
    assert s1["canh_bao_do_thi"] is True
    t1 = client.post(f"/sessions/{s1['session_id']}/messages", data={"text": "đúng rồi"}).json()
    assert t1["done"] is True
    assert t1["ket_luan"]["muc"] == "chua_du_can_cu"  # _graph_floor blocked giong_binh_thuong!
    assert t1["ket_luan"]["san_do_thi"] is True
    assert db.account(target) is None  # 1 customer not enough for persistent yellow

    # Verify tk_phu persisted on saved report
    saved = [r for r in db.report_clues() if r["so_tk"] == target]
    assert len(saved) == 1 and saved[0]["tk_phu"] == [RED]

    # Customer 2 also reports `target` mentioning RED as backup account -> promotes to persistent graph yellow!
    u1 = as_user(client, "user1")
    s2 = u1.post(
        "/sessions",
        json={"so_tk": target, "so_tien": 2_000_000, "tin_mo_dau": f"nó cho tk phụ {RED}"},
    ).json()
    assert s2["canh_bao_do_thi"] is True
    t2 = u1.post(f"/sessions/{s2['session_id']}/messages", data={"text": "vâng"}).json()
    assert t2["done"] is True

    acc = db.account(target)
    assert acc is not None and (acc["nhan"], acc["dat_boi"]) == ("dang_bi_bao_cao", "do_thi_tu_dong")

    # Verify persistent SQLite graph tables populated!
    edges = db.graph_edges()
    assert any(e["edge_type"] == "backup_acc" and {e["src"], e["dst"]} == {RED, target} for e in edges)
    ns = db.graph_node_score(target)
    assert ns is not None and ns["risk_score"] > 0.3 and ns["features"]["ppr_backup"] > 0.2

    # Privacy check: customer check response contains zero leaked account numbers or internal words
    chk = u1.post("/transfer/check", json={"so_tk": target, "so_tien": 100_000}).json()
    assert chk["do_thi"] is True and chk["canh_bao"] == "vang"
    raw = json.dumps(chk, ensure_ascii=False).replace(target, "")
    assert not re.search(r"\d{6,}", raw), raw
    for forbidden in ("đồ thị", "PPR", "GBDT", "bang_chung", "diem_do_thi"):
        assert forbidden not in raw


def test_background_worker_updates_transfer_and_staff_clusters_show_multilayer_ring(app_client):
    client, db = app_client
    mule = "999002233445"

    # Seed a confirmed-red -> mule money forwarding transfer through DB + worker queue
    db.add_transfer(RED, mule, 15_000_000, loai="demo")
    from e7.service import on_transfer_recorded
    on_transfer_recorded(db, RED, mule, 15_000_000, time.time())
    flush_graph_runtime(db)

    # Worker must have persisted the transfer edge and computed a positive GBDT score for `mule` without double-counting
    assert any(e["edge_type"] == "transfer" and e["src"] == RED and e["dst"] == mule for e in db.graph_edges())
    ns = db.graph_node_score(mule)
    assert ns is not None and ns["features"]["ppr_transfer_out"] > 0.25 and ns["risk_score"] > 0.2
    assert ns["evidence"] and "15.000.000đ" in ns["evidence"][0], ns["evidence"]

    # Staff clusters endpoint must show RED and `mule` joined in the same multi-layer cluster with transfer info
    cl_resp = client.get("/staff/clusters").json()
    assert cl_resp["mo_hinh_do_thi"].startswith("hgb-multigraph-")
    assert len(db.graph_clusters()) >= 1
    found = [c for c in cl_resp["cum"] if {a["so_tk"] for a in c["tai_khoan"]} >= {RED, mule}]
    assert found, f"Expected RED and {mule} joined in a multi-layer cluster: {cl_resp['cum']}"
    assert any(t["tu"] == RED and t["den"] == mule for t in found[0]["dong_tien"])


def test_dockerignore_allows_new_graph_modules_and_model_artifact():
    lines = [x.strip() for x in (ROOT / ".dockerignore").read_text().splitlines() if x.strip() and not x.startswith("#")]

    def allowed(rel: str) -> bool:
        ok = True
        for line in lines:
            if fnmatch.fnmatch(rel, line.lstrip("!")):
                ok = line.startswith("!")
        return ok

    for rel in (
        "e7/multigraph.py",
        "e7/scorer.py",
        "e7/worker.py",
        "e7/artifacts/graph_gbdt.joblib",
    ):
        assert (ROOT / rel).exists(), f"Missing {rel}"
        assert allowed(rel), f"{rel} blocked by .dockerignore"


def test_db_in_place_migration_adds_tk_phu_and_graph_tables(tmp_path):
    """An existing SQLite file created before the graph upgrade migrates cleanly without losing rows."""
    import sqlite3
    from app.db import DB

    p = tmp_path / "legacy.sqlite"
    with sqlite3.connect(p) as conn:
        conn.executescript(
            "CREATE TABLE reports (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL UNIQUE, "
            "so_tk TEXT NOT NULL, muc TEXT NOT NULL, kich_ban TEXT, nut TEXT, sdt TEXT NOT NULL, link TEXT NOT NULL, "
            "noi_dung TEXT NOT NULL, tao_luc REAL NOT NULL);"
            "INSERT INTO reports (session_id, so_tk, muc, kich_ban, nut, sdt, link, noi_dung, tao_luc) "
            "VALUES ('old1', '000123450004', 'giong_chieu_lua', 'gia_shipper', 'dung_lai', '[]', '[]', '{}', 1.0);"
        )
    migrated = DB(p)
    reps = migrated.report_clues()
    assert len(reps) == 1 and reps[0]["session_id"] == "old1" and reps[0]["tk_phu"] == []
    assert migrated.graph_edges() == [] and migrated.graph_node_scores() == [] and migrated.graph_clusters() == []


def test_admin_queue_and_report_detail_show_gbdt_score_and_reasons(app_client):
    """After a customer session mentioning a red backup account, admin queue & report detail show GBDT score + reasons."""
    client, db = app_client
    target = "999008877665"

    s = client.post(
        "/sessions",
        json={"so_tk": target, "so_tien": 2_000_000, "tin_mo_dau": f"chuyển sang stk {RED} nếu lỗi"},
    ).json()
    assert s["canh_bao_do_thi"] is True
    t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "đúng rồi"}).json()
    assert t["done"] is True

    q = client.get("/staff/queue").json()
    row = next(r for r in q if r["so_tk"] == target)
    assert row["diem_do_thi"] is not None and row["diem_do_thi"] >= 0.40
    assert row["bang_chung_do_thi"] and RED in row["bang_chung_do_thi"][0]
    assert row["dong_gop_mo_hinh"].get("do_thi_tong", 0.0) > 0.0

    detail = client.get(f"/staff/reports/{row['id']}").json()
    assert detail["diem_do_thi"] == row["diem_do_thi"]
    assert detail["tk_phu"] == [RED]
    assert detail["bang_chung_do_thi"] and detail["mo_hinh_do_thi"].startswith("hgb-multigraph-")


def test_backup_accounts_ignore_amounts_dates_and_the_customers_own_account():
    mine = "000555666777"
    text = ("Mình chuyển vào 5000000 đồng, hẹn ngày 12012026, stk 20261203, chuyển sang 3000000k, "
            f"số tài khoản {mine} là của mình, còn số tài khoản 000111222333 là của người bán, "
            "stk 5000000đ là tiền cọc.")
    out = extract_backup_accounts_from_text(text, exclude_account="999000111222", exclude_accounts=[mine])
    assert out == ["000111222333"]
    assert extract_backup_accounts_from_text("chuyển vào 500000000 nhé") == []  # a keyword with no account word
    assert extract_backup_accounts_from_text("chuyển vào tk 20000000 nhé, hoặc stk 50000000.") == []  # round amounts
    assert extract_backup_accounts_from_text("stk 100200300400") == ["100200300400"]  # a real number is kept


def test_money_flow_from_a_confirmed_account_never_makes_graph_yellow(app_client):
    """A new account paid once by a confirmed account, after two customers' checks ended "looks ordinary": the
    transfer is shown to staff in the group but never promotes the account."""
    client, db = app_client
    target = "999003344556"
    db.add_transfer(RED, target, 15_000_000, loai="demo")
    on_transfer_recorded(db, RED, target, 15_000_000, time.time())
    flush_graph_runtime(db)
    for c in (client, as_user(client, "user1")):
        s = c.post("/sessions", json={"so_tk": target, "so_tien": 500_000, "tin_mo_dau": "trả tiền ship"}).json()
        t = c.post(f"/sessions/{s['session_id']}/messages", data={"text": "đúng rồi"}).json()
        assert t["done"] is True and t["ket_luan"]["muc"] == "giong_binh_thuong"
    flush_graph_runtime(db)
    ns = db.graph_node_score(target)
    assert ns is not None and ns["features"]["ppr_transfer_out"] > 0.2  # the engine sees the transfer
    acc = db.account(target)
    assert acc is None or acc["dat_boi"] != "do_thi_tu_dong"


def test_a_transfer_from_a_confirmed_account_does_not_complete_the_backup_account_path(app_client):
    """The target is paid by a confirmed account and names, in two customers' reports, a middle account that itself
    names the confirmed account as backup. It has a confirmed account one step away (the transfer) but no
    backup-account edge to a confirmed account: it stays unlabelled."""
    client, db = app_client
    target, middle = "999005566778", "999005566779"
    client.post("/sessions", json={"so_tk": middle, "so_tien": 2_000_000,
                                   "tin_mo_dau": f"shop bảo chuyển sang stk {RED} nếu lỗi"})
    db.add_transfer(RED, target, 15_000_000, loai="demo")
    on_transfer_recorded(db, RED, target, 15_000_000, time.time())
    for c in (client, as_user(client, "user1")):
        s = c.post("/sessions", json={"so_tk": target, "so_tien": 500_000,
                                      "tin_mo_dau": f"nó cho tk phụ {middle}"}).json()
        t = c.post(f"/sessions/{s['session_id']}/messages", data={"text": "đúng rồi"}).json()
        assert t["done"] is True
    flush_graph_runtime(db)
    f = db.graph_node_score(target)["features"]
    assert f["red_1hop_count"] >= 1.0  # the transfer counts as a step for the trained score, not for promotion
    acc = db.account(target)
    assert acc is None or acc["dat_boi"] != "do_thi_tu_dong"


def test_the_groups_endpoint_gives_each_account_its_path_to_a_confirmed_account(app_client):
    client, db = app_client
    target = "999006677889"
    for c in (client, as_user(client, "user1")):
        s = c.post("/sessions", json={"so_tk": target, "so_tien": 2_000_000,
                                      "tin_mo_dau": f"shop dặn chuyển sang stk {RED} nếu lỗi"}).json()
        c.post(f"/sessions/{s['session_id']}/messages", data={"text": "đúng rồi"})
    flush_graph_runtime(db)
    accounts = [a for g in client.get("/staff/clusters").json()["cum"] for a in g["tai_khoan"] if a["so_tk"] == target]
    assert len(accounts) == 1
    paths = accounts[0]["duong_toi_do"]
    assert paths and paths[0]["tk_do"] == RED and paths[0]["so_buoc"] == 1
    assert paths[0]["qua"][0]["loai"] == "tk_phu" and paths[0]["qua"][0]["gia_tri"] == RED


def test_the_app_starts_when_the_first_graph_load_fails(app_client, monkeypatch):
    import app.main
    from e7.worker import GraphRuntime

    def boom(self, *a, **k):
        raise RuntimeError("no graph today")

    monkeypatch.setattr(GraphRuntime, "ensure_synced", boom)
    with TestClient(app.main.app) as c:  # runs the lifespan
        assert c.get("/healthz").status_code == 200


def test_a_graph_failure_on_a_request_never_fails_the_customer(app_client, monkeypatch):
    import app.main

    def boom(*a, **k):
        raise RuntimeError("graph is down")

    monkeypatch.setattr(app.main, "session_warning", boom)
    monkeypatch.setattr(app.main, "promote_related_accounts", boom)
    client, db = app_client
    r = client.post("/sessions", json={"so_tk": "999007788990", "so_tien": 500_000, "tin_mo_dau": f"shop dặn stk {RED}"})
    assert r.status_code == 200 and r.json()["canh_bao_do_thi"] is False
    t = client.post(f"/sessions/{r.json()['session_id']}/messages", data={"text": "đúng rồi"})
    assert t.status_code == 200 and t.json()["done"] is True  # the report is saved although the update fails
    assert [x for x in db.report_clues() if x["so_tk"] == "999007788990"]


def test_a_runtime_that_cannot_be_built_never_fails_the_customer(app_client, monkeypatch):
    """`runtime(db)` builds the scorer (the model load) and the graph; when that raises on a request, the customer's
    check and its report still go through, without a graph warning."""
    import e7.service as service

    def no_runtime(db):
        raise RuntimeError("model load failed")

    client, db = app_client
    real_runtime = service.runtime
    monkeypatch.setattr(service, "runtime", no_runtime)
    r = client.post("/sessions", json={"so_tk": "999007788991", "so_tien": 500_000, "tin_mo_dau": f"shop dặn stk {RED}"})
    assert r.status_code == 200 and r.json()["canh_bao_do_thi"] is False
    t = client.post(f"/sessions/{r.json()['session_id']}/messages", data={"text": "đúng rồi"})
    assert t.status_code == 200 and t.json()["done"] is True
    assert [x for x in db.report_clues() if x["so_tk"] == "999007788991"]
    monkeypatch.setattr(service, "runtime", real_runtime)  # the fixture's teardown stops the real runtime


def test_a_transfer_is_recorded_even_when_the_graph_cannot_hear_it(app_client, monkeypatch):
    import e7.service as service

    def no_runtime(db):
        raise RuntimeError("graph is down")

    client, db = app_client
    user = as_user(client, "user1")
    target = "999008899001"
    real_runtime = service.runtime
    monkeypatch.setattr(service, "runtime", no_runtime)
    r = user.post("/transfer/done", json={"so_tk": target, "so_tien": 500_000})
    assert r.status_code == 200 and r.json()["da_ghi"] is True
    assert [t for t in db.all_transfers() if t["den"] == target]
    monkeypatch.setattr(service, "runtime", real_runtime)


def test_a_score_does_not_depend_on_the_order_of_changes(app_client):
    """The incremental update is the full rebuild: scores after several single changes equal those of one rebuild."""
    client, db = app_client
    from e7.service import rebuild_graph_runtime
    for i, ph in enumerate(("0322448981", "0322448982")):
        s = client.post("/sessions", json={"so_tk": f"99900770000{i}", "so_tien": 2_000_000,
                                           "tin_mo_dau": f"gọi {ph}, nếu lỗi chuyển sang stk {RED}"}).json()
        client.post(f"/sessions/{s['session_id']}/messages", data={"text": "ok"})
    flush_graph_runtime(db)
    step = {r["so_tk"]: round(r["risk_score"], 6) for r in db.graph_node_scores()}
    rebuild_graph_runtime(db)
    full = {r["so_tk"]: round(r["risk_score"], 6) for r in db.graph_node_scores()}
    assert step and step == {k: full[k] for k in step}
