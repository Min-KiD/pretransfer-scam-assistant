"""Self-contained unit & integration tests inside `e7/`."""
from __future__ import annotations

import json

import numpy as np
import pytest

from e7.eval import _precision_at_k, _recall_at_fpr, run_single_seed
from e7.gen_graph import GenPreset, generate_dataset, save_dataset
from e7.graph_engine import (
    GraphRiskConfig,
    build_bipartite_graph,
    extract_clusters,
    extract_louvain_communities,
    hard_label_propagation,
    label_spreading,
    score_account_graph,
    typed_linbp,
)
from e7.models import wl_subtree_feature_dict


def test_four_account_shopee_hub_example():
    """Verify the 4-account Shopee hotline / hub cutoff & evidence trail example."""
    accounts = [
        {"so_tk": "000100000001", "loai": "ca_nhan"},  # A: Old Scammer (confirmed)
        {"so_tk": "000100000002", "loai": "ca_nhan"},  # B: New Scammer (1-hop via rare phone)
        {"so_tk": "000100000003", "loai": "to_chuc"},  # C: Honest Shop (shares shopee.vn hub)
        {"so_tk": "000100000004", "loai": "ca_nhan"},  # D: Random Person (isolated)
    ]
    reports = [
        {"id": 1, "so_tk": "000100000001", "tao_luc": 10.0, "sdt": ["0987654321"], "link": ["https://shopee.vn/item/1"], "muc": "giong_chieu_lua"},
        {"id": 2, "so_tk": "000100000002", "tao_luc": 12.0, "sdt": ["0987654321"], "link": [], "muc": "giong_chieu_lua"},
        {"id": 3, "so_tk": "000100000003", "tao_luc": 12.0, "sdt": [], "link": ["shopee.vn"], "muc": "giong_binh_thuong"},
        {"id": 4, "so_tk": "000100000004", "tao_luc": 12.0, "sdt": ["0911111111"], "link": [], "muc": "giong_binh_thuong"},
    ]
    for i in range(24):
        sid = f"000200000{i:03d}"
        accounts.append({"so_tk": sid, "loai": "to_chuc"})
        reports.append({"id": 10 + i, "so_tk": sid, "tao_luc": 11.0, "sdt": [], "link": ["www.shopee.vn/shop"], "muc": "giong_binh_thuong"})

    cfg = GraphRiskConfig(hub_degree_cap=20, ppr_alpha=0.70, flag_threshold=0.20)
    res = score_account_graph(accounts, reports, confirmed_scam_ids={"000100000001"}, config=cfg)

    assert ("domain", "shopee.vn") in {(h["entity_type"], h["value"]) for h in res.filtered_hubs}
    b = res.account_scores["000100000002"]
    assert b["score"] == pytest.approx(0.70, abs=1e-4)
    assert b["status"] == "can_nhan_vien_xem"
    assert len(b["evidence_paths"]) == 1 and b["evidence_paths"][0]["hops"] == 1
    assert "098***321" in b["evidence_paths"][0]["summary"]

    for safe_id in ("000100000003", "000100000004"):
        assert res.account_scores[safe_id]["score"] == 0.0
        assert res.account_scores[safe_id]["status"] == "chua_du_can_cu"


def test_ppr_decays_monotonically_with_hops():
    accounts = [{"so_tk": f"00010000000{i}"} for i in range(1, 5)]
    reports = [
        {"id": 1, "so_tk": "000100000001", "day": 1, "sdt": ["0980000001"], "link": []},
        {"id": 2, "so_tk": "000100000002", "day": 2, "sdt": ["0980000001", "0980000002"], "link": []},
        {"id": 3, "so_tk": "000100000003", "day": 3, "sdt": ["0980000002", "0980000003"], "link": []},
        {"id": 4, "so_tk": "000100000004", "day": 4, "sdt": ["0980000003"], "link": []},
    ]
    res = score_account_graph(accounts, reports, confirmed_scam_ids={"000100000001"},
                              config=GraphRiskConfig(ppr_alpha=0.70, time_decay_per_day=0.0))
    scores = [res.account_scores[f"00010000000{i}"]["score"] for i in range(1, 5)]
    assert scores[0] == 1.0 and scores[0] > scores[1] > scores[2] > scores[3] > 0.0


def test_temporal_cutoff_prevents_leakage():
    accounts = [{"so_tk": "000100000001"}, {"so_tk": "000100000002"}]
    reports = [
        {"id": 1, "so_tk": "000100000001", "day": 10, "sdt": ["0980000099"], "link": []},
        {"id": 2, "so_tk": "000100000002", "day": 60, "sdt": ["0980000099"], "link": []},
    ]
    past = score_account_graph(accounts, reports, confirmed_scam_ids={"000100000001"}, cutoff_ts=55.0)
    assert past.account_scores["000100000002"]["score"] == 0.0
    future = score_account_graph(accounts, reports, confirmed_scam_ids={"000100000001"}, cutoff_ts=65.0)
    assert future.account_scores["000100000002"]["score"] > 0.5


def test_solvers_and_wl_subtrees_and_end_to_end(tmp_path):
    accounts = [{"so_tk": f"00030000000{i}", "loai": "ca_nhan" if i <= 2 else "to_chuc"} for i in range(1, 5)]
    reports = [
        {"id": 1, "so_tk": "000300000001", "day": 5, "sdt": ["0981111111"], "link": ["bad.xyz"], "muc": "giong_chieu_lua"},
        {"id": 2, "so_tk": "000300000002", "day": 6, "sdt": ["0981111111"], "link": ["bad.xyz"], "muc": "giong_chieu_lua"},
        {"id": 3, "so_tk": "000300000003", "day": 7, "sdt": ["0902222222"], "link": [], "muc": "giong_binh_thuong"},
        {"id": 4, "so_tk": "000300000004", "day": 8, "sdt": ["0902222222"], "link": [], "muc": "giong_binh_thuong"},
    ]
    g = build_bipartite_graph(accounts, reports)
    pos, neg = [g.account_index["000300000001"]], [g.account_index["000300000004"]]
    assert hard_label_propagation(g.W, pos, neg)[g.account_index["000300000002"]] > 0.5
    assert label_spreading(g.W, pos, negative_idx=neg)[g.account_index["000300000002"]] > 0.5
    bp = typed_linbp(g.W_by_type, pos, negative_idx=neg)
    assert np.all(np.isfinite(bp)) and bp[g.account_index["000300000002"]] > bp[g.account_index["000300000004"]]

    cls = extract_clusters(g, remove_hubs=True)
    assert len(cls) == 2
    assert wl_subtree_feature_dict(cls[0], g) != wl_subtree_feature_dict(cls[1], g)

    small = GenPreset(name="tiny", n_accounts=450, scam_rate=0.08)
    m1 = save_dataset(generate_dataset(small, seed=99), tmp_path / "r1")
    m2 = save_dataset(generate_dataset(small, seed=99), tmp_path / "r2")
    assert json.loads(m1.read_text())["sha256"] == json.loads(m2.read_text())["sha256"]

    out = run_single_seed(small, seed=99)
    n_arms = {r["arm"]: r for r in out["node_metrics"]}
    c_arms = {r["arm"]: r for r in out["cluster_metrics"]}
    assert n_arms["g1b_ppr"]["honest_shop_fpr"] <= n_arms["g0b_union_find"]["honest_shop_fpr"]
    assert n_arms["g3_hybrid_cs"]["pr_auc"] > n_arms["g0a_lookup"]["pr_auc"]
    assert {"g4_naive_uf_count", "g4_hubcut_uf_ppr", "g4_louvain_max_ppr", "g4_louvain_wl"} <= set(c_arms)
    y_dummy = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert _precision_at_k(y_dummy, np.zeros(10), 2) == pytest.approx(0.20)
    assert _recall_at_fpr(y_dummy, np.array([1.0, 0.9] + [0.1] * 8), 0.01) == pytest.approx(1.0)
    assert len(extract_louvain_communities(g)) == 2


def test_v2_public_entities_verified_normal_barrier_and_no_m3_scam_prob():
    """Verify v2 public_entities filtering, verified_normal blocking spread, and phan_phoi fallback."""
    accounts = [
        {"so_tk": "000900000001", "loai": "ca_nhan", "gt_is_scam": 1, "gt_role": "scam_organizer"},
        {"so_tk": "000900000002", "loai": "ca_nhan", "gt_is_scam": 0, "gt_role": "normal_personal"},
        {"so_tk": "000900000003", "loai": "ca_nhan", "gt_is_scam": 0, "gt_role": "normal_personal"},
        {"so_tk": "000900000004", "loai": "to_chuc", "gt_is_scam": 0, "gt_role": "normal_merchant"},
    ]
    # 1 -> 2 via phone A, 2 -> 3 via phone B; 1 & 4 share public domain shopee.vn (deg=2 only!)
    reports = [
        {"id": 1, "so_tk": "000900000001", "day": 1, "tao_luc": 0.2, "sdt": ["0980000001"], "link": ["shopee.vn"],
         "muc": "giong_chieu_lua", "kich_ban": "gia_cong_an", "phan_phoi": {"gia_cong_an": 0.9, "bt_tra_tien_nguoi_ban_quen": 0.1}},
        {"id": 2, "so_tk": "000900000002", "day": 2, "tao_luc": 1.2, "sdt": ["0980000001", "0980000002"], "link": [],
         "muc": "giong_binh_thuong", "kich_ban": "bt_tra_tien_nguoi_ban_quen", "phan_phoi": {"gia_cong_an": 0.05, "bt_tra_tien_nguoi_ban_quen": 0.95}},
        {"id": 3, "so_tk": "000900000003", "day": 3, "tao_luc": 2.2, "sdt": ["0980000002"], "link": [],
         "muc": "giong_binh_thuong", "kich_ban": "bt_tra_tien_nguoi_ban_quen", "phan_phoi": {"gia_cong_an": 0.02, "bt_tra_tien_nguoi_ban_quen": 0.98}},
        {"id": 4, "so_tk": "000900000004", "day": 4, "tao_luc": 3.2, "sdt": [], "link": ["shopee.vn"],
         "muc": "giong_binh_thuong", "kich_ban": "bt_mua_online_nguoi_ban_moi", "phan_phoi": {"gia_cong_an": 0.01, "bt_mua_online_nguoi_ban_moi": 0.99}},
    ]
    pub = [{"type": "domain", "value": "shopee.vn"}]

    # Account 2 is verified_normal -> nothing spreads through 2 to 3, and shopee.vn is filtered despite deg=2!
    res = score_account_graph(
        accounts, reports,
        confirmed_scam_ids={"000900000001"},
        verified_normal_ids={"000900000002"},
        public_entities=pub,
        config=GraphRiskConfig(hub_degree_cap=50),
    )
    assert any(h["value"] == "shopee.vn" and h["reason"] == "known_public_entity" for h in res.filtered_hubs)
    assert res.account_scores["000900000004"]["score"] == 0.0
    assert res.account_scores["000900000002"]["score"] == 0.0
    assert res.account_scores["000900000003"]["score"] == 0.0
    assert res.account_scores["000900000003"]["evidence_paths"] == []

    # Verify _report_scam_prob reads phan_phoi when m3_scam_prob is absent
    from e7.models import _report_scam_prob
    assert _report_scam_prob(reports[0], {"gia_cong_an"}) == pytest.approx(0.9)
    assert _report_scam_prob(reports[1], {"gia_cong_an"}) == pytest.approx(0.05)


def test_app_graph_auto_yellow_and_human_only_red(tmp_path, monkeypatch):
    """End-to-end API test:
    - Brand-new account linked via rare phone to RED seed -> auto-promoted to YELLOW (`dang_bi_bao_cao`)
      and immediately triggers warning (`vang`) + opens chat (`bat_luon`).
    - Public hub (`shopee.vn`) NEVER triggers auto-yellow.
    - Screenshot upload on brand-new account triggers live auto-yellow in DB + chat response.
    - Staff-cleared (`go` -> `nhan_vien_go`) blocks re-promotion.
    - Only human staff (`duyet`) can promote to RED (`da_xac_nhan`), which auto-flags linked `moi` peers YELLOW.
    """
    import importlib
    from fastapi.testclient import TestClient
    from core import dialog, llm, vision

    def fake(text="", output=None):
        return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")

    monkeypatch.setenv("APP_DB", str(tmp_path / "e7_app.sqlite"))
    monkeypatch.setattr(dialog, "dien_bang", lambda text, f, h: ([], fake(), 0))
    monkeypatch.setattr(dialog, "viet_cau_hoi", lambda f, t, h, co_anh=False: fake(f"hỏi {f}?"))
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table: fake(f"kết luận {c.muc}"))

    import app.db
    import app.main
    importlib.reload(app.db)
    importlib.reload(app.main)
    client = TestClient(app.main.app)

    # Seed one report on existing RED account `000123450010` with rare phone + public hub shopee.vn
    app.main.db.add_report(
        "seed_s1", "000123450010", "giong_chieu_lua", "gia_shipper", "dung_lai",
        ["0987654321"], ["shopee.vn"], {"so_tien": 500000},
    )

    # 1. Brand-new account with public hub shopee.vn ONLY -> stays `moi`, no warning, soft invite
    safe = client.post("/transfer/check", json={"so_tk": "999000222333", "so_tien": 200000, "link": ["shopee.vn"]}).json()
    assert safe["nhan"] == "moi"
    assert safe["canh_bao"] is None
    assert safe["tro_chuyen"] == "moi_kiem_tra"
    assert safe["do_thi"]["tu_dong_chuyen_vang"] is False

    # 2. Brand-new account sharing rare phone with RED seed -> auto-promoted to YELLOW + warning + chat opens immediately!
    risky = client.post("/transfer/check", json={"so_tk": "999000111222", "so_tien": 500000, "sdt": ["0987654321"]}).json()
    assert risky["nhan"] == "dang_bi_bao_cao"
    assert risky["canh_bao"] == "vang"
    assert risky["tro_chuyen"] == "bat_luon"
    assert risky["loi_moi"] is None
    assert risky["do_thi"]["tu_dong_chuyen_vang"] is True
    assert any("098***321" in s for s in risky["do_thi"]["bang_chung"])
    acc_row = app.main.db.account("999000111222")
    assert acc_row["nhan"] == "dang_bi_bao_cao" and acc_row["dat_boi"] == "do_thi_tu_dong"

    # 3. Brand-new account starts clean at /transfer/check, then screenshot reveals rare phone -> live auto-yellow!
    new_tk = "999000333444"
    c0 = client.post("/transfer/check", json={"so_tk": new_tk, "so_tien": 300000}).json()
    assert c0["nhan"] == "moi" and c0["tro_chuyen"] == "moi_kiem_tra"
    sess = client.post("/sessions", json={"so_tk": new_tk, "so_tien": 300000}).json()
    rd = vision.Reading("vlm", {"kenh": "zalo"}, result=fake())
    rd.strings["phone"] = ["0987654321"]
    monkeypatch.setattr(vision, "READERS", [lambda img, model=None: rd])
    turn = client.post(f"/sessions/{sess['session_id']}/messages", files={"image": ("chat.png", b"img", "image/png")}).json()
    assert turn["canh_bao_do_thi"]["canh_bao"] == "vang"
    assert app.main.db.account(new_tk)["nhan"] == "dang_bi_bao_cao"
    # Next customer checking `new_tk` immediately gets yellow warning + auto-open chat!
    c1 = client.post("/transfer/check", json={"so_tk": new_tk, "so_tien": 300000}).json()
    assert c1["nhan"] == "dang_bi_bao_cao" and c1["canh_bao"] == "vang" and c1["tro_chuyen"] == "bat_luon"

    # 4. Staff clears 999000111222 (`go` -> `nhan_vien_go`) -> graph must NOT re-promote it back to yellow
    cleared = client.post("/staff/accounts/999000111222/label", json={"hanh_dong": "go"}).json()
    assert cleared["nhan"] == "moi" and cleared["dat_boi"] == "nhan_vien_go"
    recheck = client.post("/transfer/check", json={"so_tk": "999000111222", "so_tien": 500000, "sdt": ["0987654321"]}).json()
    assert recheck["nhan"] == "moi" and recheck["canh_bao"] is None

    # 5. Promoting to RED still requires human staff (`duyet`), and auto-promotes linked `moi` peers to YELLOW (never RED!)
    app.main.db.add_report("peer_s1", "999000555111", "giong_chieu_lua", "dat_coc_gia_re", "dung_lai", ["0971112223"], [], {})
    app.main.db.add_report("peer_s2", "999000555222", "giong_binh_thuong", "bt_dat_coc_da_xem", "van_chuyen", ["0971112223"], [], {})
    assert (app.main.db.account("999000555222") or {"nhan": "moi"})["nhan"] == "moi"
    approved = client.post("/staff/accounts/999000555111/label", json={"hanh_dong": "duyet"}).json()
    assert approved["nhan"] == "da_xac_nhan"
    assert any(x["so_tk"] == "999000555222" for x in approved["do_thi_chuyen_vang"])
    peer_check = client.post("/transfer/check", json={"so_tk": "999000555222", "so_tien": 100000}).json()
    assert peer_check["nhan"] == "dang_bi_bao_cao" and peer_check["canh_bao"] == "vang" and peer_check["tro_chuyen"] == "bat_luon"
    assert peer_check["do_thi"]["diem"] >= 0.20 and len(peer_check["do_thi"]["bang_chung"]) >= 1

    # 6. Revoking RED on 999000555111 (`go`) automatically reverts collateral auto-yellow 999000555222 back to `moi`!
    revoked = client.post("/staff/accounts/999000555111/label", json={"hanh_dong": "go"}).json()
    assert revoked["nhan"] == "moi"
    assert "999000555222" in revoked["do_thi_go_vang"]
    assert app.main.db.account("999000555222")["nhan"] == "moi"


def test_practical_edge_cases_subdomain_text_clues_and_zero_report_staff_queue(tmp_path, monkeypatch):
    """Verify subdomain public-hub filtering, plain-text clue extraction, 0-report staff visibility, and 2nd-customer evidence."""
    import importlib
    from fastapi.testclient import TestClient
    from core import dialog, llm
    from e7.service import extract_clues_from_text

    def fake(text="", output=None):
        return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")

    # Plain-text extractor picks VN phones & domains, ignores VND amounts & bank account numbers
    ph, dm = extract_clues_from_text(
        "Chuyển 5000000đ tới 999000777888, nó gọi số 0987.654.321 gửi link https://crypto-vip.site/login và m.shopee.vn",
        exclude_account="999000777888",
    )
    assert ph == ["0987654321"]
    assert dm == ["crypto-vip.site", "m.shopee.vn"]

    monkeypatch.setenv("APP_DB", str(tmp_path / "e7_practical.sqlite"))
    monkeypatch.setattr(dialog, "dien_bang", lambda text, f, h: ([], fake(), 0))
    monkeypatch.setattr(dialog, "viet_cau_hoi", lambda f, t, h, co_anh=False: fake(f"hỏi {f}?"))
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table: fake(f"kết luận {c.muc}"))

    import app.db
    import app.main
    importlib.reload(app.db)
    importlib.reload(app.main)
    client = TestClient(app.main.app)

    # RED seed has a rare phishing domain + a public subdomain `m.shopee.vn` + a junk short number "113"
    app.main.db.add_report(
        "seed_r1", "000123450010", "giong_chieu_lua", "dau_tu_san_gia", "dung_lai",
        ["113", "0988111222"], ["m.shopee.vn", "crypto-vip.site"], {"so_tien": 2000000},
    )

    # 1. Subdomain `m.shopee.vn` & junk number `113` must NEVER trigger auto-yellow
    safe = client.post("/transfer/check", json={
        "so_tk": "999000888001", "so_tien": 100000, "sdt": ["113"], "link": ["m.shopee.vn"],
    }).json()
    assert safe["nhan"] == "moi" and safe["canh_bao"] is None

    # 2. Brand-new account pastes rare phone as PLAIN TEXT inside chat message -> live auto-yellow BEFORE posterior!
    tk_txt = "999000888002"
    sess = client.post("/sessions", json={"so_tk": tk_txt, "so_tien": 500000}).json()
    turn = client.post(
        f"/sessions/{sess['session_id']}/messages",
        data={"text": "Nó gọi từ số 0988 111 222 gửi web crypto-vip.site"},
    ).json()
    assert turn["canh_bao_do_thi"]["canh_bao"] == "vang"
    assert app.main.db.session(sess["session_id"])["state"]["table"]["nhan_tai_khoan"] == "dang_bi_bao_cao"

    # 3. Even with ZERO completed reports, `tk_txt` is visible to staff in `cho_duyet_tu_do_thi` AND 2nd customer gets evidence!
    cl = client.get("/staff/clusters").json()
    assert any(a["so_tk"] == tk_txt and a["diem_do_thi"] >= 0.20 for a in cl["cho_duyet_tu_do_thi"])
    second_check = client.post("/transfer/check", json={"so_tk": tk_txt, "so_tien": 500000}).json()
    assert second_check["nhan"] == "dang_bi_bao_cao" and second_check["tro_chuyen"] == "bat_luon"
    assert second_check["do_thi"]["diem"] >= 0.20 and len(second_check["do_thi"]["bang_chung"]) >= 1
    assert second_check["do_thi"].get("tu_do_thi_truoc_do") is True

    # 4. Once staff reviews (`duyet` -> RED), `tk_txt` leaves `cho_duyet_tu_do_thi`
    assert client.post(f"/staff/accounts/{tk_txt}/label", json={"hanh_dong": "duyet"}).json()["nhan"] == "da_xac_nhan"
    cl2 = client.get("/staff/clusters").json()
    assert not any(a["so_tk"] == tk_txt for a in cl2["cho_duyet_tu_do_thi"])
