"""E7 Customer-Session Flow & Staff-Queue Replay Evaluator (EXPERIMENTS.md, E7; offline, run by e7/eval.py).

Evaluates the actual operational loop on Days 71-90 customer sessions:
1. Customer-facing warning policies (strictly RED-only spread, `public_entities.json` filtered,
   `verified_normal` blocks spread, zero `gt_*` used to pick any threshold):
   - `flow_no_m4`          : Labels from `label_events.jsonl` only (red or yellow at account entry)
   - `flow_no_m4_red_only` : Red at account entry only
   - `flow_onestep_cap60`  : 1-step red-only rule, unweighted, no threshold (`public_entities` + degree <= 60)
   - `flow_onestep_cap25`  : 1-step red-only rule, unweighted, no threshold (`public_entities` + degree <= 25)
   - `flow_ppr_strict`     : Hub-safe Fading-Ink PPR (red-only), threshold = the (1 - 0.8%) quantile of D56-70
                             proxy-negative scores (sessions whose account is neither red nor yellow at entry nor by
                             day 70), floor 0.05
   - `flow_ppr_balanced`   : the same with the (1 - 2.0%) quantile
2. Staff-queue replay (Days 1-90 via `staff_calendar.jsonl`):
   - Runs default queue on Days 1-55; trains candidate models strictly on Days 1-55 staff labels.
   - Replays Days 56-90 ordering the waiting yellow queue via each method (`queue_default`,
     `queue_g1b_ppr`, `queue_g3_tabular`, `queue_g3_hybrid_cs`, `queue_g4_louvain_wl`,
     `queue_hybrid_ring_first`), with the PPR thresholds fixed from part 1,
     using the deterministic `_staff_outcome` below so each account meets the same staff error regardless
     of queue order, then scores Days 71-90 customer sessions.

The shipped rule is not one of these policies: `e7/one_step.py` says how it relates to the red-only PPR here, and
`e7/onestep_replay.py` replays it.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from core.scenarios import load as load_scenarios
from e7.graph_engine import (
    BipartiteGraph,
    GraphRiskConfig,
    build_bipartite_graph,
    extract_louvain_communities,
    normalise_public_entities,
    personalized_pagerank,
)
from e7.models import (
    _correct_and_smooth,
    _extract_account_tabular_features,
    _extract_seed_free_ego_features,
    _seed_indices,
    cluster_structural_features,
    wl_subtree_feature_dict,
)


def _staff_outcome(
    account: dict[str, Any],
    day: int,
    preset: dict[str, Any],
    seed: int,
    n_prior_reviews: int = 0,
    observed_correct_override: int | None = None,
) -> tuple[str, int]:
    """Deterministic staff review outcome for replaying alternative queue orders.

    Uses only `account`'s true status on `day` plus a deterministic hash of
    `(seed, so_tk, n_prior_reviews)` so the same account meets the same staff
    mistake regardless of queue order. This is not the generator's own draw (`e7.gen_graph.staff_outcome`):
    reviews the data set already holds are pinned through `observed_correct_override`.
    Returns `(label, gt_staff_correct)` where label is `da_xac_nhan` or `verified_normal`.
    """
    wrong_red = float(preset.get("staff_wrong_red_prob", 0.03))
    wrong_clear = float(preset.get("staff_wrong_clear_prob", 0.08))

    is_scam_now = bool(account.get("gt_is_scam", 0))
    if is_scam_now and account.get("gt_role") == "hijacked_account":
        hday = account.get("gt_hijack_day", account.get("hijack_day"))
        if hday is not None and day < int(hday):
            is_scam_now = False

    if observed_correct_override is not None:
        correct = int(bool(observed_correct_override))
    else:
        key = f"{seed}|{account['so_tk']}|{n_prior_reviews}".encode("utf-8")
        u = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / float(1 << 64)
        err_prob = wrong_clear if is_scam_now else wrong_red
        correct = 0 if u < err_prob else 1

    if is_scam_now:
        label = "da_xac_nhan" if correct else "verified_normal"
    else:
        label = "verified_normal" if correct else "da_xac_nhan"
    return label, correct


def _session_online_ppr(
    sid: str,
    sess_ents: list[tuple[str, str]],
    day_graph: BipartiteGraph,
    ppr_day: np.ndarray,
    red_set: set[str],
    cleared_set: set[str],
    ent_accs: dict[tuple[str, str], set[str]],
    acc_ents: dict[str, set[tuple[str, str]]],
    ent_latest_day: dict[tuple[str, str], int],
    cur_day: int,
    cfg: GraphRiskConfig,
) -> float:
    """Exact 1-step online absorbing-seed PPR update for session `sid` with its screenshot clues."""
    if sid in red_set:
        return 1.0
    if sid in cleared_set:
        return 0.0
    cand_ents = set(sess_ents) | acc_ents.get(sid, set())
    if not cand_ents:
        return 0.0

    num, den = 0.0, 0.0
    for ek in cand_ents:
        owners = ent_accs.get(ek, set())
        deg = len(owners | {sid})
        if deg < 2 or deg > cfg.hub_degree_cap:
            continue
        base_w = cfg.edge_weights.get(ek[0], 0.5)
        age = max(0.0, float(cur_day - ent_latest_day.get(ek, cur_day)))
        recency = math.exp(-cfg.time_decay_per_day * age) if cfg.time_decay_per_day > 0 else 1.0
        rarity = 1.0 / (math.log(1.0 + deg) ** cfg.rarity_power)
        ew = base_w * recency * rarity
        for other in owners:
            if other == sid:
                continue
            if other in red_set:
                f_other = 1.0
            elif other in cleared_set:
                f_other = 0.0
            elif other in day_graph.account_index:
                f_other = float(ppr_day[day_graph.account_index[other]])
            else:
                f_other = 0.0
            num += ew * f_other
            den += ew
    if den <= 0.0:
        return 0.0
    return float(np.clip(cfg.ppr_alpha * (num / den), 0.0, 1.0))


def _evaluate_sessions_under_events(
    accounts: list[dict[str, Any]],
    reports: list[dict[str, Any]],
    label_events: list[dict[str, Any]],
    public_entities: list[dict[str, Any]] | set[tuple[str, str]],
    *,
    train_end: int = 55,
    val_end: int = 70,
    ppr_cfg: GraphRiskConfig | None = None,
    fixed_ppr_taus: dict[str, float] | None = None,
    day_graphs_cache: dict[int, BipartiteGraph] | None = None,
) -> dict[str, Any]:
    """Replay customer sessions sequentially with strict causality (`id < r.id`, staff `day < r.day`)."""
    cfg = ppr_cfg or GraphRiskConfig(hub_degree_cap=45, rarity_power=2.0, ppr_alpha=0.70)
    pub_set = normalise_public_entities(public_entities)
    acc_by_id = {a["so_tk"]: a for a in accounts}

    staff_by_day: dict[int, list[dict[str, Any]]] = {}
    yellow_by_rid: dict[int, dict[str, Any]] = {}
    for e in label_events:
        if e["by"] == "nhan_vien":
            staff_by_day.setdefault(int(e["day"]), []).append(e)
        elif "report_id" in e:
            yellow_by_rid[int(e["report_id"])] = e

    # Pre-compute observable val-window confirmed reds (for choosing PPR tau without gt_*)
    latest_d70: dict[str, str] = {}
    for e in label_events:
        if int(e["day"]) <= val_end:
            latest_d70[e["so_tk"]] = e["label"]

    cur_label: dict[str, str] = {}
    ent_accs: dict[tuple[str, str], set[str]] = {}
    acc_ents: dict[str, set[tuple[str, str]]] = {}
    ent_latest_day: dict[tuple[str, str], int] = {}
    prev_day = 0

    day_graph: BipartiteGraph | None = None
    ppr_day: np.ndarray = np.zeros(0, dtype=np.float64)
    red_set: set[str] = set()
    cleared_set: set[str] = set()

    val_ppr_scores: list[float] = []
    val_obs_pos: list[int] = []

    test_records: list[dict[str, Any]] = []
    seen_reports_before_day: list[dict[str, Any]] = []

    reports_sorted = sorted(reports, key=lambda r: (int(r["day"]), int(r["id"])))
    idx_ptr = 0
    min_graph_day = val_end if fixed_ppr_taus is not None else train_end

    for r in reports_sorted:
        d = int(r["day"])
        if d > prev_day:
            while prev_day < d:
                for se in staff_by_day.get(prev_day, []):
                    cur_label[se["so_tk"]] = se["label"]
                prev_day += 1
            while idx_ptr < len(reports_sorted) and int(reports_sorted[idx_ptr]["day"]) < d:
                seen_reports_before_day.append(reports_sorted[idx_ptr])
                idx_ptr += 1

            red_set = {s for s, l in cur_label.items() if l == "da_xac_nhan"}
            cleared_set = {s for s, l in cur_label.items() if l == "verified_normal"}
            if d > min_graph_day:
                if day_graphs_cache is not None and d in day_graphs_cache:
                    day_graph = day_graphs_cache[d]
                else:
                    day_graph = build_bipartite_graph(
                        accounts, seen_reports_before_day, cutoff_ts=float(d - 1),
                        config=cfg, public_entities=pub_set,
                    )
                    if day_graphs_cache is not None:
                        day_graphs_cache[d] = day_graph
                ppr_day = personalized_pagerank(
                    day_graph.W,
                    _seed_indices(day_graph, red_set),
                    blocked_idx=_seed_indices(day_graph, cleared_set) or None,
                    alpha=cfg.ppr_alpha,
                )

        sid = r["so_tk"]
        lbl = cur_label.get(sid)
        sess_ents = [
            ("phone", p) for p in r.get("sdt", []) if ("phone", p) not in pub_set
        ] + [
            ("domain", dm) for dm in r.get("link", []) if ("domain", dm) not in pub_set
        ]

        if d > min_graph_day and day_graph is not None:
            ppr_sc = _session_online_ppr(
                sid, sess_ents, day_graph, ppr_day, red_set, cleared_set,
                ent_accs, acc_ents, ent_latest_day, d, cfg,
            )

            if d <= val_end:
                # Strictly observable calibration on D56-70 (NO gt_*!):
                # Exclude accounts already red/yellow by Day 70 from negative proxy pool so
                # unreviewed backlog scams do not artificially inflate the ordinary-customer quantile.
                if lbl not in ("da_xac_nhan", "dang_bi_bao_cao"):
                    d70_lbl = latest_d70.get(sid)
                    if d70_lbl == "da_xac_nhan":
                        val_ppr_scores.append(ppr_sc)
                        val_obs_pos.append(1)
                    elif d70_lbl != "dang_bi_bao_cao":
                        val_ppr_scores.append(ppr_sc)
                        val_obs_pos.append(0)
            else:
                warn_entry = lbl in ("da_xac_nhan", "dang_bi_bao_cao")
                is_red_entry = lbl == "da_xac_nhan"

                def _one_step(cap: int) -> bool:
                    if warn_entry:
                        return True
                    if lbl == "verified_normal":
                        return False
                    for ek in set(sess_ents) | acc_ents.get(sid, set()):
                        owners = ent_accs.get(ek, set())
                        if len(owners | {sid}) <= cap:
                            if any(o != sid and o in red_set for o in owners):
                                return True
                    return False

                acc_meta = acc_by_id.get(sid, {})
                test_records.append({
                    "gt_is_scam": int(r.get("gt_is_scam", acc_meta.get("gt_is_scam", 0))),
                    "gt_is_heldout_ring": int(acc_meta.get("gt_is_heldout_ring", 0)),
                    "warn_entry": warn_entry,
                    "is_red_entry": is_red_entry,
                    "lbl_cleared": lbl == "verified_normal",
                    "warn_1step_60": _one_step(60),
                    "warn_1step_25": _one_step(25),
                    "ppr_score": ppr_sc,
                })

        # Reveal current session to future sessions (id > r.id)
        for ek in sess_ents:
            ent_accs.setdefault(ek, set()).add(sid)
            acc_ents.setdefault(sid, set()).add(ek)
            ent_latest_day[ek] = d
        ye = yellow_by_rid.get(int(r["id"]))
        if ye and cur_label.get(sid) != "da_xac_nhan":
            cur_label[ye["so_tk"]] = ye["label"]

    # Choose PPR customer-warning thresholds strictly from D56-70 observable sessions (zero gt_*)
    if fixed_ppr_taus is not None:
        taus = dict(fixed_ppr_taus)
    else:
        v_sc = np.array(val_ppr_scores, dtype=np.float64)
        v_pos = np.array(val_obs_pos, dtype=int)
        v_neg_sc = v_sc[v_pos == 0]
        taus = {}
        for name, target_fpr in (("strict", 0.008), ("balanced", 0.020)):
            if len(v_neg_sc) > 0:
                q = float(np.quantile(v_neg_sc, 1.0 - target_fpr))
                taus[name] = max(q + 1e-6, 0.05)
            else:
                taus[name] = 0.25

    def _summarise(flags: list[bool]) -> dict[str, Any]:
        scam_all = [f for f, rec in zip(flags, test_records) if rec["gt_is_scam"] == 1]
        scam_seen = [f for f, rec in zip(flags, test_records) if rec["gt_is_scam"] == 1 and not rec["gt_is_heldout_ring"]]
        scam_unseen = [f for f, rec in zip(flags, test_records) if rec["gt_is_scam"] == 1 and rec["gt_is_heldout_ring"]]
        ord_all = [f for f, rec in zip(flags, test_records) if rec["gt_is_scam"] == 0]
        return {
            "n_scam_sessions": len(scam_all),
            "n_ord_sessions": len(ord_all),
            "scam_warn_all": round(float(np.mean(scam_all)) if scam_all else 0.0, 4),
            "scam_warn_seen": round(float(np.mean(scam_seen)) if scam_seen else 0.0, 4),
            "scam_warn_unseen": round(float(np.mean(scam_unseen)) if scam_unseen else 0.0, 4),
            "ord_warn": round(float(np.mean(ord_all)) if ord_all else 0.0, 4),
            "n_ord_warned": int(sum(ord_all)),
        }

    policies = {
        "flow_no_m4": _summarise([rec["warn_entry"] for rec in test_records]),
        "flow_no_m4_red_only": _summarise([rec["is_red_entry"] for rec in test_records]),
        "flow_onestep_cap60": _summarise([rec["warn_1step_60"] for rec in test_records]),
        "flow_onestep_cap25": _summarise([rec["warn_1step_25"] for rec in test_records]),
        "flow_ppr_strict": _summarise([
            rec["warn_entry"] or (not rec["lbl_cleared"] and rec["ppr_score"] >= taus["strict"])
            for rec in test_records
        ]),
        "flow_ppr_balanced": _summarise([
            rec["warn_entry"] or (not rec["lbl_cleared"] and rec["ppr_score"] >= taus["balanced"])
            for rec in test_records
        ]),
    }
    return {"policies": policies, "ppr_taus": {k: round(v, 4) for k, v in taus.items()}}


def _fit_day55_models(
    accounts: list[dict[str, Any]],
    reports: list[dict[str, Any]],
    d55_red: set[str],
    d55_cleared: set[str],
    d55_yellow: set[str],
    scenario_ids: list[str],
    scam_sids: set[str],
    pub_set: set[tuple[str, str]],
    train_end: int,
    cfg: GraphRiskConfig,
) -> dict[str, Any]:
    """Fit Tabular, Hybrid-Stage1, and Louvain+WL models strictly on Days 1..train_end staff labels."""
    tr_g = build_bipartite_graph(
        accounts, reports, cutoff_ts=float(train_end), config=cfg, public_entities=pub_set,
    )
    reported_d55 = sorted({r["_so_tk"] for r in tr_g.reports})
    pending = d55_yellow - d55_red - d55_cleared
    fit_ids = [s for s in reported_d55 if s not in pending]
    y_tr = np.array([1 if s in d55_red else 0 for s in fit_ids], dtype=int)
    if len(np.unique(y_tr)) < 2:
        fit_ids = reported_d55
        y_tr = np.array([1 if s in d55_red else 0 for s in fit_ids], dtype=int)

    X_tab = _extract_account_tabular_features(tr_g, scenario_ids, fit_ids, scam_sids=scam_sids)
    X_ego = _extract_seed_free_ego_features(tr_g, fit_ids, scam_sids=scam_sids)
    X_hyb = np.hstack([X_tab, X_ego])

    def _fit_pair(X: np.ndarray) -> Any:
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1500, random_state=42)
        lr.fit(Xs, y_tr)
        min_leaf = max(2, min(8, int(np.sum(y_tr == 1)) // 2))
        hgb = HistGradientBoostingClassifier(
            max_depth=3, max_iter=100, learning_rate=0.05, min_samples_leaf=min_leaf,
            l2_regularization=1.5, class_weight="balanced", random_state=42,
        )
        hgb.fit(X, y_tr)
        return lambda Xnew: 0.65 * lr.predict_proba(sc.transform(Xnew))[:, 1] + 0.35 * hgb.predict_proba(Xnew)[:, 1]

    pred_tab = _fit_pair(X_tab)
    pred_hyb = _fit_pair(X_hyb)

    # Fit Louvain + 1-WL cluster classifier strictly on Days 1..train_end
    tr_comms = [
        c for c in extract_louvain_communities(tr_g, resolution=1.75, seed=42)
        if len(c["accounts"]) >= 2 or c["n_reports"] >= 2
    ]
    tr_cls = [
        c for c in tr_comms
        if any(a in d55_red for a in c["accounts"]) or not any(a in pending for a in c["accounts"])
    ]
    y_cl = np.array([1 if any(a in d55_red for a in c["accounts"]) else 0 for c in tr_cls], dtype=int)
    dv = DictVectorizer(sparse=True)
    tfidf = TfidfTransformer(sublinear_tf=True)
    sc_st = StandardScaler()
    clf_wl = None
    if len(tr_cls) >= 4 and len(np.unique(y_cl)) >= 2:
        X_wl = tfidf.fit_transform(dv.fit_transform([wl_subtree_feature_dict(c, tr_g, n_iter=2) for c in tr_cls]))
        X_st = sc_st.fit_transform(np.vstack([cluster_structural_features(c, tr_g, scam_sids=scam_sids) for c in tr_cls]))
        clf_wl = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1500, random_state=42)
        clf_wl.fit(sparse.hstack([sparse.csr_matrix(X_st), X_wl]).tocsr(), y_cl)

    return {
        "pred_tab": pred_tab,
        "pred_hyb": pred_hyb,
        "wl_bundle": (dv, tfidf, sc_st, clf_wl),
    }


def run_flow_evaluation(data: dict[str, Any]) -> dict[str, Any]:
    """Run both Customer-Facing Warning Evaluation and Staff-Queue Replay on a v2 dataset."""
    accounts = data["accounts"]
    reports = data["reports"]
    label_events = data["label_events"]
    public_entities = data.get("public_entities", [])
    staff_calendar = data.get("staff_calendar", [])
    preset = data["preset"]
    seed = int(data["seed"])

    train_end = int(preset.get("train_end_day", 55))
    val_end = int(preset.get("val_end_day", 70))
    min_delay = int(preset.get("staff_min_delay_days", 1))
    cfg = GraphRiskConfig(hub_degree_cap=45, rarity_power=2.0, ppr_alpha=0.70)
    pub_set = normalise_public_entities(public_entities)

    # Part 1: Customer-facing warning policies on the observed `label_events.jsonl`
    shared_day_graphs: dict[int, BipartiteGraph] = {}
    customer_eval = _evaluate_sessions_under_events(
        accounts, reports, label_events, pub_set,
        train_end=train_end, val_end=val_end, ppr_cfg=cfg,
        day_graphs_cache=shared_day_graphs,
    )
    if not staff_calendar:
        return {"customer_facing": customer_eval, "staff_queue_replay": {}}

    # Part 2: Staff-queue replay (Days 1-55 default; Days 56-90 replayed per queue strategy)
    scen_map, _ = load_scenarios()
    scenario_ids = sorted(scen_map.keys())
    scam_sids = {k for k, v in scen_map.items() if v.nhom == "lua_dao"}
    acc_by_id = {a["so_tk"]: a for a in accounts}

    # Build lookup of observed gt_staff_correct per (so_tk, n_prior_reviews) so default replay matches bit-for-bit
    obs_override: dict[tuple[str, int], int] = {}
    obs_prior_cnt: dict[str, int] = {}
    for e in sorted(label_events, key=lambda x: (int(x["day"]), x["so_tk"])):
        if e["by"] == "nhan_vien" and "gt_staff_correct" in e:
            sid = e["so_tk"]
            n_pr = obs_prior_cnt.get(sid, 0)
            obs_override[(sid, n_pr)] = int(e["gt_staff_correct"])
            obs_prior_cnt[sid] = n_pr + 1

    reports_by_day: dict[int, list[dict[str, Any]]] = {}
    for r in sorted(reports, key=lambda x: (int(x["day"]), int(x["id"]))):
        reports_by_day.setdefault(int(r["day"]), []).append(r)

    # First run Days 1..train_end once (identical across all queue strategies!)
    base_status: dict[str, str] = {}
    base_flagged_day: dict[str, int] = {}
    base_scam_cnt: dict[str, int] = {}
    base_prior_rev: dict[str, int] = {}
    base_events: list[dict[str, Any]] = []

    for row in staff_calendar:
        d = int(row["day"])
        if d > train_end:
            break
        for r in reports_by_day.get(d, []):
            sid = r["so_tk"]
            if r.get("muc") == "giong_chieu_lua":
                base_scam_cnt[sid] = base_scam_cnt.get(sid, 0) + 1
                if base_status.get(sid) not in ("yellow", "red"):
                    base_status[sid] = "yellow"
                    base_flagged_day[sid] = d
                    base_events.append({
                        "so_tk": sid, "label": "dang_bi_bao_cao",
                        "by": "bao_cao_tu_dong", "day": d, "report_id": r["id"],
                    })
        if row["working"] and int(row["capacity"]) > 0:
            waiting = [s for s, st in base_status.items() if st == "yellow" and d - base_flagged_day[s] >= min_delay]
            waiting.sort(key=lambda s: (-base_scam_cnt.get(s, 0), base_flagged_day[s], s))
            for sid in waiting[:int(row["capacity"])]:
                n_pr = base_prior_rev.get(sid, 0)
                lbl, corr = _staff_outcome(
                    acc_by_id[sid], d, preset, seed, n_pr,
                    observed_correct_override=obs_override.get((sid, n_pr)),
                )
                base_prior_rev[sid] = n_pr + 1
                base_status[sid] = "red" if lbl == "da_xac_nhan" else "cleared"
                base_events.append({
                    "so_tk": sid, "label": lbl, "by": "nhan_vien",
                    "day": d, "flagged_day": base_flagged_day[sid], "gt_staff_correct": corr,
                })

    d55_red = {s for s, st in base_status.items() if st == "red"}
    d55_cleared = {s for s, st in base_status.items() if st == "cleared"}
    d55_yellow = {s for s, st in base_status.items() if st == "yellow"}

    models = _fit_day55_models(
        accounts, reports, d55_red, d55_cleared, d55_yellow,
        scenario_ids, scam_sids, pub_set, train_end, cfg,
    )
    dv, tfidf, sc_st, clf_wl = models["wl_bundle"]

    # Pre-compute label-independent daily graph & Stage-1 predictions ONCE for each working day in D56..90!
    daily_cache: dict[int, dict[str, Any]] = {}
    for row in staff_calendar:
        d = int(row["day"])
        if d <= train_end or not row["working"] or int(row["capacity"]) <= 0:
            continue
        g_d = build_bipartite_graph(
            accounts, reports, cutoff_ts=float(d), config=cfg, public_entities=pub_set,
        )
        all_ids = g_d.account_ids
        X_tab = _extract_account_tabular_features(g_d, scenario_ids, all_ids, scam_sids=scam_sids)
        X_ego = _extract_seed_free_ego_features(g_d, all_ids, scam_sids=scam_sids)
        tab_map = {s: float(p) for s, p in zip(all_ids, models["pred_tab"](X_tab))}
        hyb_base_map = {s: float(p) for s, p in zip(all_ids, models["pred_hyb"](np.hstack([X_tab, X_ego])))}

        cl_prob_by_acc: dict[str, float] = {}
        comm_id_by_acc: dict[str, int] = {}
        comms = extract_louvain_communities(g_d, resolution=1.75, seed=42)
        for cid, c in enumerate(comms):
            for a in c["accounts"]:
                comm_id_by_acc[a] = cid
        if clf_wl is not None:
            elig = [c for c in comms if len(c["accounts"]) >= 2 or c["n_reports"] >= 2]
            if elig:
                Xw = tfidf.transform(dv.transform([wl_subtree_feature_dict(c, g_d, n_iter=2) for c in elig]))
                Xs = sc_st.transform(np.vstack([cluster_structural_features(c, g_d, scam_sids=scam_sids) for c in elig]))
                probs = clf_wl.predict_proba(sparse.hstack([sparse.csr_matrix(Xs), Xw]).tocsr())[:, 1]
                for c, p in zip(elig, probs):
                    for a in c["accounts"]:
                        cl_prob_by_acc[a] = float(p)

        daily_cache[d] = {
            "graph": g_d,
            "tab_map": tab_map,
            "hyb_base_map": hyb_base_map,
            "cl_prob_by_acc": cl_prob_by_acc,
            "comm_id_by_acc": comm_id_by_acc,
        }

    fixed_taus = customer_eval["ppr_taus"]
    strategies = (
        "queue_default",
        "queue_g1b_ppr",
        "queue_g3_tabular",
        "queue_g3_hybrid_cs",
        "queue_g4_louvain_wl",
        "queue_hybrid_ring_first",
    )
    queue_results: dict[str, Any] = {}

    for strat in strategies:
        status = dict(base_status)
        flagged_day = dict(base_flagged_day)
        scam_cnt = dict(base_scam_cnt)
        prior_rev = dict(base_prior_rev)
        events = list(base_events)
        rev_d56_90_total = 0
        rev_d56_90_true_scam = 0
        rev_d56_90_wrong_red = 0
        rings_red_d70: set[str] = {
            acc_by_id[s]["gt_ring_id"] for s in d55_red
            if acc_by_id.get(s, {}).get("gt_is_scam") and acc_by_id[s].get("gt_ring_id")
        }

        for row in staff_calendar:
            d = int(row["day"])
            if d <= train_end:
                continue
            for r in reports_by_day.get(d, []):
                sid = r["so_tk"]
                if r.get("muc") == "giong_chieu_lua":
                    scam_cnt[sid] = scam_cnt.get(sid, 0) + 1
                    if status.get(sid) not in ("yellow", "red"):
                        status[sid] = "yellow"
                        flagged_day[sid] = d
                        events.append({
                            "so_tk": sid, "label": "dang_bi_bao_cao",
                            "by": "bao_cao_tu_dong", "day": d, "report_id": r["id"],
                        })
            if not row["working"] or int(row["capacity"]) <= 0:
                continue
            waiting = [s for s, st in status.items() if st == "yellow" and d - flagged_day[s] >= min_delay]
            if not waiting:
                continue

            if strat == "queue_default":
                waiting.sort(key=lambda s: (-scam_cnt.get(s, 0), flagged_day[s], s))
            else:
                dc = daily_cache[d]
                g_d = dc["graph"]
                cur_red = {s for s, st in status.items() if st == "red"}
                cur_clr = {s for s, st in status.items() if st == "cleared"}
                if strat == "queue_g1b_ppr":
                    ppr_d = personalized_pagerank(
                        g_d.W, _seed_indices(g_d, cur_red),
                        blocked_idx=_seed_indices(g_d, cur_clr) or None, alpha=0.70,
                    )
                    sc_map = {s: float(ppr_d[g_d.account_index[s]]) if s in g_d.account_index else 0.0 for s in waiting}
                elif strat == "queue_g3_tabular":
                    sc_map = {s: dc["tab_map"].get(s, 0.0) for s in waiting}
                elif strat == "queue_g3_hybrid_cs":
                    ppr_d = personalized_pagerank(
                        g_d.W, _seed_indices(g_d, cur_red),
                        blocked_idx=_seed_indices(g_d, cur_clr) or None, alpha=0.70,
                    )
                    cs_d = _correct_and_smooth(g_d, dc["hyb_base_map"], cur_red, set(), alpha1=0.50, alpha2=0.45, scale=0.60)
                    sc_map = {
                        s: (
                            0.75 * float(cs_d[g_d.account_index[s]]) + 0.25 * float(ppr_d[g_d.account_index[s]])
                            if s in g_d.account_index else dc["hyb_base_map"].get(s, 0.0)
                        )
                        for s in waiting
                    }
                elif strat == "queue_g4_louvain_wl":
                    sc_map = {
                        s: 0.70 * dc["cl_prob_by_acc"].get(s, dc["tab_map"].get(s, 0.0)) + 0.30 * dc["tab_map"].get(s, 0.0)
                        for s in waiting
                    }
                    waiting.sort(key=lambda s: (-round(sc_map.get(s, 0.0), 6), -scam_cnt.get(s, 0), flagged_day[s], s))
                else:  # queue_hybrid_ring_first: submodular unseeded-ring discovery using g3_hybrid + Louvain
                    ppr_d = personalized_pagerank(
                        g_d.W, _seed_indices(g_d, cur_red),
                        blocked_idx=_seed_indices(g_d, cur_clr) or None, alpha=0.70,
                    )
                    comm_map = dc["comm_id_by_acc"]
                    seeded_comms = {comm_map[r_acc] for r_acc in cur_red if r_acc in comm_map}
                    # Rank by seed-free hybrid score; prioritize high-risk accounts in UNSEEDED communities
                    # (picking at most 1 per unseeded community per day to maximize red-seed ring coverage!)
                    def _base_sc(s: str) -> float:
                        return 0.65 * dc["hyb_base_map"].get(s, 0.0) + 0.35 * dc["cl_prob_by_acc"].get(s, dc["hyb_base_map"].get(s, 0.0))

                    cap_n = int(row["capacity"])
                    unseeded = [
                        s for s in waiting
                        if (s not in g_d.account_index or float(ppr_d[g_d.account_index[s]]) < fixed_taus["strict"])
                        and comm_map.get(s, -1) not in seeded_comms
                        and _base_sc(s) >= 0.50
                    ]
                    unseeded.sort(key=lambda s: (-round(_base_sc(s), 6), -scam_cnt.get(s, 0), flagged_day[s], s))
                    picked_ordered: list[str] = []
                    used_comms: set[int] = set()
                    for s in unseeded:
                        cid = comm_map.get(s, -1)
                        if cid != -1 and cid in used_comms:
                            continue
                        picked_ordered.append(s)
                        if cid != -1:
                            used_comms.add(cid)
                        if len(picked_ordered) >= cap_n:
                            break
                    if len(picked_ordered) < cap_n:
                        picked_set = set(picked_ordered)
                        rest = [s for s in waiting if s not in picked_set]
                        rest.sort(key=lambda s: (-round(_base_sc(s), 6), -scam_cnt.get(s, 0), flagged_day[s], s))
                        picked_ordered.extend(rest[:cap_n - len(picked_ordered)])
                    waiting = picked_ordered

                if strat not in ("queue_g4_louvain_wl", "queue_hybrid_ring_first"):
                    waiting.sort(key=lambda s: (-round(sc_map.get(s, 0.0), 6), -scam_cnt.get(s, 0), flagged_day[s], s))

            for sid in waiting[:int(row["capacity"])]:
                n_pr = prior_rev.get(sid, 0)
                lbl, corr = _staff_outcome(
                    acc_by_id[sid], d, preset, seed, n_pr,
                    observed_correct_override=obs_override.get((sid, n_pr)),
                )
                prior_rev[sid] = n_pr + 1
                status[sid] = "red" if lbl == "da_xac_nhan" else "cleared"
                events.append({
                    "so_tk": sid, "label": lbl, "by": "nhan_vien",
                    "day": d, "flagged_day": flagged_day[sid], "gt_staff_correct": corr,
                })
                rev_d56_90_total += 1
                is_sc = bool(acc_by_id[sid].get("gt_is_scam", 0))
                if is_sc:
                    rev_d56_90_true_scam += 1
                if lbl == "da_xac_nhan" and not corr:
                    rev_d56_90_wrong_red += 1
                if d <= val_end and lbl == "da_xac_nhan" and is_sc and acc_by_id[sid].get("gt_ring_id"):
                    rings_red_d70.add(acc_by_id[sid]["gt_ring_id"])

        ev_res = _evaluate_sessions_under_events(
            accounts, reports, events, pub_set,
            train_end=train_end, val_end=val_end, ppr_cfg=cfg, fixed_ppr_taus=fixed_taus,
            day_graphs_cache=shared_day_graphs,
        )
        queue_results[strat] = {
            "staff_reviews_d56_90": rev_d56_90_total,
            "staff_scam_precision": round(rev_d56_90_true_scam / max(rev_d56_90_total, 1), 4),
            "staff_wrong_red_d56_90": rev_d56_90_wrong_red,
            "distinct_scam_rings_red_by_d70": len(rings_red_d70),
            "entry_scam_warn": ev_res["policies"]["flow_no_m4"]["scam_warn_all"],
            "entry_scam_red": ev_res["policies"]["flow_no_m4_red_only"]["scam_warn_all"],
            "entry_ord_warn": ev_res["policies"]["flow_no_m4"]["ord_warn"],
            "onestep60_scam_warn": ev_res["policies"]["flow_onestep_cap60"]["scam_warn_all"],
            "onestep60_scam_unseen": ev_res["policies"]["flow_onestep_cap60"]["scam_warn_unseen"],
            "onestep60_ord_warn": ev_res["policies"]["flow_onestep_cap60"]["ord_warn"],
            "ppr_strict_scam_warn": ev_res["policies"]["flow_ppr_strict"]["scam_warn_all"],
            "ppr_strict_scam_unseen": ev_res["policies"]["flow_ppr_strict"]["scam_warn_unseen"],
            "ppr_strict_ord_warn": ev_res["policies"]["flow_ppr_strict"]["ord_warn"],
        }

    return {"customer_facing": customer_eval, "staff_queue_replay": queue_results}
