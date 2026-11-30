"""E7 Leakage-Free Temporal & Held-Out Ring Evaluation Harness.

Usage:
    python -m e7.eval --preset base --seeds 20261127 20261128 20261129
    python -m e7.eval --sweep --seeds 20261127 20261128 20261129
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_curve

from core.scenarios import load as load_scenarios
from e7.gen_graph import PRESETS, GenPreset, generate_dataset, load_dataset
from e7.graph_engine import GraphRiskConfig, build_bipartite_graph
from e7.models import (
    ClusterArmOutput,
    NodeArmOutput,
    run_g0a_lookup,
    run_g0b_union_find,
    run_g0c_neighbor_count,
    run_g1a_weighted_lp,
    run_g1b_ppr,
    run_g2a_label_spreading,
    run_g2b_linbp,
    run_g3_hybrid_arms,
    run_g4_cluster_classification,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments/E7"


def _precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Tie-averaged exact expected Precision@K (prevents list-order bias when scores tie at 0.0)."""
    n = len(y_true)
    if n == 0:
        return 0.0
    k_eff = min(k, n)
    uniq_desc = np.unique(scores)[::-1]
    taken = 0
    expected_tp = 0.0
    for val in uniq_desc:
        mask = (scores == val)
        cnt = int(np.sum(mask))
        pos_in_tie = float(np.sum(y_true[mask]))
        if taken + cnt <= k_eff:
            expected_tp += pos_in_tie
            taken += cnt
        else:
            rem = k_eff - taken
            expected_tp += rem * (pos_in_tie / cnt)
            taken = k_eff
            break
    return float(expected_tp / k_eff)


def _recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Exact max TPR on the ROC curve where FPR <= max_fpr."""
    if len(y_true) == 0 or np.sum(y_true == 1) == 0 or np.sum(y_true == 0) == 0:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = fpr <= max_fpr + 1e-12
    return float(np.max(tpr[valid])) if np.any(valid) else 0.0


def _evaluate_node_arm(
    arm: NodeArmOutput,
    test_ids: list[str],
    gt_by_acc: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    y_true = np.array([int(gt_by_acc[s]["gt_is_scam"]) for s in test_ids], dtype=int)
    scores = np.array([arm.test_scores[s] for s in test_ids], dtype=np.float64)
    pred = scores >= arm.threshold

    pr_auc = float(average_precision_score(y_true, scores)) if 0 < np.sum(y_true) < len(y_true) else 0.0
    p20 = _precision_at_k(y_true, scores, 20)
    p50 = _precision_at_k(y_true, scores, 50)
    r_fpr1 = _recall_at_fpr(y_true, scores, 0.01)

    neg_mask = (y_true == 0)
    fpr_all = float(np.mean(pred[neg_mask])) if np.sum(neg_mask) else 0.0

    shop_mask = np.array([gt_by_acc[s]["gt_role"] == "normal_merchant" for s in test_ids], dtype=bool)
    shop_fpr = float(np.mean(pred[shop_mask])) if np.sum(shop_mask) else 0.0

    seen_scam = np.array([
        gt_by_acc[s]["gt_is_scam"] == 1 and not gt_by_acc[s].get("gt_is_heldout_ring", 0)
        for s in test_ids
    ], dtype=bool)
    unseen_scam = np.array([
        gt_by_acc[s]["gt_is_scam"] == 1 and bool(gt_by_acc[s].get("gt_is_heldout_ring", 0))
        for s in test_ids
    ], dtype=bool)
    seen_rec = float(np.mean(pred[seen_scam])) if np.sum(seen_scam) else 0.0
    unseen_rec = float(np.mean(pred[unseen_scam])) if np.sum(unseen_scam) else 0.0

    abstain = np.array([arm.abstain_mask_test.get(s, False) for s in test_ids], dtype=bool)
    abstain_rate = float(np.mean(abstain))
    covered_pred = pred & (~abstain)
    sel_prec = float(np.sum(covered_pred & (y_true == 1)) / max(int(np.sum(covered_pred)), 1)) if np.sum(covered_pred) else 0.0

    return {
        "arm": arm.name,
        "pr_auc": round(pr_auc, 4),
        "p_at_20": round(p20, 4),
        "p_at_50": round(p50, 4),
        "recall_at_fpr1": round(r_fpr1, 4),
        "fpr_all": round(fpr_all, 4),
        "honest_shop_fpr": round(shop_fpr, 4),
        "seen_ring_recall": round(seen_rec, 4),
        "unseen_ring_recall": round(unseen_rec, 4),
        "abstain_rate": round(abstain_rate, 4),
        "selective_precision": round(sel_prec, 4),
        "fit_ms": arm.fit_ms,
        "infer_ms": arm.infer_ms,
        "params": arm.best_params,
    }


def _evaluate_cluster_arm(arm: ClusterArmOutput) -> dict[str, Any]:
    cls = arm.test_clusters
    if not cls:
        return {"arm": arm.name, "n_test_clusters": 0}
    y_true = np.array([c["gt_is_scam_cluster"] for c in cls], dtype=int)
    scores = arm.test_scores
    pred = scores >= arm.threshold

    pr_auc = float(average_precision_score(y_true, scores)) if 0 < np.sum(y_true) < len(y_true) else 0.0
    p10 = _precision_at_k(y_true, scores, 10)
    p20 = _precision_at_k(y_true, scores, 20)
    f1 = float(f1_score(y_true, pred, zero_division=0))

    benign_mask = (y_true == 0)
    benign_fpr = float(np.mean(pred[benign_mask])) if np.sum(benign_mask) else 0.0

    unseen_mask = np.array([c["gt_is_unseen_scam_ring"] == 1 for c in cls], dtype=bool)
    unseen_rec = float(np.mean(pred[unseen_mask])) if np.sum(unseen_mask) else 0.0

    return {
        "arm": arm.name,
        "n_test_clusters": len(cls),
        "n_scam_clusters": int(np.sum(y_true)),
        "cluster_pr_auc": round(pr_auc, 4),
        "cluster_p_at_10": round(p10, 4),
        "cluster_p_at_20": round(p20, 4),
        "cluster_f1": round(f1, 4),
        "unseen_ring_cluster_recall": round(unseen_rec, 4),
        "benign_cluster_fpr": round(benign_fpr, 4),
        "mean_purity": round(float(np.mean([c["gt_purity"] for c in cls])), 4),
        "max_cluster_size": max(len(c["accounts"]) for c in cls),
        "fit_ms": arm.fit_ms,
        "infer_ms": arm.infer_ms,
        "params": arm.best_params,
    }


def _latest_labels_by_day(events: list[dict[str, Any]], max_day: float) -> dict[str, dict[str, Any]]:
    """Return each account's latest label event up to `max_day` (staff end-of-day overrides same-day auto yellow)."""
    cur: dict[str, dict[str, Any]] = {}
    ordered = sorted(
        events,
        key=lambda e: (float(e["day"]), 0 if e.get("by") == "bao_cao_tu_dong" else 1, int(e.get("report_id", 0))),
    )
    for e in ordered:
        if float(e["day"]) <= max_day:
            cur[e["so_tk"]] = e
    return cur


def run_dataset(
    data: dict[str, Any],
    *,
    label: str | None = None,
    run_flow: bool = False,
) -> dict[str, Any]:
    """Run all node-level (G0..G3), cluster-level (G4), and optional v2 flow/queue arms on one dataset."""
    scen_map, _ = load_scenarios()
    scenario_ids = sorted(scen_map.keys())
    scam_sids = {k for k, v in scen_map.items() if v.nhom == "lua_dao"}

    preset_dict = data["preset"]
    preset_name = label or str(preset_dict.get("name", "dataset"))
    seed = int(data.get("seed", 0))
    schema_version = str(data.get("schema_version", "e7-synth-v1"))

    accounts, reports, label_events = data["accounts"], data["reports"], data["label_events"]
    public_entities = data.get("public_entities") or None
    gt_by_acc = {a["so_tk"]: a for a in accounts}

    tr_end = float(preset_dict.get("train_end_day", 55))
    va_end = float(preset_dict.get("val_end_day", 70))
    te_end = float(preset_dict.get("horizon_days", 90))

    first_rep_day: dict[str, float] = {}
    for r in reports:
        sid, d = r["so_tk"], float(r["day"])
        if sid not in first_rep_day or d < first_rep_day[sid]:
            first_rep_day[sid] = d

    d55_latest = _latest_labels_by_day(label_events, tr_end)
    d70_latest = _latest_labels_by_day(label_events, va_end)
    d90_latest = _latest_labels_by_day(label_events, te_end)

    train_pos_seeds = {s for s, e in d55_latest.items() if e["label"] == "da_xac_nhan"}
    train_neg_seeds = {s for s, e in d55_latest.items() if e["label"] == "verified_normal"}
    train_pending_yellow = {s for s, e in d55_latest.items() if e["label"] == "dang_bi_bao_cao"}

    val_pos_seeds = {s for s, e in d70_latest.items() if e["label"] == "da_xac_nhan"}
    val_new_pos_seeds = val_pos_seeds - train_pos_seeds
    val_weak_ids = {s for s, e in d70_latest.items() if e["label"] == "dang_bi_bao_cao"}
    test_weak_ids = {s for s, e in d90_latest.items() if e["label"] == "dang_bi_bao_cao"}

    train_ids, val_ids, test_ids = [], [], []
    for a in accounts:
        sid = a["so_tk"]
        if sid not in first_rep_day:
            continue
        hday = a.get("gt_hijack_day", a.get("hijack_day"))
        eff_day = float(hday) if (a.get("gt_role") == "hijacked_account" and hday is not None) else first_rep_day[sid]
        if eff_day <= tr_end:
            train_ids.append(sid)
        elif eff_day <= va_end:
            val_ids.append(sid)
        else:
            test_ids.append(sid)

    val_ids = [s for s in val_ids if s not in train_pos_seeds and s not in train_neg_seeds]
    test_ids = [s for s in test_ids if s not in train_pos_seeds and s not in train_neg_seeds]

    # Strictly zero-gt_* validation tuning whenever D56..70 staff reviews exist (all e7-synth-v2 datasets!)
    # Exclude observable pending-yellow accounts (`val_weak_ids`) from validation negatives so unreviewed
    # backlog scams do not distort threshold/FPR calibration (uses label_events.jsonl ONLY, zero gt_*).
    if val_new_pos_seeds:
        reported_by_val = sorted(s for s, d in first_rep_day.items() if d <= va_end)
        val_pending = val_weak_ids - val_pos_seeds
        val_tune_ids = [
            s for s in reported_by_val
            if s not in train_pos_seeds and s not in train_neg_seeds and s not in val_pending
        ]
        y_val_tune = np.array([1 if s in val_new_pos_seeds else 0 for s in val_tune_ids], dtype=int)
        val_label_source = "staff_labels_d56_70_no_gt"
        g4_val_pos: set[str] | None = val_pos_seeds
    else:
        val_tune_ids = val_ids
        y_val_tune = np.array([int(gt_by_acc[s]["gt_is_scam"]) for s in val_tune_ids], dtype=int)
        val_label_source = "v1_gt_fallback"
        g4_val_pos = None

    y_val_gt = np.array([int(gt_by_acc[s]["gt_is_scam"]) for s in val_ids], dtype=int)

    # Naive G0 baselines intentionally run WITHOUT public_entities filtering
    va_g0 = build_bipartite_graph(accounts, reports, cutoff_ts=va_end, config=GraphRiskConfig())
    te_g0 = build_bipartite_graph(accounts, reports, cutoff_ts=te_end, config=GraphRiskConfig())
    te_g_pub = build_bipartite_graph(
        accounts, reports, cutoff_ts=te_end,
        config=GraphRiskConfig(hub_degree_cap=45 if public_entities else 20),
        public_entities=public_entities,
    )

    node_arms: list[NodeArmOutput] = [
        run_g0a_lookup(val_tune_ids, test_ids, train_pos_seeds),
        run_g0b_union_find(va_g0, te_g0, val_tune_ids, test_ids, train_pos_seeds),
        run_g0c_neighbor_count(va_g0, te_g0, val_tune_ids, test_ids, y_val_tune, train_pos_seeds),
        run_g1a_weighted_lp(
            accounts, reports, va_end, te_end, val_tune_ids, test_ids, y_val_tune,
            train_pos_seeds, train_neg_seeds, public_entities=public_entities,
        ),
        run_g1b_ppr(
            accounts, reports, va_end, te_end, val_tune_ids, test_ids, y_val_tune,
            train_pos_seeds, train_neg_seeds=train_neg_seeds, public_entities=public_entities,
        ),
        run_g2a_label_spreading(
            accounts, reports, va_end, te_end, val_tune_ids, test_ids, y_val_tune,
            train_pos_seeds, train_neg_seeds, val_weak_ids, test_weak_ids,
            public_entities=public_entities,
        ),
        run_g2b_linbp(
            accounts, reports, va_end, te_end, val_tune_ids, test_ids, y_val_tune,
            train_pos_seeds, train_neg_seeds, val_weak_ids, test_weak_ids,
            public_entities=public_entities,
        ),
    ]
    arm_tab, arm_hyb = run_g3_hybrid_arms(
        accounts, reports, scenario_ids, tr_end, va_end, te_end,
        train_ids, val_tune_ids, test_ids, y_val_tune, train_pos_seeds, train_neg_seeds,
        scam_sids=scam_sids, public_entities=public_entities, train_pending_yellow=train_pending_yellow,
    )
    node_arms.extend([arm_tab, arm_hyb])

    cluster_arms = run_g4_cluster_classification(
        accounts, reports, gt_by_acc, tr_end, va_end, te_end, train_pos_seeds,
        train_neg_seeds=train_neg_seeds, val_pos_seeds=g4_val_pos,
        train_pending_yellow=train_pending_yellow, scam_sids=scam_sids,
        public_entities=public_entities,
    )

    test_scams = [s for s in test_ids if gt_by_acc[s]["gt_is_scam"] == 1]
    test_unseen = [s for s in test_scams if gt_by_acc[s].get("gt_is_heldout_ring", 0)]

    result: dict[str, Any] = {
        "preset": preset_name,
        "schema_version": schema_version,
        "val_label_source": val_label_source,
        "seed": seed,
        "split_counts": {
            "train_reported": len(train_ids),
            "train_pos_seeds": len(train_pos_seeds),
            "train_neg_seeds": len(train_neg_seeds),
            "train_pending_yellow": len(train_pending_yellow),
            "val_accounts": len(val_ids),
            "val_scams": int(np.sum(y_val_gt)),
            "val_new_staff_red": len(val_new_pos_seeds),
            "test_accounts": len(test_ids),
            "test_scams": len(test_scams),
            "test_seen_ring_scams": len(test_scams) - len(test_unseen),
            "test_unseen_ring_scams": len(test_unseen),
            "filtered_hubs_at_test": len(te_g_pub.filtered_hubs),
        },
        "node_metrics": [_evaluate_node_arm(a, test_ids, gt_by_acc) for a in node_arms],
        "cluster_metrics": [_evaluate_cluster_arm(c) for c in cluster_arms],
    }

    if run_flow and data.get("staff_calendar"):
        from e7.flow_eval import run_flow_evaluation
        result["flow_metrics"] = run_flow_evaluation(data)

    return result


def run_single_seed(preset: GenPreset, seed: int) -> dict[str, Any]:
    """Run all node-level (G0..G3) and subgraph-level (G4) arms on one generated v1 dataset."""
    data = generate_dataset(preset, seed=seed)
    return run_dataset(data, label=preset.name, run_flow=False)


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(key: str, fields: list[str]) -> list[dict[str, Any]]:
        by_arm: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for r in runs:
            for row in r[key]:
                name = row["arm"]
                if name not in by_arm:
                    by_arm[name] = []
                    order.append(name)
                by_arm[name].append(row)
        out = []
        for name in order:
            rows = by_arm[name]
            rec: dict[str, Any] = {"arm": name, "n_seeds": len(rows)}
            for mf in fields:
                vals = [float(x[mf]) for x in rows if mf in x]
                rec[mf] = round(float(np.mean(vals)), 4) if vals else 0.0
                rec[f"{mf}_std"] = round(float(np.std(vals)), 4) if len(vals) > 1 else 0.0
            out.append(rec)
        return out

    node_fields = [
        "pr_auc", "p_at_20", "p_at_50", "recall_at_fpr1", "fpr_all", "honest_shop_fpr",
        "seen_ring_recall", "unseen_ring_recall", "abstain_rate", "selective_precision", "infer_ms",
    ]
    cluster_fields = [
        "cluster_pr_auc", "cluster_p_at_10", "cluster_p_at_20", "cluster_f1",
        "unseen_ring_cluster_recall", "benign_cluster_fpr", "mean_purity", "max_cluster_size", "infer_ms",
    ]
    out = {
        "preset": runs[0]["preset"],
        "schema_version": runs[0].get("schema_version", "e7-synth-v1"),
        "val_label_source": runs[0].get("val_label_source", "v1_gt_fallback"),
        "seeds": [r["seed"] for r in runs],
        "split_counts_mean": {
            k: round(float(np.mean([r["split_counts"][k] for r in runs])), 1)
            for k in runs[0]["split_counts"]
        },
        "node_summary": _agg("node_metrics", node_fields),
        "cluster_summary": _agg("cluster_metrics", cluster_fields),
    }
    if runs[0].get("flow_metrics"):
        out["flow_metrics"] = runs[0]["flow_metrics"]
    return out


def _discover_disk_scenarios(data_dir: Path) -> list[tuple[str, Path]]:
    """Discover scenario directories under `data_dir` (putting `base` first and `holdout_*` last)."""
    if (data_dir / "graph_manifest.json").exists():
        return [(data_dir.name, data_dir)]
    dirs = [p for p in data_dir.iterdir() if p.is_dir() and (p / "graph_manifest.json").exists()]
    def _sort_key(p: Path) -> tuple[int, str]:
        name = p.name
        if name == "base":
            return (0, name)
        if name.startswith("holdout"):
            return (2, name)
        return (1, name)
    dirs.sort(key=_sort_key)
    return [(p.name, p) for p in dirs]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E7 benchmark (Node + Cluster + Flow/Queue Replay).")
    ap.add_argument("--preset", default="base", choices=sorted(PRESETS.keys()))
    ap.add_argument("--sweep", action="store_true", help="Run base + S1..S6 + base_2class comparison (v1 generator).")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Evaluate saved disk dataset(s) (e.g. `data/E7_ver2` or `data/E7_ver2/base`).")
    ap.add_argument("--only", nargs="+", default=None,
                    help="Optional scenario subfolder names to filter when using `--data-dir`.")
    ap.add_argument("--no-flow", action="store_true", help="Skip customer-session & staff-queue replay on v2.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261127, 20261128, 20261129])
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    all_results: dict[str, Any] = {}
    if args.data_dir is not None:
        scenarios = _discover_disk_scenarios(args.data_dir)
        if args.only:
            want = set(args.only)
            scenarios = [(name, p) for name, p in scenarios if name in want]
        for label, sdir in scenarios:
            data = load_dataset(sdir)
            run = run_dataset(data, label=label, run_flow=not args.no_flow)
            agg = aggregate_runs([run])
            all_results[label] = {"aggregate": agg, "runs": [run]}

            print(f"\n=== {label} (schema={run['schema_version']}, seed={run['seed']}, val={run['val_label_source']}) ===")
            print("Split:", agg["split_counts_mean"])
            for row in agg["node_summary"]:
                print(
                    f"  [NODE]    {row['arm']:20s} PR-AUC={row['pr_auc']:.3f} P@20={row['p_at_20']:.3f} "
                    f"P@50={row['p_at_50']:.3f} ShopFPR={row['honest_shop_fpr']:.3f} "
                    f"Seen={row['seen_ring_recall']:.3f} Unseen={row['unseen_ring_recall']:.3f} ({row['infer_ms']:.1f}ms)"
                )
            for row in agg["cluster_summary"]:
                print(
                    f"  [CLUSTER] {row['arm']:20s} PR-AUC={row['cluster_pr_auc']:.3f} P@10={row['cluster_p_at_10']:.3f} "
                    f"F1={row['cluster_f1']:.3f} Unseen={row['unseen_ring_cluster_recall']:.3f} "
                    f"BenFPR={row['benign_cluster_fpr']:.3f} Purity={row['mean_purity']:.3f} MaxSz={row['max_cluster_size']:.0f}"
                )
            fm = run.get("flow_metrics")
            if fm:
                print("  [FLOW-CUSTOMER] (D71-90 sessions, taus:", fm["customer_facing"]["ppr_taus"], ")")
                for pname, pm in fm["customer_facing"]["policies"].items():
                    print(
                        f"    {pname:22s} ScamAll={100*pm['scam_warn_all']:5.1f}% "
                        f"Seen={100*pm['scam_warn_seen']:5.1f}% Unseen={100*pm['scam_warn_unseen']:5.1f}% "
                        f"OrdWarn={100*pm['ord_warn']:5.2f}% ({pm['n_ord_warned']})"
                    )
                if fm.get("staff_queue_replay"):
                    print("  [FLOW-QUEUE-REPLAY] (D56-90 staff order -> D71-90 sessions)")
                    for qname, qm in fm["staff_queue_replay"].items():
                        print(
                            f"    {qname:22s} StaffPrec={100*qm['staff_scam_precision']:5.1f}% "
                            f"RingsRedD70={qm['distinct_scam_rings_red_by_d70']:2d} "
                            f"EntryRed={100*qm['entry_scam_red']:5.1f}% EntryWarn={100*qm['entry_scam_warn']:5.1f}% "
                            f"1Step={100*qm['onestep60_scam_warn']:5.1f}%/{100*qm['onestep60_ord_warn']:4.1f}% "
                            f"PPR={100*qm['ppr_strict_scam_warn']:5.1f}%/{100*qm['ppr_strict_ord_warn']:4.1f}%"
                        )
    else:
        jobs: list[tuple[str, GenPreset]] = []
        if args.sweep:
            for pname, p in PRESETS.items():
                jobs.append((pname, p))
            jobs.append((
                "base_2class_10pct_neg",
                GenPreset(**{**asdict(PRESETS["base"]), "name": "base_2class_10pct_neg", "verified_normal_frac": 0.10}),
            ))
        else:
            jobs.append((args.preset, PRESETS[args.preset]))

        for label, preset in jobs:
            runs = [run_single_seed(preset, s) for s in args.seeds]
            agg = aggregate_runs(runs)
            all_results[label] = {"aggregate": agg, "runs": runs}

            print(f"\n=== {label} (seeds={args.seeds}) ===")
            print("Split:", agg["split_counts_mean"])
            for row in agg["node_summary"]:
                print(
                    f"  [NODE]    {row['arm']:20s} PR-AUC={row['pr_auc']:.3f} P@20={row['p_at_20']:.3f} "
                    f"P@50={row['p_at_50']:.3f} ShopFPR={row['honest_shop_fpr']:.3f} "
                    f"Seen={row['seen_ring_recall']:.3f} Unseen={row['unseen_ring_recall']:.3f} ({row['infer_ms']:.1f}ms)"
                )
            for row in agg["cluster_summary"]:
                print(
                    f"  [CLUSTER] {row['arm']:20s} PR-AUC={row['cluster_pr_auc']:.3f} P@10={row['cluster_p_at_10']:.3f} "
                    f"F1={row['cluster_f1']:.3f} Unseen={row['unseen_ring_cluster_recall']:.3f} "
                    f"BenFPR={row['benign_cluster_fpr']:.3f} Purity={row['mean_purity']:.3f} MaxSz={row['max_cluster_size']:.0f}"
                )

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "results.json"
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    from e7.report import write_report
    rep_path = write_report(all_results, args.out / "report.md")
    print(f"\nSaved {out_json} and {rep_path}")


if __name__ == "__main__":
    main()
