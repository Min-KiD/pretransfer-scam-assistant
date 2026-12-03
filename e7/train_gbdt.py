"""Offline training & anti-leakage evaluation of the single GBDT risk scorer (`e7/artifacts/graph_gbdt.joblib`).

Addresses all three historical failure modes documented in docs/decisions.md:
1. "Report swallows Graph" (`ppr_gamma = 0` in E7):
   - Builds event-time snapshots (including live-session pre-save snapshots with 0-1 prior reports) + cold-start
     report-dropout augmentation so GBDT relies heavily on the 8 multi-relation Graph features.
   - Enforces `monotonic_cst = MONOTONIC_CST` so stronger red-linked graph signals never decrease predicted risk.
   - Explicitly evaluates Cold-Start (`rep_unique_customers <= 1`) and Chat-Missed (`muc == giong_binh_thuong`) slices,
     comparing Graph-only vs Report-only vs Combined.
2. PU sign inversion:
   - Trains strictly with future-safe staff labels (positive: confirmed red strictly after snapshot day d within
     days 1..55; clean negative: staff-cleared or unflagged accounts outside 1-hop red neighborhood by day 55).
   - Reads no `gt_*` column as a feature, and no label outside the staff events as a training label. It does read
     `gt_ring_id` and `gt_is_scam` to make up the backup accounts (`augment_backup_accounts`): a scam account names
     a peer of its own ring, an ordinary one now and then an ordinary account. The train and test sets thus carry a
     backup-account signal that the generator wrote, not one measured from customers.
3. Weak 1-hop money rule (U3a):
   - Uses directed net-outflow transfer propagation (`ppr_transfer_out`, 1-2 hops) + non-hub co-collector links
     (`ppr_co_collector`) + secondary/backup account links (`ppr_backup`) alongside phones and domains.

Usage:
    python -m e7.train_gbdt [--data-dir data/E7] [--transfers-dir data/E7T] [--out e7/artifacts/graph_gbdt.joblib]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from e7.gen_graph import PRESETS, ROOT, generate_dataset, load_dataset, save_dataset
from e7.gen_transfers import generate_transfers, write_transfers
from e7.multigraph import (
    FEATURE_NAMES,
    MONOTONIC_CST,
    MultiGraphConfig,
    MultiRelationGraph,
)
from e7.one_step import PublicFilter

DEFAULT_DATA_DIR = ROOT / "data" / "E7"
DEFAULT_TRANSFERS_DIR = ROOT / "data" / "E7T"
DEFAULT_OUT = Path(__file__).resolve().parent / "artifacts" / "graph_gbdt.joblib"
TRAIN_PRESETS = ("base", "s2_high_heterophily")
EVAL_PRESETS = ("base", "s2_high_heterophily", "holdout_mixed")


def ensure_datasets(data_dir: Path, transfers_dir: Path, presets: tuple[str, ...] = EVAL_PRESETS) -> None:
    """Generate deterministic `e7-synth-v2` graph and transfer datasets if missing or stale (v1)."""
    for name in presets:
        gdir = data_dir / name
        manifest_path = gdir / "graph_manifest.json"
        needs_graph = True
        if manifest_path.exists():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                needs_graph = m.get("schema_version") != "e7-synth-v2"
            except Exception:
                needs_graph = True
        if needs_graph:
            preset = PRESETS[name]
            ds = generate_dataset(preset)
            save_dataset(ds, gdir)
        tfile = transfers_dir / name / "transfers.jsonl"
        needs_transfers = needs_graph or (not tfile.exists()) or (
            manifest_path.exists() and tfile.stat().st_mtime < manifest_path.stat().st_mtime
        )
        if needs_transfers:
            data = load_dataset(gdir)
            write_transfers(tfile, generate_transfers(data))


def augment_backup_accounts(
    accounts: list[dict[str, Any]],
    reports: list[dict[str, Any]],
    *,
    seed: int = 20261202,
    scam_ring_backup_prob: float = 0.28,
    benign_noise_prob: float = 0.03,
) -> list[dict[str, Any]]:
    """Deterministically attach realistic `tk_phu` (backup/secondary account mentions) to synthetic reports.

    - Scam ring accounts switching backup accounts mention 1-2 active accounts of the same ring with prob ~0.28.
    - Ordinary accounts occasionally mention an ordinary counterparty account (prob ~0.03) so the model learns
      that merely having a `tk_phu` is NOT risky unless it connects toward a confirmed red region.
    """
    rng = random.Random(seed)
    acc_by_id = {a["so_tk"]: a for a in accounts}
    rings: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ordinary: list[dict[str, Any]] = []
    for a in accounts:
        rid = a.get("gt_ring_id")
        if rid and a.get("gt_is_scam"):
            rings[str(rid)].append(a)
        elif not a.get("gt_is_scam"):
            ordinary.append(a)

    out: list[dict[str, Any]] = []
    for r in reports:
        row = dict(r)
        so_tk = row["so_tk"]
        day = int(row.get("day", 1))
        meta = acc_by_id.get(so_tk, {})
        backups: list[str] = []
        rid = meta.get("gt_ring_id")
        if rid and meta.get("gt_is_scam") and rng.random() < scam_ring_backup_prob:
            peers = [
                a["so_tk"]
                for a in rings[str(rid)]
                if a["so_tk"] != so_tk and int(a.get("created_day", 1)) <= day
            ]
            if peers:
                k = 2 if (len(peers) >= 2 and rng.random() < 0.25) else 1
                backups = sorted(rng.sample(peers, k))
        elif not meta.get("gt_is_scam") and ordinary and rng.random() < benign_noise_prob:
            cand = rng.choice(ordinary)
            if cand["so_tk"] != so_tk and int(cand.get("created_day", 1)) <= day:
                backups = [cand["so_tk"]]
        row["tk_phu"] = backups
        out.append(row)
    return out


def _load_transfers(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class _ZeroScorer:
    """Dummy scorer so `score_live_session` can extract exact 12-feature vectors during offline snapshot building."""

    model_version = "feature-only"

    class _Out:
        risk_score = 0.0
        contributions: dict[str, float] = {}
        model_version = "feature-only"

    def score_one(self, features: dict[str, float], *, with_contributions: bool = False):
        return self._Out()


def build_temporal_snapshots(
    preset_name: str,
    data_dir: Path,
    transfers_dir: Path,
    *,
    train_end_day: int = 55,
    val_end_day: int = 70,
    horizon_days: int = 90,
    observe: Callable[[MultiRelationGraph, dict[str, Any], float], dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Chronologically replay days 1..90 with zero future leakage, producing event-time 12-feature snapshots
    for Train (days 1..55), Validation (days 56..70), and Test (days 71..90). `observe(graph, report, now)`, when
    given, is called for each live session at the graph state it is scored in; its dict is stored under `observed`."""
    ds = load_dataset(data_dir / preset_name)
    accounts = ds["accounts"]
    reports = augment_backup_accounts(accounts, ds["reports"], seed=20261202 + sum(ord(c) for c in preset_name))
    events = ds["label_events"]
    public_raw = ds["public_entities"]
    public = PublicFilter([(e["type"] if e["type"] != "link" else "domain", e["value"]) for e in public_raw])
    transfers = _load_transfers(transfers_dir / preset_name / "transfers.jsonl")

    acc_by_id = {a["so_tk"]: a for a in accounts}
    # Index events, reports, transfers by integer day (1..90)
    events_by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
    staff_red_day: dict[str, int] = {}
    staff_cleared_day: dict[str, int] = {}
    latest_d70: dict[str, str] = {}
    for ev in sorted(events, key=lambda e: int(e["day"])):
        d = int(ev["day"])
        events_by_day[d].append(ev)
        if d <= val_end_day:
            latest_d70[ev["so_tk"]] = ev["label"]
        if ev.get("by") == "nhan_vien":
            tk = ev["so_tk"]
            if ev["label"] == "da_xac_nhan":
                staff_red_day[tk] = min(staff_red_day.get(tk, d), d)
            elif ev["label"] == "verified_normal":
                staff_cleared_day[tk] = d

    reports_by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in reports:
        reports_by_day[int(r["day"])].append(r)

    transfers_by_day: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for x in transfers:
        transfers_by_day[int(x["day"])].append(x)

    cfg = MultiGraphConfig(day_seconds=1.0)  # E7 simulation clock is in days
    mg = MultiRelationGraph(public, config=cfg)
    for a in accounts:
        mg.set_account_label(a["so_tk"], "moi", "seed", cap_nhat=float(a.get("created_day", 1)))

    dummy_scorer = _ZeroScorer()
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Periodically refresh cached multi-relation PPR features on active nodes so live-session 2-hop lookups match runtime
    def _refresh_active_cache(now_day: float) -> None:
        if not mg.red_accounts:
            return
        # BFS 2 hops from all red seeds gives every account with non-zero propagation score (expand_backward=False
        # since all red seeds are already inside `affected`!)
        affected = mg.affected_neighborhood(mg.red_accounts, now_day, max_hops=2, max_nodes=3000)
        if not affected:
            return
        feats_map, _ = mg.compute_subgraph_features_and_evidence(
            affected, now_day, with_evidence=False, expand_backward=False
        )
        for tk, f in feats_map.items():
            mg.node_scores[tk] = {"features": f, "risk_score": 0.0}

    for day in range(1, horizon_days + 1):
        # 1) Apply staff labels decided strictly before `day` (day - 1)
        if day > 1:
            for ev in events_by_day.get(day - 1, ()):
                if ev.get("by") != "nhan_vien":
                    continue
                tk = ev["so_tk"]
                if ev["label"] == "da_xac_nhan":
                    mg.set_account_label(tk, "da_xac_nhan", "nhan_vien", cap_nhat=float(day - 1))
                elif ev["label"] == "verified_normal":
                    mg.set_account_label(tk, "moi", "nhan_vien_go", cap_nhat=float(day - 1))

            # Ingest day - 1 transfers and reports
            for x in transfers_by_day.get(day - 1, ()):
                t_abs = float(x["day"] - 1) + float(x["t"])
                mg.add_transfer(x["from"], x["to"], x["amount"], t_abs)
            for r in reports_by_day.get(day - 1, ()):
                r_row = {
                    "id": r.get("report_id") or r.get("id"),
                    "session_id": r.get("report_id") or r.get("id"),
                    "so_tk": r["so_tk"],
                    "muc": r.get("chat_verdict") or r.get("muc", "chua_du_can_cu"),
                    "kich_ban": r.get("chat_scenario") or r.get("kich_ban"),
                    "nut": r.get("customer_action") or r.get("nut"),
                    "khach": r.get("reporter_id") or r.get("khach"),
                    "sdt": r.get("phones") or r.get("sdt") or [],
                    "link": r.get("domains") or r.get("link") or [],
                    "tk_phu": r.get("tk_phu") or [],
                    "tao_luc": float(r["day"] - 1) + float(r.get("tao_luc", 0.5)),
                }
                mg.add_report(r_row)

            # Refresh cached propagation for red neighborhood
            _refresh_active_cache(float(day - 1))

        # 2) Score today's incoming sessions BEFORE today's reports are saved (exact live-session behavior!)
        split_name = "train" if day <= train_end_day else ("val" if day <= val_end_day else "test")
        for r in reports_by_day.get(day, ()):
            so_tk = r["so_tk"]
            if so_tk in mg.red_accounts or so_tk in mg.cleared_accounts:
                continue
            now_t = float(day - 1) + float(r.get("tao_luc", 0.5))
            phones = r.get("phones") or r.get("sdt") or []
            domains = r.get("domains") or r.get("link") or []
            backups = r.get("tk_phu") or []
            live = mg.score_live_session(so_tk, phones, domains, backups, now_t, dummy_scorer)
            observed = observe(mg, r, now_t) if observe else None

            meta = acc_by_id.get(so_tk, {})
            # Staff labels of day `d` take effect on day `d + 1`, so `day <= staff_red_day[so_tk]` has zero leakage:
            # `so_tk` is strictly NOT in `mg.red_accounts` when these features are computed!
            confirmed_red_train = (so_tk in staff_red_day) and (day <= staff_red_day[so_tk] <= train_end_day)
            cleared_train = (so_tk in staff_cleared_day) and (staff_cleared_day[so_tk] <= train_end_day)
            confirmed_red_by_val = (so_tk in staff_red_day) and (staff_red_day[so_tk] <= val_end_day)
            flagged_by_val = latest_d70.get(so_tk) in ("da_xac_nhan", "dang_bi_bao_cao")

            splits[split_name].append({
                "preset": preset_name,
                "day": day,
                "so_tk": so_tk,
                "kind": "live_session",
                "features": live.features,
                "chat_verdict": r.get("chat_verdict") or r.get("muc", "chua_du_can_cu"),
                "gt_is_scam": bool(meta.get("gt_is_scam", False)),
                "confirmed_red_train": confirmed_red_train,
                "cleared_train": cleared_train,
                "confirmed_red_by_val": confirmed_red_by_val,
                "flagged_by_val": flagged_by_val,
                "has_red_link": live.has_red_link,
                "observed": observed,
                "direct_red": bool(live.direct_red_clues or live.direct_red_backups),
            })

        # 3) Every 3 days (or on any day with newly ingested reports), snapshot post-report non-red accounts
        #    so the single GBDT trains on BOTH cold-start live sessions AND warm post-report background nodes!
        if day >= 5 and day % 3 == 0 and mg.red_accounts:
            bg_candidates = set(mg.node_scores.keys()) | set(mg.report_rows.keys())
            bg_candidates -= mg.red_accounts
            bg_candidates -= mg.cleared_accounts
            red_adj = [
                a for a in bg_candidates
                if mg.node_scores.get(a, {}).get("features", {}).get("red_1hop_count", 0) > 0
                or mg.node_scores.get(a, {}).get("features", {}).get("red_2hop_count", 0) > 0
                or any(r.get("muc") == "giong_chieu_lua" for r in mg.report_rows.get(a, ()))
            ]
            others = [a for a in bg_candidates if a not in set(red_adj)]
            rng_snap = random.Random(day * 101 + len(preset_name))
            picked = red_adj + rng_snap.sample(others, min(len(others), 250))
            feats_map, _ = mg.compute_subgraph_features_and_evidence(
                picked, float(day), with_evidence=False, expand_backward=False
            )
            for so_tk, f in feats_map.items():
                meta = acc_by_id.get(so_tk, {})
                confirmed_red_train = (so_tk in staff_red_day) and (day <= staff_red_day[so_tk] <= train_end_day)
                cleared_train = (so_tk in staff_cleared_day) and (staff_cleared_day[so_tk] <= train_end_day)
                confirmed_red_by_val = (so_tk in staff_red_day) and (staff_red_day[so_tk] <= val_end_day)
                splits[split_name].append({
                    "preset": preset_name,
                    "day": day,
                    "so_tk": so_tk,
                    "kind": "background_node",
                    "features": f,
                    "chat_verdict": "none",
                    "gt_is_scam": bool(meta.get("gt_is_scam", False)),
                    "confirmed_red_train": confirmed_red_train,
                    "cleared_train": cleared_train,
                    "confirmed_red_by_val": confirmed_red_by_val,
                    "has_red_link": f["red_1hop_count"] >= 1.0,
                })

    # Tag PU-clean negatives on train split:
    # - `confirmed_red_train`: confirmed red by staff by day 55 (positive, y=1)
    # - `cleared_train`: explicitly cleared by staff (clean negative, y=0 — crucial because some cleared accounts
    #   have weak/noisy 1-hop links!)
    # - Unconfirmed accounts with 0 scam reports and either 0 red-1hop OR only weak/diluted noisy links
    #   (below strong direct signal) are included as clean negatives so GBDT learns to separate strong rare links
    #   from diluted/noisy heterophily links without PU sign inversion on true unreviewed ring members!
    red_at_55 = {tk for tk, d in staff_red_day.items() if d <= train_end_day}
    for row in splits["train"]:
        tk = row["so_tk"]
        f = row["features"]
        strong_graph = (
            f["ppr_phone"] >= 0.30
            or f["ppr_domain"] >= 0.30
            or f["ppr_backup"] >= 0.25
            or f["ppr_transfer_out"] >= 0.30
            or f["ppr_co_collector"] >= 0.30
        )
        if row["confirmed_red_train"]:
            row["pu_label"] = 1
        elif row["cleared_train"]:
            row["pu_label"] = 0
            row["sample_weight"] = 3.0
        elif tk not in red_at_55 and f["rep_scam_count"] == 0.0 and not strong_graph:
            row["pu_label"] = 0
            # Give extra weight to weak noisy-neighbor negatives so the model calibrates the decision boundary cleanly
            row["sample_weight"] = 2.0 if (f["red_1hop_count"] > 0 or f["red_2hop_count"] > 0) else 1.0
        else:
            row["pu_label"] = -1  # ambiguous strong-linked unreviewed: excluded from naive negative label!

    return splits


def _rows_to_matrix(rows: list[dict[str, Any]], cols: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    return np.array([[float(r["features"][c]) for c in cols] for r in rows], dtype=np.float64)


def _evaluate_slice(name: str, y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    n = len(y_true)
    pos = int(y_true.sum())
    neg = n - pos
    if pos == 0 or neg == 0:
        return {"slice": name, "n": n, "pos": pos, "neg": neg}
    preds = probs >= threshold
    recall = float((preds & (y_true == 1)).sum() / pos)
    fpr = float((preds & (y_true == 0)).sum() / neg)
    pr_auc = float(average_precision_score(y_true, probs))
    roc_auc = float(roc_auc_score(y_true, probs))
    return {
        "slice": name,
        "n": n,
        "pos": pos,
        "neg": neg,
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "recall_at_thr": round(recall, 4),
        "fpr_at_thr": round(fpr, 4),
    }


def train_and_evaluate(
    data_dir: Path = DEFAULT_DATA_DIR,
    transfers_dir: Path = DEFAULT_TRANSFERS_DIR,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ensure_datasets(data_dir, transfers_dir, EVAL_PRESETS)

    all_splits: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for p in EVAL_PRESETS:
        all_splits[p] = build_temporal_snapshots(p, data_dir, transfers_dir)

    # Assemble the training set from TRAIN_PRESETS (days 1..55 only; labels from staff events; gt_* only in the made-up
    # backup accounts, see the module docstring)
    train_rows = [r for p in TRAIN_PRESETS for r in all_splits[p]["train"] if r.get("pu_label", -1) in (0, 1)]
    pos_rows = [r for r in train_rows if r["pu_label"] == 1]
    neg_rows = [r for r in train_rows if r["pu_label"] == 0]

    # Balance negatives: keep all hard/cleared negatives (sample_weight > 1) + up to 10x random clean negatives
    rng = random.Random(20261202)
    hard_negs = [r for r in neg_rows if float(r.get("sample_weight", 1.0)) > 1.0]
    easy_negs = [r for r in neg_rows if float(r.get("sample_weight", 1.0)) <= 1.0]
    easy_cap = max(len(pos_rows) * 8, 2000)
    neg_sampled = hard_negs + (rng.sample(easy_negs, easy_cap) if len(easy_negs) > easy_cap else easy_negs)

    # Anti-"Report swallows Graph" & Anti-"Phone swallows Transfer/Backup" augmentation:
    # 1) Cold-start augmentation: zero out the 4 report columns on graph-linked positives so brand-new accounts fire.
    # 2) Single-channel augmentation: zero out phone/domain/report on backup-linked or transfer-linked positives so
    #    each individual edge type (especially directed money forwarding `ppr_transfer_out` and `ppr_backup`)
    #    carries genuine standalone predictive power when scammers rotate all phones & links!
    aug_rows: list[dict[str, Any]] = []
    for r in pos_rows:
        f = r["features"]
        has_graph = (
            f["ppr_phone"] > 0.05
            or f["ppr_domain"] > 0.05
            or f["ppr_backup"] > 0.05
            or f["ppr_transfer_out"] > 0.05
            or f["ppr_co_collector"] > 0.05
        )
        if has_graph and f["rep_unique_customers"] > 0:
            cold_f = dict(f)
            cold_f["rep_unique_customers"] = 0.0
            cold_f["rep_scam_count"] = 0.0
            cold_f["rep_scam_ratio"] = 0.0
            cold_f["rep_stop_ratio"] = 0.0
            aug_rows.append({**r, "features": cold_f, "pu_label": 1, "sample_weight": 0.4})

            # Chat-missed prior report augmentation: 1 prior customer report with 0 scam verdicts must never
            # suppress strong confirmed-red graph linkage.
            missed_f = dict(cold_f)
            missed_f["rep_unique_customers"] = 1.0
            aug_rows.append({**r, "features": missed_f, "pu_label": 1, "sample_weight": 0.4})

        if f["ppr_phone"] >= 0.25:
            p_only = {k: 0.0 for k in FEATURE_NAMES}
            p_only["ppr_phone"] = f["ppr_phone"]
            p_only["red_1hop_count"] = max(1.0, f["red_1hop_count"])
            p_only["distinct_clue_types_to_red"] = 1.0
            aug_rows.append({**r, "features": p_only, "pu_label": 1, "sample_weight": 0.35})

        if f["ppr_domain"] >= 0.25:
            d_only = {k: 0.0 for k in FEATURE_NAMES}
            d_only["ppr_domain"] = f["ppr_domain"]
            d_only["red_1hop_count"] = max(1.0, f["red_1hop_count"])
            d_only["distinct_clue_types_to_red"] = 1.0
            aug_rows.append({**r, "features": d_only, "pu_label": 1, "sample_weight": 0.5})

        if f["ppr_backup"] >= 0.20:
            b_only = {k: 0.0 for k in FEATURE_NAMES}
            b_only["ppr_backup"] = f["ppr_backup"]
            b_only["red_1hop_count"] = max(1.0, f["red_1hop_count"])
            b_only["distinct_clue_types_to_red"] = 1.0
            aug_rows.append({**r, "features": b_only, "pu_label": 1, "sample_weight": 0.6})

        if f["ppr_transfer_out"] >= 0.20:
            t_only = {k: 0.0 for k in FEATURE_NAMES}
            t_only["ppr_transfer_out"] = f["ppr_transfer_out"]
            t_only["red_1hop_count"] = max(1.0, f["red_1hop_count"])
            t_only["distinct_clue_types_to_red"] = 1.0
            aug_rows.append({**r, "features": t_only, "pu_label": 1, "sample_weight": 0.6})

        if f["ppr_co_collector"] >= 0.20:
            c_only = {k: 0.0 for k in FEATURE_NAMES}
            c_only["ppr_co_collector"] = f["ppr_co_collector"]
            c_only["red_1hop_count"] = max(1.0, f["red_1hop_count"])
            c_only["distinct_clue_types_to_red"] = 1.0
            aug_rows.append({**r, "features": c_only, "pu_label": 1, "sample_weight": 0.5})

    # Balanced single-channel calibration anchors for sparse channels (domain, backup_acc, transfer_out):
    # in synthetic rings scammers almost always reuse a phone too, so explicit strong-single-channel anchors
    # ensure a clean direct link to a red account via domain, backup account, or money forwarding fires reliably
    # even when phone is rotated.
    for ch in ("ppr_domain", "ppr_backup", "ppr_transfer_out"):
        for val in (0.35, 0.45, 0.60, 0.70):
            for _ in range(12):
                a_pos = {k: 0.0 for k in FEATURE_NAMES}
                a_pos[ch] = val
                a_pos["red_1hop_count"] = 1.0
                a_pos["distinct_clue_types_to_red"] = 1.0
                aug_rows.append({"features": a_pos, "pu_label": 1, "sample_weight": 0.5})

    fit_rows = pos_rows + aug_rows + neg_sampled
    X_train = _rows_to_matrix(fit_rows)
    y_train = np.array([r["pu_label"] for r in fit_rows], dtype=np.int32)
    w_train = np.array([float(r.get("sample_weight", 1.0)) for r in fit_rows], dtype=np.float64)

    # Fit primary HistGradientBoostingClassifier with monotonic constraints
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=25,
        l2_regularization=2.0,
        monotonic_cst=list(MONOTONIC_CST),
        random_state=42,
    )
    clf.fit(X_train, y_train, sample_weight=w_train)

    # Ablation baselines on the exact same training data (to verify Graph genuinely adds value!)
    clf_graph_only = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=25,
        l2_regularization=2.0,
        monotonic_cst=list(MONOTONIC_CST[:8]),
        random_state=42,
    )
    clf_graph_only.fit(X_train[:, :8], y_train, sample_weight=w_train)

    clf_report_only = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=25,
        l2_regularization=2.0,
        monotonic_cst=list(MONOTONIC_CST[8:]),
        random_state=42,
    )
    clf_report_only.fit(X_train[:, 8:], y_train, sample_weight=w_train)

    # Calibrate operating thresholds on Validation (days 56..70, staff events only):
    # GBDT pushes confident negatives down (<0.20) and confident positives up (>0.70), while ~2-4% of unflagged
    # validation sessions are real heldout-ring scams not yet flagged by day 70. Placing the threshold at the
    # midpoint of the validation separation valley between the 95th percentile of observable-clean unflagged
    # sessions and the median of confirmed/flagged validation sessions lands squarely between noise and true links.
    val_clean_q95: list[float] = []
    val_pos_q50: list[float] = []
    for p in TRAIN_PRESETS:
        val_clean = [
            r for r in all_splits[p]["val"]
            if r["kind"] == "live_session"
            and not r.get("flagged_by_val")
            and r.get("chat_verdict") != "giong_chieu_lua"
            and r["features"]["rep_scam_count"] == 0.0
        ]
        val_pos = [
            r for r in all_splits[p]["val"]
            if r["kind"] == "live_session"
            and (r.get("confirmed_red_by_val") or r.get("flagged_by_val"))
        ]
        if val_clean:
            probs_c = clf.predict_proba(_rows_to_matrix(val_clean))[:, 1]
            val_clean_q95.append(float(np.quantile(probs_c, 0.95)))
        if val_pos:
            probs_p = clf.predict_proba(_rows_to_matrix(val_pos))[:, 1]
            val_pos_q50.append(float(np.quantile(probs_p, 0.50)))
    lo = max(val_clean_q95, default=0.20)
    hi = min(val_pos_q50, default=0.85)
    midpoint = 0.5 * (lo + hi)
    session_warn_threshold = round(float(max(0.45, min(0.65, midpoint))), 4)
    promote_threshold = round(float(max(session_warn_threshold, min(0.75, midpoint + 0.05))), 4)

    # Comprehensive evaluation on Test (days 71..90) across all 3 presets (including unseen holdout_mixed!)
    report_metrics: dict[str, Any] = {
        "train_counts": {
            "pos": len(pos_rows),
            "cold_start_aug": len(aug_rows),
            "clean_neg": len(neg_sampled),
            "total": len(fit_rows),
        },
        "thresholds": {
            "session_warn_threshold": round(session_warn_threshold, 4),
            "promote_threshold": round(promote_threshold, 4),
        },
        "test_by_preset": {},
    }

    for p in EVAL_PRESETS:
        test_live = [r for r in all_splits[p]["test"] if r["kind"] == "live_session"]
        X_t = _rows_to_matrix(test_live)
        y_t = np.array([int(r["gt_is_scam"]) for r in test_live], dtype=np.int32)
        p_full = clf.predict_proba(X_t)[:, 1]
        p_graph = clf_graph_only.predict_proba(X_t[:, :8])[:, 1]
        p_rep = clf_report_only.predict_proba(X_t[:, 8:])[:, 1]

        cold_mask = np.array([r["features"]["rep_unique_customers"] <= 1.0 for r in test_live], dtype=bool)
        zero_rep_mask = np.array([r["features"]["rep_unique_customers"] == 0.0 for r in test_live], dtype=bool)
        chat_miss_mask = np.array([r["chat_verdict"] == "giong_binh_thuong" for r in test_live], dtype=bool)

        report_metrics["test_by_preset"][p] = {
            "overall_combined": _evaluate_slice("overall_combined", y_t, p_full, session_warn_threshold),
            "overall_graph_only": _evaluate_slice("overall_graph_only", y_t, p_graph, session_warn_threshold),
            "overall_report_only": _evaluate_slice("overall_report_only", y_t, p_rep, session_warn_threshold),
            "cold_start_le1_combined": _evaluate_slice(
                "cold_start_le1_combined", y_t[cold_mask], p_full[cold_mask], session_warn_threshold
            ),
            "cold_start_le1_report_only": _evaluate_slice(
                "cold_start_le1_report_only", y_t[cold_mask], p_rep[cold_mask], session_warn_threshold
            ),
            "zero_report_combined": _evaluate_slice(
                "zero_report_combined", y_t[zero_rep_mask], p_full[zero_rep_mask], session_warn_threshold
            ),
            "chat_missed_combined": _evaluate_slice(
                "chat_missed_combined", y_t[chat_miss_mask], p_full[chat_miss_mask], session_warn_threshold
            ),
        }

    # Save artifact
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": clf,
        "feature_names": list(FEATURE_NAMES),
        "monotonic_cst": list(MONOTONIC_CST),
        "session_warn_threshold": round(session_warn_threshold, 4),
        "promote_threshold": round(promote_threshold, 4),
        "model_version": f"hgb-multigraph-v1-sk{sklearn.__version__}",
        "sklearn_version": sklearn.__version__,
        "trained_at": time.time(),
        "metrics": report_metrics,
    }
    joblib.dump(payload, out_path, compress=3)
    report_metrics["artifact_path"] = str(out_path)
    report_metrics["artifact_bytes"] = out_path.stat().st_size
    report_metrics["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return report_metrics


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate the single multi-relation GBDT graph scorer.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--transfers-dir", type=Path, default=DEFAULT_TRANSFERS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    metrics = train_and_evaluate(args.data_dir, args.transfers_dir, args.out)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
