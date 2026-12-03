"""Replay of the session warning the product ships against the one-step session rule it replaced (offline only).

    python -m e7.shipped_replay [--data-dir data/E7] [--transfers-dir data/E7T] [--out results/graph_scorer/replay.jsonl]

Needs the three presets of `e7/train_gbdt.py::EVAL_PRESETS` (`python -m e7.gen_graph --preset base s2_high_heterophily`, then `python -m e7.gen_graph --preset holdout_mixed
--seed 20261127`, then `python -m e7.gen_transfers`; `ensure_datasets` writes missing presets with seed 20261127). The
tracked rows use seed 20261127 for `holdout_mixed`; the preset's own seed in `gen_graph.SEEDS`, 20261203, gives a
different draw and different `holdout_mixed` figures.

Every session of days 71 to 90 is taken at the graph state it was scored in, the one `e7/train_gbdt.py::
build_temporal_snapshots` builds (staff labels of day k apply from day k+1, a session sees only the reports and
transfers saved before it). Backup accounts are the ones that function makes up from the generator's ring ids.
Arms, over the same sessions:

- `label_only`: the account has at least one earlier report ending "giống chiêu lừa" (a stand-in for "already yellow
  at entry"; both arms below add to it, so the comparison does not depend on it).
- `shipped_session`: `e7/service.py::session_warning_holds`, with the trained score of the artifact and its stored
  session threshold.
- `one_step_session`: the session rule of M4 (`e7/one_step.py`): the share of the clue weight that comes from
  confirmed accounts, at the threshold of `e7/service.py::ONE_STEP`, over the clue maps of the graph.
- `score_only`: the trained score at the stored threshold with no condition on a link to a confirmed account.

`label_or_*` rows are the share of sessions warned either by the label stand-in or by the rule. Scam % is over
sessions of scam accounts, ordinary % over sessions of ordinary accounts, both from the generator's `gt_is_scam`,
which is used here to count and nowhere else. The persistent yellow (one-step rule or the backup path) is not part of
this replay.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from e7.gen_graph import ROOT
from e7.multigraph import MultiRelationGraph, normalise_backup_accounts
from e7.scorer import GraphScorer
from e7.service import ONE_STEP, session_warning_holds
from e7.train_gbdt import (
    DEFAULT_DATA_DIR,
    DEFAULT_TRANSFERS_DIR,
    EVAL_PRESETS,
    build_temporal_snapshots,
    ensure_datasets,
)

DEFAULT_OUT = ROOT / "results" / "graph_scorer" / "replay.jsonl"


def one_step_session_holds(mg: MultiRelationGraph, so_tk: str, phones, domains, now: float) -> bool:
    """The M4 session rule over the graph's clue maps: clues of this session count for the red share, the account's
    earlier clues only dilute it; the rule fires when a clue is shared with a confirmed account and the share of
    the weight that comes from confirmed accounts is at the threshold."""
    clues = mg.public.clues(list(phones), list(domains))
    num = den = 0.0
    shared = False
    for c in sorted(clues | set(mg.account_clues.get(so_tk, ()))):
        owners = set(mg.clue_accounts.get(c, {}).keys())
        deg = len(owners | {so_tk})
        if deg < 2 or deg > ONE_STEP.hub_cap:
            continue
        age = max(0.0, now - mg.clue_last_ts.get(c, now))
        weight = (1.0 if c[0] == "phone" else 0.75) * math.exp(-ONE_STEP.decay_per_day * age) / (
            math.log(1.0 + deg) ** ONE_STEP.rarity_power)
        others = owners - {so_tk}
        den += weight * len(others)
        reds = (others & mg.red_accounts) if c in clues else set()
        num += weight * len(reds)
        shared |= bool(reds)
    return bool(shared and den > 0 and num / den >= ONE_STEP.threshold)


def observe(mg: MultiRelationGraph, report: dict[str, Any], now: float) -> dict[str, Any]:
    phones = report.get("phones") or report.get("sdt") or []
    domains = report.get("domains") or report.get("link") or []
    backups = normalise_backup_accounts(report.get("tk_phu") or [], exclude_account=report["so_tk"],
                                        exclude_phones=phones)
    return {"one_step": one_step_session_holds(mg, report["so_tk"], phones, domains, now),
            "has_backups": bool(backups), "any_red": bool(mg.red_accounts)}


def rates(flags: np.ndarray, scam: np.ndarray) -> dict[str, Any]:
    return {"scam": [round(100.0 * float((flags & scam).sum() / scam.sum()), 2), int((flags & scam).sum())],
            "ordinary": [round(100.0 * float((flags & ~scam).sum() / (~scam).sum()), 2), int((flags & ~scam).sum())]}


def run_preset(preset: str, data_dir: Path, transfers_dir: Path, scorer: GraphScorer) -> dict[str, Any]:
    snaps = build_temporal_snapshots(preset, data_dir, transfers_dir, observe=observe)
    test = [r for r in snaps["test"] if r["kind"] == "live_session"]
    scam = np.array([r["gt_is_scam"] for r in test], dtype=bool)
    risk = np.array([o.risk_score for o in scorer.score_batch([r["features"] for r in test], with_contributions=False)])
    label = np.array([r["features"]["rep_scam_count"] >= 1 for r in test])
    one_step = np.array([r["observed"]["one_step"] for r in test])
    shipped = np.array([
        session_warning_holds(direct_red=r["direct_red"], has_backups=r["observed"]["has_backups"],
                              ppr_backup=r["features"]["ppr_backup"], risk=float(p),
                              threshold=scorer.session_warn_threshold, any_red=r["observed"]["any_red"])
        for r, p in zip(test, risk)])
    score_only = risk >= scorer.session_warn_threshold
    return {
        "preset": preset, "scam_sessions": int(scam.sum()), "ordinary_sessions": int((~scam).sum()),
        "model_version": scorer.model_version, "session_threshold": scorer.session_warn_threshold,
        "one_step_threshold": ONE_STEP.threshold,
        "label_only": rates(label, scam),
        "shipped_session": rates(shipped, scam),
        "one_step_session": rates(one_step, scam),
        "score_only": rates(score_only, scam),
        "label_or_shipped": rates(label | shipped, scam),
        "label_or_one_step": rates(label | one_step, scam),
        "scam_warned_by_one_step_only": int((one_step & ~shipped & ~label & scam).sum()),
        "scam_warned_by_shipped_only": int((shipped & ~one_step & ~label & scam).sum()),
        "ordinary_warned_by_one_step_only": int((one_step & ~shipped & ~label & ~scam).sum()),
        "ordinary_warned_by_shipped_only": int((shipped & ~one_step & ~label & ~scam).sum()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--transfers-dir", type=Path, default=DEFAULT_TRANSFERS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    ensure_datasets(a.data_dir, a.transfers_dir)
    scorer = GraphScorer()
    if not scorer.is_trained_model:
        raise SystemExit("e7/artifacts/graph_gbdt.joblib is missing or unreadable; the replay needs the trained model")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for preset in EVAL_PRESETS:
            row = run_preset(preset, a.data_dir, a.transfers_dir, scorer)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
