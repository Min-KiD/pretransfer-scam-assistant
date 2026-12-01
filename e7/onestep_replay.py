"""Offline replay of the customer flow with the M4 rule exactly as the app ships it (e7/one_step.py).

    python -m e7.onestep_replay [<data dir of one preset> ...]   (e7-synth-v2 data; default: data/E7/<preset> for
    base, s2_high_heterophily, holdout_mixed; one JSON line per preset on stdout)

Sessions are replayed in time order with the causality of e7/flow_eval.py: staff labels of day k apply from day k+1,
a session sees the reports saved before it, the report-driven yellows of `label_events` apply after their report.
A session is warned when its account is red or yellow at entry, or when the clues of this session reach the threshold
(session warning; the account's earlier saved clues only dilute the score). Graph yellows are persisted the way the
app does it: after each saved report and each day of staff labels, an unlabelled account whose clues carried by >= 2
distinct sessions reach the threshold turns yellow; when staff clear a red account, every graph yellow that no longer
qualifies is recalled.

The threshold is chosen on days 56-70 only, as e7/flow_eval.py does: the (1 - 2%) quantile of session scores over
sessions whose account is not red or yellow at entry and not red or yellow by day 70 (floor 0.05). `gt_*` fields are
read only to score days 71-90 and to count the persisted yellows.

Rows per preset: no M4 (labels only); the review's variant (session clues plus all saved clues of the account raise
the score, nothing persisted); the shipped rule with its own day 56-70 threshold; the shipped rule with the app's
constant.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from e7.gen_graph import load_dataset, require_v2
from e7.one_step import ClueIndex, OneStepRule, PublicFilter, one_step_score, persistent_score, qualifies, session_score

RED, YELLOW, CLEARED = "da_xac_nhan", "dang_bi_bao_cao", "verified_normal"


def replay(data: dict[str, Any], *, tau: float | None, persist: bool, mode: str = "shipped", two_customers: bool = False,
           train_end: int = 55, val_end: int = 70, target_fpr: float = 0.02) -> dict[str, Any]:
    """two_customers (U2): the yellow of users' reports needs giong_chieu_lua reports of 2 different customers (in
    this data every session is a different customer) and a staff-cleared account is never raised again; otherwise
    the report yellows of `label_events` (the first giong_chieu_lua report) apply as recorded."""
    rule = OneStepRule(threshold=tau if tau is not None else 1.0)
    public = PublicFilter(data["public_entities"])
    acc_by_id = {a["so_tk"]: a for a in data["accounts"]}
    staff_by_day: dict[int, list[dict]] = {}
    yellow_by_rid: dict[int, dict] = {}
    for e in data["label_events"]:
        if e["by"] == "nhan_vien":
            staff_by_day.setdefault(int(e["day"]), []).append(e)
        elif "report_id" in e:
            yellow_by_rid[int(e["report_id"])] = e
    latest_d70 = {e["so_tk"]: e["label"] for e in data["label_events"] if int(e["day"]) <= val_end}

    label: dict[str, str] = {}
    graph_yellow: dict[str, int] = {}  # account -> day it turned yellow (graph only, persisted)
    ever_graph_yellow: set[str] = set()
    scam_sessions: dict[str, set[str]] = {}  # account -> sessions whose report said giong_chieu_lua
    idx = ClueIndex()
    val_scores: list[float] = []
    test: list[dict] = []

    def reds() -> set[str]:
        return {s for s, l in label.items() if l == RED}

    def still(s: str, red: set[str], day: float) -> bool:
        return qualifies(persistent_score(idx, s, red, day, rule), rule)

    def promote(cands, red: set[str], day: int) -> None:
        for s in cands:
            if s not in label and still(s, red, day):  # unlabelled only; cleared and red never
                label[s] = YELLOW
                graph_yellow[s] = day
                ever_graph_yellow.add(s)

    prev_day = 0
    for r in sorted(data["reports"], key=lambda r: (int(r["day"]), int(r["id"]))):
        d = int(r["day"])
        if d > prev_day:
            lost_red = False
            while prev_day < d:
                for e in staff_by_day.get(prev_day, []):
                    lost_red |= label.get(e["so_tk"]) == RED and e["label"] != RED
                    label[e["so_tk"]] = e["label"]
                    graph_yellow.pop(e["so_tk"], None)  # staff acted on it
                    if e["label"] == CLEARED:
                        scam_sessions.pop(e["so_tk"], None)  # a staff clear resets the count (U2)
                prev_day += 1
            if persist:
                red = reds()
                if lost_red:
                    for s in [s for s in graph_yellow if not still(s, red, d)]:
                        del graph_yellow[s], label[s]
                promote(list(idx.sessions), red, d)

        sid, lbl = r["so_tk"], label.get(r["so_tk"])
        clues = public.clues(r.get("sdt", []), r.get("link", []))
        if d > train_end:
            red = reds()
            if lbl in (RED, CLEARED):
                score = 0.0
            elif mode == "review":  # session clues plus every saved clue of the account raise it
                score = one_step_score(idx, sid, clues | set(idx.sessions.get(sid, {})), red, d, rule)[0]
            else:
                score = session_score(idx, sid, clues, red, d, rule)[0]
            if d <= val_end:
                if lbl not in (RED, YELLOW) and latest_d70.get(sid) != YELLOW:
                    if latest_d70.get(sid) != RED:
                        val_scores.append(score)
            else:
                acc = acc_by_id.get(sid, {})
                test.append({"scam": int(r.get("gt_is_scam", acc.get("gt_is_scam", 0))),
                             "entry": lbl in (RED, YELLOW), "graph_entry": sid in graph_yellow, "score": score,
                             "cleared": lbl == CLEARED,
                             "light": lbl not in (RED, YELLOW) and bool(scam_sessions.get(sid))})

        idx.add(sid, str(r.get("session_id") or r["id"]), clues, d)
        if two_customers:
            if r.get("muc") == "giong_chieu_lua":
                scam_sessions.setdefault(sid, set()).add(str(r.get("session_id") or r["id"]))
            raise_it = len(scam_sessions.get(sid, ())) >= 2 and label.get(sid) not in (RED, CLEARED, YELLOW)
        else:
            raise_it = int(r["id"]) in yellow_by_rid and label.get(sid) != RED
        if raise_it:
            label[sid] = YELLOW
            graph_yellow.pop(sid, None)  # now a yellow from users' reports
        if persist and d > 0:
            red = reds()
            promote({sid} | {o for c in clues for o in idx.owners.get(c, ())}, red, d)

    if tau is None:
        q = float(np.quantile(np.array(val_scores), 1.0 - target_fpr)) if val_scores else 0.25
        tau = max(q + 1e-6, 0.05)

    def rate(flags, scam):
        sel = [f for f, t in zip(flags, test) if t["scam"] == scam]
        return 100.0 * float(np.mean(sel)) if sel else 0.0, int(sum(sel)), len(sel)

    no_m4 = [t["entry"] and not t["graph_entry"] for t in test]
    warned = [t["entry"] or (not t["cleared"] and t["score"] >= tau) for t in test]
    # if light yellow were shown to every customer (a neutral reminder): at least light yellow at the transfer
    no_m4_light = [n or t["light"] for n, t in zip(no_m4, test)]
    m4_light = [w or t["light"] for w, t in zip(warned, test)]
    gt = {a["so_tk"]: int(a.get("gt_is_scam", 0)) for a in data["accounts"]}
    rep_yellow = [s for s, l in label.items() if l == YELLOW and s not in graph_yellow]
    # light yellow (two_customers): giong_chieu_lua reports since the last staff clear, neither red nor yellow
    light = [s for s, v in scam_sessions.items() if v and label.get(s) not in (RED, YELLOW)]
    return {
        "tau": round(tau, 4), "n_val": len(val_scores),
        "no_m4": {"scam": rate(no_m4, 1), "ord": rate(no_m4, 0)},
        "m4": {"scam": rate(warned, 1), "ord": rate(warned, 0)},
        "no_m4_light": {"scam": rate(no_m4_light, 1), "ord": rate(no_m4_light, 0)},
        "m4_light": {"scam": rate(m4_light, 1), "ord": rate(m4_light, 0)},
        "graph_yellow_end": len(graph_yellow), "graph_yellow_end_ordinary": sum(1 - gt.get(s, 0) for s in graph_yellow),
        "graph_yellow_ever": len(ever_graph_yellow),
        "graph_yellow_ever_ordinary": sum(1 - gt.get(s, 0) for s in ever_graph_yellow),
        "test_sessions_graph_yellow_at_entry": sum(t["graph_entry"] for t in test),
        "report_yellow_end": len(rep_yellow), "report_yellow_end_ordinary": sum(1 - gt.get(s, 0) for s in rep_yellow),
        "light_yellow_end": len(light), "light_yellow_end_ordinary": sum(1 - gt.get(s, 0) for s in light),
    }


def run(data_dir: Path, app_tau: float) -> dict[str, Any]:
    data = load_dataset(data_dir)
    require_v2(data, "e7.onestep_replay")
    review = replay(data, tau=None, persist=False, mode="review")
    own = replay(data, tau=None, persist=False)  # the shipped rule's own threshold, days 56-70
    shipped_own = replay(data, tau=own["tau"], persist=True)
    shipped_app = replay(data, tau=app_tau, persist=True)
    two = replay(data, tau=app_tau, persist=True, two_customers=True)  # U2: yellow for all after 2 customers
    return {"preset": data_dir.name, "review_variant": review, "shipped_own_tau": shipped_own,
            "shipped_app_tau": shipped_app, "two_customers_app_tau": two}


if __name__ == "__main__":
    from e7.gen_graph import ROOT
    from e7.service import ONE_STEP
    dirs = [Path(a) for a in sys.argv[1:]] or [ROOT / "data/E7" / p for p in ("base", "s2_high_heterophily",
                                                                               "holdout_mixed")]
    for d in dirs:
        print(json.dumps(run(d, ONE_STEP.threshold)), flush=True)
