"""Experiment U3, rejected (EXPERIMENTS.md, U3): the app does not import this module.

Offline replay of the money-flow rule (e7/money.py) next to M4. Needs e7-synth-v2 data.

    python -m e7.money_replay [--src DIR] [--transfers DIR] [--out DIR] [preset ...]
    (defaults: data/E7 and data/E7T in, data/U3/replay.jsonl out, presets base s2_high_heterophily holdout_mixed)

Sessions are the saved reports, in time order, with labels, clues and transfers as they stood at that moment. The
label and clue part is the replay of e7/onestep_replay.py (same causality: staff labels of day k apply from day k+1,
graph yellows persisted after each report and each day of staff labels, both public-yellow rules) with M4's app
threshold; it is re-implemented here only to keep each session's flags, and checked against that module's rates.

The money warning fires at the moment of the transfer (it knows the receiver only) when money_score >= T; it sets no
label. Money scores use the transfers strictly before the session's `tao_luc` and the red accounts at that time.

T is picked on days 56-70 under the two-customer public rule: among {1, 200k, 500k, 1M, 2M} the candidates that raise
the share of ordinary sessions warned at the moment of the transfer by at most 0.5 point, the one with the largest
gain in scam sessions warned at that moment, ties to the larger T. One T across presets (the one the rule would have
shipped with; `T_app` in the output): the largest of the presets' picks. Days 71-90 are scored with that T. `gt_*`
fields are read only to pick T on days 56-70 and to score. The rule did not meet its decision rule and is not in the
app.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from e7.gen_graph import ROOT, load_dataset, require_v2
from e7.gen_transfers import DEFAULT_OUT as DEFAULT_TRANSFERS, DEFAULT_SRC, PRESETS, abs_time, generate_transfers, \
    load_transfers
from e7.money import TransferIndex, build_index, money_score, money_source, money_warns
from e7.one_step import ClueIndex, OneStepRule, PublicFilter, persistent_score, qualifies, session_score
from e7.onestep_replay import CLEARED, RED, YELLOW

T_CANDIDATES = (1, 200_000, 500_000, 1_000_000, 2_000_000)
MAX_ORD_RISE_VAL = 0.5  # points, days 56-70
STRESS = {"bait_prob": 0.6, "forward_direct_prob": 0.3}  # generator stress for reading only, T unchanged


def label_replay(data: dict[str, Any], tau: float, two_customers: bool, train_end: int = 55) -> dict[str, Any]:
    """Per-session flags of the M4 replay (persisted graph yellows on) for every report after `train_end`, plus a
    snapshot per day of the red accounts and the time from which each counts as red."""
    rule = OneStepRule(threshold=tau)
    public = PublicFilter(data["public_entities"])
    staff_by_day: dict[int, list[dict]] = {}
    yellow_by_rid: dict[int, dict] = {}
    for e in data["label_events"]:
        if e["by"] == "nhan_vien":
            staff_by_day.setdefault(int(e["day"]), []).append(e)
        elif "report_id" in e:
            yellow_by_rid[int(e["report_id"])] = e
    label: dict[str, str] = {}
    graph_yellow: dict[str, int] = {}
    scam_sessions: dict[str, set[str]] = {}
    red_since: dict[str, float] = {}
    red_by_day: dict[int, dict[str, float]] = {}
    idx = ClueIndex()
    sessions: list[dict[str, Any]] = []

    def reds() -> set[str]:
        return {s for s, lab in label.items() if lab == RED}

    def still(s: str, red: set[str], day: float) -> bool:
        return qualifies(persistent_score(idx, s, red, day, rule), rule)

    def promote(cands, red: set[str], day: int) -> None:
        for s in cands:
            if s not in label and still(s, red, day):
                label[s] = YELLOW
                graph_yellow[s] = day

    prev_day = 0
    for r in sorted(data["reports"], key=lambda r: (int(r["day"]), int(r["id"]))):
        d = int(r["day"])
        if d > prev_day:
            lost_red = False
            while prev_day < d:
                for e in staff_by_day.get(prev_day, []):
                    lost_red |= label.get(e["so_tk"]) == RED and e["label"] != RED
                    label[e["so_tk"]] = e["label"]
                    graph_yellow.pop(e["so_tk"], None)
                    if e["label"] == RED:
                        red_since.setdefault(e["so_tk"], float(prev_day))  # from the start of day prev_day + 1
                    else:
                        red_since.pop(e["so_tk"], None)
                prev_day += 1
            red_by_day[d] = dict(red_since)
            red = reds()
            if lost_red:
                for s in [s for s in graph_yellow if not still(s, red, d)]:
                    del graph_yellow[s], label[s]
            promote(list(idx.sessions), red, d)

        sid, lbl = r["so_tk"], label.get(r["so_tk"])
        clues = public.clues(r.get("sdt", []), r.get("link", []))
        if d > train_end:
            score = 0.0 if lbl in (RED, CLEARED) else session_score(idx, sid, clues, reds(), d, rule)[0]
            sessions.append({"id": int(r["id"]), "day": d, "time": float(r["tao_luc"]), "so_tk": sid,
                             "scam": int(r["gt_is_scam"]), "entry": lbl in (RED, YELLOW),
                             "graph_entry": sid in graph_yellow, "red_entry": lbl == RED, "cleared": lbl == CLEARED,
                             "m4_session": lbl != CLEARED and score >= tau})

        idx.add(sid, str(r.get("session_id") or r["id"]), clues, d)
        if two_customers:
            if r.get("muc") == "giong_chieu_lua":
                scam_sessions.setdefault(sid, set()).add(str(r.get("session_id") or r["id"]))
            raise_it = len(scam_sessions.get(sid, ())) >= 2 and label.get(sid) not in (RED, CLEARED, YELLOW)
        else:
            raise_it = int(r["id"]) in yellow_by_rid and label.get(sid) != RED
        if raise_it:
            label[sid] = YELLOW
            graph_yellow.pop(sid, None)
        if d > 0:
            promote({sid} | {o for c in clues for o in idx.owners.get(c, ())}, reds(), d)
    return {"sessions": sessions, "red_by_day": red_by_day}


def add_money(lr: dict[str, Any], tix: TransferIndex) -> list[dict[str, Any]]:
    """Each session with its money score and the red account behind it, as of the session's time."""
    out = []
    for s in lr["sessions"]:
        red = lr["red_by_day"][s["day"]]
        out.append({**s, "money": money_score(tix, s["so_tk"], red, s["time"]),
                    "money_src": money_source(tix, s["so_tk"], red, s["time"])})
    return out


def rate(flags: list[bool], sessions: list[dict], scam: int) -> list:
    sel = [f for f, s in zip(flags, sessions) if s["scam"] == scam]
    k = int(sum(sel))
    return [k, len(sel), round(100.0 * k / len(sel), 2) if sel else 0.0]


def table(sessions: list[dict], T: int) -> dict[str, dict[str, list]]:
    rows = {
        "moment_labels_only": [s["entry"] and not s["graph_entry"] for s in sessions],
        "moment_plus_graph_yellow": [s["entry"] for s in sessions],
        "moment_plus_money": [s["entry"] or money_warns(s["money"], T) for s in sessions],
        "end_without_money": [s["entry"] or s["m4_session"] for s in sessions],
        "end_with_money": [s["entry"] or s["m4_session"] or money_warns(s["money"], T) for s in sessions],
    }
    return {k: {"scam": rate(v, sessions, 1), "ord": rate(v, sessions, 0)} for k, v in rows.items()}


def gains(sessions: list[dict], T: int) -> tuple[float, float]:
    """(gain in scam sessions warned at the moment of the transfer, rise in ordinary ones), in points."""
    tb = table(sessions, T)
    a, b = tb["moment_plus_graph_yellow"], tb["moment_plus_money"]
    return round(b["scam"][2] - a["scam"][2], 2), round(b["ord"][2] - a["ord"][2], 2)


def pick_T(val: list[dict]) -> tuple[int | None, list[dict]]:
    grid = [{"T": T, "scam_gain": g, "ord_rise": o} for T in T_CANDIDATES for g, o in [gains(val, T)]]
    ok = [x for x in grid if x["ord_rise"] <= MAX_ORD_RISE_VAL]
    best = max(ok, key=lambda x: (x["scam_gain"], x["T"]), default=None)
    return (best["T"] if best else None), grid


def _cause(s: dict, acc: dict[str, dict], pair_kinds: dict[tuple[str, str], list]) -> str:
    """Why an ordinary session got the money warning: what the red account behind the score is, and what it paid."""
    src = acc[s["money_src"]]
    if not src["gt_is_scam"]:
        return "wrong red"
    paid = Counter()
    for t, kind, amount in pair_kinds.get((s["money_src"], s["so_tk"]), []):
        if s["time"] - 30 <= t < s["time"]:
            paid[kind] += amount
    kind = max(sorted(paid), key=lambda k: paid[k]) if paid else "none"
    return {"scam_bait": "bait", "scam_camouflage": "camouflage", "scam_forward_to_intermediary": "intermediary hop",
            "scam_ordinary_out": "ordinary payment from a scam account", "scam_refund": "refund",
            "ord_regular": "ordinary payment from a scam account (before take-over)",
            "ord_oneoff": "ordinary payment from a scam account (before take-over)"}.get(kind, kind)


def breakdowns(sessions: list[dict], T: int, data: dict, transfers: list[dict]) -> dict[str, Any]:
    acc = {a["so_tk"]: a for a in data["accounts"]}
    pair_kinds: dict[tuple[str, str], list] = {}
    for x in transfers:
        pair_kinds.setdefault((x["from"], x["to"]), []).append((abs_time(x), x["gt_kind"], x["amount"]))
    added = [s for s in sessions if money_warns(s["money"], T) and not s["entry"]]
    queue = {s["so_tk"] for s in sessions if money_warns(s["money"], T) and not s["red_entry"]}
    return {
        "added_by_role": dict(sorted(Counter(f"{acc[s['so_tk']]['gt_role']}|{'scam' if s['scam'] else 'ord'}"
                                             for s in added).items())),
        "false_alarm_causes": dict(Counter(_cause(s, acc, pair_kinds) for s in added if not s["scam"]).most_common()),
        "added_on_cleared_accounts": sum(s["cleared"] for s in added),
        "staff_queue_accounts": len(queue),
        "staff_queue_ordinary": sum(1 - acc[s]["gt_is_scam"] for s in queue),
    }


def run_preset(data_dir: Path, transfers_path: Path, tau: float) -> dict[str, Any]:
    data = load_dataset(data_dir)
    require_v2(data, "e7.money_replay")
    transfers = load_transfers(transfers_path)
    tix = build_index(transfers, data["accounts"])
    stress_tix = build_index(generate_transfers(data, STRESS), data["accounts"])
    out: dict[str, Any] = {"preset": data_dir.name}
    for mode, two in (("one_session", False), ("two_customers", True)):
        lr = label_replay(data, tau, two)
        sess = add_money(lr, tix)
        val = [s for s in sess if s["day"] <= 70]
        out[mode] = {"sessions": sess, "val": val, "test": [s for s in sess if s["day"] > 70],
                     "stress_test": [s for s in add_money(lr, stress_tix) if s["day"] > 70]}
        if two:
            out["T_pick"], out["T_grid"] = pick_T(val)
    out["_data"], out["_transfers"] = data, transfers
    return out


def finish(res: dict[str, Any], T: int) -> dict[str, Any]:
    rep: dict[str, Any] = {"preset": res["preset"], "T_pick_days_56_70": res["T_pick"], "T_grid_days_56_70":
                           res["T_grid"], "T_app": T}
    for mode in ("one_session", "two_customers"):
        m = res[mode]
        rep[mode] = {"table": table(m["test"], T), "decision_inputs": gains(m["test"], T),
                     "breakdowns": breakdowns(m["test"], T, res["_data"], res["_transfers"]),
                     "stress_table": table(m["stress_test"], T), "stress_decision_inputs": gains(m["stress_test"], T)}
    return rep


def main() -> None:
    from e7.service import ONE_STEP
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--transfers", type=Path, default=DEFAULT_TRANSFERS)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "U3")
    args = ap.parse_args()
    res = [run_preset(args.src / p, args.transfers / p / "transfers.jsonl", ONE_STEP.threshold) for p in args.presets]
    picks = [r["T_pick"] for r in res if r["T_pick"] is not None]
    T = max(picks) if picks else max(T_CANDIDATES)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "replay.jsonl").open("w", encoding="utf-8") as f:
        for r in res:
            line = json.dumps(finish(r, T))
            f.write(line + "\n")
            print(line, flush=True)


if __name__ == "__main__":
    main()
