"""Experiment U3, rejected (EXPERIMENTS.md, U3): the app does not import this module; the offline world builder
app/build_world.py reads the transfers file it writes.

Mock transfer history for the synthetic account world (e7-synth-v2 data).

    python -m e7.gen_transfers [--src DIR] [--out DIR] [preset ...]
    (defaults: data/E7 in, data/E7T out, presets base s2_high_heterophily holdout_mixed)

Writes `<out>/<preset>/transfers.jsonl`, one row per transfer:
    {"id", "day", "t", "from", "to", "amount", "gt_kind"}
`day` is the integer day (1..90) and `t` the fraction of that day, so the absolute time is `day - 1 + t`, the same
clock as a report's `tao_luc` (day d covers [d - 1, d)). No transfer touches an account before its `created_day`.

Flows (all parameters in PARAMS, fixed before the money rule was first run and not changed after it; the two bugs
found later, a time that rounded to t = 1.0 and bait paid by a hijacked account before its take-over day, were fixed
in the code, not in PARAMS):
- ordinary background: each normal_personal pays 2-6 regular counterparties repeatedly from its created_day on, plus
  one-off payments to accounts it never paid before (mostly merchants, so merchants get fan-in from first-time
  senders); merchants pay suppliers; accounts created late have short histories by construction;
- scam flows tied to the reports: each scam report becomes a victim -> receiver transfer with probability 0.5 (the
  customer went ahead), plus as many unreported victim transfers again; collecting accounts (scam_mule,
  hijacked_account) forward most of each inflow within a day, directly to their ring with probability 0.6, otherwise
  off-platform or through one ordinary intermediate account (two steps); with probability 0.5 a mule is seeded by an
  organizer or an older mule of its ring 1-10 days before its first victim; a hijacked account has an ordinary history
  until its take-over day and scam flows after it;
- noise: bait (task / commission scenarios: the scam account pays the victim a small amount first), refunds, ordinary
  payments of scam accounts to merchants and people and small ordinary inflows to them, camouflage (a ring account pays
  one random ordinary account once); staff mistakes in the data (an ordinary account made red) need no extra flow: its
  ordinary background already pays ordinary counterparties.

Deterministic for a seed: the preset's own seed from its graph_manifest.json. `gt_kind` is for scoring only.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from e7.gen_graph import ROOT, load_dataset, require_v2

PRESETS = ("base", "s2_high_heterophily", "holdout_mixed")
DEFAULT_SRC = ROOT / "data" / "E7"
DEFAULT_OUT = ROOT / "data" / "E7T"
HORIZON = 90

PARAMS: dict[str, Any] = {
    # ordinary background
    "regular_min": 2, "regular_max": 6,           # regular counterparties per normal_personal
    "regular_merchant_share": 0.5,                # share of regular counterparties that are merchants
    "regular_gap_days": (5.0, 30.0),              # mean gap between payments to one counterparty (drawn per pair)
    "regular_amount": (50_000, 3_000_000),        # typical amount per pair, log-uniform
    "regular_amount_jitter": 0.3,                 # +-30% around the pair's typical amount
    "oneoff_per_week": 0.5,                       # payments to accounts never paid before
    "oneoff_merchant_share": 0.7,
    "oneoff_amount": (20_000, 5_000_000),
    "merchant_out_per_week": 1.0,                 # merchant pays a supplier (merchant or person)
    "merchant_out_amount": (200_000, 20_000_000),
    # scam flows
    "victim_went_ahead": 0.5,                     # a scam report becomes a transfer
    "unreported_victims_ratio": 1.0,              # unreported victim transfers per reported one
    "unreported_margin_days": 3.0,                # spread around the account's scam reports
    "victim_amount": (200_000, 45_000_000),       # unreported victims (reported ones use the report's so_tien)
    "victim_delay_days": (0.001, 0.02),           # transfer right after the session
    "forward_share": (0.80, 0.97),
    "forward_delay_days": (0.02, 1.0),
    "forward_direct_prob": 0.6,                   # directly to an account of the ring
    "forward_offplatform_share": 0.5,             # of the rest: off-platform; otherwise through an intermediary
    "forward_to_organizer_prob": 0.7,             # direct target: an organizer when one exists, else another mule
    "intermediary_delay_days": (0.05, 1.0),
    "seeding_prob": 0.5,
    "seeding_lag_days": (1.0, 10.0),
    "seeding_amount": (50_000, 500_000),
    # noise
    "bait_prob": 0.3,
    "bait_scenarios": ("mo_vi_tra_sau_nhan_hoa_hong", "ctv_online"),
    "bait_amount": (20_000, 300_000),
    "bait_lead_days": (0.05, 3.0),
    "refund_prob": 0.05,                          # per victim transfer, part of it paid back later
    "refund_share": (0.2, 1.0),
    "refund_delay_days": (0.5, 5.0),
    "scam_life_per_week": (0.0, 3.0),             # rate drawn per scam account
    "scam_life_merchant_share": 0.7,
    "scam_life_amount": (30_000, 2_000_000),
    "scam_small_in_per_week": (0.0, 2.0),
    "scam_small_in_amount": (20_000, 500_000),
    "camouflage_prob": 0.1,
    "camouflage_amount": (100_000, 3_000_000),
}


def abs_time(row: dict[str, Any]) -> float:
    """Absolute time of a transfer row, on the reports' `tao_luc` clock."""
    return row["day"] - 1 + row["t"]


class _Gen:
    def __init__(self, data: dict[str, Any], params: dict[str, Any], seed: int):
        self.p = params
        self.rng = random.Random(f"e7-transfers|{seed}")
        self.accounts = data["accounts"]
        self.acc = {a["so_tk"]: a for a in self.accounts}
        self.reports = sorted(data["reports"], key=lambda r: (int(r["day"]), int(r["id"])))
        self.rows: list[tuple[float, str, str, int, str]] = []
        roles: dict[str, list[dict]] = {}
        for a in self.accounts:
            roles.setdefault(a["gt_role"], []).append(a)
        self.personal = roles.get("normal_personal", [])
        self.merchant = roles.get("normal_merchant", [])
        self.people = self.personal + roles.get("hijacked_account", [])  # hijacked accounts live an ordinary life too
        self.rings: dict[str, list[dict]] = {}
        for a in self.accounts:
            if a["gt_role"] in ("scam_organizer", "scam_mule"):
                self.rings.setdefault(a["gt_ring_id"], []).append(a)

    # -- helpers ---------------------------------------------------------------------------------------------------
    @staticmethod
    def hijack_day(a: dict) -> int:
        return int(a.get("hijack_day", a.get("gt_hijack_day")))

    def start(self, a: dict) -> float:
        return float(a["created_day"] - 1)

    def logu(self, lo_hi: tuple[float, float]) -> int:
        lo, hi = lo_hi
        return max(1_000, int(round(math.exp(self.rng.uniform(math.log(lo), math.log(hi))), -3)))

    def emit(self, t: float, src: str, dst: str, amount: int, kind: str) -> bool:
        if src == dst or amount <= 0 or not (0.0 <= t < HORIZON):
            return False
        lo = max(self.start(self.acc[src]), self.start(self.acc[dst]))
        if kind.startswith("scam_"):  # a hijacked account has scam flows only from its take-over day
            lo = max([lo] + [self.active_from(self.acc[k]) for k in (src, dst) if self.acc[k]["gt_is_scam"]])
        if t < lo:
            return False
        self.rows.append((t, src, dst, int(amount), kind))
        return True

    def pick(self, pool: list[dict], t: float, exclude: str = "", tries: int = 40) -> dict | None:
        for _ in range(tries):
            a = self.rng.choice(pool)
            if a["so_tk"] != exclude and self.start(a) <= t:
                return a
        return None

    def poisson_times(self, per_week: float, t0: float, t1: float) -> list[float]:
        out, t = [], t0
        if per_week <= 0:
            return out
        while True:
            t += self.rng.expovariate(per_week / 7.0)
            if t >= t1:
                return out
            out.append(t)

    # -- ordinary background ---------------------------------------------------------------------------------------
    def ordinary(self) -> None:
        p = self.p
        for a in self.people:
            t0 = self.start(a)
            t1 = float(self.hijack_day(a) - 1) if a["gt_role"] == "hijacked_account" else float(HORIZON)
            if t1 <= t0:
                continue
            for _ in range(self.rng.randint(p["regular_min"], p["regular_max"])):
                pool = self.merchant if self.rng.random() < p["regular_merchant_share"] else self.people
                cp = self.pick(pool, t1, exclude=a["so_tk"])
                if cp is None:
                    continue
                gap = self.rng.uniform(*p["regular_gap_days"])
                typical = self.logu(p["regular_amount"])
                t = max(t0, self.start(cp)) + self.rng.uniform(0, gap)
                while t < t1:
                    j = 1.0 + self.rng.uniform(-p["regular_amount_jitter"], p["regular_amount_jitter"])
                    self.emit(t, a["so_tk"], cp["so_tk"], int(round(typical * j, -3)), "ord_regular")
                    t += self.rng.expovariate(1.0 / gap)
            for t in self.poisson_times(p["oneoff_per_week"], t0, t1):
                pool = self.merchant if self.rng.random() < p["oneoff_merchant_share"] else self.people
                cp = self.pick(pool, t, exclude=a["so_tk"])
                if cp is not None:
                    self.emit(t, a["so_tk"], cp["so_tk"], self.logu(p["oneoff_amount"]), "ord_oneoff")
        for m in self.merchant:
            for t in self.poisson_times(p["merchant_out_per_week"], self.start(m), float(HORIZON)):
                pool = self.merchant if self.rng.random() < 0.5 else self.personal
                cp = self.pick(pool, t, exclude=m["so_tk"])
                if cp is not None:
                    self.emit(t, m["so_tk"], cp["so_tk"], self.logu(p["merchant_out_amount"]), "merchant_out")

    # -- scam flows --------------------------------------------------------------------------------------------------
    def active_from(self, a: dict) -> float:
        return float(self.hijack_day(a) - 1) if a["gt_role"] == "hijacked_account" else self.start(a)

    def ring_target(self, a: dict, t: float) -> dict | None:
        ring = [x for x in self.rings.get(a["gt_ring_id"], []) if x["so_tk"] != a["so_tk"] and self.start(x) <= t]
        orgs = [x for x in ring if x["gt_role"] == "scam_organizer"]
        mules = [x for x in ring if x["gt_role"] == "scam_mule"]
        if orgs and (not mules or self.rng.random() < self.p["forward_to_organizer_prob"]):
            return self.rng.choice(orgs)
        return self.rng.choice(mules) if mules else None

    def scam(self) -> None:
        p = self.p
        scam_reps: dict[str, list[dict]] = {}
        for r in self.reports:
            if int(r.get("gt_is_scam", 0)):
                scam_reps.setdefault(r["so_tk"], []).append(r)
        intermediary: dict[str, dict] = {}
        first_victim: dict[str, float] = {}
        for a in self.accounts:
            if not a["gt_is_scam"]:
                continue
            sid, reps = a["so_tk"], scam_reps.get(a["so_tk"], [])
            collecting = a["gt_role"] in ("scam_mule", "hijacked_account")
            act = self.active_from(a)
            victims: list[tuple[float, str, int, str]] = []  # time, victim, amount, scenario
            for r in reps:
                t_rep = float(r["tao_luc"])
                first_victim[sid] = min(first_victim.get(sid, t_rep), t_rep)
                v = self.pick(self.personal, t_rep)
                if v is None:
                    continue
                if self.rng.random() < p["victim_went_ahead"]:
                    victims.append((t_rep + self.rng.uniform(*p["victim_delay_days"]), v["so_tk"], int(r["so_tien"]),
                                    r.get("gt_kich_ban", "")))
                elif r.get("gt_kich_ban") in p["bait_scenarios"] and self.rng.random() < p["bait_prob"]:
                    self.emit(t_rep - self.rng.uniform(*p["bait_lead_days"]), sid, v["so_tk"],
                              self.logu(p["bait_amount"]), "scam_bait")  # bait paid, the customer stopped
            if reps:
                n_unrep = int(round(len(victims) * p["unreported_victims_ratio"]))
                lo = max(act, float(reps[0]["tao_luc"]) - p["unreported_margin_days"])
                hi = min(float(HORIZON) - 1e-3, float(reps[-1]["tao_luc"]) + p["unreported_margin_days"])
                for _ in range(n_unrep if hi > lo else 0):
                    t = self.rng.uniform(lo, hi)
                    v = self.pick(self.personal, t)
                    if v is not None:
                        victims.append((t, v["so_tk"], self.logu(p["victim_amount"]),
                                        self.rng.choice(reps).get("gt_kich_ban", "")))
            victims.sort()
            for t, v, amount, scen in victims:
                if scen in p["bait_scenarios"] and self.rng.random() < p["bait_prob"]:
                    self.emit(t - self.rng.uniform(*p["bait_lead_days"]), sid, v, self.logu(p["bait_amount"]),
                              "scam_bait")
                if not self.emit(t, v, sid, amount, "scam_victim"):
                    continue
                first_victim[sid] = min(first_victim.get(sid, t), t)
                if self.rng.random() < p["refund_prob"]:
                    self.emit(t + self.rng.uniform(*p["refund_delay_days"]), sid, v,
                              int(round(amount * self.rng.uniform(*p["refund_share"]), -3)), "scam_refund")
                if not collecting:
                    continue  # organizers cash out off-platform
                tf = t + self.rng.uniform(*p["forward_delay_days"])
                fwd = int(round(amount * self.rng.uniform(*p["forward_share"]), -3))
                if self.rng.random() < p["forward_direct_prob"]:
                    tgt = self.ring_target(a, tf)
                    if tgt is not None:
                        self.emit(tf, sid, tgt["so_tk"], fwd, "scam_forward_direct")
                elif self.rng.random() >= p["forward_offplatform_share"]:
                    if sid not in intermediary:
                        intermediary[sid] = self.pick(self.personal, act) or self.rng.choice(self.personal)
                    mid = intermediary[sid]
                    if self.emit(tf, sid, mid["so_tk"], fwd, "scam_forward_to_intermediary"):
                        t2 = tf + self.rng.uniform(*p["intermediary_delay_days"])
                        tgt = self.ring_target(a, t2)
                        if tgt is not None:
                            self.emit(t2, mid["so_tk"], tgt["so_tk"], int(round(fwd * 0.98, -3)),
                                      "scam_forward_from_intermediary")
            # ordinary life of a scam account: pays merchants and people, receives small transfers
            for t in self.poisson_times(self.rng.uniform(*p["scam_life_per_week"]), act, float(HORIZON)):
                pool = self.merchant if self.rng.random() < p["scam_life_merchant_share"] else self.personal
                cp = self.pick(pool, t)
                if cp is not None:
                    self.emit(t, sid, cp["so_tk"], self.logu(p["scam_life_amount"]), "scam_ordinary_out")
            for t in self.poisson_times(self.rng.uniform(*p["scam_small_in_per_week"]), act, float(HORIZON)):
                cp = self.pick(self.personal, t)
                if cp is not None:
                    self.emit(t, cp["so_tk"], sid, self.logu(p["scam_small_in_amount"]), "scam_ordinary_in")
            if a["gt_role"] in ("scam_organizer", "scam_mule") and self.rng.random() < p["camouflage_prob"]:
                t = self.rng.uniform(act, float(HORIZON))
                cp = self.pick(self.personal + self.merchant, t)
                if cp is not None:
                    self.emit(t, sid, cp["so_tk"], self.logu(p["camouflage_amount"]), "scam_camouflage")
        # seeding: a small transfer from the ring 1-10 days before a mule's first victim
        for a in self.accounts:
            if a["gt_role"] != "scam_mule" or a["so_tk"] not in first_victim or self.rng.random() >= p["seeding_prob"]:
                continue
            fv = first_victim[a["so_tk"]]
            t = max(self.start(a), fv - self.rng.uniform(*p["seeding_lag_days"]))
            src = [x for x in self.rings.get(a["gt_ring_id"], []) if x["so_tk"] != a["so_tk"] and self.start(x) <= t
                   and (x["gt_role"] == "scam_organizer" or x["created_day"] < a["created_day"])]
            if src and t < fv:
                self.emit(t, self.rng.choice(src)["so_tk"], a["so_tk"], self.logu(p["seeding_amount"]),
                          "scam_seeding")

    def run(self) -> list[dict[str, Any]]:
        self.ordinary()
        self.scam()
        self.rows.sort(key=lambda r: (round(r[0], 5), r[1], r[2], r[3], r[4]))
        out = []
        for i, (t, src, dst, amount, kind) in enumerate(self.rows, 1):
            t = min(round(t, 5), HORIZON - 1e-5)
            day = int(math.floor(t)) + 1
            out.append({"id": i, "day": day, "t": round(t - (day - 1), 5), "from": src, "to": dst, "amount": amount,
                        "gt_kind": kind})
        return out


def generate_transfers(data: dict[str, Any], params: dict[str, Any] | None = None,
                       seed: int | None = None) -> list[dict[str, Any]]:
    """All transfers of one preset, sorted by time. `params` overrides PARAMS keys (generator stress only)."""
    return _Gen(data, {**PARAMS, **(params or {})}, int(data["seed"] if seed is None else seed)).run()


def summary(data: dict[str, Any], transfers: list[dict[str, Any]]) -> dict[str, Any]:
    acc = {a["so_tk"]: a for a in data["accounts"]}
    first_victim: dict[str, float] = {}
    for r in data["reports"]:
        if int(r.get("gt_is_scam", 0)):
            first_victim[r["so_tk"]] = min(first_victim.get(r["so_tk"], 9e9), float(r["tao_luc"]))
    for x in transfers:
        if x["gt_kind"] == "scam_victim":
            first_victim[x["to"]] = min(first_victim.get(x["to"], 9e9), abs_time(x))
    seeded, paid_by_scam = set(), set()
    for x in transfers:
        src, dst = acc[x["from"]], acc[x["to"]]
        if (dst["gt_role"] == "scam_mule" and src["gt_is_scam"] and src.get("gt_ring_id") == dst["gt_ring_id"]
                and abs_time(x) < first_victim.get(dst["so_tk"], 9e9)):
            seeded.add(dst["so_tk"])
        if src["gt_is_scam"] and not dst["gt_is_scam"]:
            paid_by_scam.add(dst["so_tk"])
    mules = [a for a in data["accounts"] if a["gt_role"] == "scam_mule"]
    ordinary = [a for a in data["accounts"] if not a["gt_is_scam"]]
    return {
        "n_transfers": len(transfers),
        "by_kind": dict(sorted(Counter(x["gt_kind"] for x in transfers).items())),
        "mules_with_ring_inflow_before_first_victim": [len(seeded), len(mules)],
        "ordinary_ever_paid_by_scam_account": [len(paid_by_scam), len(ordinary)],
    }


def write_transfers(path: Path, transfers: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for x in transfers:
            f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_transfers(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    for name in args.presets:
        data = load_dataset(args.src / name)
        require_v2(data, "e7.gen_transfers")
        transfers = generate_transfers(data)
        write_transfers(args.out / name / "transfers.jsonl", transfers)
        print(json.dumps({"preset": name, "seed": data["seed"], **summary(data, transfers)}), flush=True)


if __name__ == "__main__":
    main()
