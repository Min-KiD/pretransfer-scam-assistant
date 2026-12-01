"""Experiment U3, rejected (EXPERIMENTS.md, U3): the app does not import this module.

Money-flow facts and one fixed warning rule over the transfer history. Reads no `gt_` field.

Times are absolute days on the reports' `tao_luc` clock: a transfer row {"day", "t"} happened at `day - 1 + t`. Every
query at time `day` sees only transfers strictly before it.

    money_score(A) = max over red accounts R of (received by A from R - sent by A to R), last `window` days, >= 0

Red means staff-confirmed (`da_xac_nhan` in label_events) at the query time; `red_at_day` maps each red account to
the time from which it counts as red. Money sent to a red account never raises the score: that is a victim.
The rule warns when money_score >= T; T is the only free number (picked on days 56-70, see e7/money_replay.py).
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

Flow = tuple[float, str, int]  # (time, counterparty, amount)


@dataclass
class TransferIndex:
    inflow: dict[str, list[Flow]] = field(default_factory=dict)   # receiver -> sorted (time, sender, amount)
    outflow: dict[str, list[Flow]] = field(default_factory=dict)  # sender -> sorted (time, receiver, amount)
    first_paid: dict[tuple[str, str], float] = field(default_factory=dict)  # (sender, receiver) -> first time
    created_day: dict[str, int] = field(default_factory=dict)


def build_index(transfers: Iterable[Mapping[str, Any]], accounts: Iterable[Mapping[str, Any]] = ()) -> TransferIndex:
    """transfers: rows with day, t, from, to, amount. accounts (optional): rows with so_tk and created_day."""
    idx = TransferIndex(created_day={str(a["so_tk"]): int(a["created_day"]) for a in accounts})
    for x in transfers:
        t, src, dst, amount = float(x["day"]) - 1 + float(x["t"]), str(x["from"]), str(x["to"]), int(x["amount"])
        idx.inflow.setdefault(dst, []).append((t, src, amount))
        idx.outflow.setdefault(src, []).append((t, dst, amount))
        key = (src, dst)
        idx.first_paid[key] = min(idx.first_paid.get(key, t), t)
    for d in (idx.inflow, idx.outflow):
        for flows in d.values():
            flows.sort()
    return idx


def _window(flows: list[Flow], lo: float, hi: float) -> list[Flow]:
    """Flows with lo <= time < hi."""
    return flows[bisect_left(flows, (lo,)):bisect_left(flows, (hi,))]


def profile(idx: TransferIndex, so_tk: str, day: float) -> dict[str, Any]:
    """Facts for display only. opened_days uses created_day when the index has it, else the first transfer seen."""
    ins = _window(idx.inflow.get(so_tk, []), day - 30, day)
    outs = _window(idx.outflow.get(so_tk, []), day - 30, day)
    seen = [f[0][0] for f in (idx.inflow.get(so_tk, []), idx.outflow.get(so_tk, [])) if f and f[0][0] < day]
    first_seen_day = int(min(seen)) + 1 if seen else None
    opened = (int(day) + 1 - idx.created_day[so_tk] if so_tk in idx.created_day
              else (int(day) + 1 - first_seen_day if first_seen_day is not None else None))
    return {"opened_days": opened, "in_30d_count": len(ins), "in_30d_senders": len({s for _, s, _ in ins}),
            "out_30d_count": len(outs), "first_seen_day": first_seen_day}


def has_paid(idx: TransferIndex, sender: str, receiver: str, day: float) -> bool:
    """You have transferred to this account before."""
    return idx.first_paid.get((sender, receiver), float("inf")) < day


def _net_from_red(idx: TransferIndex, so_tk: str, red_at_day: Mapping[str, float], day: float,
                  window: float) -> dict[str, int]:
    """Received from R minus sent to R, for each account R red at `day` that paid so_tk in the window."""
    lo = day - window
    net: dict[str, int] = {}
    for _, src, amount in _window(idx.inflow.get(so_tk, []), lo, day):
        if red_at_day.get(src, float("inf")) <= day:
            net[src] = net.get(src, 0) + amount
    if net:
        for _, dst, amount in _window(idx.outflow.get(so_tk, []), lo, day):
            if dst in net:
                net[dst] -= amount
    return net


def money_score(idx: TransferIndex, so_tk: str, red_at_day: Mapping[str, float], day: float, window: float = 30) -> int:
    """Largest (received from R - sent to R) over accounts R red at `day`, last `window` days; 0 when none."""
    return max(0, max(_net_from_red(idx, so_tk, red_at_day, day, window).values(), default=0))


def money_source(idx: TransferIndex, so_tk: str, red_at_day: Mapping[str, float], day: float,
                 window: float = 30) -> str | None:
    """The red account behind money_score (largest net), for the staff queue; None when the score is 0."""
    net = _net_from_red(idx, so_tk, red_at_day, day, window)
    best = max(sorted(net), key=lambda s: net[s], default=None)
    return best if best is not None and net[best] > 0 else None


def money_warns(score: int, T: int) -> bool:
    return score >= T
