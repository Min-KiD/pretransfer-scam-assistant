"""The rule that puts a graph warning on an account: a clue shared directly with a staff-confirmed (red) account.

A clue is a phone number or a link domain carried by saved reports. For an account A and a set of clues C:

    score(A, C) = sum_{c in C} sum_{o in owners(c), o != A} w(c) * [o is red]
                  ---------------------------------------------------------
                  sum_{c in C} sum_{o in owners(c), o != A} w(c)

    w(c) = type weight * exp(-decay_per_day * days since c was last reported) / log(1 + deg(c)) ** rarity_power

deg(c) is the number of accounts carrying c, A included. Public numbers and domains (and subdomains of public domains)
never enter the index; a clue carried by more than `hub_cap` accounts, or by A alone, is skipped. Only red accounts add
to the numerator: an unconfirmed, yellow or staff-cleared neighbour only adds weight to the denominator, so risk never
passes through an account staff have not confirmed. It is e7/flow_eval.py's red-only PPR session score with the
multi-hop term removed and without its constant 0.70 factor.

Two uses, with the same score and threshold; in both, the account's other saved clues only dilute the score:
- session warning: the clues of the current session raise it (screenshot strings, chat text); nothing is written;
- persistent graph yellow: only clues of A carried by saved reports of at least `min_sessions` distinct reporters
  (customers; a report without one counts as its own) raise it.
Pure functions, no database: the app (e7/service.py) and the offline replay (e7/onestep_replay.py) share them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from core.lookup import normalise_account
from e7.graph_engine import _is_known_public_entity, normalise_domain, normalise_phone, normalise_public_entities

Clue = tuple[str, str]  # ("phone", "0987654321") or ("domain", "crypto-vip.site")


@dataclass(frozen=True)
class OneStepRule:
    threshold: float
    min_sessions: int = 2
    hub_cap: int = 45
    rarity_power: float = 2.0
    decay_per_day: float = 0.015
    phone_weight: float = 1.0
    domain_weight: float = 0.75


class PublicFilter:
    """Known public numbers and domains; a subdomain of a public domain is public too (m.shopee.vn)."""

    def __init__(self, raw: Any):
        self.exact = normalise_public_entities(raw)
        self.domains = tuple(sorted(v for t, v in self.exact if t == "domain"))

    def clues(self, phones: Iterable[str], domains: Iterable[str]) -> set[Clue]:
        out = {("phone", p) for p in (normalise_phone(x) for x in phones or ()) if p}
        out |= {("domain", d) for d in (normalise_domain(x) for x in domains or ()) if d}
        return {c for c in out if not _is_known_public_entity(c, self.exact, self.domains)}


@dataclass
class ClueIndex:
    """Who carries which clue, from saved reports. Times are in days. A report's reporter is its logged-in customer
    (U2); a report without one (before login, the offline replay) counts as a reporter of its own."""
    owners: dict[Clue, set[str]] = field(default_factory=dict)
    sessions: dict[str, dict[Clue, set[str]]] = field(default_factory=dict)  # account -> clue -> reporters
    latest: dict[Clue, float] = field(default_factory=dict)

    def add(self, so_tk: str, session: str, clues: Iterable[Clue], t: float) -> None:
        per_acc = self.sessions.setdefault(so_tk, {})
        for c in clues:
            self.owners.setdefault(c, set()).add(so_tk)
            per_acc.setdefault(c, set()).add(session)
            self.latest[c] = max(self.latest.get(c, t), t)

    def persistent_clues(self, so_tk: str, min_sessions: int) -> set[Clue]:
        return {c for c, s in self.sessions.get(so_tk, {}).items() if len(s) >= min_sessions}


def build_clue_index(reports: Iterable[dict[str, Any]], public: PublicFilter, *, day_seconds: float) -> ClueIndex:
    """reports: dicts with so_tk, sdt, link, tao_luc, khach (the customer, may be NULL) and session_id (the report
    id when absent). The reporter is khach, else the session: one customer's sessions count once."""
    idx = ClueIndex()
    for r in reports:
        so_tk = normalise_account(str(r["so_tk"]))
        clues = public.clues(r.get("sdt") or (), r.get("link") or ())
        if so_tk and clues:
            who = f"khach:{r['khach']}" if r.get("khach") else str(r.get("session_id") or r.get("id"))
            idx.add(so_tk, who, clues, float(r.get("tao_luc") or 0.0) / day_seconds)
    return idx


def one_step_score(idx: ClueIndex, so_tk: str, clues: Iterable[Clue], red: set[str], now: float,
                   rule: OneStepRule, dilute: Iterable[Clue] = ()) -> tuple[float, list[dict[str, Any]]]:
    """The score above, and the clues shared with red accounts (for staff): type, value, red owners, deg, weight.
    Clues in `dilute` (and not in `clues`) add to the denominator only: they can lower the score, never raise it."""
    num = den = 0.0
    shared: list[dict[str, Any]] = []
    clues = set(clues)
    for c in sorted(clues | set(dilute)):
        owners = idx.owners.get(c, set())
        deg = len(owners | {so_tk})
        if deg < 2 or deg > rule.hub_cap:
            continue
        age = max(0.0, now - idx.latest.get(c, now))
        w = ((rule.phone_weight if c[0] == "phone" else rule.domain_weight) * math.exp(-rule.decay_per_day * age)
             / math.log(1.0 + deg) ** rule.rarity_power)
        others = owners - {so_tk}
        den += w * len(others)
        reds = sorted(others & red) if c in clues else []
        num += w * len(reds)
        if reds:
            shared.append({"loai": c[0], "gia_tri": c[1], "tk_do": reds, "so_tk_dung_chung": deg, "trong_so": round(w, 5)})
    return (num / den if den > 0 else 0.0), shared


def session_score(idx: ClueIndex, so_tk: str, session_clues: Iterable[Clue], red: set[str], now: float,
                  rule: OneStepRule) -> tuple[float, list[dict[str, Any]]]:
    """Warning for this session only: its own clues raise the score, the account's saved clues dilute it."""
    return one_step_score(idx, so_tk, session_clues, red, now, rule, dilute=idx.sessions.get(so_tk, {}).keys())


def persistent_score(idx: ClueIndex, so_tk: str, red: set[str], now: float,
                     rule: OneStepRule) -> tuple[float, list[dict[str, Any]]]:
    """Graph yellow written to the account: only clues carried by >= min_sessions saved sessions raise the score."""
    return one_step_score(idx, so_tk, idx.persistent_clues(so_tk, rule.min_sessions), red, now, rule,
                          dilute=idx.sessions.get(so_tk, {}).keys())


def qualifies(score_and_shared: tuple[float, list[dict[str, Any]]], rule: OneStepRule) -> bool:
    score, shared = score_and_shared
    return bool(shared) and score >= rule.threshold
