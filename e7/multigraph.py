"""Multi-relation account graph engine (4 edge types: phone, domain, backup_acc, directed transfer).

Provides:
- In-RAM adjacency index backed by SQLite (`graph_edges`, `graph_node_scores`, `graph_clusters`).
- Bounded BFS neighborhood discovery (`affected_neighborhood`, 2-3 hops along risk-valid directions only).
- Per-relation absorbing-seed fading-ink PPR (`compute_local_propagation`) with cleared-account barriers.
- One shared 12-feature extractor (`FEATURE_NAMES`) used identically by offline training, hot-path live session
  scoring (`score_live_session`), and background BFS updates.
- Multi-source Dijkstra evidence paths across all 4 edge types (`extract_evidence_paths`).
- Weighted multi-layer Louvain community detection (`compute_multilayer_clusters`).
"""
from __future__ import annotations

import heapq
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import networkx as nx

from core.lookup import normalise_account
from e7.graph_engine import mask_entity, normalise_domain, normalise_phone
from e7.one_step import PublicFilter

DAY = 86400.0
RED, YELLOW, BY_GRAPH, CLEARED_BY = "da_xac_nhan", "dang_bi_bao_cao", "do_thi_tu_dong", "nhan_vien_go"

# Fixed 12-feature contract shared across offline training, hot-path session scoring, and background BFS updates.
FEATURE_NAMES: tuple[str, ...] = (
    "ppr_phone",
    "ppr_domain",
    "ppr_backup",
    "ppr_transfer_out",
    "ppr_co_collector",
    "red_1hop_count",
    "red_2hop_count",
    "distinct_clue_types_to_red",
    "rep_unique_customers",
    "rep_scam_count",
    "rep_scam_ratio",
    "rep_stop_ratio",
)
# Monotonic constraints for HistGradientBoostingClassifier:
# every graph propagation signal and report count/ratio signal is non-decreasing so a chat-missed prior report
# (rep_unique_customers >= 1, rep_scam_count == 0) can never suppress strong confirmed-red graph links.
MONOTONIC_CST: tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

# Explicit context regex for extracting backup/secondary bank account numbers from plain Vietnamese chat text
# without false-matching money amounts or phone numbers.
_BACKUP_ACC_RE = re.compile(
    r"(?i)(?:số\s*tài\s*khoản|số\s*tk|stk|tài\s*khoản\s*(?:phụ|mới|dự\s*phòng|khác)|"
    r"tk\s*(?:phụ|mới|dự\s*phòng|khác)|số\s*dự\s*phòng|"
    r"chuyển\s*(?:sang|qua|vào)\s*(?:số\s*tài\s*khoản|số\s*tk|tk|stk))\s*"
    r"[:#\-]?\s*(\d{8,19})(?!\d)(?!\s*(?:đ\b|đồng|vnd|vnđ|k\b|nghìn|ngàn|tr\b|triệu|trăm|%))"
)


def _is_date_digits(acc: str) -> bool:
    """Eight digits that read as a calendar date (ddmmyyyy or yyyymmdd): a date, not an account."""
    if len(acc) != 8:
        return False
    for d, m, y in ((acc[:2], acc[2:4], acc[4:]), (acc[6:], acc[4:6], acc[:4])):
        if 1 <= int(d) <= 31 and 1 <= int(m) <= 12 and 1900 <= int(y) <= 2100:
            return True
    return False


def _is_round_amount(acc: str) -> bool:
    """A money amount in plain digits ("20000000", "50000000"): at most 3 significant digits followed by at least 4
    zeros. Leading zeros are kept in account numbers, so only the digits between them count."""
    body = acc.strip("0")
    return len(body) <= 3 and len(acc) - len(acc.rstrip("0")) >= 4 and acc[:1] != "0"


def _backup_candidates(
    raw: Iterable[str],
    exclude_account: str,
    exclude_phones: Iterable[str],
    exclude_accounts: Iterable[str],
) -> list[str]:
    """Account numbers worth linking: 8 to 19 digits, not a date, not the receiver, a phone of the story, or one of
    the customer's own accounts."""
    excl = {normalise_account(x) for x in (exclude_account, *exclude_accounts) if x}
    phones = {normalise_phone(p) for p in exclude_phones if p}
    out: set[str] = set()
    for m in raw:
        acc = normalise_account(str(m))
        if not acc or len(acc) < 8 or len(acc) > 19 or _is_date_digits(acc):
            continue
        if acc in excl or acc in phones or _is_round_amount(acc):
            continue
        out.add(acc)
    return sorted(out)


def extract_backup_accounts_from_text(
    text: str,
    *,
    exclude_account: str = "",
    exclude_phones: Iterable[str] = (),
    exclude_accounts: Iterable[str] = (),
) -> list[str]:
    """Secondary bank account numbers explicitly named in plain customer text ("stk ...", "tài khoản phụ ...").
    Not amounts, dates, phone numbers, the receiver or the customer's own accounts (`exclude_accounts`)."""
    if not text or not text.strip():
        return []
    return _backup_candidates(_BACKUP_ACC_RE.findall(text), exclude_account, exclude_phones, exclude_accounts)


def normalise_backup_accounts(
    raw_accounts: Iterable[str],
    *,
    exclude_account: str = "",
    exclude_phones: Iterable[str] = (),
    exclude_accounts: Iterable[str] = (),
) -> list[str]:
    """Normalise screenshot/stored backup account strings, dropping the receiver, phones, dates and the customer's own
    accounts."""
    return _backup_candidates(raw_accounts or (), exclude_account, exclude_phones, exclude_accounts)


@dataclass(frozen=True)
class MultiGraphConfig:
    hub_cap: int = 45
    transfer_hub_cap: int = 25
    co_collector_hub_cap: int = 12
    min_transfer_amount: int = 1_000_000
    co_collector_min_amount: int = 2_000_000
    rarity_power: float = 2.0
    decay_per_day: float = 0.015
    ppr_alpha: float = 0.70
    ppr_iters: int = 15
    clue_damp: float = 0.05
    transfer_damp: float = 0.30
    max_hops: int = 3
    bfs_max_nodes: int = 500
    weight_phone: float = 1.0
    weight_domain: float = 0.75
    weight_backup: float = 1.5
    weight_transfer: float = 0.85
    weight_co_collector: float = 0.65
    day_seconds: float = DAY
    louvain_resolution: float = 1.75
    louvain_seed: int = 42


def _reporter_key(row: Mapping[str, Any]) -> str:
    if row.get("khach"):
        return f"khach:{row['khach']}"
    return f"phien:{row.get('session_id') or row.get('id')}"


def _money_str(amount: int | float) -> str:
    return f"{int(round(amount)):,}".replace(",", ".") + "đ"


@dataclass
class LiveScoreResult:
    so_tk: str
    risk_score: float
    features: dict[str, float]
    contributions: dict[str, float]
    direct_red_clues: list[dict[str, Any]]
    direct_red_backups: list[str]
    has_red_link: bool


class MultiRelationGraph:
    """In-RAM 4-relation account graph supporting incremental edge ingestion, bounded BFS local updates,
    multi-relation absorbing-seed PPR, 12-feature extraction, Dijkstra evidence paths, and Louvain clustering."""

    def __init__(
        self,
        public_filter: PublicFilter,
        config: MultiGraphConfig = MultiGraphConfig(),
    ):
        self.public = public_filter
        self.config = config
        self.clear()

    def clear(self) -> None:
        # Clue bipartite indices: (kind, val) -> {so_tk: {reporters: set[str], last_ts: float}}
        self.clue_accounts: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        self.account_clues: dict[str, set[tuple[str, str]]] = {}
        self.clue_last_ts: dict[tuple[str, str], float] = {}

        # Backup account symmetric edges: a -> {b: {reporters: set[str], count: int, last_ts: float}}
        self.backup_adj: dict[str, dict[str, dict[str, Any]]] = {}

        # Directed transfer edges: src -> {dst: {amount: int, count: int, last_ts: float}}
        self.transfer_out: dict[str, dict[str, dict[str, Any]]] = {}
        self.transfer_in: dict[str, dict[str, dict[str, Any]]] = {}
        # Incremental O(1) index of significant net transfers (>= min_transfer_amount):
        # dst -> {src: (net_amount, last_ts)} and src -> {dst: (net_amount, last_ts)}
        self.net_in_sig: dict[str, dict[str, tuple[int, float]]] = {}
        self.net_out_sig: dict[str, dict[str, tuple[int, float]]] = {}

        # Report aggregates per account (for the 4 report features + cluster summary)
        self.report_rows: dict[str, list[dict[str, Any]]] = {}
        self.seen_report_ids: set[Any] = set()

        # Account labels & metadata
        self.account_meta: dict[str, dict[str, Any]] = {}
        self.red_accounts: set[str] = set()
        self.cleared_accounts: set[str] = set()
        self.cleared_at: dict[str, float] = {}

        # Cached computed outputs (synchronized with SQLite graph_node_scores / graph_clusters)
        self.node_scores: dict[str, dict[str, Any]] = {}
        self.clusters: list[dict[str, Any]] = []
        self.filtered_hubs: list[dict[str, Any]] = []
        self.latest_ts: float = 0.0

    # ------------------------------------------------------------------ ingestion (incremental or bulk)
    def set_account_label(
        self,
        so_tk: str,
        nhan: str,
        dat_boi: str = "",
        *,
        chu_tk: str | None = None,
        cap_nhat: float = 0.0,
    ) -> None:
        so_tk = normalise_account(so_tk)
        if not so_tk:
            return
        prev = self.account_meta.get(so_tk, {})
        self.account_meta[so_tk] = {
            "so_tk": so_tk,
            "nhan": nhan,
            "dat_boi": dat_boi,
            "chu_tk": chu_tk if chu_tk is not None else prev.get("chu_tk"),
            "cap_nhat": float(cap_nhat or prev.get("cap_nhat") or 0.0),
        }
        if nhan == RED:
            self.red_accounts.add(so_tk)
            self.cleared_accounts.discard(so_tk)
            self.cleared_at.pop(so_tk, None)
        elif nhan == "moi" and dat_boi == CLEARED_BY:
            self.red_accounts.discard(so_tk)
            self.cleared_accounts.add(so_tk)
            self.cleared_at[so_tk] = float(cap_nhat or 0.0)
        else:
            self.red_accounts.discard(so_tk)
            self.cleared_accounts.discard(so_tk)
            self.cleared_at.pop(so_tk, None)

    def add_report(self, row: Mapping[str, Any]) -> set[str]:
        """Incrementally ingest one report row; returns the accounts directly touched."""
        rid = row.get("id") or row.get("session_id")
        if rid is not None and rid in self.seen_report_ids:
            # Update `nut` if the customer pressed a decision button after the report was first saved
            so_tk = normalise_account(str(row.get("so_tk") or ""))
            for r in self.report_rows.get(so_tk, ()):
                if (r.get("id") or r.get("session_id")) == rid:
                    r["nut"] = row.get("nut")
                    break
            return {so_tk} if so_tk else set()

        so_tk = normalise_account(str(row.get("so_tk") or ""))
        if not so_tk:
            return set()
        if rid is not None:
            self.seen_report_ids.add(rid)

        ts = float(row.get("tao_luc") or row.get("day") or 0.0)
        if ts > self.latest_ts:
            self.latest_ts = ts
        who = _reporter_key(row)
        touched: set[str] = {so_tk}

        phones = [p for raw in (row.get("sdt") or row.get("phones") or ()) if (p := normalise_phone(raw))]
        domains = [d for raw in (row.get("link") or row.get("domains") or ()) if (d := normalise_domain(raw))]
        backups = normalise_backup_accounts(
            row.get("tk_phu") or row.get("backup_accounts") or (),
            exclude_account=so_tk,
            exclude_phones=phones,
        )

        # Store compact report summary for report features and cluster details
        self.report_rows.setdefault(so_tk, []).append({
            "id": row.get("id"),
            "session_id": row.get("session_id"),
            "so_tk": so_tk,
            "muc": row.get("muc", "chua_du_can_cu"),
            "kich_ban": row.get("kich_ban"),
            "nut": row.get("nut"),
            "khach": row.get("khach"),
            "reporter": who,
            "sdt": phones,
            "link": domains,
            "tk_phu": backups,
            "tao_luc": ts,
            "san_kho_phan_biet": row.get("san_kho_phan_biet"),
        })

        # Add phone & domain clue edges
        for clue in self.public.clues(phones, domains):
            acc_map = self.clue_accounts.setdefault(clue, {})
            entry = acc_map.setdefault(so_tk, {"reporters": set(), "last_ts": ts})
            entry["reporters"].add(who)
            if ts > entry["last_ts"]:
                entry["last_ts"] = ts
            self.account_clues.setdefault(so_tk, set()).add(clue)
            if ts > self.clue_last_ts.get(clue, 0.0):
                self.clue_last_ts[clue] = ts
            if len(acc_map) <= self.config.hub_cap:
                touched.update(acc_map.keys())

        # Add backup account symmetric edges
        for b in backups:
            for u, v in ((so_tk, b), (b, so_tk)):
                adj = self.backup_adj.setdefault(u, {})
                entry = adj.setdefault(v, {"reporters": set(), "count": 0, "last_ts": ts})
                entry["reporters"].add(who)
                entry["count"] += 1
                if ts > entry["last_ts"]:
                    entry["last_ts"] = ts
            touched.add(b)

        return touched

    def add_transfer(
        self,
        src: str,
        dst: str,
        amount: int | float,
        ts: float,
    ) -> set[str]:
        """Incrementally ingest one directed transfer `src -> dst`."""
        u = normalise_account(str(src or ""))
        v = normalise_account(str(dst or ""))
        amt = int(round(float(amount or 0)))
        if not u or not v or u == v or amt <= 0:
            return set()
        ts_f = float(ts or 0.0)
        if ts_f > self.latest_ts:
            self.latest_ts = ts_f

        out_entry = self.transfer_out.setdefault(u, {}).setdefault(v, {"amount": 0, "count": 0, "last_ts": ts_f})
        out_entry["amount"] += amt
        out_entry["count"] += 1
        if ts_f > out_entry["last_ts"]:
            out_entry["last_ts"] = ts_f

        in_entry = self.transfer_in.setdefault(v, {}).setdefault(u, {"amount": 0, "count": 0, "last_ts": ts_f})
        in_entry["amount"] += amt
        in_entry["count"] += 1
        if ts_f > in_entry["last_ts"]:
            in_entry["last_ts"] = ts_f

        # Keep O(1) net significant transfer indices updated for both directions (u->v and v->u)
        self._sync_net_sig_pair(u, v)
        self._sync_net_sig_pair(v, u)

        return {u, v}

    def _sync_net_sig_pair(self, src: str, dst: str) -> None:
        net, ts = self._net_transfer_out(src, dst)
        if net >= self.config.min_transfer_amount:
            self.net_out_sig.setdefault(src, {})[dst] = (net, ts)
            self.net_in_sig.setdefault(dst, {})[src] = (net, ts)
        else:
            if src in self.net_out_sig:
                self.net_out_sig[src].pop(dst, None)
            if dst in self.net_in_sig:
                self.net_in_sig[dst].pop(src, None)

    def load_all(
        self,
        accounts: Iterable[Mapping[str, Any]],
        reports: Iterable[Mapping[str, Any]],
        transfers: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        """Full in-RAM rebuild from raw rows (used on startup, seed/reset, and offline training)."""
        self.clear()
        for a in accounts:
            self.set_account_label(
                a["so_tk"],
                a.get("nhan", "moi"),
                a.get("dat_boi", ""),
                chu_tk=a.get("chu_tk"),
                cap_nhat=float(a.get("cap_nhat") or 0.0),
            )
        for r in reports:
            self.add_report(r)
        for x in transfers:
            self.add_transfer(
                x.get("tu") or x.get("from", ""),
                x.get("den") or x.get("to", ""),
                x.get("so_tien") if "so_tien" in x else x.get("amount", 0),
                x.get("tao_luc") if "tao_luc" in x else x.get("ts", 0.0),
            )
        self._refresh_filtered_hubs()

    # ------------------------------------------------------------------ edge helpers & hub filters
    def _age_days(self, ts: float, now_ts: float) -> float:
        return max(0.0, (now_ts - ts) / self.config.day_seconds)

    def _decay(self, ts: float, now_ts: float) -> float:
        return math.exp(-self.config.decay_per_day * self._age_days(ts, now_ts))

    def _is_valid_clue(self, clue: tuple[str, str]) -> bool:
        accs = self.clue_accounts.get(clue)
        if not accs:
            return False
        deg = len(accs)
        return 2 <= deg <= self.config.hub_cap

    def _clue_weight(self, clue: tuple[str, str], now_ts: float) -> float:
        accs = self.clue_accounts.get(clue)
        if not accs:
            return 0.0
        deg = len(accs)
        if deg < 2 or deg > self.config.hub_cap:
            return 0.0
        base = self.config.weight_phone if clue[0] == "phone" else self.config.weight_domain
        ts = self.clue_last_ts.get(clue, now_ts)
        return base * self._decay(ts, now_ts) / (math.log(1.0 + deg) ** self.config.rarity_power)

    def _backup_weight(self, u: str, v: str, now_ts: float) -> float:
        entry = self.backup_adj.get(u, {}).get(v)
        if not entry:
            return 0.0
        deg_u = len(self.backup_adj.get(u, {}))
        deg_v = len(self.backup_adj.get(v, {}))
        if deg_u > self.config.hub_cap or deg_v > self.config.hub_cap:
            return 0.0
        deg = max(deg_u, deg_v)
        return self.config.weight_backup * self._decay(entry["last_ts"], now_ts) / math.log(1.0 + deg + 1.0)

    def _net_transfer_out(self, src: str, dst: str) -> tuple[int, float]:
        out_e = self.transfer_out.get(src, {}).get(dst)
        if not out_e:
            return 0, 0.0
        back_e = self.transfer_out.get(dst, {}).get(src)
        net = out_e["amount"] - (back_e["amount"] if back_e else 0)
        return max(0, net), out_e["last_ts"]

    def _valid_transfer_in_senders(self, dst: str) -> dict[str, tuple[int, float]]:
        """O(1) lookup of senders with net positive transfer >= min_transfer_amount into `dst`."""
        return self.net_in_sig.get(dst, {})

    def _transfer_out_weight(self, src: str, dst: str, now_ts: float) -> float:
        """Directed risk weight `src -> dst` (money sent from src to dst)."""
        if dst in self.cleared_accounts or src in self.cleared_accounts:
            return 0.0
        sig = self.net_out_sig.get(src, {}).get(dst)
        if sig is None:
            return 0.0
        net, ts = sig
        in_deg = len(self.transfer_in.get(dst, {}))
        if in_deg > self.config.transfer_hub_cap:
            return 0.0
        mag = min(3.0, math.log1p(net / 1_000_000.0))
        return self.config.weight_transfer * mag * self._decay(ts, now_ts) / math.log(2.0 + in_deg)

    def _refresh_filtered_hubs(self) -> list[dict[str, Any]]:
        hubs = []
        for (kind, val), accs in self.clue_accounts.items():
            deg = len(accs)
            if deg > self.config.hub_cap:
                hubs.append({
                    "type": kind,
                    "value_masked": mask_entity(kind, val),
                    "degree": deg,
                    "reason": "degree_cap",
                })
        hubs.sort(key=lambda h: (-h["degree"], h["value_masked"]))
        self.filtered_hubs = hubs
        return hubs

    def export_edges_rows(self, now_ts: float) -> list[dict[str, Any]]:
        """Serialize current multi-relation graph edges for SQLite `graph_edges` persistence."""
        rows: list[dict[str, Any]] = []
        # 1) phone & domain projected account-account edges (undirected stored canonically src < dst)
        for (kind, val), acc_map in self.clue_accounts.items():
            deg = len(acc_map)
            active = 1 if (2 <= deg <= self.config.hub_cap) else 0
            if not active:
                continue
            w = self._clue_weight((kind, val), now_ts)
            accs = sorted(acc_map.keys())
            for i in range(len(accs)):
                u = accs[i]
                for j in range(i + 1, len(accs)):
                    v = accs[j]
                    ts = max(acc_map[u]["last_ts"], acc_map[v]["last_ts"])
                    rows.append({
                        "src": u,
                        "dst": v,
                        "edge_type": kind,
                        "clue_val": val,
                        "weight": round(w, 6),
                        "count": 1,
                        "last_ts": ts,
                        "active": 1,
                    })
        # 2) backup_acc edges (undirected canonical src < dst)
        for u, nbrs in self.backup_adj.items():
            for v, entry in nbrs.items():
                if u >= v:
                    continue
                w = self._backup_weight(u, v, now_ts)
                rows.append({
                    "src": u,
                    "dst": v,
                    "edge_type": "backup_acc",
                    "clue_val": f"{u}|{v}",
                    "weight": round(w, 6),
                    "count": entry["count"],
                    "last_ts": entry["last_ts"],
                    "active": 1 if w > 0 else 0,
                })
        # 3) directed transfer edges (only net positive >= min_transfer_amount or red-adjacent)
        for u, nbrs in self.transfer_out.items():
            for v, entry in nbrs.items():
                net, ts = self._net_transfer_out(u, v)
                if net < self.config.min_transfer_amount:
                    continue
                w = self._transfer_out_weight(u, v, now_ts)
                rows.append({
                    "src": u,
                    "dst": v,
                    "edge_type": "transfer",
                    "clue_val": str(net),
                    "weight": round(w, 6),
                    "count": entry["count"],
                    "last_ts": ts,
                    "active": 1 if w > 0 else 0,
                })
        return rows

    # ------------------------------------------------------------------ bounded BFS neighborhood discovery
    def _risk_forward_neighbors(self, node: str, now_ts: float) -> dict[str, list[tuple[str, float, str]]]:
        """Outgoing risk-propagation edges from `node`: returns {nbr: [(edge_type, weight, label), ...]}."""
        out: dict[str, list[tuple[str, float, str]]] = {}

        def _add(nbr: str, etype: str, w: float, lbl: str) -> None:
            if nbr == node or w <= 0.0:
                return
            out.setdefault(nbr, []).append((etype, w, lbl))

        # phone & domain clues (undirected)
        for clue in sorted(self.account_clues.get(node, ())):  # sorted: a set's order moves with PYTHONHASHSEED
            w = self._clue_weight(clue, now_ts)
            if w <= 0.0:
                continue
            kind, val = clue
            lbl = f"{'SĐT' if kind == 'phone' else 'Link'} {mask_entity(kind, val)}"
            for nbr in self.clue_accounts[clue]:
                if nbr != node:
                    _add(nbr, kind, w, lbl)

        # backup account links (undirected)
        for nbr in self.backup_adj.get(node, ()):
            w = self._backup_weight(node, nbr, now_ts)
            if w > 0.0:
                _add(nbr, "backup_acc", w, f"TK phụ {nbr}")

        # directed transfer out (money forwarding: node -> dst) using O(1) significant net-out index
        for dst, (net, _) in self.net_out_sig.get(node, {}).items():
            w = self._transfer_out_weight(node, dst, now_ts)
            if w > 0.0:
                _add(dst, "transfer", w, f"Chuyển tiền {_money_str(net)}")

        # co-collector 2-step bridge: node -> collector <- other (strictly non-hub collector with large net inflows)
        co_min = self.config.co_collector_min_amount
        co_cap = self.config.co_collector_hub_cap
        for collector, (net_u, ts_u) in self.net_out_sig.get(node, {}).items():
            if net_u < co_min or collector in self.cleared_accounts:
                continue
            if len(self.transfer_in.get(collector, {})) > co_cap:
                continue
            senders = self._valid_transfer_in_senders(collector)
            big_senders = [(s, ts_v) for s, (n_v, ts_v) in senders.items() if n_v >= co_min]
            deg_c = len(big_senders)
            if deg_c < 2 or deg_c > co_cap:
                continue
            base_c = self.config.weight_co_collector / (math.log(1.0 + deg_c) ** self.config.rarity_power)
            for other, ts_v in big_senders:
                if other == node or other in self.cleared_accounts:
                    continue
                w = base_c * self._decay(min(ts_u, ts_v), now_ts)
                _add(other, "co_collector", w, f"Cùng chuyển về TK {collector}")

        return out

    def _risk_backward_neighbors(self, node: str, now_ts: float) -> set[str]:
        """Nodes that can send risk INTO `node` (used so BFS also gathers nearby red seeds)."""
        out: set[str] = set()
        for clue in self.account_clues.get(node, ()):
            if self._is_valid_clue(clue):
                out.update(self.clue_accounts[clue].keys())
        out.update(self.backup_adj.get(node, {}).keys())
        # Incoming net transfers into `node`: src -> node can transmit risk to `node`
        for src in self.net_in_sig.get(node, ()):
            if self._transfer_out_weight(src, node, now_ts) > 0.0:
                out.add(src)
        # Co-collector peers (symmetric, strictly non-hub large inflows only)
        co_min = self.config.co_collector_min_amount
        co_cap = self.config.co_collector_hub_cap
        for collector, (net_u, _) in self.net_out_sig.get(node, {}).items():
            if net_u < co_min or collector in self.cleared_accounts:
                continue
            if len(self.transfer_in.get(collector, {})) > co_cap:
                continue
            senders = self._valid_transfer_in_senders(collector)
            big = [s for s, (n_v, _) in senders.items() if n_v >= co_min]
            if 2 <= len(big) <= co_cap:
                out.update(big)
        out.discard(node)
        return out

    def affected_neighborhood(
        self,
        seeds: Iterable[str],
        now_ts: float,
        *,
        max_hops: int | None = None,
        max_nodes: int | None = None,
    ) -> set[str]:
        """Bounded BFS (2-3 hops) from changed seed accounts along risk-valid directions only.
        Never traverses backward to victims (`victim -> red`)."""
        hops_limit = self.config.max_hops if max_hops is None else max_hops
        node_limit = self.config.bfs_max_nodes if max_nodes is None else max_nodes
        start = sorted({normalise_account(s) for s in seeds if normalise_account(s)})
        visited: set[str] = set(start)
        q: deque[tuple[str, int]] = deque((s, 0) for s in start)

        while q and len(visited) < node_limit:
            u, d = q.popleft()
            if d >= hops_limit:
                continue
            # Forward risk neighbors (what `u` affects)
            fwd = self._risk_forward_neighbors(u, now_ts)
            ranked = sorted(
                ((nbr, sum(w for _, w, _ in edges)) for nbr, edges in fwd.items()),
                key=lambda x: -x[1],
            )
            for nbr, _ in ranked:
                if nbr not in visited:
                    visited.add(nbr)
                    if len(visited) >= node_limit:
                        break
                    q.append((nbr, d + 1))
        return visited

    # ------------------------------------------------------------------ multi-relation absorbing-seed PPR
    def _build_channel_incoming(
        self,
        nodes: set[str],
        now_ts: float,
        *,
        expand_backward: bool = True,
    ) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, list[tuple[str, float, str]]]]]:
        """Build incoming edge-weight maps per channel for `nodes`, plus unified forward map for Dijkstra.
        channels: phone, domain, backup_acc, transfer, co_collector.
        `incoming[channel][dst][src] = weight` means risk flows `src -> dst`."""
        channels = ("phone", "domain", "backup_acc", "transfer", "co_collector")
        incoming: dict[str, dict[str, dict[str, float]]] = {c: {} for c in channels}
        unified_fwd: dict[str, dict[str, list[tuple[str, float, str]]]] = {}

        # Include immediate backward risk sources of `nodes` so seeds right outside `nodes` still feed into `nodes`
        source_pool = set(nodes)
        if expand_backward:
            for u in sorted(nodes):
                for src in sorted(self._risk_backward_neighbors(u, now_ts)):
                    if src in self.red_accounts or src in source_pool:
                        source_pool.add(src)
                    else:
                        for src2 in sorted(self._risk_backward_neighbors(src, now_ts)):
                            if src2 in self.red_accounts:
                                source_pool.add(src)
                                source_pool.add(src2)
                                break

        for src in sorted(source_pool):
            fwd = self._risk_forward_neighbors(src, now_ts)
            for dst, edges in fwd.items():
                if dst not in source_pool:
                    continue
                unified_fwd.setdefault(src, {})[dst] = edges
                for etype, w, _ in edges:
                    dmap = incoming[etype].setdefault(dst, {})
                    dmap[src] = dmap.get(src, 0.0) + w
        return incoming, unified_fwd

    def _run_channel_ppr(
        self,
        incoming: dict[str, dict[str, float]],
        nodes: set[str],
        red_seeds: set[str],
        cleared: set[str],
        damp: float,
        *,
        exclude_self_seed: str | None = None,
    ) -> dict[str, float]:
        """Absorbing-seed fading-ink PPR on a single relation channel, bounded in [0, 1]."""
        seeds = red_seeds - ({exclude_self_seed} if exclude_self_seed else set())
        if not seeds:
            return {n: 0.0 for n in nodes}

        all_nodes = set(nodes) | set(incoming.keys())
        for dst_map in incoming.values():
            all_nodes.update(dst_map.keys())

        scores: dict[str, float] = {n: (1.0 if n in seeds else 0.0) for n in all_nodes}
        alpha = self.config.ppr_alpha
        for _ in range(self.config.ppr_iters):
            nxt: dict[str, float] = {}
            max_diff = 0.0
            for n in all_nodes:
                if n in seeds:
                    val = 1.0
                elif n in cleared:
                    val = 0.0
                else:
                    in_edges = incoming.get(n)
                    if not in_edges:
                        val = 0.0
                    else:
                        total_w = sum(in_edges.values()) + damp
                        weighted = sum(w * scores.get(src, 0.0) for src, w in in_edges.items())
                        val = min(1.0, alpha * (weighted / total_w))
                nxt[n] = val
                diff = abs(val - scores[n])
                if diff > max_diff:
                    max_diff = diff
            scores = nxt
            if max_diff < 1e-6:
                break
        return {n: scores.get(n, 0.0) for n in nodes}

    # ------------------------------------------------------------------ report aggregates (4 features)
    def report_features(self, so_tk: str, *, before_ts: float | None = None) -> dict[str, float]:
        """Compute the 4 report-derived features for `so_tk` strictly up to `before_ts` (if provided)."""
        rows = self.report_rows.get(so_tk, ())
        since = self.cleared_at.get(so_tk, 0.0)
        customers: set[str] = set()
        total = 0
        scam = 0
        stops = 0
        decided = 0
        for r in rows:
            ts = float(r.get("tao_luc") or 0.0)
            if ts <= since:
                continue
            if before_ts is not None and ts >= before_ts:
                continue
            total += 1
            customers.add(r["reporter"])
            if r.get("muc") == "giong_chieu_lua":
                scam += 1
            nut = r.get("nut")
            if nut:
                decided += 1
                if nut == "dung_lai":
                    stops += 1
        return {
            "rep_unique_customers": float(len(customers)),
            "rep_scam_count": float(scam),
            "rep_scam_ratio": float(scam / total) if total else 0.0,
            "rep_stop_ratio": float(stops / decided) if decided else 0.0,
        }

    # ------------------------------------------------------------------ shared 12-feature batch computation
    def compute_subgraph_features_and_evidence(
        self,
        target_nodes: Iterable[str],
        now_ts: float,
        *,
        red_override: set[str] | None = None,
        cleared_override: set[str] | None = None,
        with_evidence: bool = True,
        expand_backward: bool = True,
        paths_out: dict[str, list[dict[str, Any]]] | None = None,
    ) -> tuple[dict[str, dict[str, float]], dict[str, list[str]]]:
        """Compute the exact 12-feature vector and Dijkstra evidence paths for every account in `target_nodes`."""
        nodes = {normalise_account(n) for n in target_nodes if normalise_account(n)}
        if not nodes:
            return {}, {}

        red_seeds = self.red_accounts if red_override is None else red_override
        cleared = self.cleared_accounts if cleared_override is None else cleared_override

        incoming, unified_fwd = self._build_channel_incoming(nodes, now_ts, expand_backward=expand_backward)
        ppr_phone = self._run_channel_ppr(incoming["phone"], nodes, red_seeds, cleared, self.config.clue_damp)
        ppr_domain = self._run_channel_ppr(incoming["domain"], nodes, red_seeds, cleared, self.config.clue_damp)
        ppr_backup = self._run_channel_ppr(incoming["backup_acc"], nodes, red_seeds, cleared, self.config.clue_damp)
        ppr_tout = self._run_channel_ppr(incoming["transfer"], nodes, red_seeds, cleared, self.config.transfer_damp)
        ppr_co = self._run_channel_ppr(incoming["co_collector"], nodes, red_seeds, cleared, self.config.transfer_damp)

        # Compute 1-hop & 2-hop red counts and distinct relation types reaching red (excluding barriers)
        # Build combined reverse map inside source_pool: dst -> {src: set[edge_type]}
        rev_types: dict[str, dict[str, set[str]]] = {}
        for etype, dst_map in incoming.items():
            norm_type = "transfer" if etype in ("transfer", "co_collector") else etype
            for dst, src_map in dst_map.items():
                for src, w in src_map.items():
                    if w > 0.0:
                        rev_types.setdefault(dst, {}).setdefault(src, set()).add(norm_type)

        features_by_node: dict[str, dict[str, float]] = {}
        for n in nodes:
            if n in cleared:
                rep_f = self.report_features(n)
                features_by_node[n] = {
                    "ppr_phone": 0.0,
                    "ppr_domain": 0.0,
                    "ppr_backup": 0.0,
                    "ppr_transfer_out": 0.0,
                    "ppr_co_collector": 0.0,
                    "red_1hop_count": 0.0,
                    "red_2hop_count": 0.0,
                    "distinct_clue_types_to_red": 0.0,
                    **rep_f,
                }
                continue

            hop1_reds: set[str] = set()
            hop2_reds: set[str] = set()
            types_to_red: set[str] = set()
            for src, etypes in rev_types.get(n, {}).items():
                if src == n or src in cleared:
                    continue
                if src in red_seeds:
                    hop1_reds.add(src)
                    types_to_red.update(etypes)
                else:
                    for src2, etypes2 in rev_types.get(src, {}).items():
                        if src2 == n or src2 in cleared or src2 in hop1_reds:
                            continue
                        if src2 in red_seeds:
                            hop2_reds.add(src2)
                            types_to_red.update(etypes)
                            types_to_red.update(etypes2)

            rep_f = self.report_features(n)
            features_by_node[n] = {
                "ppr_phone": round(ppr_phone.get(n, 0.0), 6),
                "ppr_domain": round(ppr_domain.get(n, 0.0), 6),
                "ppr_backup": round(ppr_backup.get(n, 0.0), 6),
                "ppr_transfer_out": round(ppr_tout.get(n, 0.0), 6),
                "ppr_co_collector": round(ppr_co.get(n, 0.0), 6),
                "red_1hop_count": float(len(hop1_reds)),
                "red_2hop_count": float(len(hop2_reds)),
                "distinct_clue_types_to_red": float(len(types_to_red)),
                **rep_f,
            }

        evidence_by_node = (
            self._dijkstra_evidence(unified_fwd, nodes, red_seeds, cleared, paths_out) if with_evidence else {}
        )
        return features_by_node, evidence_by_node

    def _dijkstra_evidence(
        self,
        unified_fwd: dict[str, dict[str, list[tuple[str, float, str]]]],
        target_nodes: set[str],
        red_seeds: set[str],
        cleared: set[str],
        paths_out: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, list[str]]:
        """Multi-source Dijkstra from confirmed red seeds along risk-valid forward edges (d = -log(min(0.99, w)))."""
        dist: dict[str, float] = {}
        hops: dict[str, int] = {}
        parent: dict[str, tuple[str, str, str]] = {}  # node -> (prev_node, etype, label)
        pq: list[tuple[float, int, str]] = []

        for r in sorted(red_seeds):
            if r in unified_fwd:
                dist[r] = 0.0
                hops[r] = 0
                heapq.heappush(pq, (0.0, 0, r))

        while pq:
            d, h, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")) + 1e-12:
                continue
            if h >= self.config.max_hops:
                continue
            for v, edges in unified_fwd.get(u, {}).items():
                if v in cleared or v in red_seeds:
                    continue
                # Pick strongest single relation label on edge u -> v
                best_etype, best_w, best_lbl = max(edges, key=lambda e: e[1])
                if best_w <= 0.0:
                    continue
                step_cost = -math.log(max(1e-4, min(0.95, best_w / (best_w + 0.25))))
                nd = d + step_cost
                nh = h + 1
                if nd < dist.get(v, float("inf")) - 1e-12:
                    dist[v] = nd
                    hops[v] = nh
                    parent[v] = (u, best_etype, best_lbl)
                    heapq.heappush(pq, (nd, nh, v))

        out: dict[str, list[str]] = {}
        for n in target_nodes:
            if n in red_seeds or n not in parent:
                out[n] = []
                continue
            chain: list[tuple[str, str, str]] = []
            steps: list[tuple[str, str, str, str]] = []
            cur = n
            guard = 0
            while cur in parent and guard < self.config.max_hops + 1:
                prev, etype, lbl = parent[cur]
                chain.append((prev, lbl, cur))
                steps.append((prev, etype, lbl, cur))
                cur = prev
                guard += 1
            chain.reverse()
            steps.reverse()
            if not chain:
                out[n] = []
                continue
            if paths_out is not None:
                paths_out[n] = [self._path_fields(steps)]
            seed_red = chain[0][0]
            if len(chain) == 1:
                _, lbl, _ = chain[0]
                out[n] = [f"{lbl}: nối trực tiếp với TK đã xác nhận {seed_red} (1 bước)"]
            else:
                parts = [f"TK đỏ {seed_red}"]
                for _, lbl, dst in chain:
                    parts.append(f"--[{lbl}]--> {dst}")
                out[n] = [f"Chuỗi {len(chain)} bước: " + " ".join(parts)]
        return out

    def _path_fields(self, steps: list[tuple[str, str, str, str]]) -> dict[str, Any]:
        """One evidence path as fields the staff groups page writes a sentence from: the confirmed account it starts
        at (`tk_do`), the steps from there to the account (`qua`, in that order: kind `loai`, the masked phone or link,
        the amount or the other account in `gia_tri`, `tu_tk` the account on the confirmed side of the step, and the
        reports of the account that name the step in `bao_cao`) and the step count."""
        kinds = {"phone": "sdt", "domain": "link", "backup_acc": "tk_phu", "transfer": "chuyen_tien",
                 "co_collector": "cung_nhan"}
        qua = []
        for prev, etype, lbl, cur in steps:
            value = lbl.split(" ", 1)[1] if etype in ("phone", "domain", "transfer") and " " in lbl else lbl
            if etype == "backup_acc":
                value = prev
            if etype == "co_collector":
                value = lbl.rsplit(" ", 1)[-1]
            ids = []
            for r in self.report_rows.get(cur, ()):
                named = (
                    (etype == "phone" and any(mask_entity("phone", normalise_phone(x) or "") == value for x in r["sdt"]))
                    or (etype == "domain" and value in r["link"])
                    or (etype == "backup_acc" and prev in r["tk_phu"])
                )
                if named and r.get("id") is not None:
                    ids.append(r["id"])
            qua.append({"loai": kinds.get(etype, etype), "gia_tri": value, "tu_tk": prev, "bao_cao": ids})
        return {"so_buoc": len(steps), "tk_do": steps[0][0], "qua": qua}

    # ------------------------------------------------------------------ hot-path single-row live scoring
    def score_live_session(
        self,
        so_tk: str,
        phones: Iterable[str],
        domains: Iterable[str],
        backup_accounts: Iterable[str],
        now_ts: float,
        scorer: Any,
    ) -> LiveScoreResult:
        """Scoring of one live row (read-only on the graph in RAM; writes nothing).

        Merges `so_tk`'s cached graph state + saved report stats with live clues/backup accounts typed or read from
        screenshots in the current session, then calls the single GBDT model on that 1 row.
        """
        so_tk = normalise_account(so_tk)
        empty_f = {k: 0.0 for k in FEATURE_NAMES}
        if not so_tk or so_tk in self.red_accounts or so_tk in self.cleared_accounts:
            return LiveScoreResult(so_tk, 0.0, empty_f, {}, [], [], False)
        meta = self.account_meta.get(so_tk)
        if meta and meta.get("nhan") == "quen":
            return LiveScoreResult(so_tk, 0.0, empty_f, {}, [], [], False)

        # Start from cached propagation features if this account already exists in RAM
        cached = self.node_scores.get(so_tk, {}).get("features") or {}
        ppr_phone = float(cached.get("ppr_phone", 0.0))
        ppr_domain = float(cached.get("ppr_domain", 0.0))
        ppr_backup = float(cached.get("ppr_backup", 0.0))
        ppr_tout = float(cached.get("ppr_transfer_out", 0.0))
        ppr_co = float(cached.get("ppr_co_collector", 0.0))
        hop1_reds: set[str] = set()
        hop2_reds: set[str] = set()
        types_to_red: set[str] = set()
        if ppr_phone > 0.0:
            types_to_red.add("phone")
        if ppr_domain > 0.0:
            types_to_red.add("domain")
        if ppr_backup > 0.0:
            types_to_red.add("backup_acc")
        if ppr_tout > 0.0 or ppr_co > 0.0:
            types_to_red.add("transfer")

        # Evaluate live phone & domain clues against RAM clue index (no mutation!)
        live_clues = self.public.clues(list(phones), list(domains))
        direct_red_clues: list[dict[str, Any]] = []
        phone_red_w, phone_tot_w = 0.0, 0.0
        dom_red_w, dom_tot_w = 0.0, 0.0

        # Include dilution from existing clues of `so_tk`
        for existing_clue in sorted(self.account_clues.get(so_tk, ())):
            if existing_clue in live_clues or not self._is_valid_clue(existing_clue):
                continue
            w = self._clue_weight(existing_clue, now_ts)
            others = [a for a in self.clue_accounts[existing_clue] if a != so_tk]
            if existing_clue[0] == "phone":
                phone_tot_w += w * len(others)
            else:
                dom_tot_w += w * len(others)

        for clue in live_clues:
            acc_map = self.clue_accounts.get(clue)
            if not acc_map:
                continue
            others = [a for a in acc_map if a != so_tk]
            if not others:
                continue
            deg = len(others) + 1
            if deg > self.config.hub_cap:
                continue
            kind, val = clue
            base = self.config.weight_phone if kind == "phone" else self.config.weight_domain
            ts = self.clue_last_ts.get(clue, now_ts)
            w = base * self._decay(ts, now_ts) / (math.log(1.0 + deg) ** self.config.rarity_power)

            red_here = sorted(a for a in others if a in self.red_accounts)
            nonred_scores = [
                float(self.node_scores.get(a, {}).get("features", {}).get(
                    "ppr_phone" if kind == "phone" else "ppr_domain", 0.0
                ))
                for a in others if a not in self.red_accounts and a not in self.cleared_accounts
            ]
            # Weighted pull from red (1.0) and non-red neighbors (cached PPR)
            pull = w * len(red_here) + w * sum(nonred_scores)
            if kind == "phone":
                phone_red_w += pull
                phone_tot_w += w * len(others)
            else:
                dom_red_w += pull
                dom_tot_w += w * len(others)

            if red_here:
                hop1_reds.update(red_here)
                types_to_red.add(kind)
                direct_red_clues.append({"loai": kind, "gia_tri": val, "tk_do": red_here, "so_tk_dung_chung": deg})
            elif any(s > 0.05 for s in nonred_scores):
                types_to_red.add(kind)
                hop2_reds.add(f"2hop:{kind}:{val}")

        if phone_tot_w > 0.0:
            live_ppr_phone = min(1.0, self.config.ppr_alpha * (phone_red_w / (phone_tot_w + self.config.clue_damp)))
            ppr_phone = max(ppr_phone, live_ppr_phone)
        if dom_tot_w > 0.0:
            live_ppr_domain = min(1.0, self.config.ppr_alpha * (dom_red_w / (dom_tot_w + self.config.clue_damp)))
            ppr_domain = max(ppr_domain, live_ppr_domain)

        # Evaluate live backup accounts against RAM (direct red OR connected to red via phone/transfer!)
        norm_backups = normalise_backup_accounts(backup_accounts, exclude_account=so_tk, exclude_phones=phones)
        direct_red_backups: list[str] = []
        backup_pull, backup_tot = 0.0, 0.0
        for b in norm_backups:
            if b in self.cleared_accounts:
                continue
            deg_b = len(self.backup_adj.get(b, {})) + 1
            if deg_b > self.config.hub_cap:
                continue
            w = self.config.weight_backup / math.log(2.0 + deg_b)
            backup_tot += w
            if b in self.red_accounts:
                backup_pull += w * 1.0
                hop1_reds.add(b)
                types_to_red.add("backup_acc")
                direct_red_backups.append(b)
            else:
                # Propagate any existing red risk of backup account `b` (e.g. `b` received red money or shares red phone)
                b_feats = self.node_scores.get(b, {}).get("features") or {}
                b_signal = max(
                    float(b_feats.get("ppr_backup", 0.0)),
                    float(b_feats.get("ppr_phone", 0.0)),
                    float(b_feats.get("ppr_domain", 0.0)),
                    float(b_feats.get("ppr_transfer_out", 0.0)),
                    float(b_feats.get("ppr_co_collector", 0.0)),
                )
                if b_signal > 0.0:
                    backup_pull += w * b_signal
                    types_to_red.add("backup_acc")
                    hop2_reds.add(b)
        if backup_tot > 0.0:
            live_ppr_backup = min(1.0, self.config.ppr_alpha * (backup_pull / (backup_tot + self.config.clue_damp)))
            ppr_backup = max(ppr_backup, live_ppr_backup)

        # Merge cached red counts with live counts
        red_1hop = max(float(cached.get("red_1hop_count", 0.0)), float(len(hop1_reds)))
        red_2hop = max(float(cached.get("red_2hop_count", 0.0)), float(len(hop2_reds)))
        distinct_types = max(float(cached.get("distinct_clue_types_to_red", 0.0)), float(len(types_to_red)))
        rep_f = self.report_features(so_tk)

        feats = {
            "ppr_phone": round(ppr_phone, 6),
            "ppr_domain": round(ppr_domain, 6),
            "ppr_backup": round(ppr_backup, 6),
            "ppr_transfer_out": round(ppr_tout, 6),
            "ppr_co_collector": round(ppr_co, 6),
            "red_1hop_count": red_1hop,
            "red_2hop_count": red_2hop,
            "distinct_clue_types_to_red": distinct_types,
            **rep_f,
        }
        scored = scorer.score_one(feats)
        has_red_link = bool(direct_red_clues or direct_red_backups or red_1hop >= 1.0)
        return LiveScoreResult(
            so_tk=so_tk,
            risk_score=scored.risk_score,
            features=feats,
            contributions=scored.contributions,
            direct_red_clues=direct_red_clues,
            direct_red_backups=direct_red_backups,
            has_red_link=has_red_link,
        )

    # ------------------------------------------------------------------ weighted multi-layer Louvain clustering
    def compute_multilayer_clusters(self, now_ts: float) -> list[dict[str, Any]]:
        """Weighted multi-layer Louvain community detection over clue + backup_acc + significant transfer edges.

        Includes accounts that have reports, backup links, or red-linked transfers so staff see complete rings
        combining contact clues and money-forwarding chains without flooding the view with normal background traffic.
        """
        G = nx.Graph()

        # Seed active accounts: every account with at least one report or backup edge
        active_accounts: set[str] = set(self.report_rows.keys()) | set(self.backup_adj.keys())
        for a in active_accounts:
            G.add_node(a)

        # 1) Phone & domain edges
        for (kind, val), acc_map in self.clue_accounts.items():
            w = self._clue_weight((kind, val), now_ts)
            if w <= 0.0:
                continue
            accs = sorted(acc_map.keys())
            for i in range(len(accs)):
                for j in range(i + 1, len(accs)):
                    u, v = accs[i], accs[j]
                    prev = G[u][v]["weight"] if G.has_edge(u, v) else 0.0
                    G.add_edge(u, v, weight=prev + w)

        # 2) Backup account edges
        for u, nbrs in self.backup_adj.items():
            for v in nbrs:
                if u >= v:
                    continue
                w = self._backup_weight(u, v, now_ts)
                if w > 0.0:
                    prev = G[u][v]["weight"] if G.has_edge(u, v) else 0.0
                    G.add_edge(u, v, weight=prev + w)

        # 3) Directed transfer edges touching active / red / flagged accounts (keeps money-forwarding chains joined!)
        interesting = active_accounts | self.red_accounts
        for u, nbrs in self.transfer_out.items():
            for v in nbrs:
                if u not in interesting and v not in interesting:
                    continue
                w = self._transfer_out_weight(u, v, now_ts)
                if w <= 0.0:
                    continue
                # Only pull an unreported pure-transfer counterparty into a cluster if it is linked to a red
                # or reported scam account (prevents ordinary background transfers from merging unrelated clusters)
                u_risky = u in self.red_accounts or any(
                    r.get("muc") == "giong_chieu_lua" for r in self.report_rows.get(u, ())
                )
                v_risky = v in self.red_accounts or any(
                    r.get("muc") == "giong_chieu_lua" for r in self.report_rows.get(v, ())
                )
                if not (u_risky or v_risky):
                    continue
                G.add_node(u)
                G.add_node(v)
                prev = G[u][v]["weight"] if G.has_edge(u, v) else 0.0
                G.add_edge(u, v, weight=prev + w)

        if G.number_of_nodes() == 0:
            self.clusters = []
            return []

        if G.number_of_edges() == 0:
            communities = [{n} for n in sorted(G.nodes())]
        else:
            raw_comms = nx.community.louvain_communities(
                G,
                weight="weight",
                resolution=self.config.louvain_resolution,
                seed=self.config.louvain_seed,
            )
            communities = [set(c) for c in raw_comms]

        out: list[dict[str, Any]] = []
        for idx, comm in enumerate(communities):
            accs = sorted(comm)
            reps: list[dict[str, Any]] = []
            phones: set[str] = set()
            domains: set[str] = set()
            backups: set[str] = set()
            transfer_links: list[dict[str, Any]] = []
            hubs_cut: set[str] = set()

            for a in accs:
                for r in self.report_rows.get(a, ()):
                    reps.append(r)
                for clue in self.account_clues.get(a, ()):
                    if self._is_valid_clue(clue):
                        if clue[0] == "phone":
                            phones.add(clue[1])
                        else:
                            domains.add(clue[1])
                    elif len(self.clue_accounts.get(clue, ())) > self.config.hub_cap:
                        hubs_cut.add(mask_entity(clue[0], clue[1]))
                for b in self.backup_adj.get(a, ()):
                    if b in comm:
                        backups.add(b)
                for dst in self.transfer_out.get(a, ()):
                    if dst in comm:
                        net, _ = self._net_transfer_out(a, dst)
                        if net >= self.config.min_transfer_amount:
                            transfer_links.append({"tu": a, "den": dst, "so_tien": net})

            # Keep clusters that have at least one report OR link a non-red account to a red account via money/backup
            has_red_and_other = any(a in self.red_accounts for a in accs) and any(
                a not in self.red_accounts for a in accs
            )
            if not reps and not has_red_and_other:
                continue

            reps.sort(key=lambda r: (float(r.get("tao_luc") or 0.0), str(r.get("id") or "")))
            max_score = max(
                (
                    float(self.node_scores.get(a, {}).get("risk_score", 0.0))
                    for a in accs
                    if a not in self.red_accounts
                ),
                default=0.0,
            )
            out.append({
                "cluster_id": f"c_{idx}_{accs[0]}",
                "accounts": accs,
                "phones": sorted(phones),
                "domains": sorted(domains),
                "backup_accounts": sorted(backups),
                "transfers": sorted(transfer_links, key=lambda x: -x["so_tien"])[:10],
                "reports": reps,
                "hubs_filtered_out": sorted(hubs_cut),
                "risk_score": round(max_score, 4),
            })

        out.sort(key=lambda c: (-c["risk_score"], -len(c["reports"]), c["accounts"][0]))
        # Stamp cluster_id back onto cached node_scores
        for c in out:
            for a in c["accounts"]:
                if a in self.node_scores:
                    self.node_scores[a]["cluster_id"] = c["cluster_id"]
        self.clusters = out
        return out
