"""Sequential background graph worker, in-RAM runtime cache, and SQLite persistence coordinator.

Separates graph execution into 3 tiers:
1. Hot path (customer /transfer/check, /sessions, /messages):
   - Reads precomputed scores from SQLite/RAM or runs 1-row live GBDT scoring on RAM (<1 ms, writes nothing).
2. Event-driven incremental updates (reports, transfers, staff labels):
   - Updates only the newly added edges in RAM & `graph_edges`, runs bounded 2-3 hop BFS (`affected_neighborhood`)
     to recompute multi-relation PPR + GBDT + Dijkstra evidence only for affected nodes, and updates
     `graph_node_scores` + yellow promotions/recalls.
3. Periodic / background global refresh:
   - Single sequential daemon worker drains queued events (`transfer`, `clusters`, `rebuild`) without SQLite write
     contention; periodic timer refreshes time decay and global weighted multi-layer Louvain into `graph_clusters`.
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
import weakref
from typing import Any, Iterable

from core.lookup import normalise_account
from e7.multigraph import (
    BY_GRAPH,
    CLEARED_BY,
    DAY,
    RED,
    YELLOW,
    LiveScoreResult,
    MultiGraphConfig,
    MultiRelationGraph,
)
from e7.one_step import PublicFilter
from e7.scorer import DEFAULT_MODEL_PATH, GraphScorer

log = logging.getLogger("uvicorn.error")

DEFAULT_PERIODIC_SECONDS = int(os.environ.get("GRAPH_PERIODIC_SECONDS", "300"))


def _promotable(acc: dict[str, Any] | None) -> bool:
    return acc is None or (acc["nhan"] == "moi" and acc.get("dat_boi") != CLEARED_BY)


def _is_graph_yellow(acc: dict[str, Any] | None) -> bool:
    return bool(acc) and acc["nhan"] == YELLOW and acc.get("dat_boi") == BY_GRAPH


class GraphRuntime:
    """Per-DB in-RAM multi-relation graph + single GBDT scorer + sequential background worker."""

    def __init__(
        self,
        db: Any,
        public_filter: PublicFilter,
        *,
        config: MultiGraphConfig = MultiGraphConfig(),
        model_path=DEFAULT_MODEL_PATH,
        periodic_seconds: int = DEFAULT_PERIODIC_SECONDS,
    ):
        self.db = db
        self.graph = MultiRelationGraph(public_filter, config=config)
        self.scorer = GraphScorer(model_path)
        self.lock = threading.RLock()
        self.periodic_seconds = periodic_seconds

        self._watermark: tuple | None = None
        self._clusters_watermark: tuple | None = None
        self._last_transfer_id: int = 0
        self._last_report_id: int = 0
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._periodic_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self.lock:
            self.ensure_synced(build_clusters=False)
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._stop.clear()
                self._worker_thread = threading.Thread(target=self._worker_loop, name="graph-worker", daemon=True)
                self._worker_thread.start()
            if self.periodic_seconds > 0 and (self._periodic_thread is None or not self._periodic_thread.is_alive()):
                self._periodic_thread = threading.Thread(
                    target=self._periodic_loop, name="graph-periodic", daemon=True
                )
                self._periodic_thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(("stop", None))
        except queue.Full:
            pass
        for t in (self._worker_thread, self._periodic_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)

    def flush(self, timeout: float = 5.0) -> None:
        """Wait until all queued background graph tasks finish (used in tests and after /staff/reset)."""
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._drain_inline()
            return
        done = threading.Event()
        self._queue.put(("barrier", done))
        done.wait(timeout=timeout)

    def _drain_inline(self) -> None:
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                self._handle_event(kind, payload)
            finally:
                self._queue.task_done()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                kind, payload = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if kind == "stop":
                    return
                if kind == "barrier":
                    payload.set()
                    continue
                self._handle_event(kind, payload)
            except Exception:
                log.exception("graph background worker error on event %s", kind)
            finally:
                self._queue.task_done()

    def _periodic_loop(self) -> None:
        while not self._stop.wait(timeout=max(1, self.periodic_seconds)):
            self._queue.put(("periodic_refresh", None))

    def _ingest_new_db_rows_locked(self) -> set[str]:
        """Incrementally ingest only unseen report/transfer rows from SQLite (never double-counting)."""
        touched: set[str] = set()
        new_txs = self.db.q(
            "SELECT id, tu, den, so_tien, tao_luc FROM transfers WHERE id > ? ORDER BY id",
            (self._last_transfer_id,),
        )
        for x in new_txs:
            touched |= self.graph.add_transfer(x["tu"], x["den"], x["so_tien"], x["tao_luc"])
            self._last_transfer_id = max(self._last_transfer_id, int(x["id"]))

        new_reps = self.db.q(
            "SELECT id, session_id, so_tk, muc, kich_ban, nut, sdt, link, tk_phu, tao_luc, khach, "
            "json_extract(noi_dung, '$.ket_luan.san_kho_phan_biet') AS san_kho_phan_biet "
            "FROM reports WHERE id > ? ORDER BY id",
            (self._last_report_id,),
        )
        if new_reps:
            import json
            for r in new_reps:
                r["sdt"] = json.loads(r["sdt"])
                r["link"] = json.loads(r["link"])
                r["tk_phu"] = json.loads(r.get("tk_phu") or "[]")
                touched |= self.graph.add_report(r)
                self._last_report_id = max(self._last_report_id, int(r["id"]))
        return touched

    def _handle_event(self, kind: str, payload: Any) -> None:
        now = time.time()
        if kind == "transfer":
            src, dst, amount, ts = payload
            with self.lock:
                if self._watermark is None:
                    self.full_rebuild(now=now, build_clusters=False)
                else:
                    touched = self._ingest_new_db_rows_locked()
                    if not touched:
                        touched = self.graph.add_transfer(src, dst, amount, ts)
                    if touched:
                        self._recompute_neighborhood_locked(touched, now, persist_edges=True)
                    self._watermark = self.db.graph_watermark()
        elif kind == "report":
            row = payload
            with self.lock:
                if self._watermark is None:
                    self.full_rebuild(now=now, build_clusters=False)
                else:
                    touched = self._ingest_new_db_rows_locked()
                    if not touched and row:
                        touched = self.graph.add_report(row)
                    if touched:
                        self._recompute_neighborhood_locked(touched, now, persist_edges=True)
                    self._watermark = self.db.graph_watermark()
        elif kind == "clusters":
            with self.lock:
                self.ensure_synced(build_clusters=False)
                self._rebuild_clusters_locked(now)
        elif kind == "periodic_refresh":
            with self.lock:
                self.full_rebuild(now=now)
        elif kind == "rebuild":
            with self.lock:
                self.full_rebuild(now=now)

    # ------------------------------------------------------------------ synchronization & full rebuild
    def ensure_synced(self, *, build_clusters: bool = False) -> None:
        """Ensure in-RAM graph matches SQLite state; O(1) when watermark matches, O(delta) when only new
        reports/transfers were appended, and full rebuild only on startup or reset/deletions."""
        with self.lock:
            wm = self.db.graph_watermark()
            if wm == self._watermark:
                if build_clusters and self._clusters_watermark != wm:
                    self._rebuild_clusters_locked(time.time())
                return
            if self._watermark is not None:
                prev_rc, _, prev_rnut, prev_tc, _, prev_amax, prev_ac = self._watermark
                rc, _, rnut, tc, _, amax, ac = wm
                # Append-only reports/transfers with no resets or label deletions -> true O(delta) incremental sync!
                if rc >= prev_rc and tc >= prev_tc and rnut == prev_rnut and amax == prev_amax and ac == prev_ac:
                    now = time.time()
                    touched = self._ingest_new_db_rows_locked()
                    if touched:
                        self._recompute_neighborhood_locked(touched, now, persist_edges=True)
                    self._watermark = wm
                    if build_clusters and self._clusters_watermark != wm:
                        self._rebuild_clusters_locked(now)
                    return
            self.full_rebuild(build_clusters=build_clusters)

    def full_rebuild(self, *, now: float | None = None, build_clusters: bool = True) -> None:
        """Full reload of RAM graph from SQLite tables and persistence of graph_edges / node_scores / clusters."""
        now_ts = time.time() if now is None else now
        with self.lock:
            accounts = self.db.accounts()
            reports = self.db.report_clues()
            transfers = self.db.all_transfers()
            self.graph.load_all(accounts, reports, transfers)
            self._last_report_id = max((int(r["id"]) for r in reports if r.get("id") is not None), default=0)
            self._last_transfer_id = max((int(x["id"]) for x in transfers if x.get("id") is not None), default=0)

            self.db.replace_graph_edges(self.graph.export_edges_rows(now_ts))

            targets: set[str] = set(self.graph.report_rows.keys()) | set(self.graph.backup_adj.keys())
            if self.graph.red_accounts:
                targets |= self.graph.affected_neighborhood(
                    self.graph.red_accounts, now_ts, max_hops=self.graph.config.max_hops, max_nodes=4000
                )
            if targets:
                self._score_and_persist_nodes_locked(targets, now_ts)
            else:
                self.graph.node_scores.clear()

            self._watermark = self.db.graph_watermark()
            if build_clusters:
                self._rebuild_clusters_locked(now_ts)

    def _score_and_persist_nodes_locked(self, target_nodes: Iterable[str], now_ts: float) -> dict[str, dict[str, Any]]:
        """Run multi-relation PPR + GBDT + Dijkstra evidence ONLY for `target_nodes` and upsert into SQLite."""
        nodes = sorted({normalise_account(n) for n in target_nodes if normalise_account(n)})
        if not nodes:
            return {}
        feats_map, evidence_map = self.graph.compute_subgraph_features_and_evidence(nodes, now_ts)
        ordered_feats = [feats_map[n] for n in nodes]
        scored_list = self.scorer.score_batch(ordered_feats, with_contributions=True)

        db_rows: list[dict[str, Any]] = []
        updated: dict[str, dict[str, Any]] = {}
        for n, sc in zip(nodes, scored_list):
            prev_cid = self.graph.node_scores.get(n, {}).get("cluster_id")
            entry = {
                "so_tk": n,
                "risk_score": sc.risk_score,
                "features": feats_map[n],
                "cluster_id": prev_cid,
                "evidence": evidence_map.get(n, []),
                "contributions": sc.contributions,
                "model_version": sc.model_version,
                "updated_at": now_ts,
            }
            self.graph.node_scores[n] = entry
            updated[n] = entry
            db_rows.append(entry)

        self.db.upsert_graph_node_scores(db_rows)
        return updated

    def _recompute_neighborhood_locked(
        self,
        seeds: Iterable[str],
        now_ts: float,
        *,
        persist_edges: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Bounded 2-3 hop BFS incremental update: touches only the affected neighborhood!"""
        self.graph._refresh_filtered_hubs()
        if persist_edges:
            # Upsert/sync edges cleanly
            self.db.replace_graph_edges(self.graph.export_edges_rows(now_ts))
        affected = self.graph.affected_neighborhood(seeds, now_ts)
        return self._score_and_persist_nodes_locked(affected, now_ts)

    def _rebuild_clusters_locked(self, now_ts: float) -> list[dict[str, Any]]:
        clusters = self.graph.compute_multilayer_clusters(now_ts)
        db_rows = []
        score_updates = []
        for c in clusters:
            db_rows.append({
                "cluster_id": c["cluster_id"],
                "risk_score": c["risk_score"],
                "accounts": c["accounts"],
                "summary": {
                    "phones": c["phones"],
                    "domains": c["domains"],
                    "backup_accounts": c["backup_accounts"],
                    "transfers": c["transfers"],
                    "report_ids": [r.get("id") for r in c["reports"]],
                    "hubs_filtered_out": c["hubs_filtered_out"],
                },
                "updated_at": now_ts,
            })
            for a in c["accounts"]:
                if a in self.graph.node_scores:
                    score_updates.append(self.graph.node_scores[a])
        self.db.replace_graph_clusters(db_rows)
        if score_updates:
            self.db.upsert_graph_node_scores(score_updates)
        self._clusters_watermark = self.db.graph_watermark()
        return clusters

    # ------------------------------------------------------------------ public API used by service.py & main.py
    def hot_score_session(
        self,
        so_tk: str,
        phones: list[str],
        domains: list[str],
        backup_accounts: list[str],
        now_ts: float | None = None,
    ) -> LiveScoreResult:
        """Hot path (<1 ms, read-only on RAM): score current session's clues + backup accounts with 1-row GBDT."""
        now = time.time() if now_ts is None else now_ts
        with self.lock:
            self.ensure_synced(build_clusters=False)
            return self.graph.score_live_session(so_tk, phones, domains, backup_accounts, now, self.scorer)

    def precomputed_node_score(self, so_tk: str) -> dict[str, Any] | None:
        """Hot path read (/transfer/check): return precomputed score row from RAM/SQLite without recomputing."""
        so_tk = normalise_account(so_tk)
        with self.lock:
            if so_tk in self.graph.node_scores:
                return self.graph.node_scores[so_tk]
        return self.db.graph_node_score(so_tk)

    def on_report_saved(self, so_tk: str, *, now_ts: float | None = None) -> dict[str, dict[str, Any]]:
        """Incremental BFS update right after a report is saved; cluster refresh goes to background queue."""
        now = time.time() if now_ts is None else now_ts
        so_tk = normalise_account(so_tk)
        with self.lock:
            # Reload new report(s) cleanly and run local BFS neighborhood scoring
            self.ensure_synced(build_clusters=False)
            updated = self._recompute_neighborhood_locked([so_tk], now, persist_edges=True)
            self._watermark = self.db.graph_watermark()
        self.enqueue_clusters_refresh()
        return updated

    def on_label_changed(
        self,
        so_tk: str,
        nhan: str,
        dat_boi: str,
        *,
        now_ts: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Incremental BFS update when staff confirm (red) or clear an account; cluster refresh goes to background."""
        now = time.time() if now_ts is None else now_ts
        so_tk = normalise_account(so_tk)
        with self.lock:
            self.ensure_synced(build_clusters=False)
            self.graph.set_account_label(so_tk, nhan, dat_boi, cap_nhat=now)
            updated = self._recompute_neighborhood_locked([so_tk], now, persist_edges=True)
            self._watermark = self.db.graph_watermark()
        self.enqueue_clusters_refresh()
        return updated

    def enqueue_transfer(self, src: str, dst: str, amount: int | float, ts: float | None = None) -> None:
        """Async event push for new transfers so /transfer/done and /transfer/skip return immediately."""
        event = (str(src), str(dst), int(round(float(amount))), float(time.time() if ts is None else ts))
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._queue.put(("transfer", event))
        else:
            self._handle_event("transfer", event)

    def enqueue_clusters_refresh(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._queue.put(("clusters", None))

    def get_clusters_snapshot(self) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Read cached multi-layer clusters + node scores for /staff/clusters (refreshes once if stale)."""
        with self.lock:
            self.ensure_synced(build_clusters=True)
            return list(self.graph.clusters), dict(self.graph.node_scores), list(self.graph.filtered_hubs)


# Registry mapping each DB instance to its GraphRuntime (WeakKeyDictionary avoids leaks across test reloads)
_RUNTIMES: weakref.WeakKeyDictionary[Any, GraphRuntime] = weakref.WeakKeyDictionary()
_REG_LOCK = threading.Lock()


def get_runtime(db: Any, public_filter: PublicFilter) -> GraphRuntime:
    with _REG_LOCK:
        rt = _RUNTIMES.get(db)
        if rt is None:
            rt = GraphRuntime(db, public_filter)
            _RUNTIMES[db] = rt
        return rt


def reset_runtime(db: Any, public_filter: PublicFilter) -> GraphRuntime:
    rt = get_runtime(db, public_filter)
    rt.full_rebuild(build_clusters=True)
    return rt
