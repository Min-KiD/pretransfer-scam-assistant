"""Sequential background graph worker, in-RAM runtime cache, and SQLite persistence coordinator.

Three kinds of work:
1. A customer's check (/transfer/check, /sessions, /messages): reads a stored score, or scores one live row in RAM.
   The scoring itself writes nothing; but if the database changed since the last look, the graph is first rebuilt
   from it and its tables are written (`ensure_synced`).
2. A change (report, transfer, staff label): the whole graph is loaded again from the database (`full_rebuild`, 0.2 s
   on the demo data), so a score never depends on the order of the changes that led to it. The accounts around the
   changed ones are then looked at for yellow promotions and recalls (`affected_neighborhood`).
3. A background worker and a timer: one daemon thread drains queued events (`transfer`, `clusters`, `rebuild`); the
   timer rebuilds the graph and the weighted multi-layer Louvain clusters into `graph_clusters`.

Lock order everywhere: the runtime's lock first, the database's lock second. Code that holds the database lock must
not ask for the runtime's (`app/seed.py` takes the graph steps after its transaction for this reason).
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
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._periodic_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self.lock:
            try:
                self.ensure_synced(build_clusters=False)
            except Exception:
                # The customer flow must start: run with an empty graph; the next change or check tries again.
                log.warning("graph: first load from the database failed; starting with an empty graph", exc_info=True)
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

    def _handle_event(self, kind: str, payload: Any) -> None:
        now = time.time()
        if kind in ("transfer", "report", "periodic_refresh", "rebuild"):
            # Every change loads the whole graph again from the database (0.2 s on the demo data): a score then
            # never depends on the order of the changes that led to it.
            with self.lock:
                self.full_rebuild(now=now, build_clusters=kind in ("periodic_refresh", "rebuild"))
        elif kind == "clusters":
            with self.lock:
                self.ensure_synced(build_clusters=False)
                self._rebuild_clusters_locked(now)

    # ------------------------------------------------------------------ synchronization & full rebuild
    def ensure_synced(self, *, build_clusters: bool = False) -> None:
        """Make the in-RAM graph match SQLite: nothing to do when the watermark matches, otherwise a full rebuild."""
        with self.lock:
            wm = self.db.graph_watermark()
            if wm == self._watermark:
                if build_clusters and self._clusters_watermark != wm:
                    self._rebuild_clusters_locked(time.time())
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
            self._clusters_watermark = None  # load_all emptied the clusters: they are stale until built again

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
        paths_map: dict[str, list[dict[str, Any]]] = {}
        feats_map, evidence_map = self.graph.compute_subgraph_features_and_evidence(nodes, now_ts, paths_out=paths_map)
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
                "paths": paths_map.get(n, []),  # in RAM only; the staff groups page reads them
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
    ) -> dict[str, dict[str, Any]]:
        """After a change around `seeds`: the full rebuild (same scores as from scratch, whatever the order of changes),
        returning the fresh entries of the 2-3 hop neighbourhood of the seeds."""
        self.full_rebuild(now=now_ts, build_clusters=False)
        affected = self.graph.affected_neighborhood(seeds, now_ts)
        return {n: self.graph.node_scores[n] for n in sorted(affected) if n in self.graph.node_scores}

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
        """Score this session's clues and backup accounts as one row; first brings the graph up to date with the database."""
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
        """Load the graph again right after a report is saved and score the accounts around it; the clusters refresh
        in the background."""
        now = time.time() if now_ts is None else now_ts
        so_tk = normalise_account(so_tk)
        with self.lock:
            # Reload everything, then score the accounts around the seeds
            self.ensure_synced(build_clusters=False)
            updated = self._recompute_neighborhood_locked([so_tk], now)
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
        """Load the graph again when staff confirm (red) or clear an account and score the accounts around it; the
        clusters refresh in the background."""
        now = time.time() if now_ts is None else now_ts
        so_tk = normalise_account(so_tk)
        with self.lock:
            self.ensure_synced(build_clusters=False)
            self.graph.set_account_label(so_tk, nhan, dat_boi, cap_nhat=now)
            updated = self._recompute_neighborhood_locked([so_tk], now)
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
