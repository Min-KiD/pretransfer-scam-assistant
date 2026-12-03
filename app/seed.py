"""Demo data for the public test (D2, U3b): the hand-made demo accounts (core.lookup.SEED_ACCOUNTS), a few saved
reports on them, and the demo world (app/demo_world.json, made by app/build_world.py): about 300 synthetic accounts
with their transfers, reports and staff-confirmed red labels.

    python -m app.seed            # adds what is missing (demo reports by session id, the world once); safe to run again
    python -m app.seed --reset    # deletes every session, message, report, graph alert, account label, skip,
                                  # "do not remind" mark and transfer (visitors' too), then loads the demo data again

The staff pages' "Khôi phục dữ liệu mẫu" (POST /staff/reset) is the same reset but keeps sessions and messages, so a
chat open during the reset still finishes. A reset first copies the database to backups/reset-<time>.sqlite next to
it (the newest RESET_BACKUPS_KEPT kept; the watcher's daily app-<date>.sqlite copies are separate), then deletes and
loads in one transaction, so a failure leaves the old data. Id sequences are not restarted: a late Jev score for a
deleted report (core/jev.py stores it by report id) cannot land on a new one.

The reports (app/demo_reports.json) are real sessions of the app with stories written for the demo, saved with the
customer's button; they were made during the deployment rehearsal (EXPERIMENTS.md, D2) by a script that is not in the
tree. Each sits on a demo account that already carries the label such a report gives, so seeding changes no label; two
of them share a phone number, a group for the account graph. The world brings only red labels: its yellows come from
the app's own rules, run here on its reports as after a customer's report (e7/service.py: yellow from two different
customers, the account graph), so the starting state obeys what ships. A world report has no customer, so each counts
as a different one. The world's last day ends at the moment it is loaded. The database is APP_DB (app/db.py).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from core.lookup import SEED_ACCOUNTS
from e7.service import apply_report_label, promote_related_accounts, rebuild_graph_runtime

from . import world as W
from .db import DB

DEMO_FILE = Path(__file__).with_name("demo_reports.json")
DEMO_TABLES = (
    "reports",
    "graph_alerts",
    "graph_edges",
    "graph_node_scores",
    "graph_clusters",
    "account_labels",
    "skips",
    "no_remind",
    "transfers",
    "khach_tk",
)  # reset
SESSION_TABLES = ("sessions", "messages")
_FILE = object()  # seed(world=...) default: read app/demo_world.json
RESET_BACKUPS_KEPT = 8


def backup_before_reset(db: DB) -> Path:
    """A copy of the database in backups/ next to it; older reset copies beyond RESET_BACKUPS_KEPT are deleted."""
    folder = db.path.parent / "backups"
    target = db.backup(folder / f"reset-{datetime.now():%Y-%m-%d-%H%M%S-%f}.sqlite")
    for old in sorted(folder.glob("reset-*.sqlite"))[:-RESET_BACKUPS_KEPT]:
        old.unlink()
    return target


def seed(db: DB, reset: bool = False, keep_sessions: bool = False, world=_FILE) -> int:
    """Returns how many demo reports were added (hand-made and world). reset: empty DEMO_TABLES first, and
    SESSION_TABLES unless keep_sessions. world: the demo world (default: app/demo_world.json if present; None: none)."""
    world = W.read_world() if world is _FILE else world
    now = time.time()
    with db.lock:  # nothing else writes between the copy and the reset
        if reset:
            backup_before_reset(db)
        with db.transaction():
            added = _seed(db, reset, keep_sessions, world, now)
    # One lock order everywhere: the graph runtime's lock first, the database's second (the worker does it so). So
    # the graph steps run here, after the database lock is let go, never inside it.
    if added or reset:
        rebuild_graph_runtime(db)
        promote_related_accounts(db)  # as after a customer's report
        rebuild_graph_runtime(db)
    return added


def _seed(db: DB, reset: bool, keep_sessions: bool, world, now: float) -> int:
    if reset:
        for t in DEMO_TABLES + (() if keep_sessions else SESSION_TABLES):
            db.conn.execute(f"DELETE FROM {t}")
    db.conn.executemany("INSERT OR IGNORE INTO account_labels (so_tk, ngan_hang, chu_tk, loai, nhan, dat_boi, "
                        "cap_nhat) VALUES (?,?,?,?,?, 'du_lieu_mau', ?)", [(*a, now) for a in SEED_ACCOUNTS])
    loaded = db.conn.execute("SELECT EXISTS(SELECT 1 FROM transfers WHERE loai='the_gioi') OR "
                             "EXISTS(SELECT 1 FROM khach_tk)").fetchone()[0]
    have = {r["session_id"] for r in db.report_clues()}
    added = 0
    for r in json.loads(DEMO_FILE.read_text(encoding="utf-8")):
        if r["session_id"] in have:
            continue
        rid = db.add_report(r["session_id"], r["so_tk"], r["muc"], r["kich_ban"], r["nut"], r["sdt"], r["link"],
                            r["noi_dung"])
        db.x("UPDATE reports SET tao_luc=? WHERE id=?", (now - r["truoc_gio"] * 3600, rid))
        added += 1
    if world and not loaded:
        for so_tk in W.load(db, world, now):  # as after each saved report: the public rule
            apply_report_label(db, so_tk)
        added += len(world["bao_cao"])
    return added


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reset", action="store_true", help="delete every visitor's data first")
    a = ap.parse_args(argv)
    n = seed(DB(), reset=a.reset)
    print(f"demo: {n} report(s) added" + (" after a reset" if a.reset else ""))


if __name__ == "__main__":
    main()
