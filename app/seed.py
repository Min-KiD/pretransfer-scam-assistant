"""Demo data for the public test (D2): the demo accounts (core.lookup.SEED_ACCOUNTS) and a few saved reports, so the
staff pages are not empty.

    python -m app.seed            # adds what is missing (demo reports by session id demo-N); safe to run again
    python -m app.seed --reset    # deletes every session, message, report, graph alert, account label, skip and
                                  # "do not remind" mark (visitors' too), then adds the demo accounts and reports again

The staff page's "Khôi phục dữ liệu mẫu" (POST /staff/reset) is the same reset but keeps sessions and messages, so a
chat open during the reset still finishes.

The reports (app/demo_reports.json, made by experiments/D2/make_demo_reports.py) are real sessions of the app with
stories written for the demo, saved with the customer's button. Each sits on a demo account that already carries the
label such a report gives, so seeding changes no label; two of them share a phone number, a group for the account
graph. The database is APP_DB (app/db.py).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from core.lookup import SEED_ACCOUNTS
from e7.service import promote_related_accounts

from .db import DB

DEMO_FILE = Path(__file__).with_name("demo_reports.json")
DEMO_TABLES = ("reports", "graph_alerts", "account_labels", "skips", "no_remind")  # what a reset puts back
SESSION_TABLES = ("sessions", "messages")


def seed(db: DB, reset: bool = False, keep_sessions: bool = False) -> int:
    """Returns how many demo reports were added. reset: empty DEMO_TABLES first, and SESSION_TABLES unless
    keep_sessions."""
    now = time.time()
    with db.lock, db.conn:
        if reset:
            tables = DEMO_TABLES + (() if keep_sessions else SESSION_TABLES)
            for t in tables:
                db.conn.execute(f"DELETE FROM {t}")
            db.conn.execute(f"DELETE FROM sqlite_sequence WHERE name IN ({','.join('?' * len(tables))})", tables)
        db.conn.executemany("INSERT OR IGNORE INTO account_labels VALUES (?,?,?,?,?, 'du_lieu_mau', ?)",
                            [(*a, now) for a in SEED_ACCOUNTS])
    have = {r["session_id"] for r in db.report_clues()}
    added = 0
    for r in json.loads(DEMO_FILE.read_text(encoding="utf-8")):
        if r["session_id"] in have:
            continue
        rid = db.add_report(r["session_id"], r["so_tk"], r["muc"], r["kich_ban"], r["nut"], r["sdt"], r["link"],
                            r["noi_dung"])
        db.x("UPDATE reports SET tao_luc=? WHERE id=?", (now - r["truoc_gio"] * 3600, rid))
        added += 1
    if added:
        promote_related_accounts(db)  # as after a customer's report
    return added


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reset", action="store_true", help="delete every visitor's data first")
    a = ap.parse_args(argv)
    n = seed(DB(), reset=a.reset)
    print(f"demo: {n} report(s) added" + (" after a reset" if a.reset else ""))


if __name__ == "__main__":
    main()
