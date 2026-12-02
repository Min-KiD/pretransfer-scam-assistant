"""SQLite storage, one file: sessions, messages, reports, account_labels, graph_alerts, skips, no_remind, transfers,
khach_tk.

The ALTER TABLE steps in DB.__init__ (and _nullable_nut) stay so a database made by an earlier build of the app
upgrades in place, as it did in the deployment rehearsal (EXPERIMENTS.md, D2). messages.co_anh is always 0: the app
marks a screenshot in the message text itself (" [ảnh]", app.main), and the column stays so files from earlier builds
keep the same shape.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from core.lookup import SEED_ACCOUNTS

DB_PATH = Path(os.environ.get("APP_DB", Path(__file__).resolve().parent.parent / "data/app/app.sqlite"))

REPORTS = """CREATE TABLE IF NOT EXISTS reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL UNIQUE, so_tk TEXT NOT NULL, muc TEXT NOT NULL,
  kich_ban TEXT, nut TEXT, sdt TEXT NOT NULL, link TEXT NOT NULL, noi_dung TEXT NOT NULL, tao_luc REAL NOT NULL);"""
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS account_labels (
  so_tk TEXT PRIMARY KEY, ngan_hang TEXT, chu_tk TEXT, loai TEXT, nhan TEXT NOT NULL,
  dat_boi TEXT NOT NULL, cap_nhat REAL NOT NULL, mo_luc REAL);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, so_tk TEXT NOT NULL, so_tien INTEGER, state TEXT NOT NULL, tao_luc REAL NOT NULL, khach TEXT);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL, text TEXT,
  co_anh INTEGER NOT NULL DEFAULT 0, ts REAL NOT NULL);
{REPORTS}
CREATE TABLE IF NOT EXISTS graph_alerts (
  so_tk TEXT PRIMARY KEY, diem REAL NOT NULL, sdt TEXT NOT NULL, link TEXT NOT NULL,
  bang_chung TEXT NOT NULL, tao_luc REAL NOT NULL);
CREATE TABLE IF NOT EXISTS skips (
  id INTEGER PRIMARY KEY AUTOINCREMENT, khach TEXT NOT NULL, so_tk TEXT NOT NULL, nhan TEXT NOT NULL, canh_bao TEXT,
  so_tien INTEGER, tao_luc REAL NOT NULL);
CREATE TABLE IF NOT EXISTS no_remind (
  khach TEXT NOT NULL, so_tk TEXT NOT NULL, muc INTEGER NOT NULL, tao_luc REAL NOT NULL, PRIMARY KEY (khach, so_tk));
CREATE TABLE IF NOT EXISTS transfers (
  id INTEGER PRIMARY KEY AUTOINCREMENT, tu TEXT NOT NULL, den TEXT NOT NULL, so_tien INTEGER NOT NULL,
  tao_luc REAL NOT NULL, loai TEXT NOT NULL, nguon TEXT, phien TEXT);
CREATE INDEX IF NOT EXISTS transfers_den ON transfers (den, tao_luc);
CREATE INDEX IF NOT EXISTS transfers_tu ON transfers (tu, den);
CREATE TABLE IF NOT EXISTS khach_tk (khach TEXT PRIMARY KEY, so_tk TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS graph_edges (
  src TEXT NOT NULL, dst TEXT NOT NULL, edge_type TEXT NOT NULL, clue_val TEXT NOT NULL,
  weight REAL NOT NULL, count INTEGER NOT NULL DEFAULT 1, last_ts REAL NOT NULL,
  active INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (src, dst, edge_type, clue_val));
CREATE INDEX IF NOT EXISTS graph_edges_src ON graph_edges (src, edge_type);
CREATE INDEX IF NOT EXISTS graph_edges_dst ON graph_edges (dst, edge_type);
CREATE TABLE IF NOT EXISTS graph_node_scores (
  so_tk TEXT PRIMARY KEY, risk_score REAL NOT NULL, feature_json TEXT NOT NULL,
  cluster_id TEXT, evidence_json TEXT NOT NULL, contributions_json TEXT NOT NULL,
  model_version TEXT, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS graph_clusters (
  cluster_id TEXT PRIMARY KEY, risk_score REAL NOT NULL, accounts_json TEXT NOT NULL,
  summary_json TEXT NOT NULL, updated_at REAL NOT NULL);
"""
# U3b: transfers between accounts, loai `the_gioi` (the demo world, app/demo_world.json) or `demo` (a mock transfer a
# logged-in customer completed in the app); a demo transfer's nguon says where it came from (app/world.py: skip,
# familiar receiver, after the customer's own check, with that session in phien); khach_tk: each login's own account
# in the demo world; account_labels.mo_luc: when the account was opened (NULL: unknown, e.g. the hand-made demo
# accounts). Added in place to an older file.
# skips (U1): every transfer a customer made without the check, with the account's label and warning at that moment.
# no_remind (U1): the customer's "Không nhắc lại với tài khoản này", with how bad the account looked then (muc, see
# app.main.muc_of); it ends when the account looks worse.
# Added to reports for core/jev.py, also to a file made before it: the Jev score for the staff queue
# (0-1, the mass on scam scenarios), Jev's pick, its probability, the Jev model version. NULL: no score.
JEV_COLUMNS = (("jev_diem", "REAL"), ("jev_chon", "TEXT"), ("jev_p", "REAL"), ("jev_model", "TEXT"))
# U2: the customer stopped the questions early (1), shown to staff.
# Multi-relation graph upgrade: `tk_phu` stores secondary/backup bank accounts extracted from screenshots & chat.
ADDED_COLUMNS = (*JEV_COLUMNS, ("dung_som", "INTEGER NOT NULL DEFAULT 0"), ("tk_phu", "TEXT NOT NULL DEFAULT '[]'"))
# U1: the logged-in customer's user name (app/auth.py) on sessions and reports; NULL on rows from before U1 and on the
# demo reports. Added in place to a file made before it.
KHACH_TABLES = ("sessions", "reports")


class DB:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()  # reentrant: q() and x() run inside transaction()
        self._in_tx = False
        with self.lock, self.conn:
            self.conn.executescript(SCHEMA)
            cols = list(self.conn.execute("PRAGMA table_info(reports)"))
            if any(c["name"] == "nut" and c["notnull"] for c in cols):
                self._nullable_nut(cols)  # U2: a report exists before the customer's button, nut NULL until then
                cols = list(self.conn.execute("PRAGMA table_info(reports)"))
            have = {c["name"] for c in cols}
            for name, kind in ADDED_COLUMNS:
                if name not in have:
                    self.conn.execute(f"ALTER TABLE reports ADD COLUMN {name} {kind}")
            for table in KHACH_TABLES:
                if "khach" not in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN khach TEXT")
            if "mo_luc" not in {r["name"] for r in self.conn.execute("PRAGMA table_info(account_labels)")}:
                self.conn.execute("ALTER TABLE account_labels ADD COLUMN mo_luc REAL")
            have = {r["name"] for r in self.conn.execute("PRAGMA table_info(transfers)")}
            for name in ("nguon", "phien"):
                if name not in have:
                    self.conn.execute(f"ALTER TABLE transfers ADD COLUMN {name} TEXT")
            if not self.conn.execute("SELECT 1 FROM account_labels LIMIT 1").fetchone():
                self.conn.executemany(
                    "INSERT INTO account_labels (so_tk, ngan_hang, chu_tk, loai, nhan, dat_boi, cap_nhat) "
                    "VALUES (?,?,?,?,?, 'du_lieu_mau', ?)", [(*a, time.time()) for a in SEED_ACCOUNTS])

    def _nullable_nut(self, cols):
        """A file made before U2 has reports.nut NOT NULL: rebuild the table with the same rows and every column
        it had (SQLite cannot drop a NOT NULL in place), in one transaction."""
        base = {"id", "session_id", "so_tk", "muc", "kich_ban", "nut", "sdt", "link", "noi_dung", "tao_luc"}
        extra = [f"ALTER TABLE reports ADD COLUMN {c['name']} {c['type']}"
                 + (f" NOT NULL DEFAULT {c['dflt_value']}" if c["notnull"] and c["dflt_value"] is not None else "") + ";"
                 for c in cols if c["name"] not in base]
        names = ", ".join(c["name"] for c in cols)
        self.conn.executescript("\n".join([
            "BEGIN;", "ALTER TABLE reports RENAME TO reports_old;", REPORTS, *extra,
            f"INSERT INTO reports ({names}) SELECT {names} FROM reports_old;", "DROP TABLE reports_old;", "COMMIT;"]))

    def q(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def x(self, sql, args=()):
        with self.transaction():
            return self.conn.execute(sql, args).lastrowid

    # accounts
    def accounts(self) -> list[dict]:
        return self.q("SELECT * FROM account_labels ORDER BY so_tk")

    def account(self, so_tk: str) -> dict | None:
        r = self.q("SELECT * FROM account_labels WHERE so_tk=?", (so_tk,))
        return r[0] if r else None

    @contextmanager
    def transaction(self):
        """Several writes as one transaction, all or nothing: x() inside it does not commit, and other threads wait on
        the lock until it ends. Nested, it joins the outer one."""
        with self.lock:
            if self._in_tx:
                yield
                return
            self._in_tx = True
            try:
                with self.conn:
                    yield
            finally:
                self._in_tx = False

    def backup(self, dest: Path) -> Path:
        """A consistent copy of the whole database at dest (sqlite3's backup API), taken under the lock; written to a
        .part file first, so dest is never half written."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        dst = sqlite3.connect(tmp)
        try:
            with self.lock:
                self.conn.backup(dst)
        finally:
            dst.close()
        tmp.replace(dest)
        return dest

    def set_label(self, so_tk: str, nhan: str, by: str):
        """One statement, so two requests labelling a new account at once cannot both insert it."""
        self.x("INSERT INTO account_labels (so_tk, nhan, dat_boi, cap_nhat) VALUES (?,?,?,?) ON CONFLICT(so_tk) "
               "DO UPDATE SET nhan=excluded.nhan, dat_boi=excluded.dat_boi, cap_nhat=excluded.cap_nhat",
               (so_tk, nhan, by, time.time()))

    def save_session(self, sid: str, so_tk: str, so_tien, state: dict, khach: str | None = None):
        """khach (the customer) is written when the session is created; later saves change the state only."""
        self.x("INSERT INTO sessions (id, so_tk, so_tien, state, tao_luc, khach) VALUES (?,?,?,?,?,?) "
               "ON CONFLICT(id) DO UPDATE SET state=excluded.state",
               (sid, so_tk, so_tien, json.dumps(state, ensure_ascii=False), time.time(), khach))

    def session(self, sid: str) -> dict | None:
        r = self.q("SELECT * FROM sessions WHERE id=?", (sid,))
        if not r:
            return None
        r[0]["state"] = json.loads(r[0]["state"])
        return r[0]

    def add_message(self, sid: str, role: str, text: str):
        self.x("INSERT INTO messages (session_id, role, text, ts) VALUES (?,?,?,?)", (sid, role, text, time.time()))

    def messages(self, sid: str) -> list[dict]:
        return self.q("SELECT role, text, co_anh, ts FROM messages WHERE session_id=? ORDER BY id", (sid,))

    # reports
    def add_report(
        self,
        sid,
        so_tk,
        muc,
        kich_ban,
        nut,
        sdt,
        link,
        noi_dung,
        dung_som: bool = False,
        tk_phu: list[str] | None = None,
    ) -> int:
        """One report per session: a second call for the same session leaves the first and returns its id. The
        report's khach is its session's (sessions.khach, the logged-in customer who made it): NULL for a demo
        report, which has no session row."""
        self.x(
            "INSERT INTO reports (session_id, so_tk, muc, kich_ban, nut, sdt, link, tk_phu, noi_dung, tao_luc, "
            "dung_som, khach) VALUES (?,?,?,?,?,?,?,?,?,?,?, (SELECT khach FROM sessions WHERE id=?)) "
            "ON CONFLICT(session_id) DO NOTHING",
            (
                sid,
                so_tk,
                muc,
                kich_ban,
                nut,
                json.dumps(sdt),
                json.dumps(link),
                json.dumps(tk_phu or []),
                json.dumps(noi_dung, ensure_ascii=False),
                time.time(),
                int(dung_som),
                sid,
            ),
        )
        return self.report_id(sid)

    def report_id(self, sid: str) -> int | None:
        r = self.q("SELECT id FROM reports WHERE session_id=?", (sid,))
        return r[0]["id"] if r else None

    def set_choice(self, sid: str, nut: str):
        """The customer's button on the session's report (the last press wins)."""
        self.x("UPDATE reports SET nut=? WHERE session_id=?", (nut, sid))

    def abandoned(self, before: float) -> list[dict]:
        """Sessions with at least one customer message, no conclusion, and no message since `before` (U2)."""
        rows = self.q(
            "SELECT s.id, s.so_tk, s.tao_luc, s.khach, MAX(m.ts) AS cuoi FROM sessions s "
            "JOIN messages m ON m.session_id = s.id WHERE json_extract(s.state, '$.done') = 0 GROUP BY s.id "
            "HAVING SUM(m.role = 'user') > 0 AND MAX(m.ts) < ? ORDER BY cuoi DESC", (before,))
        for r in rows:
            r["tin_khach"] = [m["text"] for m in self.messages(r["id"]) if m["role"] == "user"]
        return rows

    def set_jev(self, rid: int, jev_diem: float, jev_chon: str, jev_p: float, jev_model: str):
        self.x("UPDATE reports SET jev_diem=?, jev_chon=?, jev_p=?, jev_model=? WHERE id=?",
               (jev_diem, jev_chon, jev_p, jev_model, rid))

    def reports(self) -> list[dict]:
        rows = self.q("SELECT * FROM reports ORDER BY id")
        for r in rows:
            r["sdt"] = json.loads(r["sdt"])
            r["link"] = json.loads(r["link"])
            r["tk_phu"] = json.loads(r.get("tk_phu") or "[]")
            r["noi_dung"] = json.loads(r["noi_dung"])
        return rows

    def report_clues(self) -> list[dict]:
        """Every report without its content: what the account graph (M4) and the report rule (U2) need, cheap at
        thousands of reports; san_kho_phan_biet: the look-alike floor lowered it (the scam scenario's id, else None)."""
        rows = self.q("SELECT id, session_id, so_tk, muc, kich_ban, nut, sdt, link, tk_phu, tao_luc, khach, "
                      "json_extract(noi_dung, '$.ket_luan.san_kho_phan_biet') AS san_kho_phan_biet FROM reports "
                      "ORDER BY id")
        for r in rows:
            r["sdt"] = json.loads(r["sdt"])
            r["link"] = json.loads(r["link"])
            r["tk_phu"] = json.loads(r.get("tk_phu") or "[]")
        return rows

    # graph alerts (auto-promoted yellow accounts awaiting human review, including 0-report accounts)
    def save_graph_alert(self, so_tk: str, diem: float, sdt: list[str], link: list[str], bang_chung: list[str]):
        self.x(
            "INSERT INTO graph_alerts VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(so_tk) DO UPDATE SET diem=excluded.diem, sdt=excluded.sdt, "
            "link=excluded.link, bang_chung=excluded.bang_chung, tao_luc=excluded.tao_luc",
            (so_tk, float(diem), json.dumps(sdt), json.dumps(link), json.dumps(bang_chung, ensure_ascii=False), time.time()),
        )

    def graph_alert(self, so_tk: str) -> dict | None:
        rows = self.q("SELECT * FROM graph_alerts WHERE so_tk=?", (so_tk,))
        if not rows:
            return None
        r = rows[0]
        r["sdt"], r["link"], r["bang_chung"] = json.loads(r["sdt"]), json.loads(r["link"]), json.loads(r["bang_chung"])
        return r

    def graph_alerts(self) -> list[dict]:
        rows = self.q("SELECT * FROM graph_alerts ORDER BY diem DESC, tao_luc DESC")
        for r in rows:
            r["sdt"], r["link"], r["bang_chung"] = json.loads(r["sdt"]), json.loads(r["link"]), json.loads(r["bang_chung"])
        return rows

    def delete_graph_alert(self, so_tk: str):
        self.x("DELETE FROM graph_alerts WHERE so_tk=?", (so_tk,))

    # skips and "do not remind" (U1)
    def add_skip(self, khach: str, so_tk: str, nhan: str, canh_bao: str | None, so_tien: int):
        self.x("INSERT INTO skips (khach, so_tk, nhan, canh_bao, so_tien, tao_luc) VALUES (?,?,?,?,?,?)",
               (khach, so_tk, nhan, canh_bao, so_tien, time.time()))

    def skips(self) -> list[dict]:
        return self.q("SELECT * FROM skips ORDER BY id DESC")

    def set_no_remind(self, khach: str, so_tk: str, muc: int):
        self.x("INSERT INTO no_remind VALUES (?,?,?,?) ON CONFLICT(khach, so_tk) DO UPDATE SET muc=excluded.muc, "
               "tao_luc=excluded.tao_luc", (khach, so_tk, muc, time.time()))

    def no_remind(self, khach: str, so_tk: str) -> dict | None:
        r = self.q("SELECT * FROM no_remind WHERE khach=? AND so_tk=?", (khach, so_tk))
        return r[0] if r else None

    def delete_no_remind(self, khach: str, so_tk: str):
        self.x("DELETE FROM no_remind WHERE khach=? AND so_tk=?", (khach, so_tk))

    # transfers (U3b)
    def add_transfer(self, tu: str, den: str, so_tien: int, loai: str = "demo", nguon: str | None = None,
                     phien: str | None = None):
        self.x("INSERT INTO transfers (tu, den, so_tien, tao_luc, loai, nguon, phien) VALUES (?,?,?,?,?,?,?)",
               (tu, den, so_tien, time.time(), loai, nguon, phien))

    def go_ahead(self, khach: str, so_tk: str) -> dict | None:
        """The customer's latest session about so_tk whose report carries "Vẫn chuyển" and no transfer yet: its
        session_id and verdict (muc). None: no such session (a staff reset deletes the reports)."""
        r = self.q("SELECT s.id AS session_id, r.muc FROM sessions s JOIN reports r ON r.session_id = s.id "
                   "WHERE s.khach=? AND s.so_tk=? AND r.nut='van_chuyen' AND NOT EXISTS "
                   "(SELECT 1 FROM transfers t WHERE t.phien = s.id) ORDER BY s.tao_luc DESC LIMIT 1", (khach, so_tk))
        return r[0] if r else None

    def transfer_facts(self, so_tk: str, since: float, tu: str | None = None) -> dict:
        """Transfers into so_tk since `since` (count, distinct senders), whether any transfer ever touched it, and how
        many times `tu` paid it."""
        with self.lock:
            n, senders = self.conn.execute("SELECT COUNT(*), COUNT(DISTINCT tu) FROM transfers WHERE den=? AND "
                                           "tao_luc>=?", (so_tk, since)).fetchone()
            seen = self.conn.execute("SELECT EXISTS(SELECT 1 FROM transfers WHERE den=?) OR "
                                     "EXISTS(SELECT 1 FROM transfers WHERE tu=?)", (so_tk, so_tk)).fetchone()[0]
            paid = self.conn.execute("SELECT COUNT(*) FROM transfers WHERE tu=? AND den=?",
                                     (tu, so_tk)).fetchone()[0] if tu else 0
        return {"nhan": n, "nguoi_gui": senders, "co_giao_dich": bool(seen), "da_chuyen": paid}

    def own_account(self, khach: str) -> str | None:
        r = self.q("SELECT so_tk FROM khach_tk WHERE khach=?", (khach,))
        return r[0]["so_tk"] if r else None

    def all_transfers(self) -> list[dict]:
        """All recorded transfers (world history + app transfers), ordered chronologically."""
        return self.q("SELECT id, tu, den, so_tien, tao_luc, loai, nguon, phien FROM transfers ORDER BY tao_luc, id")

    # persistent multi-relation graph tables (graph_edges, graph_node_scores, graph_clusters)
    def graph_watermark(self) -> tuple[int, int, int, int, int, float, int]:
        """Fast DB state fingerprint so the in-RAM graph detects external/direct DB writes cleanly."""
        with self.lock:
            rc, rmax, rnut = self.conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(id), 0), SUM(CASE WHEN nut IS NOT NULL THEN 1 ELSE 0 END) FROM reports"
            ).fetchone()
            tc, tmax = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM transfers").fetchone()
            ac, amax = self.conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(cap_nhat), 0.0) FROM account_labels"
            ).fetchone()
        return (int(rc), int(rmax), int(rnut or 0), int(tc), int(tmax), round(float(amax), 6), int(ac))

    def replace_graph_edges(self, rows: list[dict]):
        with self.transaction():
            self.conn.execute("DELETE FROM graph_edges")
            if rows:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO graph_edges (src, dst, edge_type, clue_val, weight, count, last_ts, active) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    [
                        (r["src"], r["dst"], r["edge_type"], r["clue_val"], float(r["weight"]),
                         int(r.get("count", 1)), float(r["last_ts"]), int(r.get("active", 1)))
                        for r in rows
                    ],
                )

    def upsert_graph_edges(self, rows: list[dict]):
        if not rows:
            return
        with self.transaction():
            self.conn.executemany(
                "INSERT INTO graph_edges (src, dst, edge_type, clue_val, weight, count, last_ts, active) "
                "VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(src, dst, edge_type, clue_val) DO UPDATE SET "
                "weight=excluded.weight, count=excluded.count, last_ts=excluded.last_ts, active=excluded.active",
                [
                    (r["src"], r["dst"], r["edge_type"], r["clue_val"], float(r["weight"]),
                     int(r.get("count", 1)), float(r["last_ts"]), int(r.get("active", 1)))
                    for r in rows
                ],
            )

    def graph_edges(self, *, active_only: bool = True) -> list[dict]:
        sql = "SELECT * FROM graph_edges WHERE active=1" if active_only else "SELECT * FROM graph_edges"
        return self.q(sql)

    def upsert_graph_node_scores(self, rows: list[dict]):
        if not rows:
            return
        with self.transaction():
            self.conn.executemany(
                "INSERT INTO graph_node_scores "
                "(so_tk, risk_score, feature_json, cluster_id, evidence_json, contributions_json, model_version, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(so_tk) DO UPDATE SET "
                "risk_score=excluded.risk_score, feature_json=excluded.feature_json, "
                "cluster_id=COALESCE(excluded.cluster_id, graph_node_scores.cluster_id), "
                "evidence_json=excluded.evidence_json, contributions_json=excluded.contributions_json, "
                "model_version=excluded.model_version, updated_at=excluded.updated_at",
                [
                    (
                        r["so_tk"],
                        float(r["risk_score"]),
                        json.dumps(r.get("features") or {}, ensure_ascii=False),
                        r.get("cluster_id"),
                        json.dumps(r.get("evidence") or [], ensure_ascii=False),
                        json.dumps(r.get("contributions") or {}, ensure_ascii=False),
                        r.get("model_version"),
                        float(r.get("updated_at") or time.time()),
                    )
                    for r in rows
                ],
            )

    def graph_node_score(self, so_tk: str) -> dict | None:
        rows = self.q("SELECT * FROM graph_node_scores WHERE so_tk=?", (so_tk,))
        if not rows:
            return None
        r = rows[0]
        r["features"] = json.loads(r["feature_json"])
        r["evidence"] = json.loads(r["evidence_json"])
        r["contributions"] = json.loads(r["contributions_json"])
        return r

    def graph_node_scores(self) -> list[dict]:
        rows = self.q("SELECT * FROM graph_node_scores ORDER BY risk_score DESC, so_tk")
        for r in rows:
            r["features"] = json.loads(r["feature_json"])
            r["evidence"] = json.loads(r["evidence_json"])
            r["contributions"] = json.loads(r["contributions_json"])
        return rows

    def replace_graph_clusters(self, rows: list[dict]):
        now = time.time()
        with self.transaction():
            self.conn.execute("DELETE FROM graph_clusters")
            if rows:
                self.conn.executemany(
                    "INSERT INTO graph_clusters (cluster_id, risk_score, accounts_json, summary_json, updated_at) "
                    "VALUES (?,?,?,?,?)",
                    [
                        (
                            r["cluster_id"],
                            float(r["risk_score"]),
                            json.dumps(r["accounts"], ensure_ascii=False),
                            json.dumps(r["summary"], ensure_ascii=False),
                            float(r.get("updated_at") or now),
                        )
                        for r in rows
                    ],
                )

    def graph_clusters(self) -> list[dict]:
        rows = self.q("SELECT * FROM graph_clusters ORDER BY risk_score DESC, cluster_id")
        for r in rows:
            r["accounts"] = json.loads(r["accounts_json"])
            r["summary"] = json.loads(r["summary_json"])
        return rows

    def clear_graph_tables(self):
        with self.transaction():
            self.conn.execute("DELETE FROM graph_edges")
            self.conn.execute("DELETE FROM graph_node_scores")
            self.conn.execute("DELETE FROM graph_clusters")
