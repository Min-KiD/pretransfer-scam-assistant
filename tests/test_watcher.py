"""deploy/watcher.py: which pings go out, how often the reported state may change, today's USD, the nightly copy."""
import json
import sqlite3
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
import watcher  # noqa: E402


@pytest.fixture
def box():
    """A fake app box: /healthz, the chat model, the OCR health and the ping service, on one port. box["down"] lists
    the paths answering 500; box["seen"] every path asked."""
    box = {"seen": [], "down": set()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self):
            box["seen"].append(self.path)
            code = 500 if self.path in box["down"] else 200
            data = json.dumps({"choices": [{"message": {"content": "x"}}]} if "chat" in self.path else {}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _reply

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    box["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield box
    srv.shutdown()


def cfg_for(box, tmp_path, hc=True):
    u = box["url"]
    return watcher.Config(public_url=u, chat_url=u + "/v1", chat_model="qwen3-4b-e13c", ocr_url=u + "/ocr",
                          data_dir=tmp_path, app_db=tmp_path / "app.sqlite", usage_log=tmp_path / "usage.jsonl",
                          disk_min_gb=0, hc={k: f"{u}/hc/{k}" for k in ("app", "gpu", "ocr")} if hc else {})


def test_each_check_pings_success_or_fail_and_nothing_without_urls(box, tmp_path):
    box["down"] = {"/v1/chat/completions"}  # the chat model behind the tunnel is down
    rec = watcher.round_once(cfg_for(box, tmp_path), {}, 1000.0)
    assert rec["reported"] == {"app": True, "gpu": False, "ocr": True}
    assert sorted(p for p in box["seen"] if p.startswith("/hc/")) == ["/hc/app", "/hc/gpu/fail", "/hc/ocr"]
    box["seen"].clear()
    watcher.round_once(cfg_for(box, tmp_path, hc=False), {}, 1000.0)
    assert box["seen"] and not [p for p in box["seen"] if p.startswith("/hc/")]  # logs only


def test_reported_state_changes_at_most_once_per_five_minutes(box, tmp_path):
    cfg, reported = cfg_for(box, tmp_path), {}
    watcher.round_once(cfg, reported, 0.0)  # healthy at start
    box["down"] = {"/v1/chat/completions"}
    assert watcher.round_once(cfg, reported, 60.0)["reported"]["gpu"] is True  # too soon after the start
    assert watcher.round_once(cfg, reported, 300.0)["reported"]["gpu"] is False
    box["down"] = set()
    assert watcher.round_once(cfg, reported, 360.0)["reported"]["gpu"] is False  # back up, but held for 5 minutes
    assert watcher.round_once(cfg, reported, 600.0)["reported"]["gpu"] is True
    gpu_pings = [p for p in box["seen"] if p.startswith("/hc/gpu")]
    assert gpu_pings == ["/hc/gpu", "/hc/gpu", "/hc/gpu/fail", "/hc/gpu/fail", "/hc/gpu"]


def test_no_ping_and_no_held_state_while_the_box_is_starting(box, tmp_path):
    cfg, reported = cfg_for(box, tmp_path), {}
    box["down"] = {"/healthz"}  # the app container is still starting
    rec = watcher.round_once(cfg, reported, 0.0, starting=True)
    assert rec["app"]["ok"] is False and not [p for p in box["seen"] if p.startswith("/hc/")]
    box["down"] = set()
    assert watcher.round_once(cfg, reported, 60.0)["reported"]["app"] is True  # not held at the starting state
    assert [p for p in box["seen"] if p.startswith("/hc/app")] == ["/hc/app"]


def test_usd_today_counts_only_today(tmp_path):
    log = tmp_path / "usage.jsonl"
    lines = [{"time": "2026-11-29T23:59:00+07:00", "usd": 1.0}, {"time": "2026-11-30T00:01:00+07:00", "usd": 0.25},
             {"time": "2026-11-30T12:00:00+07:00", "usd": 0.5}]
    log.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert watcher.usd_today(log, "2026-11-30") == 0.75
    assert watcher.usd_today(tmp_path / "none.jsonl", "2026-11-30") == 0.0


def test_usd_today_skips_bad_lines(tmp_path):
    """A half-written line, a non-object line or a bad usd value is skipped; the other lines still count."""
    log = tmp_path / "usage.jsonl"
    good = json.dumps({"time": "2026-11-30T12:00:00+07:00", "usd": 0.5})
    log.write_text("\n".join([good, '{"time": "2026-11-30T12:01', "[1, 2]", "null",
                              json.dumps({"time": "2026-11-30T12:02:00+07:00", "usd": "x"}), good]) + "\n")
    assert watcher.usd_today(log, "2026-11-30") == 1.0
    log.write_bytes(good.encode() + b"\n\xff\xfe\n" + good.encode() + b"\n")  # not UTF-8
    assert watcher.usd_today(log, "2026-11-30") == 1.0


def test_daily_copy_of_the_database_keeps_the_newest_eight(box, tmp_path):
    cfg = cfg_for(box, tmp_path)
    con = sqlite3.connect(cfg.app_db)
    con.execute("CREATE TABLE t (x)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    con.close()
    assert watcher.backup(cfg, datetime(2026, 12, 1, 2, 0)) is None  # before BACKUP_HOUR
    for day in range(1, 11):
        assert watcher.backup(cfg, datetime(2026, 12, day, 3, 0)) is not None
        assert watcher.backup(cfg, datetime(2026, 12, day, 4, 0)) is None  # once a day
    kept = sorted(p.name for p in (tmp_path / "backups").iterdir())
    assert kept == [f"app-2026-12-{d:02d}.sqlite" for d in range(3, 11)]
    assert sqlite3.connect(tmp_path / "backups" / kept[-1]).execute("SELECT x FROM t").fetchall() == [(1,)]
