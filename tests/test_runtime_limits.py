"""Input limits, the start check on scenario files, one turn at a time per session, the staff reset's backup and
transaction, and the /healthz OCR probe. Models stubbed as in test_api."""
import logging
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

import test_api
from core import chat

client = test_api.client  # the app on a fresh database, logged in as staff
PNG = test_api.PNG
SHIPPER = "shipper lạ nhắn trước bảo đơn lỗi"


def new_session(c, **body):
    return c.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000} | body)


def test_long_text_is_refused_before_any_model_call(client, monkeypatch):
    import app.main
    calls = []
    monkeypatch.setattr(chat, "ask_next", lambda *a, **k: calls.append(1) or test_api.ask_next(*a, **k))
    r = new_session(client, tin_mo_dau="a" * (app.main.MAX_TEXT_CHARS + 1))
    assert (r.status_code, r.json()["detail"]) == (413, app.main.TEXT_TOO_LONG) and not calls
    sid = new_session(client).json()["session_id"]
    n = len(calls)
    r = client.post(f"/sessions/{sid}/messages", data={"text": "a" * (app.main.MAX_TEXT_CHARS + 1)})
    assert (r.status_code, r.json()["detail"]) == (413, app.main.TEXT_TOO_LONG) and len(calls) == n
    assert client.post(f"/sessions/{sid}/messages", data={"text": "a" * app.main.MAX_TEXT_CHARS}).status_code == 200


def test_upload_must_be_a_png_jpeg_or_webp_under_the_limit(client, monkeypatch):
    import app.main
    from core import reader
    seen = []
    monkeypatch.setattr(reader, "READERS", [lambda img, model=None, **k: seen.append(img) or test_api.down()])
    sid = new_session(client).json()["session_id"]
    r = client.post(f"/sessions/{sid}/messages", files={"image": ("a.png", b"not an image", "image/png")})
    assert (r.status_code, r.json()["detail"]) == (415, app.main.IMAGE_TYPE_TEXT) and not seen
    monkeypatch.setattr(app.main, "MAX_IMAGE_BYTES", 32)
    r = client.post(f"/sessions/{sid}/messages", files={"image": ("a.png", PNG + b"0" * 32, "image/png")})
    assert r.status_code == 413 and not seen
    assert client.post(f"/sessions/{sid}/messages", files={"image": ("a.png", PNG, "image/png")}).status_code == 200
    assert seen == [PNG]
    assert app.main._is_image(b"\xff\xd8\xff\xe0" + b"0" * 8) and app.main._is_image(b"RIFF0000WEBPVP8 ")
    assert not app.main._is_image(b"GIF89a") and not app.main._is_image(b"RIFF0000WAVE")


def test_account_and_amount_are_checked_on_every_start(client):
    import app.main
    for path in ("/sessions", "/transfer/check", "/transfer/skip", "/transfer/done"):
        for so_tk, detail in (("", "số tài khoản trống"), ("abc", "số tài khoản trống"),
                              ("1" * (app.main.MAX_ACCOUNT_DIGITS + 1), app.main.ACCOUNT_TOO_LONG)):
            r = client.post(path, json={"so_tk": so_tk, "so_tien": 30000})
            assert (r.status_code, r.json()["detail"]) == (400, detail), (path, so_tk)
        for so_tien, detail in ((0, app.main.AMOUNT_TEXT), (-5, app.main.AMOUNT_TEXT),
                                (app.main.MAX_AMOUNT + 1, app.main.AMOUNT_TOO_BIG)):
            r = client.post(path, json={"so_tk": "000123450004", "so_tien": so_tien})
            assert (r.status_code, r.json()["detail"]) == (400, detail), (path, so_tien)
    assert client.get("/staff/queue").json() == [] and not app.main.db.skips()


def test_a_scenario_file_problem_stops_the_start(client, monkeypatch, caplog):
    import app.main
    monkeypatch.setattr(app.main, "SCEN_ISSUES", ["gia_shipper.yaml:3: unknown field"])
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        with pytest.raises(RuntimeError, match="scenarios/"):
            with TestClient(app.main.app):
                pass
    assert any("gia_shipper.yaml:3: unknown field" in r.getMessage() for r in caplog.records)


def test_two_messages_at_once_on_one_session_keep_both_turns(client, monkeypatch):
    import app.main

    def slow(*a, **k):
        time.sleep(0.3)  # long enough for the second request to read the state before the first saves
        return test_api.ask_next(*a, **k)

    monkeypatch.setattr(chat, "ask_next", slow)
    sid = new_session(client).json()["session_id"]
    other = test_api.logged_in(client.app, "admin")
    out = {}
    threads = [threading.Thread(target=lambda c, t: out.setdefault(t, c.post(f"/sessions/{sid}/messages",
                                                                               data={"text": t}).status_code),
                                args=(c, t)) for c, t in ((client, "tin một"), (other, "tin hai"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == {"tin một": 200, "tin hai": 200}
    said = [m["text"] for m in app.main.db.session(sid)["state"]["history"] if m["role"] == "user"]
    assert sorted(said) == ["tin hai", "tin một"]
    assert len(app.main.db.session(sid)["state"]["asked"]) == 2


def scam_report(c) -> int:
    sid = new_session(c, tin_mo_dau=SHIPPER).json()["session_id"]
    return c.post(f"/sessions/{sid}/decision", json={"nut": "dung_lai"}).json()["report_id"]


def test_staff_reset_backs_up_first_and_never_reuses_a_report_id(client, tmp_path):
    import app.main
    before = scam_report(client)
    assert client.post("/staff/reset").status_code == 200
    copies = sorted((tmp_path / "backups").glob("reset-*.sqlite"))
    assert len(copies) == 1 and not list((tmp_path / "backups").glob("*.part"))
    with sqlite3.connect(copies[0]) as old:
        assert old.execute("SELECT COUNT(*) FROM reports WHERE id=?", (before,)).fetchone()[0] == 1
    assert app.main.db.q("SELECT COUNT(*) AS k FROM reports WHERE id=?", (before,))[0]["k"] == 0
    assert min(r["id"] for r in app.main.db.reports()) > before  # the seed's own reports take new ids too
    assert scam_report(client) > before


def test_a_failed_reset_leaves_the_data_as_it_was(client, monkeypatch):
    import app.main
    from app import seed
    db = app.main.db
    scam_report(client)
    reports, labels = db.reports(), db.accounts()

    def broken(*a, **k):
        raise RuntimeError("world file broken")

    monkeypatch.setattr(seed.W, "load", broken)
    with pytest.raises(RuntimeError, match="world file broken"):
        seed.seed(db, reset=True, keep_sessions=True, world={"bao_cao": []})
    assert db.reports() == reports and db.accounts() == labels
    db.x("UPDATE reports SET nut='van_chuyen' WHERE id=?", (reports[0]["id"],))  # the connection still commits
    assert db.reports()[0]["nut"] == "van_chuyen"


def test_reset_keeps_only_the_newest_backups(client, tmp_path, monkeypatch):
    import app.main
    from app import seed
    monkeypatch.setattr(seed, "RESET_BACKUPS_KEPT", 2)
    for _ in range(4):
        seed.backup_before_reset(app.main.db)
    assert len(list((tmp_path / "backups").glob("reset-*.sqlite"))) == 2


def test_healthz_probes_the_ocr_service_once_per_window(client, monkeypatch):
    hits = []

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("OCR_URL", f"http://127.0.0.1:{srv.server_port}")
        anon = TestClient(client.app)
        for _ in range(5):
            assert anon.get("/healthz").json()["ocr"] == {"on": True, "ok": True}
    finally:
        srv.shutdown()
    assert hits == ["/health"]


def test_resets_while_the_graph_worker_is_busy_all_return(client):
    """One lock order (graph runtime first, database second): 20 resets in a row, with the worker running and
    events queued, must all return and leave the database answering."""
    import app.main
    from e7 import service
    db = app.main.db
    service.start_graph_runtime(db)
    done = []

    def resets():
        for _ in range(20):
            service.on_transfer_recorded(db, "000123450004", "000999900001", 50000)
            service.runtime(db).enqueue_clusters_refresh()
            assert client.post("/staff/reset").status_code == 200
            service.on_transfer_recorded(db, "000123450004", "000999900002", 70000)
        done.append(True)

    t = threading.Thread(target=resets, daemon=True)
    t.start()
    t.join(timeout=120)
    try:
        assert done == [True], "a reset never returned"
        assert db.q("SELECT 1 AS k")[0]["k"] == 1
        assert client.get("/healthz").status_code == 200
    finally:
        service.stop_graph_runtime(db)
