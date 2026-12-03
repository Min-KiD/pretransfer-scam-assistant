"""API flow with the model stubbed: transfer check, session, decision -> report -> label loop, clusters."""
import importlib
import json
import os
import socket
import time

import pytest
from fastapi.testclient import TestClient

from core import chat, dialog, llm, settings


def fake(text="", output=None):
    return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")


PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8  # passes the upload's signature check; the reader is stubbed


# Catalogue v2 adds the ordinary look-alike `bt_tra_shipper_khi_nhan_hang`, so "money for the goods" alone no longer
# points to the scam; an "order error to fix" does.
SHIP = [{"truong": "tu_xung", "gia_tri": ["shipper"], "trich": "shipper"},
        {"truong": "nguoi_lien_lac", "gia_tri": ["nguoi_la"], "trich": "lạ"},
        {"truong": "ai_bat_dau", "gia_tri": ["ho_truoc"], "trich": "nhắn trước"},
        {"truong": "ly_do_tien", "gia_tri": ["khac_phuc_loi"], "trich": "đơn lỗi"}]


def ask_next(history, scen, account, asked, reading=None, model=None, **k):
    """Stub chat model: a shipper story is gia_shipper at once; otherwise it keeps asking, and says chua_du at the end."""
    said = " ".join(m["text"] for m in history if m["role"] == "user")
    du_doan, q = ("gia_shipper", "") if "shipper" in said else (chat.CHUA_DU, f"hỏi {asked + 1}?")
    r = fake()
    r.parsed = chat.ChatTurn(du_doan=du_doan, cau_hoi=q)
    return r


PASSWORD, SECRET = "mat-khau-cua-bai-test", "khoa-ky-cookie-cua-bai-test"  # test values, never the real ones


def logged_in(app, ten, password=PASSWORD, **kw):
    """A client of the app holding the login cookie of `ten`."""
    c = TestClient(app, **kw)
    r = c.post("/login", json={"ten": ten, "mat_khau": password})
    assert r.status_code == 200, r.text
    return c


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The app on a fresh database, models stubbed, logged in as staff (admin may use the customer routes too)."""
    monkeypatch.setenv("APP_DB", str(tmp_path / "t.sqlite"))
    monkeypatch.setenv("DEMO_PASSWORD", PASSWORD)
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    monkeypatch.setattr(dialog, "dien_bang",
                        lambda text, f, h, **k: (dialog.clean_fills(SHIP if "shipper" in text else []), fake(), 0))
    monkeypatch.setattr(chat, "ask_next", ask_next)
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table, **k: fake(f"kết luận {c.muc}"))
    for kind in ("chat", "reader", "dien_bang", "ket_luan"):  # one model each, whatever .env says
        monkeypatch.setitem(settings.MODELS, kind, [f"stub-{kind}"])
    import app.auth
    import app.db
    import app.main
    importlib.reload(app.auth)  # its failed-login counts start empty
    importlib.reload(app.db)
    importlib.reload(app.main)
    return logged_in(app.main.app, "admin")


def test_transfer_check_by_label(client):
    r = {n: client.post("/transfer/check", json={"so_tk": n, "so_tien": 1000}).json()
         for n in ("000123450001", "000123450004", "000123450007", "000123450010", "999 888 777")}
    assert r["000123450001"]["tro_chuyen"] == "khong"
    assert r["000123450004"]["tro_chuyen"] == "moi_kiem_tra" and r["000123450004"]["loi_moi"]
    assert (r["000123450007"]["canh_bao"], r["000123450007"]["tro_chuyen"]) == ("vang", "bat_luon")
    assert (r["000123450010"]["canh_bao"], r["000123450010"]["tro_chuyen"]) == ("do", "bat_luon")
    assert r["999 888 777"]["so_tk"] == "999888777" and r["999 888 777"]["nhan"] == "moi"


def test_report_turns_label_and_staff_confirms_and_removes(client):
    acc = "000123450004"  # moi, ca_nhan
    s = client.post("/sessions", json={"so_tk": acc, "so_tien": 30000}).json()
    assert (s["kind"], s["text"], s["so_cau_da_hoi"]) == ("mo_dau", chat.OPENING_QUESTION, 0) and "vi_sao" not in s
    assert client.post(f"/sessions/{s['session_id']}/decision", json={"nut": "dung_lai"}).status_code == 409
    t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "shipper lạ nhắn trước bảo đơn lỗi"}).json()
    assert t["done"] and t["ket_luan"]["muc"] == "giong_chieu_lua" and t["ket_luan"]["top"] == "gia_shipper"
    d = client.post(f"/sessions/{s['session_id']}/decision", json={"nut": "kiem_tra_them"}).json()
    assert d["nhan_tai_khoan"] == "moi"  # one customer: light yellow, for that customer only (U2)
    c = client.post("/transfer/check", json={"so_tk": acc, "so_tien": 1}).json()
    assert (c["canh_bao"], c["vang_nhat"], c["tro_chuyen"]) == ("vang_nhat", True, "bat_luon")
    other = logged_in(client.app, "user1")
    c = other.post("/transfer/check", json={"so_tk": acc, "so_tien": 1}).json()  # the neutral reminder, no band
    assert (c["vang_nhat"], c["khach_da_bao"], c["canh_bao"]) == (True, False, None)
    shipper_report(other)  # a second customer: yellow for everyone
    assert client.post("/transfer/check", json={"so_tk": acc, "so_tien": 1}).json()["canh_bao"] == "vang"
    assert logged_in(client.app, "user2").post("/transfer/check", json={"so_tk": acc, "so_tien": 1}).json()["nhan"] \
        == "dang_bi_bao_cao"
    cl = client.get("/staff/clusters").json()
    assert cl["cum"][0]["tai_khoan"][0]["so_tk"] == acc and cl["cum"][0]["giong_chieu_lua"] == 2
    rep = client.get(f"/staff/reports/{d['report_id']}").json()
    assert rep["nut"] == "kiem_tra_them" and rep["noi_dung"]["bang_cau_chuyen"]["ten_khop_tu_xung"] == "khong"
    assert client.post(f"/staff/accounts/{acc}/label", json={"hanh_dong": "duyet"}).json()["nhan"] == "da_xac_nhan"
    assert client.post("/transfer/check", json={"so_tk": acc, "so_tien": 1}).json()["canh_bao"] == "do"
    assert client.post(f"/staff/accounts/{acc}/label", json={"hanh_dong": "go"}).json()["nhan"] == "moi"


def test_not_enough_goes_to_new_trick_list(client):
    s = client.post("/sessions", json={"so_tk": "000123450006", "so_tien": 5000}).json()
    for _ in range(4):  # the fixed opening question, then 3 questions
        t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "không biết"}).json()
    assert t["done"] and t["ket_luan"]["muc"] == "chua_du_can_cu"
    client.post(f"/sessions/{s['session_id']}/decision", json={"nut": "van_chuyen"})
    cl = client.get("/staff/clusters").json()
    assert cl["cum"] == [] and len(cl["co_the_la_chieu_moi"]) == 1
    assert client.post("/transfer/check", json={"so_tk": "000123450006", "so_tien": 1}).json()["nhan"] == "moi"


def test_image_one_char_off_gets_free_confirmation(client, monkeypatch):
    from core import reader
    rd = reader.Reading("vlm", {"kenh": "zalo", "tu_xung": "shipper"}, result=fake())
    rd.strings["account"] = ["000123450005"]  # paying 000123450004
    monkeypatch.setattr(reader, "READERS", [lambda img, model=None, **k: rd])
    s = client.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000}).json()
    t = client.post(f"/sessions/{s['session_id']}/messages", files={"image": ("a.png", PNG, "image/png")}).json()
    assert t["kind"] == "xac_nhan" and "000123450005" in t["text"] and t["so_cau_da_hoi"] == s["so_cau_da_hoi"]
    assert t["doc_anh"]["khong_chac"] == ["chuoi:account"] and set(t["doc_anh"]["truong"]) == {"kenh", "tu_xung"}
    t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "đúng số 0004"}).json()
    assert t["kind"] in ("cau_hoi", "ket_luan")


def down(*a, **k):
    raise llm.LLMError("down", "refused")


def test_model_failures_never_give_500_and_keep_the_verdict(client, monkeypatch):
    from core import reader
    monkeypatch.setattr(dialog, "dien_bang", down)
    monkeypatch.setattr(dialog, "viet_ket_luan", down)
    monkeypatch.setattr(reader, "READERS", [down])
    s = client.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000}).json()
    r = client.post(f"/sessions/{s['session_id']}/messages", files={"image": ("a.png", PNG, "image/png")})
    assert r.status_code == 200 and r.json()["kind"] == "doc_anh_loi"
    r = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "shipper lạ nhắn trước bảo đơn lỗi"})
    t = r.json()
    assert r.status_code == 200 and t["done"] and t["ket_luan"]["muc"] == "giong_chieu_lua"
    assert t["ket_luan"]["dau_hieu"] and t["text"]


def test_a_failed_turn_writes_no_message_rows(client, monkeypatch):
    import app.main
    s = client.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000}).json()
    sid = s["session_id"]
    rows = app.main.db.messages(sid)
    assert [m["role"] for m in rows] == ["assistant"]

    def crash(*a, **k):
        raise RuntimeError("bug")

    monkeypatch.setattr(app.main.S, "answer", crash)
    with pytest.raises(RuntimeError):
        client.post(f"/sessions/{sid}/messages", data={"text": "shipper"})
    assert app.main.db.messages(sid) == rows


def test_old_session_state_gets_409(client):
    import app.main
    app.main.db.save_session("old", "000123450004", 1000, {"table": {}, "done": False, "asked": []})
    r = client.post("/sessions/old/messages", data={"text": "x"})
    assert r.status_code == 409 and "bắt đầu lại" in r.json()["detail"]
    assert client.post("/sessions/old/decision", json={"nut": "dung_lai"}).status_code == 409


@pytest.mark.parametrize("ten_khop, words", [("co", "khớp"), ("khong", "không khớp"), (None, "chưa rõ có khớp")])
def test_name_match_line_is_settable(client, monkeypatch, ten_khop, words):
    seen = []
    monkeypatch.setattr(chat, "ask_next", lambda h, s, account, *a, **k: seen.append(account) or ask_next(h, s, account,
                                                                                                            *a, **k))
    body = {"so_tk": "000123450004", "so_tien": 30000, "tin_mo_dau": "mua hàng"}
    if ten_khop:
        body["ten_khop"] = ten_khop
    assert client.post("/sessions", json=body).status_code == 200
    assert seen == [chat.account_line("moi", "ca_nhan", ten_khop)] and f"tên chủ tài khoản {words} với" in seen[0]


def test_start_logs_the_model_names_only(client, caplog, monkeypatch):
    import logging
    import app.main
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-value")
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        with TestClient(app.main.app):
            pass
    lines = [r.getMessage() for r in caplog.records if "models" in r.getMessage()]
    assert len(lines) == 1 and "chat stub-chat;" in lines[0] and "secret-key-value" not in caplog.text


def test_healthz_models_local_skip_and_ocr(client, monkeypatch):
    import socket
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from core import session

    monkeypatch.delenv("OCR_URL", raising=False)
    monkeypatch.setattr(session, "LOCAL", {"down_until": 0.0})
    h = client.get("/healthz")
    assert h.status_code == 200
    j = h.json()
    assert j["models"] == {"chat": ["stub-chat"], "reader": ["stub-reader"], "writer": ["stub-ket_luan"]}  # staff
    assert "models" not in TestClient(client.app).get("/healthz").json()  # not for anyone else
    assert j["local"] == {"skipped": False, "until": None} and j["ocr"] == {"on": False, "ok": None}

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OCR_URL", f"http://127.0.0.1:{srv.server_port}")
    session.LOCAL["down_until"] = time.time() + 30
    j = client.get("/healthz").json()
    srv.shutdown()
    assert j["local"]["skipped"] is True and j["local"]["until"] and j["ocr"] == {"on": True, "ok": True}
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    monkeypatch.setenv("OCR_URL", f"http://127.0.0.1:{port}")
    assert client.get("/healthz").json()["ocr"] == {"on": True, "ok": False}
    assert str(port) not in client.get("/healthz").text  # the address stays private


# ---------------------------------------------------------------- Jev score for the staff queue
SCAM_ID, ORDINARY_ID = "gia_shipper", "bt_tra_shipper_khi_nhan_hang"


def jev_reply(probs, model="jev-1.14.0"):
    pick = max(probs, key=probs.get)
    return (200, {"model": model, "answers": {"kich_ban": {"choice": pick, "probabilities": probs, "confidence": 0.8}},
                  "usage": {"input_tokens": 4000}})


@pytest.fixture
def jev_on(client, fake_server, monkeypatch):
    """Jev on, pointed at the fake server; its background calls run on a pool the test waits for (shutdown)."""
    from concurrent.futures import ThreadPoolExecutor

    from core import jev
    monkeypatch.setattr(settings, "JEV", True)
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-jev-key")
    monkeypatch.setattr(jev, "URL", fake_server["url"] + "/v1/systemone")
    monkeypatch.setattr(jev, "_pool", ThreadPoolExecutor(max_workers=1))
    fake_server["default"] = jev_reply({SCAM_ID: 0.7, ORDINARY_ID: 0.3})
    return fake_server


def shipper_report(client):
    """One session to 'giống chiêu lừa' and the customer's button: (last turn, decision reply, seconds of the decision)."""
    s = client.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000}).json()
    t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "shipper lạ nhắn trước bảo đơn lỗi"}).json()
    t0 = time.perf_counter()
    d = client.post(f"/sessions/{s['session_id']}/decision", json={"nut": "kiem_tra_them"}).json()
    return t, d, time.perf_counter() - t0


def jev_lines():
    lines = [json.loads(x) for x in open(settings.USAGE_LOG, encoding="utf-8")] if os.path.exists(settings.USAGE_LOG) else []
    return [x for x in lines if x["kind"] == "jev"]


def test_jev_score_is_stored_with_the_report(client, jev_on, monkeypatch):
    from core import jev
    from core.scenarios import load
    scen = load()[0]
    accounts = []
    monkeypatch.setattr(chat, "ask_next", lambda h, sc, account, *a, **k: accounts.append(account) or
                        ask_next(h, sc, account, *a, **k))
    t, d, _ = shipper_report(client)
    jev._pool.shutdown(wait=True)
    (path, body), = jev_on["seen"]
    assert path == "/v1/systemone" and jev_on["headers"][0]["Authorization"] == "Bearer fake-jev-key"
    assert body["model"] == "jev-1.14.0"
    # the conversation and the account line the chat model read; the conclusion message is not sent
    assert body["state"] == {"cuoc_tro_chuyen": "Bạn: shipper lạ nhắn trước bảo đơn lỗi",
                             "tra_cuu_tai_khoan": accounts[-1]}
    q = body["questions"]["kich_ban"]
    assert q["type"] == "choice" and len(q["criteria"]) == 25
    assert q["criteria"][SCAM_ID] == f"{scen[SCAM_ID].ten} - {scen[SCAM_ID].mo_ta}"
    rep = client.get(f"/staff/reports/{d['report_id']}").json()
    assert (rep["jev_diem"], rep["jev_chon"], rep["jev_p"], rep["jev_model"]) == (0.7, SCAM_ID, 0.7, "jev-1.14.0")
    assert rep["muc"] == t["ket_luan"]["muc"] == "giong_chieu_lua" and set(d) == {"report_id", "nhan_tai_khoan"}
    line, = jev_lines()
    assert line["ok"] and line["model"] == "jev-1.14.0" and line["tokens_in"] == 4000
    assert line["usd"] == pytest.approx(4000 * 0.042 / 1e6)


@pytest.mark.parametrize("trouble", ["down", "slow"])
def test_jev_down_or_slow_leaves_the_customer_and_the_report_alone(client, jev_on, monkeypatch, trouble):
    from core import jev
    monkeypatch.setattr(settings, "JEV_TIMEOUT", 0.5)
    if trouble == "down":
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        monkeypatch.setattr(jev, "URL", f"http://127.0.0.1:{s.getsockname()[1]}/v1/systemone")
        s.close()
    else:
        jev_on["hang"] = 2.0
    t, d, seconds = shipper_report(client)
    assert seconds < 0.4 and set(d) == {"report_id", "nhan_tai_khoan"} and d["nhan_tai_khoan"] == "moi"
    jev._pool.shutdown(wait=True)
    rep = client.get(f"/staff/reports/{d['report_id']}").json()
    assert rep["jev_diem"] is None and rep["jev_chon"] is None and rep["muc"] == t["ket_luan"]["muc"]
    line, = jev_lines()
    reason = "refused" if trouble == "down" else "timeout"
    assert not line["ok"] and line["failed"] == [{"model": "jev-1.14.0", "reason": reason}] * 2  # one retry


@pytest.mark.parametrize("off", ["setting", "no_key"])
def test_jev_off_makes_no_request(client, jev_on, monkeypatch, tmp_path, off):
    from core import jev
    if off == "setting":
        monkeypatch.setattr(settings, "JEV", False)
    else:
        monkeypatch.delenv("TYPESAFE_API_KEY")
        monkeypatch.setattr(llm, "ROOT", tmp_path)  # no .env either
    _, d, _ = shipper_report(client)
    jev._pool.shutdown(wait=True)
    assert jev_on["seen"] == [] and jev_lines() == []
    assert client.get(f"/staff/reports/{d['report_id']}").json()["jev_diem"] is None


def test_staff_queue_by_verdict_then_jev_score_then_time(client):
    import app.main
    db = app.main.db
    rows = [("a", "giong_binh_thuong", 0.9, SCAM_ID), ("b", "giong_chieu_lua", None, None),
            ("c", "giong_chieu_lua", 0.2, ORDINARY_ID), ("d", "giong_chieu_lua", 0.95, SCAM_ID),
            ("e", "chua_du_can_cu", 0.5, SCAM_ID), ("f", "giong_chieu_lua", None, None)]
    ids = {}
    for i, (sid, muc, _, _) in enumerate(rows):
        ids[db.add_report(sid, f"00012345000{i}", muc, SCAM_ID, "dung_lai", [], [], {})] = sid
        db.x("UPDATE reports SET tao_luc=? WHERE session_id=?", (0 if sid == "f" else 10 + i, sid))

    def queue():
        return {ids[q["id"]]: q for q in client.get("/staff/queue").json()}

    assert list(queue()) == ["f", "b", "c", "d", "e", "a"]  # no score yet: verdict group, then oldest first
    for rid, sid in ids.items():
        _, _, diem, chon = next(r for r in rows if r[0] == sid)
        if diem is not None:
            db.set_jev(rid, diem, chon, 0.6, "jev-1.14.0")
    q = queue()
    assert list(q) == ["d", "c", "f", "b", "e", "a"]  # scored first by score, then the rest oldest first
    # Jev's pick in the other definite group than the chat verdict
    assert {sid: x["jev_khac"] for sid, x in q.items()} == {"d": False, "c": True, "f": None, "b": None, "e": None,
                                                            "a": True}
    assert q["d"]["jev_diem"] == 0.95 and q["f"]["jev_diem"] is None


def test_old_database_gets_the_jev_columns(tmp_path):
    import sqlite3

    from app import db as appdb
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as con:  # a file from before the Jev columns, with one report
        con.executescript(appdb.SCHEMA)
        con.execute("INSERT INTO reports (session_id, so_tk, muc, kich_ban, nut, sdt, link, noi_dung, tao_luc) "
                    "VALUES ('s', '1', 'giong_chieu_lua', 'x', 'dung_lai', '[]', '[]', '{}', 0)")
    db = appdb.DB(path)
    (old,) = db.reports()
    assert old["jev_diem"] is None and old["jev_model"] is None
    db.set_jev(old["id"], 0.4, "x", 0.4, "jev-1.14.0")
    assert db.reports()[0]["jev_diem"] == 0.4


def test_new_sessions_per_visitor_ip_are_limited_per_hour(client, monkeypatch):
    monkeypatch.setattr(settings, "SESSIONS_PER_IP_HOUR", 2)
    body = {"so_tk": "000123450004", "so_tien": 1000, "tin_mo_dau": "mình chuyển tiền"}
    assert [client.post("/sessions", json=body).status_code for _ in range(2)] == [200, 200]
    r = client.post("/sessions", json=body)
    assert r.status_code == 429 and "một giờ" in r.json()["detail"]  # a plain sentence the page shows as is
    assert logged_in(client.app, "user2", client=("203.0.113.9", 50000)).post("/sessions", json=body).status_code == 200
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 3601)  # an hour later the first visitor may start again
    assert client.post("/sessions", json=body).status_code == 200


def test_demo_seed_fills_the_staff_pages_once_and_reset_undoes_visitors(client):
    import app.main
    from app import seed
    db = app.main.db
    n = seed.seed(db)
    assert n >= 4 and seed.seed(db) == 0  # a second run adds nothing
    reps = db.reports()
    assert len(reps) == n and {r["muc"] for r in reps} == {"giong_chieu_lua", "giong_binh_thuong", "chua_du_can_cu"}
    q = client.get("/staff/queue").json()
    assert len(q) == n and all(client.get(f"/staff/reports/{x['id']}").status_code == 200 for x in q)
    assert client.get("/staff/clusters").json()["cum"]
    labels = {a["so_tk"]: a["nhan"] for a in db.accounts()}
    shipper_report(client)  # scam reports of two visitors turn a demo account yellow for everyone
    shipper_report(logged_in(client.app, "user1"))
    assert db.account("000123450004")["nhan"] == "dang_bi_bao_cao"
    assert seed.seed(db, reset=True) == n
    assert {a["so_tk"]: a["nhan"] for a in db.accounts()} == labels and len(db.reports()) == n
    assert db.q("SELECT COUNT(*) AS k FROM sessions")[0]["k"] == 0


def test_staff_report_story_table_has_words_next_to_the_ids(client, monkeypatch):
    """Every cell of a report's story table comes with words for staff: field name, value, source; the ids stay as
    stored, and a value read from the screenshot keeps its own source."""
    import app.main
    from app import seed
    from core import reader
    from core.schema import FIELDS, SOURCE_LABELS, field_name, value_label
    # every field and value of the catalogue has words, so any table a session can build does
    every = [field_name(n) for n in FIELDS] + [value_label(n, v) for n, f in FIELDS.items() for v in f.values]
    assert all(w and "_" not in w for w in every + list(SOURCE_LABELS.values()))
    rd = reader.Reading("vlm", {"kenh": "zalo"}, result=fake())
    monkeypatch.setattr(reader, "READERS", [lambda img, model=None, **k: rd])
    s = client.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000}).json()
    t = client.post(f"/sessions/{s['session_id']}/messages", data={"text": "shipper lạ nhắn trước bảo đơn lỗi"},
                    files={"image": ("a.png", PNG, "image/png")}).json()
    assert t["done"]
    rid = client.post(f"/sessions/{s['session_id']}/decision", json={"nut": "dung_lai"}).json()["report_id"]
    seed.seed(app.main.db)  # the hand-made demo reports (the world's carry no table)
    ids = [r["id"] for r in app.main.db.reports() if not r["noi_dung"].get("the_gioi")]
    assert rid in ids and len(ids) >= 5

    def words(x):
        return [x] if isinstance(x, str) else x
    for i in ids:
        rep = client.get(f"/staff/reports/{i}").json()
        table, lab = rep["noi_dung"]["bang_cau_chuyen"], rep["bang_cau_chuyen_nhan"]
        assert [r["truong"] for r in lab["dong"]] == [n for n in FIELDS if table.get(n) not in (None, [])]
        assert all(r["gia_tri"] == table[r["truong"]] for r in lab["dong"])
        cells = [w for r in lab["dong"] for w in (r["ten_truong"], *words(r["nhan_gia_tri"]), *r["nhan_nguon"])]
        cells += [w for e in lab["bang_chung"] for w in (e["ten_truong"], *words(e["nhan_gia_tri"]), e["nhan_nguon"])]
        cells += [k["ten_truong"] for k in lab["khong_chac"]] + [c["ten"] for c in lab["chuoi_trich"]]
        assert cells and all(isinstance(w, str) and w and "_" not in w for w in cells), i
    rows = {r["truong"]: r for r in client.get(f"/staff/reports/{rid}").json()["bang_cau_chuyen_nhan"]["dong"]}
    assert (rows["kenh"]["nhan_gia_tri"], rows["kenh"]["nhan_nguon"]) == ("Zalo", ["đọc từ ảnh"])
    assert (rows["tu_xung"]["ten_truong"], rows["tu_xung"]["nhan_gia_tri"], rows["tu_xung"]["nhan_nguon"]) == \
        ("Người kia tự xưng là ai", "shipper, nhân viên giao hàng", ["khách kể ở tin đầu"])


# ---------------------------------------------------------------- login (U1)
OPEN = {"/healthz", "/login", "/logout", "/"}  # every other route needs the login cookie
STAFF_PAGES = ("/web/staff.html", "/web/staff-reports.html", "/web/staff-approvals.html",
               "/web/staff-groups.html")  # Tổng quan, Báo cáo, Phê duyệt, Nhóm liên quan


def routes(app):
    """(method, path) of every API route and page outside OPEN, path parameters filled with dummies."""
    from fastapi.routing import APIRoute
    for r in app.routes:
        if isinstance(r, APIRoute) and r.path not in OPEN:
            for m in sorted(r.methods - {"HEAD"}):
                yield m, r.path.replace("{sid}", "x").replace("{rid}", "1").replace("{so_tk}", "1")


def test_every_route_but_health_needs_login(client):
    from app import auth
    anon = TestClient(client.app, follow_redirects=False)
    seen = set()
    for method, path in routes(client.app):
        r = anon.request(method, path)
        if path.endswith(".html"):  # a page sends the visitor to the login page
            assert r.status_code == 303 and r.headers["location"] == "/web/login.html", path
        else:
            assert r.status_code == 401, (method, path, r.status_code)
        seen.add(path)
    assert {"/transfer/check", "/sessions", "/sessions/x/decision", "/staff/queue", "/web/index.html",
            *STAFF_PAGES} <= seen
    for p in STAFF_PAGES:  # also when a page sits in web/, which the /web mount would serve to anyone without its route
        r = anon.get(p)
        assert r.status_code == 303 and r.headers["location"] == "/web/login.html", p
    assert anon.get("/healthz").status_code == 200 and anon.get("/web/login.html").status_code == 200
    raw = logged_in(client.app, "user1").cookies[auth.COOKIE]  # a customer's cookie with the name changed
    forged = TestClient(client.app)
    forged.cookies.set(auth.COOKIE, raw.replace("user1", "admin", 1))
    assert forged.get("/staff/queue").status_code == 401 and forged.get("/me").status_code == 401


def test_a_customer_gets_403_on_staff_routes(client):
    from app import auth
    u = logged_in(client.app, "user1", follow_redirects=False)
    staff = [(m, p) for m, p in routes(client.app) if p.startswith("/staff") or p in STAFF_PAGES]
    assert len(staff) >= 6 and all(u.request(m, p).status_code == 403 for m, p in staff)
    assert all(auth.STAFF_TEXT in u.get(p).text for p in STAFF_PAGES)
    assert u.get("/web/index.html").status_code == 200
    assert u.get("/me").json() == {"ten": "user1", "vai": "khach"}
    assert client.get("/me").json() == {"ten": "admin", "vai": "nhan_vien"}
    assert all(client.get(p).status_code == 200 for p in STAFF_PAGES)


def test_login_cookie_is_httponly_lax_14_days_and_secure_over_https(client, monkeypatch):
    r = TestClient(client.app).post("/login", json={"ten": "user2", "mat_khau": PASSWORD})
    assert r.json() == {"ten": "user2", "vai": "khach", "trang": "/web/index.html"}
    c = r.headers["set-cookie"].lower()
    assert "httponly" in c and "samesite=lax" in c and "max-age=1209600" in c and "secure" not in c
    r = TestClient(client.app, base_url="https://testserver").post("/login", json={"ten": " Admin ", "mat_khau": PASSWORD})
    assert r.json()["trang"] == "/web/staff.html" and "secure" in r.headers["set-cookie"].lower()
    u = logged_in(client.app, "user3")
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 14 * 86400 + 60)  # the cookie's own expiry, not the browser's
    assert u.get("/me").status_code == 401


def test_wrong_password_and_the_failed_login_limit(client, monkeypatch):
    from app import auth
    anon = TestClient(client.app)
    r = anon.post("/login", json={"ten": "user1", "mat_khau": "sai"})
    assert r.status_code == 401 and "Sai" in r.json()["detail"] and auth.COOKIE not in anon.cookies
    assert anon.post("/login", json={"ten": "user9", "mat_khau": PASSWORD}).status_code == 401  # no such user
    for _ in range(8):  # 10 failures from this IP
        anon.post("/login", json={"ten": "admin", "mat_khau": "doan"})
    r = anon.post("/login", json={"ten": "user1", "mat_khau": PASSWORD})  # now even the right one waits
    assert r.status_code == 429 and "10 phút" in r.json()["detail"] and auth.COOKIE not in anon.cookies
    logged_in(client.app, "user1", client=("203.0.113.9", 50000))  # another IP is not held
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 601)
    assert anon.post("/login", json={"ten": "user1", "mat_khau": PASSWORD}).status_code == 200


def test_no_route_returns_or_logs_the_password(client, caplog):
    import logging
    texts = []
    with caplog.at_level(logging.DEBUG):
        anon = TestClient(client.app)
        for body in ({"ten": "user1", "mat_khau": PASSWORD + "x"}, {"mat_khau": PASSWORD}, {"ten": 1, "mat_khau": PASSWORD},
                     {"ten": "user1", "mat_khau": PASSWORD}):
            r = anon.post("/login", json=body)
            texts += [r.text, str(r.headers)]
        texts += [anon.get(p).text for p in ("/me", "/healthz", "/web/index.html", "/web/login.html", *STAFF_PAGES,
                                             "/web/staff.js")]
        texts += [client.get(p).text for p in STAFF_PAGES]  # as the admin
    assert not [t for t in texts if PASSWORD in t] and PASSWORD not in caplog.text


@pytest.mark.parametrize("missing", ["DEMO_PASSWORD", "SESSION_SECRET"])
def test_app_refuses_to_start_without_the_login_settings(client, monkeypatch, tmp_path, missing):
    import app.main
    monkeypatch.setattr(llm, "ROOT", tmp_path)  # no .env to fall back on
    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeError, match=missing):
        with TestClient(app.main.app):
            pass


def test_sessions_and_reports_carry_the_customer(client):
    import app.main
    u1, u2 = logged_in(client.app, "user1"), logged_in(client.app, "user2")
    sid = u1.post("/sessions", json={"so_tk": "000123450004", "so_tien": 30000}).json()["session_id"]
    assert app.main.db.session(sid)["khach"] == "user1"
    assert u2.post(f"/sessions/{sid}/messages", data={"text": "shipper"}).status_code == 404  # not their session
    assert u1.post(f"/sessions/{sid}/messages", data={"text": "shipper lạ nhắn trước bảo đơn lỗi"}).json()["done"]
    assert u2.post(f"/sessions/{sid}/decision", json={"nut": "dung_lai"}).status_code == 404
    d = u1.post(f"/sessions/{sid}/decision", json={"nut": "dung_lai"}).json()
    assert client.get(f"/staff/reports/{d['report_id']}").json()["khach"] == "user1"
    assert app.main.db.session(sid)["khach"] == "user1"  # later turns keep it


def test_old_database_gets_the_khach_columns(tmp_path):
    import sqlite3

    from app import db as appdb
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as con:  # sessions and reports as before U1, one row each
        con.executescript("""
            CREATE TABLE sessions (id TEXT PRIMARY KEY, so_tk TEXT NOT NULL, so_tien INTEGER, state TEXT NOT NULL,
              tao_luc REAL NOT NULL);
            CREATE TABLE reports (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL UNIQUE,
              so_tk TEXT NOT NULL, muc TEXT NOT NULL, kich_ban TEXT, nut TEXT NOT NULL, sdt TEXT NOT NULL,
              link TEXT NOT NULL, noi_dung TEXT NOT NULL, tao_luc REAL NOT NULL);
            INSERT INTO sessions VALUES ('s', '1', 1000, '{}', 0);
            INSERT INTO reports (session_id, so_tk, muc, kich_ban, nut, sdt, link, noi_dung, tao_luc)
              VALUES ('s', '1', 'giong_chieu_lua', 'x', 'dung_lai', '[]', '[]', '{}', 0);""")
    db = appdb.DB(path)
    assert db.session("s")["khach"] is None and db.reports()[0]["khach"] is None
    db.save_session("t", "2", 1000, {}, khach="user3")
    db.add_report("t", "2", "giong_binh_thuong", "x", "dung_lai", [], [], {})
    assert db.session("t")["khach"] == "user3" and db.reports()[1]["khach"] == "user3"
    assert appdb.DB(path).session("t")["khach"] == "user3"  # opening it again changes nothing


# ---------------------------------------------------------------- reset, skips, "do not remind", hint (U1)
NEW, NEW2, YELLOW, RED, KNOWN = "000123450004", "000123450006", "000123450007", "000123450010", "000123450001"


def check(c, so_tk):
    return c.post("/transfer/check", json={"so_tk": so_tk, "so_tien": 30000}).json()


def skip(c, so_tk, so_tien=30000, khong_nhac=False):
    return c.post("/transfer/skip", json={"so_tk": so_tk, "so_tien": so_tien, "khong_nhac": khong_nhac})


def test_reset_restores_the_seed_and_an_open_session_still_finishes(client):
    import app.main
    from app import seed
    db = app.main.db
    n = seed.seed(db)
    labels = {a["so_tk"]: a["nhan"] for a in db.accounts()}
    u1, u2 = logged_in(client.app, "user1"), logged_in(client.app, "user2")
    sid = u1.post("/sessions", json={"so_tk": NEW, "so_tien": 30000}).json()["session_id"]  # open during the reset
    shipper_report(client)  # a visitor's report turns NEW yellow
    client.post(f"/staff/accounts/{YELLOW}/label", json={"hanh_dong": "duyet"})
    assert skip(u2, NEW2, khong_nhac=True).status_code == 200 and check(u2, NEW2)["khong_nhac"]
    assert client.get("/staff/skips").json()
    r = client.post("/staff/reset")
    assert r.status_code == 200 and r.json()["bao_cao_mau"] == n
    assert {a["so_tk"]: a["nhan"] for a in db.accounts()} == labels and len(db.reports()) == n
    assert client.get("/staff/skips").json() == [] and not check(u2, NEW2)["khong_nhac"]
    t = u1.post(f"/sessions/{sid}/messages", data={"text": "shipper lạ nhắn trước bảo đơn lỗi"})
    assert t.status_code == 200 and t.json()["done"]
    d = u1.post(f"/sessions/{sid}/decision", json={"nut": "dung_lai"})
    assert d.status_code == 200 and client.get(f"/staff/reports/{d.json()['report_id']}").json()["khach"] == "user1"


def test_skips_are_recorded_and_shown_to_staff_red_first(client):
    import app.main
    db = app.main.db
    u1, u2, u3 = (logged_in(client.app, u) for u in ("user1", "user2", "user3"))
    labels = {a["so_tk"]: a["nhan"] for a in db.accounts()}
    assert skip(u1, NEW, 30000).status_code == 200
    assert skip(u2, YELLOW, 50000).status_code == 200 and skip(u1, YELLOW, 60000).status_code == 200
    assert skip(u1, KNOWN).status_code == 400  # a known receiver has no check to skip
    assert {a["so_tk"]: a["nhan"] for a in db.accounts()} == labels  # a skip never changes a label
    view = client.get("/staff/skips").json()
    assert [a["so_tk"] for a in view] == [YELLOW, NEW] and not any(a["co_luot_do"] for a in view)
    assert view[0]["so_luot"] == 2 and {(x["khach"], x["nhan"], x["so_tien"]) for x in view[0]["luot"]} == {
        ("user2", "dang_bi_bao_cao", 50000), ("user1", "dang_bi_bao_cao", 60000)}
    client.post(f"/staff/accounts/{NEW}/label", json={"hanh_dong": "duyet"})  # NEW turns red: a later skip is marked
    assert skip(u3, NEW, 70000).status_code == 200 and skip(u3, RED, 80000).status_code == 200
    view = client.get("/staff/skips").json()
    assert [(a["so_tk"], a["co_luot_do"]) for a in view[:2]] in ([(NEW, True), (RED, True)], [(RED, True), (NEW, True)])
    new = next(a for a in view if a["so_tk"] == NEW)
    assert [x["nhan"] for x in new["luot"]] == ["da_xac_nhan", "moi"]  # newest first, each with its label then
    assert new["nhan"] == "da_xac_nhan" and new["chu_tk"] == "LE MINH TUAN"


def test_do_not_remind_is_per_customer_never_for_red_and_ends_when_the_label_worsens(client):
    u1, u2 = logged_in(client.app, "user1"), logged_in(client.app, "user2")
    c = check(u1, NEW)
    assert c["co_the_khong_nhac"] and not c["khong_nhac"]
    assert check(u1, YELLOW)["co_the_khong_nhac"] and not check(u1, RED)["co_the_khong_nhac"]
    assert not check(u1, KNOWN)["co_the_khong_nhac"]
    skip(u1, NEW, khong_nhac=True)
    skip(u1, YELLOW, khong_nhac=True)
    skip(u1, RED, khong_nhac=True)  # not offered for red: no mark
    assert check(u1, NEW)["khong_nhac"] and check(u1, YELLOW)["khong_nhac"] and not check(u1, RED)["khong_nhac"]
    assert not check(u2, NEW)["khong_nhac"]  # per customer
    shipper_report(u2)  # NEW: new -> light yellow (one customer, U2), worse than when user1 ticked
    assert check(u1, NEW)["vang_nhat"] and not check(u1, NEW)["khong_nhac"]
    client.post(f"/staff/accounts/{NEW}/label", json={"hanh_dong": "go"})  # back to new: the mark stays ended
    assert not check(u1, NEW)["khong_nhac"]
    client.post(f"/staff/accounts/{YELLOW}/label", json={"hanh_dong": "duyet"})  # yellow -> red
    assert not check(u1, YELLOW)["khong_nhac"]
    client.post(f"/staff/accounts/{YELLOW}/label", json={"hanh_dong": "go"})
    assert not check(u1, YELLOW)["khong_nhac"]


def test_screenshot_hint_is_page_text_only(client, monkeypatch):
    import re
    hint = re.search(r'id="goi_y_anh"[^>]*>([^<]+)<', client.get("/web/index.html").text).group(1).strip()
    assert "ảnh chụp" in hint
    histories = []
    monkeypatch.setattr(chat, "ask_next", lambda h, *a, **k: histories.append([dict(m) for m in h]) or ask_next(h, *a, **k))
    u = logged_in(client.app, "user1")
    s = u.post("/sessions", json={"so_tk": NEW, "so_tien": 30000}).json()
    assert s["text"] == chat.OPENING_QUESTION
    u.post(f"/sessions/{s['session_id']}/messages", data={"text": "người bán hàng nhắn"})
    # the opening question is not in the model's history (core/session.py::start): the first call reads the answer alone
    assert histories[0] == [{"role": "user", "text": "người bán hàng nhắn"}]
    assert not [m for h in histories for m in h if hint in m["text"]]
