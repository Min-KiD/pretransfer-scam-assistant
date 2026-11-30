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


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DB", str(tmp_path / "t.sqlite"))
    monkeypatch.setattr(dialog, "dien_bang",
                        lambda text, f, h, **k: (dialog.clean_fills(SHIP if "shipper" in text else []), fake(), 0))
    monkeypatch.setattr(chat, "ask_next", ask_next)
    monkeypatch.setattr(dialog, "viet_ket_luan", lambda c, ten, table, **k: fake(f"kết luận {c.muc}"))
    for kind in ("chat", "reader", "dien_bang", "ket_luan"):  # one model each, whatever .env says
        monkeypatch.setitem(settings.MODELS, kind, [f"stub-{kind}"])
    import app.db
    import app.main
    importlib.reload(app.db)
    importlib.reload(app.main)
    return TestClient(app.main.app)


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
    assert d["nhan_tai_khoan"] == "dang_bi_bao_cao"
    assert client.post("/transfer/check", json={"so_tk": acc, "so_tien": 1}).json()["canh_bao"] == "vang"
    cl = client.get("/staff/clusters").json()
    assert cl["cum"][0]["tai_khoan"][0]["so_tk"] == acc and cl["cum"][0]["giong_chieu_lua"] == 1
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
    t = client.post(f"/sessions/{s['session_id']}/messages", files={"image": ("a.png", b"x", "image/png")}).json()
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
    r = client.post(f"/sessions/{s['session_id']}/messages", files={"image": ("a.png", b"x", "image/png")})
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
    assert j["models"] == {"chat": ["stub-chat"], "reader": ["stub-reader"], "writer": ["stub-ket_luan"]}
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


# ---------------------------------------------------------------- Jev score for the staff queue (R1 Part C)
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
    assert seconds < 0.4 and set(d) == {"report_id", "nhan_tai_khoan"} and d["nhan_tai_khoan"] == "dang_bi_bao_cao"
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
    with sqlite3.connect(path) as con:  # a file from before Part C, with one report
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
    assert TestClient(client.app, client=("203.0.113.9", 50000)).post("/sessions", json=body).status_code == 200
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
    _, d, _ = shipper_report(client)  # a visitor's scam report turns a demo account yellow for everyone
    assert db.account("000123450004")["nhan"] == "dang_bi_bao_cao"
    assert seed.seed(db, reset=True) == n
    assert {a["so_tk"]: a["nhan"] for a in db.accounts()} == labels and len(db.reports()) == n
    assert db.q("SELECT COUNT(*) AS k FROM sessions")[0]["k"] == 0
