"""API flow with the model stubbed: transfer check, session, decision -> report -> label loop, clusters."""
import importlib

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
