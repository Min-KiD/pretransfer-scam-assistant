"""E14 cross-check: R1 flag and R2 repair on fixed inputs, and read_image with the OCR service off, down, slow, up."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core import llm, ocr_check, vision


def test_r1_finds_numbers_split_by_spaces_dots_and_line_wraps():
    lines = ["STK: 1903 6688 8899 Techcombank", "Gọi 0912.345.678 hoặc +84 86 9448260", "Số tài khoản 1234567", "89012"]
    text = ocr_check.blob(lines)
    for n in ("190366888899", "0912345678", "0869448260", "123456789012"):
        assert not ocr_check.flagged(n, text), n
    assert ocr_check.flagged("190366888898", text)


def test_r2_repairs_only_when_one_run_is_near():
    runs = ocr_check.digit_runs(["Nạp vào STK 97022971510 ACB", "lúc 15:02"])
    assert ocr_check.repair("9702297150", runs) == "97022971510"  # one digit dropped by the reader
    assert ocr_check.repair("9702291234", runs) is None  # 4 edits away
    two = ocr_check.digit_runs(["STK 97022971510", "STK 97022971519"])
    assert ocr_check.repair("9702297151", two) is None  # two candidates: stays flagged


def test_check_repairs_flags_and_keeps_numbers_found():
    lines = ["Chuyển vào STK 261918183031 TPBank", "Hotline 0378219038"]
    strings = {"account": ["26191818301", "555566667777"], "phone": ["0378219038"], "link": ["x.vn"], "amount": []}
    out, bad, notes = ocr_check.check(strings, lines)
    assert out["account"] == ["261918183031", "555566667777"]
    assert out["phone"] == ["0378219038"] and out["link"] == ["x.vn"]
    assert bad == ["account"]
    assert {n["value"]: n["repaired"] for n in notes} == {"26191818301": "261918183031", "555566667777": None}


def reading(account):
    r = vision.Reading("vlm", {"kenh": "zalo"}, result=llm.Result({}, "", 1, 1, 0.0, 0.0, "stub"))
    r.strings["account"] = list(account)
    return r


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.setattr(vision, "READERS", [lambda img, model=None: reading(["26191818301"])])


class _Handler(BaseHTTPRequestHandler):
    delay = 0.0
    lines = ["Chuyển vào STK 261918183031 TPBank"]

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(self.delay)
        body = json.dumps({"lines": [{"text": t, "box": [0, 0, 1, 1]} for t in self.lines], "seconds": 0.01}).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:  # the client gave up (slow-service test)
            pass

    def log_message(self, *a):
        pass


@pytest.fixture
def service():
    servers = []

    def make(delay=0.0):
        h = type("H", (_Handler,), {"delay": delay})
        srv = ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"
    yield make
    for s in servers:
        s.shutdown()


def test_off_by_default_gives_the_reading_unchanged(reader, monkeypatch):
    monkeypatch.delenv("OCR_URL", raising=False)
    assert ocr_check.start(b"img") is None
    fields, strings, unsure, results = vision.read_image(b"img")
    assert strings["account"] == ["26191818301"] and unsure == [] and fields == {"kenh": "zalo"}


def test_service_up_repairs_the_number(reader, service, monkeypatch):
    monkeypatch.setenv("OCR_URL", service())
    _, strings, unsure, _ = vision.read_image(b"img")
    assert strings["account"] == ["261918183031"] and unsure == []


def test_service_down_gives_the_reading_unchanged(reader, monkeypatch, caplog):
    monkeypatch.setenv("OCR_URL", "http://127.0.0.1:9")  # discard port: nothing listens
    _, strings, unsure, _ = vision.read_image(b"img")
    assert strings["account"] == ["26191818301"] and unsure == []
    assert "ocr_check skipped" in caplog.text


def test_service_slow_gives_the_reading_unchanged_within_the_timeout(reader, service, monkeypatch, caplog):
    monkeypatch.setattr(ocr_check, "TIMEOUT", 0.3)
    monkeypatch.setenv("OCR_URL", service(delay=1.0))
    t0 = time.perf_counter()
    _, strings, unsure, _ = vision.read_image(b"img")
    assert time.perf_counter() - t0 < 0.8
    assert strings["account"] == ["26191818301"] and unsure == []
    assert "ocr_check skipped" in caplog.text
