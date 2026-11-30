"""E14 cross-check: R1 flag and R2 repair on fixed inputs, and core.reader.read_screenshot with the OCR service off,
down, slow, up."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core import llm, ocr_check, reader


def found(number, lines):
    return not ocr_check.flagged(number, ocr_check.digit_groups(lines))


def test_r1_finds_numbers_split_by_spaces_dots_plus84_and_line_wraps():
    lines = ["STK: 1903 6688 8899 Techcombank", "Gọi 0912.345.678 hoặc +84 86 9448260", "Zalo +84869448261",
             "Số tài khoản 1234567", "89012", "0383 9968 701 (ted16699)"]
    for n in ("190366888899", "0912345678", "0869448260", "0869448261", "123456789012", "03839968701"):
        assert found(n, lines), n
    assert not found("190366888898", lines)


@pytest.mark.parametrize("line", ["SĐT 0912345678 0987654321", "0912345678, 0987654321", "0912345678 / 0987654321",
                                  "0912345678 - 0987654321", "0912345678 0987.654.321", "STK0912345678 0987654321đ"])
def test_r1_finds_two_numbers_side_by_side_on_one_line(line):
    assert found("0912345678", [line]) and found("0987654321", [line])


def test_r1_flags_a_number_seen_only_inside_a_longer_one():
    lines = ["Số tài khoản:68889399999,tại Vietcombank"]  # web_13: the reader dropped the last digit
    assert not found("6888939999", lines)
    assert not found("8889399999", lines)  # first digit dropped
    assert found("68889399999", lines)
    _, bad, notes = ocr_check.check({"account": ["6888939999"]}, lines)
    assert notes[0]["repaired"] == "68889399999" and bad == []


def test_r2_repairs_only_when_one_run_is_near():
    runs = ocr_check.digit_runs(["Nạp vào STK 97022971510 ACB", "lúc 15:02"])
    assert ocr_check.repair("9702297150", runs) == "97022971510"  # one digit dropped by the reader
    assert ocr_check.repair("9702291234", runs) is None  # 4 edits away
    two = ocr_check.digit_runs(["STK 97022971510", "STK 97022971519"])
    assert ocr_check.repair("9702297151", two) is None  # two candidates: stays flagged


def test_r2_never_repairs_to_fewer_than_8_digits():
    lines = ["Số điện thoại đăng ký: 091"]  # web_07: the rest of the number is masked in the image
    out, bad, notes = ocr_check.check({"phone": ["0919"]}, lines)
    assert out["phone"] == ["0919"] and bad == ["phone"] and notes[0]["repaired"] is None


def test_check_repairs_flags_and_keeps_numbers_found():
    lines = ["Chuyển vào STK 261918183031 TPBank", "Hotline 0378219038"]
    strings = {"account": ["26191818301", "555566667777"], "phone": ["0378219038"], "link": ["x.vn"], "amount": []}
    out, bad, notes = ocr_check.check(strings, lines)
    assert out["account"] == ["261918183031", "555566667777"]
    assert out["phone"] == ["0378219038"] and out["link"] == ["x.vn"]
    assert bad == ["account"]
    assert {n["value"]: n["repaired"] for n in notes} == {"26191818301": "261918183031", "555566667777": None}


def reading(account):
    r = reader.Reading("vlm", {"kenh": "zalo"}, result=llm.Result({}, "", 1, 1, 0.0, 0.0, "stub"))
    r.strings["account"] = list(account)
    return r


@pytest.fixture
def vlm(monkeypatch):
    """The VLM reader stubbed; vlm.vlm_seconds sets how long it takes."""
    def read(img, model=None, **k):
        time.sleep(read.vlm_seconds)
        return reading(["26191818301"])
    read.vlm_seconds = 0.0
    monkeypatch.setattr(reader, "READERS", [read])
    return read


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


def test_off_by_default_gives_the_reading_unchanged(vlm, monkeypatch):
    monkeypatch.delenv("OCR_URL", raising=False)
    assert ocr_check.start(b"img") is None
    fields, strings, unsure, results = reader.read_screenshot(b"img")
    assert strings["account"] == ["26191818301"] and unsure == [] and fields == {"kenh": "zalo"}


def test_service_up_repairs_the_number(vlm, service, monkeypatch):
    monkeypatch.setenv("OCR_URL", service())
    seen = []
    _, strings, unsure, _ = reader.read_screenshot(b"img", ocr_report=lambda *a: seen.append(a))
    assert strings["account"] == ["261918183031"] and unsure == []
    assert len(seen) == 1 and seen[0][0] is None and seen[0][2] == {"account": {"26191818301": "261918183031"}}


def test_service_down_gives_the_reading_unchanged(vlm, monkeypatch, caplog):
    monkeypatch.setenv("OCR_URL", "http://127.0.0.1:9")  # discard port: nothing listens
    seen = []
    _, strings, unsure, _ = reader.read_screenshot(b"img", ocr_report=lambda *a: seen.append(a))
    assert strings["account"] == ["26191818301"] and unsure == []
    assert "ocr_check skipped" in caplog.text
    assert [(s[0], s[2]) for s in seen] == [("refused", {})]


def test_service_slow_gives_the_reading_unchanged_after_vlm_plus_grace(vlm, service, monkeypatch, caplog):
    monkeypatch.setattr(ocr_check, "GRACE", 0.3)
    vlm.vlm_seconds = 0.5
    monkeypatch.setenv("OCR_URL", service(delay=2.0))
    t0 = time.perf_counter()
    _, strings, unsure, _ = reader.read_screenshot(b"img")
    assert 0.5 + 0.3 <= time.perf_counter() - t0 < 0.5 + 0.3 + 0.4
    assert strings["account"] == ["26191818301"] and unsure == []
    assert "ocr_check skipped" in caplog.text


def test_ocr_reply_after_2s_is_used_when_the_vlm_is_still_reading(vlm, service, monkeypatch):
    vlm.vlm_seconds = 3.0  # default GRACE; the OCR replies 2.5 s after the image is sent, before the VLM is done
    monkeypatch.setenv("OCR_URL", service(delay=2.5))
    t0 = time.perf_counter()
    _, strings, unsure, _ = reader.read_screenshot(b"img")
    assert time.perf_counter() - t0 < 3.0 + 0.3  # no wait past the VLM
    assert strings["account"] == ["261918183031"] and unsure == []
