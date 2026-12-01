"""e1/ocr_service.py without paddle: the POST /ocr length checks, the reply format, one slow client not blocking."""
import http.client
import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from e1 import ocr_service

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 100


@pytest.fixture
def server():
    calls = []

    def fake_ocr(path, prompt):
        calls.append(path.suffix)
        return {"lines": [{"text": "STK 0123 4567 890", "box": [0, 0, 10, 10]}]}

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ocr_service.make_handler(fake_ocr, {}))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_port, calls
    srv.shutdown()


def post(port, body=b"", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("POST", "/ocr", skip_accept_encoding=True)
    for k, v in (headers or {}).items():
        c.putheader(k, v)
    c.endheaders()
    if body:
        c.send(body)
    r = c.getresponse()
    out = r.status, json.loads(r.read())
    c.close()
    return out


def test_valid_image_keeps_the_reply_format(server):
    port, calls = server
    code, obj = post(port, PNG, {"Content-Length": str(len(PNG))})
    assert code == 200 and set(obj) == {"lines", "seconds"}
    assert obj["lines"] == [{"text": "STK 0123 4567 890", "box": [0, 0, 10, 10]}] and calls == [".png"]


@pytest.mark.parametrize("length", [None, "abc", "-1", "0", "1e3", ""])
def test_missing_or_invalid_length_is_400(server, length):
    port, calls = server
    code, _ = post(port, b"", {} if length is None else {"Content-Length": length})
    assert code == 400 and not calls


def test_over_the_cap_is_413_without_reading_the_body(server):
    port, calls = server
    code, obj = post(port, b"", {"Content-Length": str(ocr_service.MAX_BODY + 1)})
    assert code == 413 and not calls


def test_body_shorter_than_its_length_is_400(server):
    port, calls = server
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    s.sendall(b"POST /ocr HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n\r\n" + PNG)
    s.shutdown(socket.SHUT_WR)  # the client stops before 500 bytes
    reply = s.recv(4096)
    s.close()
    assert reply.startswith(b"HTTP/1.0 400") and not calls


def test_a_stalled_client_does_not_block_others(server):
    port, calls = server
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    s.sendall(b"POST /ocr HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n\r\n")  # body never sent
    t0 = time.perf_counter()
    code, _ = post(port, PNG, {"Content-Length": str(len(PNG))})
    assert code == 200 and time.perf_counter() - t0 < 5
    s.close()
