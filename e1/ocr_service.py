"""PP-OCRv6 as one warm HTTP service on the GPU box, for core.ocr_check (OCR_URL; EXPERIMENTS.md, E14).

  python -m e1.ocr_service [--port 8100]     # binds 127.0.0.1 only; reach it through an ssh tunnel

POST /ocr  body = image bytes  -> {"lines": [{"text", "box"}], "seconds"}  (lines in PaddleOCR's order; same model,
           settings and code as the PP-OCRv6 runs of EXPERIMENTS.md, E1b and E4: e1.open_models.PPOCR)
           400 when Content-Length is missing, not a number, negative, zero or longer than the body sent;
           413 above MAX_BODY; 422 when the image cannot be read.
GET /health                    -> {"ok", "cold_start_s", "requests", "versions", "python", "model", GPU memory}
Each connection gets its own thread, so a slow or stalled client holds only its own thread (and at most
SOCKET_TIMEOUT per read); the model reads one image at a time under LOCK (it is not shared between threads). The image
goes through a temporary file so the decode path is the one those runs used. The full package list of the process is
printed once in the READY line at start, not served.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

T0 = time.perf_counter()
STATE = {"requests": 0}
LOCK = threading.Lock()
# The app refuses an upload above 8 MiB (app/main.py, post_message) and core.ocr_check posts those bytes unchanged
# (raw, not base64), so no request from the app is larger.
MAX_BODY = 8 * 1024 * 1024
# Seconds one read or write on a connection may wait (core.ocr_check gives up on the whole call after 15 s anyway).
SOCKET_TIMEOUT = 30


def make_handler(ocr, info):
    class Handler(BaseHTTPRequestHandler):
        timeout = SOCKET_TIMEOUT  # socketserver.StreamRequestHandler sets it on the connection

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"error": "not found"})
            import subprocess
            import torch
            smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            mine = [int(m) for p, m in (x.split(",") for x in smi.splitlines() if "," in x) if int(p) == os.getpid()]
            self._send(200, {**info, "ok": True, "requests": STATE["requests"],
                             "gpu_mib_reserved": round(torch.cuda.memory_reserved() / 2**20),
                             "gpu_mib_max_reserved": round(torch.cuda.max_memory_reserved() / 2**20),
                             "gpu_mib_max_allocated": round(torch.cuda.max_memory_allocated() / 2**20),
                             "gpu_mib_process": mine[0] if mine else None})

        def do_POST(self):
            if self.path != "/ocr":
                return self._send(404, {"error": "not found"})
            raw = self.headers.get("Content-Length", "").strip()
            if not (raw.isascii() and raw.isdigit()):  # missing, not a number or negative: never read to the end
                self.close_connection = True
                return self._send(400, {"error": "Content-Length required"})
            n = int(raw)
            if n > MAX_BODY:
                self.close_connection = True
                return self._send(413, {"error": f"body over {MAX_BODY} bytes"})
            data = self.rfile.read(n)
            if not data:
                return self._send(400, {"error": "empty body"})
            if len(data) < n:
                self.close_connection = True
                return self._send(400, {"error": "body shorter than Content-Length"})
            t0 = time.perf_counter()
            try:
                # PaddleX picks its reader by file suffix: an unknown one yields no result
                suffix = ".png" if data[:4] == b"\x89PNG" else ".webp" if data[8:12] == b"WEBP" else ".jpg"
                with LOCK, tempfile.NamedTemporaryFile(suffix=suffix) as f:
                    f.write(data)
                    f.flush()
                    lines = ocr(Path(f.name), "")["lines"]
            except Exception as e:  # unreadable image and the like: the client keeps its reading
                return self._send(422, {"error": f"{type(e).__name__}: {str(e)[:200]}"})
            with LOCK:
                STATE["requests"] += 1
            self._send(200, {"lines": lines, "seconds": round(time.perf_counter() - t0, 4)})

        def log_message(self, fmt, *a):
            pass

    return Handler


def packages() -> dict:
    """Every installed distribution with a module loaded in this process after the warm-up read: the pip list the
    deploy image needs (name -> version)."""
    import sys
    from importlib.metadata import packages_distributions, version
    dists = packages_distributions()
    names = {d for m in list(sys.modules) for d in dists.get(m.split(".")[0], [])}
    return dict(sorted((n, version(n)) for n in names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("OCR_PORT", 8100)))
    ap.add_argument("--warmup", default="", help="an image to read once before serving (CUDA init, kernel autotune)")
    a = ap.parse_args()
    from e1.open_models import PPOCR, versions
    ocr = PPOCR()
    if a.warmup:
        ocr(Path(a.warmup), "")
    info = {"cold_start_s": round(time.perf_counter() - T0, 2), "versions": versions(),
            "python": platform.python_version(),
            "model": "PP-OCRv6_medium_det + PP-OCRv6_medium_rec, PaddleOCR transformers engine, gpu:0"}
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(ocr, info))
    print("READY " + json.dumps({**info, "packages": packages(), "port": a.port, "pid": os.getpid()}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
