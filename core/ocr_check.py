"""Cross-check of the screenshot reader's numbers against PP-OCRv6 text (E14). Off unless OCR_URL is set.

OCR_URL: base URL of the OCR service (`POST <OCR_URL>/ocr` with the image bytes as the body returns
{"lines": [{"text", "box"}], "seconds"}), on the GPU box behind an ssh tunnel; read from the environment only. Empty
or unset: start() returns None and core.reader.read_screenshot returns exactly what it returns without this module.

R1 flag: an account or phone number the reader returned is found when it equals one digit group of the OCR text or
several consecutive ones (groups = digits split by spaces, dots or line breaks; "+84" read as "0"), so a number the
OCR shows as "0383 9968 701", "0912.345.678" or wrapped over two lines is found, and a number that appears only
inside a longer group (a digit dropped at either end) is not. A number not found puts "chuoi:<type>" in khong_chac.
R2 repair: for a number R1 flags, when the OCR text holds exactly one digit run within edit distance 2 of it (length
difference at most 2) and that run has at least MIN_REPAIR digits, the run replaces it and nothing is flagged.
Otherwise the number stays, flagged. (Both the group rule of R1 and MIN_REPAIR were chosen after reading the images of
EXPERIMENTS.md, E14.)
The OCR call runs while the VLM reads the image. Once the VLM readings are done, apply() waits at most GRACE more
seconds for it (the VLM alone takes about 2.3 s, so a slower OCR reply costs the user nothing until then). Past
GRACE, or on any error, the reading is returned unchanged and one line is logged. POST_TIMEOUT is a hard cap on the
HTTP call itself so a hung service cannot hold a pool thread. (Changed after the latency measurement of
EXPERIMENTS.md, E14, which ran with a 2 s deadline from the start of the call.)
"""
from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .llm import reason_of

GRACE = 1.0
POST_TIMEOUT = 15.0
TYPES = ("account", "phone")
MAX_EDITS = 2
MIN_REPAIR = 8
log = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ocr_check")


def digit_groups(lines: list[str]) -> list[list[str]]:
    """Each stretch of the OCR text made of digits and separators (spaces, dots, line breaks), as its digit groups:
    "STK 0383 9968 701 (abc)" -> [["0383", "9968", "701"]]."""
    text = "\n".join(lines).replace("+84", "0")  # raw OCR text: only a literal +84 (see core/reader.py, norm_phone)
    return [re.findall(r"\d+", m) for m in re.findall(r"\d+(?:[\s.]+\d+)*", text)]


def digit_runs(lines: list[str]) -> set[str]:
    """Every maximal digit run of each line (digits split only by spaces, dots or dashes count as one run) and of
    the joined text (numbers wrapped over two lines)."""
    runs = set()
    for line in lines:
        runs.update(re.findall(r"\d+", re.sub(r"(?<=\d)[\s.\-]+(?=\d)", "", line.replace("+84", "0"))))
    runs.update(re.findall(r"\d+", re.sub(r"[\s.]", "", "".join(lines)).replace("+84", "0")))
    return runs


def edits(a: str, b: str, cap: int = MAX_EDITS) -> int:
    """Levenshtein distance, cut at cap + 1."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def flagged(number: str, groups: list[list[str]]) -> bool:
    """R1 on a normalised number (digits; phones with a leading 0) and digit_groups(lines): True unless the number is
    one group or several consecutive groups of one stretch."""
    for gs in groups:
        for i in range(len(gs)):
            acc = ""
            for g in gs[i:]:
                acc += g
                if len(acc) >= len(number):
                    break
            if acc == number:
                return False
    return True


def repair(number: str, runs: set[str], min_len: int = MIN_REPAIR) -> str | None:
    """R2: the only OCR digit run within MAX_EDITS edits of number, when it has at least min_len digits; else None."""
    near = {r for r in runs if r != number and edits(r, number) <= MAX_EDITS}
    return near.pop() if len(near) == 1 and len(next(iter(near))) >= min_len else None


def check(strings: dict, lines: list[str]) -> tuple[dict, list[str], list[dict]]:
    """R1 and R2 on the normalised strings of a reading. Returns the strings (numbers repaired), the types with a
    flagged number, and one record per number that R1 flagged."""
    groups, runs = digit_groups(lines), None
    out, bad, notes = dict(strings), [], []
    for t in TYPES:
        kept = []
        for v in strings.get(t, []):
            if not flagged(v, groups):
                kept.append(v)
                continue
            runs = digit_runs(lines) if runs is None else runs
            r = repair(v, runs)
            kept.append(r or v)
            notes.append({"type": t, "value": v, "repaired": r})
            if not r:
                bad.append(t)
        out[t] = sorted(set(kept))
    return out, sorted(set(bad)), notes


def _post(url: str, image: bytes) -> list[str]:
    import httpx
    r = httpx.post(url.rstrip("/") + "/ocr", content=image, timeout=POST_TIMEOUT)
    r.raise_for_status()
    return [x["text"] for x in r.json()["lines"]]


def url() -> str:
    """OCR_URL, or "" when the cross-check is off."""
    return os.environ.get("OCR_URL", "").strip()


def start(image: bytes):
    """Send the image to the OCR service in the background; None when OCR_URL is unset."""
    if not url():
        return None
    job = _pool.submit(_post, url(), image)
    job.t0 = time.perf_counter()
    return job


def apply(job, strings: dict, unsure: list[str], report=None) -> tuple[dict, list[str]]:
    """Called once the VLM readings are done: wait at most GRACE seconds more for the OCR lines, then R1 and R2.
    Timeout or error: inputs back unchanged. report(reason, seconds, repairs), if given, is told the outcome: reason
    None when the OCR answered (else timeout / refused / http N / error, as core.llm.reason_of), seconds since start(),
    repairs {type: {number read: number repaired}}."""
    try:
        lines = job.result(timeout=GRACE)
    except Exception as e:  # timeout, connection refused, bad reply: the reading stands as the VLM gave it
        job.cancel()  # still queued behind slow calls: drop it (a running call ends by POST_TIMEOUT)
        log.warning("ocr_check skipped: %s %s", type(e).__name__, str(e)[:200])
        if report:
            report(reason_of(e), time.perf_counter() - job.t0, {})
        return strings, unsure
    out, bad, notes = check(strings, lines)
    if report:
        repairs = {}
        for n in notes:
            if n["repaired"]:
                repairs.setdefault(n["type"], {})[n["value"]] = n["repaired"]
        report(None, time.perf_counter() - job.t0, repairs)
    return out, unsure + [f"chuoi:{t}" for t in bad if f"chuoi:{t}" not in unsure]
