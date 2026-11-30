"""Cross-check of the screenshot reader's numbers against PP-OCRv6 text (E14). Off unless OCR_URL is set.

OCR_URL: base URL of the OCR service (`POST <OCR_URL>/ocr` with the image bytes as the body returns
{"lines": [{"text", "box"}], "seconds"}), on the GPU box behind an ssh tunnel. Empty or unset: start() returns None
and core.vision.read_image returns exactly what it returns without this module.

R1 flag: an account or phone number the reader returned whose digits are not in the OCR text (lines joined,
whitespace and dots dropped, "+84" read as "0") puts "chuoi:<type>" in khong_chac.
R2 repair: for a number R1 flags, when the OCR text holds exactly one digit run within edit distance 2 of it (length
difference at most 2), that run replaces it and nothing is flagged. Otherwise the number stays, flagged.
The OCR call runs while the VLM reads the image; past TIMEOUT seconds from the start, or on any error, the reading
is returned unchanged and one line is logged.
"""
from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 2.0
TYPES = ("account", "phone")
MAX_EDITS = 2
log = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ocr_check")


def blob(lines: list[str]) -> str:
    """The OCR text as one string: lines joined (wrapped numbers stay whole), whitespace and dots dropped."""
    return re.sub(r"[\s.]", "", "".join(lines)).replace("+84", "0")


def digit_runs(lines: list[str]) -> set[str]:
    """Every maximal digit run of each line (digits split only by spaces, dots or dashes count as one run) and of
    the joined text (numbers wrapped over two lines)."""
    runs = set()
    for line in lines:
        runs.update(re.findall(r"\d+", re.sub(r"(?<=\d)[\s.\-]+(?=\d)", "", line.replace("+84", "0"))))
    runs.update(re.findall(r"\d+", blob(lines)))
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


def flagged(number: str, text: str) -> bool:
    """R1 on a normalised number (digits; phones with a leading 0) and blob(lines)."""
    return number not in text


def repair(number: str, runs: set[str]) -> str | None:
    """R2: the only OCR digit run within MAX_EDITS edits of number, else None."""
    near = {r for r in runs if r != number and edits(r, number) <= MAX_EDITS}
    return near.pop() if len(near) == 1 else None


def check(strings: dict, lines: list[str]) -> tuple[dict, list[str], list[dict]]:
    """R1 and R2 on the normalised strings of a reading. Returns the strings (numbers repaired), the types with a
    flagged number, and one record per number that R1 flagged."""
    text, runs = blob(lines), None
    out, bad, notes = dict(strings), [], []
    for t in TYPES:
        kept = []
        for v in strings.get(t, []):
            if not flagged(v, text):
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
    r = httpx.post(url.rstrip("/") + "/ocr", content=image, timeout=TIMEOUT)
    r.raise_for_status()
    return [x["text"] for x in r.json()["lines"]]


def start(image: bytes):
    """Send the image to the OCR service in the background; None when OCR_URL is unset."""
    url = os.environ.get("OCR_URL", "").strip()
    if not url:
        return None
    return time.monotonic() + TIMEOUT, _pool.submit(_post, url, image)


def apply(job, strings: dict, unsure: list[str]) -> tuple[dict, list[str]]:
    """Wait for the OCR lines until the deadline, then R1 and R2. Timeout or error: inputs back unchanged."""
    deadline, fut = job
    try:
        lines = fut.result(timeout=max(0.0, deadline - time.monotonic()))
    except Exception as e:  # timeout, connection refused, bad reply: the reading stands as the VLM gave it
        log.warning("ocr_check skipped: %s %s", type(e).__name__, str(e)[:200])
        return strings, unsure
    out, bad, _ = check(strings, lines)
    return out, unsure + [f"chuoi:{t}" for t in bad if f"chuoi:{t}" not in unsure]
