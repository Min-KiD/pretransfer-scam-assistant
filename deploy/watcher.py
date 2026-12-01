"""The app box's watcher (EXPERIMENTS.md, D2): every WATCH_SECONDS (60) it checks

  app  the public URL's /healthz answers 200, and the data volume has DISK_MIN_GB (2) free
  gpu  the fine-tuned chat model answers one tiny request (1 token) through the tunnel (LOCAL_LLM_URL, the first
       local: model of CHAT_MODELS); not checked when there is none
  ocr  the OCR service's /health answers 200 (OCR_URL); not checked when unset

and writes one JSON line to stdout with the results, the free disk and today's paid USD from the usage log (USAGE_LOG;
logged only, no cap). Alerts go out as dead-man pings (healthchecks.io style): for each check with a ping URL
(HC_APP_URL, HC_GPU_URL, HC_OCR_URL) it pings the URL when healthy and URL/fail when not, every round; the state it
reports changes at most once per FLIP_SECONDS (300), so a flapping check sends at most one alert per 5 minutes. The ping
service sends the e-mail, and also when the pings stop (the app box itself is down). With no ping URL it only logs.
It makes no paid call.

Also once a day (from BACKUP_HOUR, 3 local time): a copy of the SQLite file (APP_DB) into DATA_DIR/backups, the newest
BACKUPS_KEPT (8) kept.

    python deploy/watcher.py          # in the compose file's watcher container
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

FLIP_SECONDS = 300
BACKUPS_KEPT = 8
STARTUP_SECONDS = 120


def _env(name: str, default: str = "") -> str:
    """The setting, or the default when it is unset or empty (an empty line in .env)."""
    return os.environ.get(name, "").strip() or default


@dataclass
class Config:
    public_url: str = ""
    chat_url: str = ""
    chat_model: str = ""
    ocr_url: str = ""
    data_dir: Path = Path("/data")
    app_db: Path = Path("/data/app.sqlite")
    usage_log: Path = Path("/data/usage.jsonl")
    disk_min_gb: float = 2.0
    every: float = 60.0
    backup_hour: int = 3
    hc: dict = field(default_factory=dict)  # check name -> ping URL

    @classmethod
    def from_env(cls) -> "Config":
        chain = [m.strip() for m in _env("CHAT_MODELS").split(",") if m.strip()]
        local = next((m.removeprefix("local:") for m in chain if m.startswith("local:")), "")
        domain = _env("APP_DOMAIN")
        data = Path(_env("DATA_DIR", "/data"))
        return cls(public_url=_env("PUBLIC_URL") or (f"https://{domain}" if domain else ""),
                   chat_url=_env("LOCAL_LLM_URL") if local else "", chat_model=local, ocr_url=_env("OCR_URL"),
                   data_dir=data, app_db=Path(_env("APP_DB", str(data / "app.sqlite"))),
                   usage_log=Path(_env("USAGE_LOG", str(data / "usage.jsonl"))),
                   disk_min_gb=float(_env("DISK_MIN_GB", "2")), every=float(_env("WATCH_SECONDS", "60")),
                   backup_hour=int(_env("BACKUP_HOUR", "3")),
                   hc={k: _env(f"HC_{k.upper()}_URL") for k in ("app", "gpu", "ocr") if _env(f"HC_{k.upper()}_URL")})


class Reported:
    """The state a check reports: the first observation, then a change only FLIP_SECONDS after the last one."""

    def __init__(self):
        self.ok: bool | None = None
        self.since = 0.0

    def update(self, observed: bool, now: float) -> bool:
        if self.ok is None or (observed != self.ok and now - self.since >= FLIP_SECONDS):
            self.ok, self.since = observed, now
        return self.ok


def _get(url: str, timeout: float) -> tuple[bool, str]:
    try:
        r = httpx.get(url, timeout=timeout)
        return r.status_code == 200, f"HTTP {r.status_code}"
    except httpx.HTTPError as e:
        return False, type(e).__name__


def check_app(cfg: Config) -> dict:
    free = shutil.disk_usage(cfg.data_dir).free / 2**30
    ok, detail = _get(cfg.public_url.rstrip("/") + "/healthz", 10.0) if cfg.public_url else (True, "no PUBLIC_URL")
    disk_ok = free >= cfg.disk_min_gb
    return {"ok": ok and disk_ok, "detail": detail if disk_ok else f"{detail}; disk {free:.1f} GB free",
            "disk_free_gb": round(free, 1)}


def check_gpu(cfg: Config) -> dict | None:
    if not (cfg.chat_url and cfg.chat_model):
        return None
    body = {"model": cfg.chat_model, "messages": [{"role": "user", "content": "Xin chào"}], "max_tokens": 1,
            "temperature": 0}
    t0 = time.perf_counter()
    try:
        r = httpx.post(cfg.chat_url.rstrip("/") + "/chat/completions", json=body, timeout=15.0)
        ok = r.status_code == 200 and bool(r.json().get("choices"))
        detail = f"HTTP {r.status_code}"
    except (httpx.HTTPError, ValueError) as e:
        ok, detail = False, type(e).__name__
    return {"ok": ok, "detail": detail, "seconds": round(time.perf_counter() - t0, 2)}


def check_ocr(cfg: Config) -> dict | None:
    if not cfg.ocr_url:
        return None
    ok, detail = _get(cfg.ocr_url.rstrip("/") + "/health", 5.0)
    return {"ok": ok, "detail": detail}


def usd_today(path: Path, today: str) -> float:
    """Paid USD of today's lines of the usage log (local date of each line's time). A line that is not a JSON object
    with a numeric usd (e.g. half written when the disk filled) is skipped, so one bad line cannot stop the watcher.

    The log is read whole every round and never rotated: a line is a few hundred bytes (core.session.record writes
    counts and model names only), so even 100,000 model calls, far more than the judging days can bring, make a file
    of a few tens of MB, read once a minute."""
    total = 0.0
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line) if line.strip() else {}
                    if str(r.get("time", "")).startswith(today):
                        total += float(r.get("usd") or 0.0)
                except (ValueError, TypeError, AttributeError):
                    continue
    except FileNotFoundError:
        pass
    return round(total, 4)


def ping(url: str, ok: bool) -> str:
    try:
        r = httpx.get(url if ok else url.rstrip("/") + "/fail", timeout=10.0)
        return f"HTTP {r.status_code}"
    except httpx.HTTPError as e:
        return type(e).__name__


def backup(cfg: Config, now: datetime) -> Path | None:
    """Today's copy of the database, once, from cfg.backup_hour; the newest BACKUPS_KEPT copies are kept."""
    dest = cfg.data_dir / "backups"
    target = dest / f"app-{now:%Y-%m-%d}.sqlite"
    if now.hour < cfg.backup_hour or target.exists() or not cfg.app_db.exists():
        return None
    dest.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    src, dst = sqlite3.connect(cfg.app_db), sqlite3.connect(tmp)
    try:
        src.backup(dst)  # a consistent copy while the app writes
    finally:
        src.close()
        dst.close()
    tmp.replace(target)
    for old in sorted(dest.glob("app-*.sqlite"))[:-BACKUPS_KEPT]:
        old.unlink()
    return target


def round_once(cfg: Config, reported: dict[str, Reported], now: float, starting: bool = False) -> dict:
    """One round: the checks, the pings, the backup; returns the log record. While the box is starting (the first
    STARTUP_SECONDS) nothing is pinged and no state is held, so a container still booting raises no alert."""
    results = {"app": check_app(cfg), "gpu": check_gpu(cfg), "ocr": check_ocr(cfg)}
    local = datetime.fromtimestamp(now).astimezone()
    rec = {"time": local.isoformat(timespec="seconds"), **results, "usd_today": usd_today(cfg.usage_log,
                                                                                            local.date().isoformat())}
    states, pings = {}, {}
    for name, res in results.items():
        if res is None:
            continue
        if starting:
            reported.pop(name, None)
            continue
        states[name] = reported.setdefault(name, Reported()).update(res["ok"], now)
        if name in cfg.hc:
            pings[name] = ping(cfg.hc[name], states[name])
    rec["reported"], rec["pings"] = states, pings
    if starting:
        rec["starting"] = True
    try:
        b = backup(cfg, local)
        if b:
            rec["backup"] = b.name
    except (OSError, sqlite3.Error) as e:
        rec["backup_error"] = f"{type(e).__name__}: {e}"
    return rec


def main():
    cfg = Config.from_env()
    print(json.dumps({"watcher": "start", "public_url": bool(cfg.public_url), "gpu": cfg.chat_model or None,
                      "ocr": bool(cfg.ocr_url), "pings": sorted(cfg.hc)}), flush=True)
    reported: dict[str, Reported] = {}
    started = time.time()
    while True:
        t0 = time.time()
        rec = round_once(cfg, reported, t0, starting=t0 - started < STARTUP_SECONDS)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        time.sleep(max(1.0, cfg.every - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
