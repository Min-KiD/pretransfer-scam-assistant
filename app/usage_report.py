"""Per-day summary of the app's usage log (core.settings.USAGE_LOG, one JSON line per model call):

    python -m app.usage_report [path]

Per day: sessions, calls answered per model, calls no model answered, fallbacks per reason (a model that failed or
was skipped before another answered, or before the call gave up), USD.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

from core import settings


def summarise(lines) -> dict:
    days = defaultdict(lambda: {"sessions": set(), "models": Counter(), "no_answer": 0, "reasons": Counter(),
                                "usd": 0.0})
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        d = days[r["time"][:10]]
        if r.get("sid"):
            d["sessions"].add(r["sid"])
        if r["ok"]:
            d["models"][r["model"]] += 1
        else:
            d["no_answer"] += 1
        d["reasons"].update(f["reason"] for f in r["failed"])
        d["usd"] += r["usd"]
    return dict(sorted(days.items()))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else settings.USAGE_LOG
    with open(path, encoding="utf-8") as f:
        days = summarise(f)
    for day, d in days.items():
        print(f"{day}: sessions {len(d['sessions'])}, usd {d['usd']:.4f}")
        print("  calls per model: " + (", ".join(f"{m} {n}" for m, n in d["models"].most_common()) or "none")
              + (f"; no model answered {d['no_answer']}" if d["no_answer"] else ""))
        print("  fallbacks per reason: " + (", ".join(f"{k} {n}" for k, n in d["reasons"].most_common()) or "none"))


if __name__ == "__main__":
    main()
