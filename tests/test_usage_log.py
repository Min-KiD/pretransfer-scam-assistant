"""app.usage_report over a usage log (settings.USAGE_LOG; the lines are written by core.session, see test_session)."""
import json

from app import usage_report


def test_report_per_day(tmp_path, capsys):
    rows = [
        {"time": "2026-12-01T09:00:00+07:00", "sid": "a", "kind": "chat", "ok": True, "model": "gemini-3.5-flash-lite",
         "failed": [{"model": "local:q", "reason": "timeout"}], "tokens_in": 10, "tokens_out": 2, "usd": 0.001,
         "seconds": 21.0},
        {"time": "2026-12-01T09:01:00+07:00", "sid": "a", "kind": "chat", "ok": True, "model": "gemini-3.5-flash-lite",
         "failed": [{"model": "local:q", "reason": "skipped"}], "tokens_in": 10, "tokens_out": 2, "usd": 0.002,
         "seconds": 1.0},
        {"time": "2026-12-01T10:00:00+07:00", "sid": "b", "kind": "chat", "ok": False, "model": None,
         "failed": [{"model": "gemini-3.5-flash-lite", "reason": "http 503"}], "tokens_in": 0, "tokens_out": 0,
         "usd": 0.0, "seconds": 3.0},
        {"time": "2026-12-02T08:00:00+07:00", "sid": "c", "kind": "chat", "ok": True, "model": "local:q",
         "failed": [], "tokens_in": 10, "tokens_out": 2, "usd": 0.0, "seconds": 0.5},
    ]
    p = tmp_path / "u.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    usage_report.main([str(p)])
    out = capsys.readouterr().out
    day1, day2 = out.split("2026-12-02")
    assert "2026-12-01" in day1 and "sessions 2" in day1 and "gemini-3.5-flash-lite 2" in day1
    assert "timeout 1" in day1 and "skipped 1" in day1 and "http 503 1" in day1 and "no model answered 1" in day1
    assert "usd 0.0030" in day1
    assert "sessions 1" in day2 and "local:q 1" in day2 and "usd 0.0000" in day2
