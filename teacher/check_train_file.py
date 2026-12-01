"""Leak checks of the fine-tune's training file against validation and test set v2 (E13, T5).

  python -m teacher.check_train_file [--train data/T5/opus/train_final2.jsonl] [--val data/T5/opus/val_all.jsonl]

Written on 1 Dec 2026, after the runs, to replace checks the team had done by hand. Needs `data/T5/opus/` (not in
this archive): the training and validation rows, and the session files that hold each story's opening, purpose line
and story table (`sessions.jsonl`, `sessions_extra.jsonl`). Test set v2 is `sim/cases_v2/`.

Checks (the first five fail the run with exit code 1 when their count is not 0):
  1. a duplicate (story, turn) row in training;
  2. a story in both training and validation;
  3. a test-set opening (`tin_mo_dau`) inside any training prompt;
  4. a test-set purpose line (`viec`) equal to a training story's purpose line, or inside any training prompt;
  5. the informed note of `teacher/run.py` (RECOVER_NOTE) inside any stored prompt;
Reported only:
  6. test openings with word overlap (Jaccard of word sets) above 0.6 with any training opening;
  7. test cases whose (scenario, story table) equals a training story's: these share the generator by design.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the default for --root
SESSIONS = ("data/T5/opus/sessions.jsonl", "data/T5/opus/sessions_extra.jsonl")
NOTE_START = "Ghi chú riêng cho lượt này, chỉ để chọn câu hỏi"  # first words of teacher/run.py RECOVER_NOTE


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def table_key(scenario: str, table: dict) -> tuple[str, str]:
    return scenario, json.dumps(table, sort_keys=True, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", default="data/T5/opus/train_final2.jsonl")
    ap.add_argument("--val", default="data/T5/opus/val_all.jsonl")
    ap.add_argument("--cases", default="sim/cases_v2")
    ap.add_argument("--shared-out", help="write the ids of test cases with a shared story table to this file")
    ap.add_argument("--root", default=str(ROOT), help="repository folder holding data/T5/opus/ (default: this one)")
    a = ap.parse_args()

    root = Path(a.root)
    train, val = rows(root / a.train), rows(root / a.val)
    tests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / a.cases).glob("*.json"))
             if not p.name.startswith("_")]
    stories: dict[str, dict] = {}
    for f in SESSIONS:
        for s in rows(root / f):
            stories.setdefault(s["story_id"], s)
    train_ids = {r["story_id"] for r in train}
    missing = train_ids - stories.keys()
    if missing:
        print(f"{len(missing)} training stories have no session row; checks 4, 6, 7 skip them")
    train_stories = [stories[i] for i in sorted(train_ids & stories.keys())]
    prompts = [m["content"] for r in train + val for m in r["messages"] if m["role"] != "assistant"]
    train_prompts = [m["content"] for r in train for m in r["messages"] if m["role"] != "assistant"]
    big = "\n\x00".join(train_prompts)

    keys = [(r["story_id"], r["turn"]) for r in train]
    n1 = len(keys) - len(set(keys))
    n2 = len(train_ids & {r["story_id"] for r in val})
    n3 = sum(t["tin_mo_dau"].strip() in big for t in tests)
    train_viec = {s.get("viec") for s in train_stories if s.get("viec")}
    n4 = sum(bool(t.get("viec")) and (t["viec"] in train_viec or t["viec"] in big) for t in tests)
    n5 = sum(NOTE_START in p for p in prompts)
    opening_words = [words(s["opening"]) for s in train_stories if s.get("opening")]
    n6 = 0
    for t in tests:
        w = words(t["tin_mo_dau"])
        n6 += any(len(w & o) / max(1, len(w | o)) > 0.6 for o in opening_words)
    train_tables = {table_key(s["scenario"], s["bang_that"]) for s in train_stories if s.get("bang_that")}
    shared = [t["id"] for t in tests if table_key(t["kich_ban"], t["bang_that"]) in train_tables]

    print(f"training rows {len(train)}, stories {len(train_ids)}; validation rows {len(val)}; test cases {len(tests)}")
    checks = [("1 duplicate (story, turn) in training", n1), ("2 story in training and validation", n2),
              ("3 test opening inside a training prompt", n3), ("4 test purpose line in training", n4),
              ("5 informed note in a stored prompt (training or validation)", n5)]
    for name, n in checks:
        print(f"  {name}: {n}")
    print(f"  6 test openings above 0.6 word overlap with a training opening: {n6} (reported only)")
    print(f"  7 test cases sharing (scenario, story table) with a training story: {len(shared)} of {len(tests)}"
          " (reported only)")
    if a.shared_out:
        Path(a.shared_out).write_text("\n".join(shared) + "\n", encoding="utf-8")
    return 1 if any(n for _, n in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
