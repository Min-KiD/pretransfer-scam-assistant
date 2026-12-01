"""Print the chat measures of EXPERIMENTS.md from a sessions file of results/ (standard library only).

  python results/score.py results/E17/q_unknown/sessions.jsonl [more files]

Right scenario: the final guess equals the case's scenario. Scam called ordinary: a scam case whose final guess is an
ordinary (bt_) scenario. The 430: the cases outside the three scenarios rewritten in T6 Part A2. Account labels are
read from sim/cases_v2/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REWRITTEN = {"chuyen_nham_tien", "gia_don_hang_lon_mua_ho", "mo_vi_tra_sau_nhan_hoa_hong"}
LABELS = ("moi", "dang_bi_bao_cao", "da_xac_nhan")


def labels() -> dict[str, str]:
    cases = Path(__file__).resolve().parent.parent / "sim" / "cases_v2"
    return {p.stem: json.loads(p.read_text())["tai_khoan"]["nhan_tai_khoan"]
            for p in cases.glob("*.json") if not p.name.startswith("_")}


def score(path: str, label: dict[str, str]) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    done = [r for r in rows if r.get("preds")]
    guess = lambda r: r["preds"][-1]  # noqa: E731
    right = lambda rs: sum(guess(r) == r["kich_ban"] for r in rs)  # noqa: E731
    scam = [r for r in done if r["nhom"] == "lua_dao"]
    ordinary = [r for r in done if r["nhom"] != "lua_dao"]
    called_ordinary = [r for r in scam if guess(r).startswith("bt_")]
    print(f"{path}")
    print(f"  sessions {len(rows)}, with a conclusion {len(done)}")
    print(f"  right scenario {right(done)}/{len(done)}"
          f" ; on the 430: {right([r for r in done if r['kich_ban'] not in REWRITTEN])}"
          f"/{sum(r['kich_ban'] not in REWRITTEN for r in done)}")
    print(f"  scam called ordinary {len(called_ordinary)}/{len(scam)}"
          f" ; scam chua_du_can_cu {sum(guess(r) == 'chua_du_can_cu' for r in scam)}")
    print(f"  ordinary flagged {sum(not guess(r).startswith('bt_') and guess(r) != 'chua_du_can_cu' for r in ordinary)}"
          f"/{len(ordinary)} ; ordinary chua_du_can_cu {sum(guess(r) == 'chua_du_can_cu' for r in ordinary)}")
    print(f"  questions per session {sum(r.get('n_asked', 0) for r in done) / len(done):.2f}")
    for lab in LABELS:
        s = [r for r in scam if label.get(r["case"]) == lab]
        print(f"  scams labelled {lab}: right {right(s)}/{len(s)}, called ordinary"
              f" {sum(guess(r).startswith('bt_') for r in s)}")


if __name__ == "__main__":
    lab = labels()
    for p in sys.argv[1:]:
        score(p, lab)
