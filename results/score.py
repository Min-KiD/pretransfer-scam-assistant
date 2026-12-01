"""Print the chat measures of EXPERIMENTS.md from sessions files of results/ (standard library only).

  python results/score.py FILE [FILE ...]          # measures of each file, also on the shared-table split
  python results/score.py --pair FILE_A FILE_B     # paired counts of two runs on the same cases

Right scenario: the final guess equals the case's scenario. Scam called ordinary: a scam case whose final guess is an
ordinary (bt_) scenario. The 430: the cases outside the three scenarios rewritten in T6 Part A2. Account labels are
read from sim/cases_v2/. Shared: the test cases whose (scenario, story table) equals a training story's
(results/shared_tables.txt, written by `python -m teacher.check_train_file --shared-out`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REWRITTEN = {"chuyen_nham_tien", "gia_don_hang_lon_mua_ho", "mo_vi_tra_sau_nhan_hoa_hong"}
LABELS = ("moi", "dang_bi_bao_cao", "da_xac_nhan")
USAGE = __doc__.split("\n\n")[1]


def labels() -> dict[str, str]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))["tai_khoan"]["nhan_tai_khoan"]
            for p in (HERE.parent / "sim" / "cases_v2").glob("*.json") if not p.name.startswith("_")}


def shared() -> set[str]:
    return set((HERE / "shared_tables.txt").read_text(encoding="utf-8").split())


def load(path: str) -> list[dict]:
    return [r for r in (json.loads(line) for line in open(path, encoding="utf-8") if line.strip()) if r.get("preds")]


def guess(r: dict) -> str:
    return r["preds"][-1]


def is_scam(r: dict) -> bool:
    return r["nhom"] == "lua_dao"


def called_ordinary(r: dict) -> bool:
    return is_scam(r) and guess(r).startswith("bt_")


def flagged(r: dict) -> bool:
    return not is_scam(r) and not guess(r).startswith("bt_") and guess(r) != "chua_du_can_cu"


def line(rs: list[dict]) -> str:
    scam = [r for r in rs if is_scam(r)]
    return (f"right {sum(guess(r) == r['kich_ban'] for r in rs)}/{len(rs)}, scam called ordinary "
            f"{sum(map(called_ordinary, rs))}/{len(scam)}, ordinary flagged {sum(map(flagged, rs))}/{len(rs) - len(scam)}")


def score(path: str, label: dict[str, str], share: set[str]) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    done = [r for r in rows if r.get("preds")]
    scam = [r for r in done if is_scam(r)]
    ordinary = [r for r in done if not is_scam(r)]
    right = lambda rs: sum(guess(r) == r["kich_ban"] for r in rs)  # noqa: E731
    print(path)
    print(f"  sessions {len(rows)}, with a conclusion {len(done)}")
    print(f"  right scenario {right(done)}/{len(done)} ; on the 430: "
          f"{right([r for r in done if r['kich_ban'] not in REWRITTEN])}/{sum(r['kich_ban'] not in REWRITTEN for r in done)}")
    print(f"  scam called ordinary {sum(map(called_ordinary, scam))}/{len(scam)} ; scam chua_du_can_cu "
          f"{sum(guess(r) == 'chua_du_can_cu' for r in scam)}")
    print(f"  ordinary flagged {sum(map(flagged, ordinary))}/{len(ordinary)} ; ordinary chua_du_can_cu "
          f"{sum(guess(r) == 'chua_du_can_cu' for r in ordinary)}")
    print(f"  questions per session {sum(r.get('n_asked', 0) for r in done) / len(done):.2f}")
    for lab in LABELS:
        s = [r for r in scam if label.get(r["case"]) == lab]
        print(f"  scams labelled {lab}: right {right(s)}/{len(s)}, called ordinary {sum(map(called_ordinary, s))}")
    print(f"  shared story table: {line([r for r in done if r['case'] in share])}")
    print(f"  other cases:        {line([r for r in done if r['case'] not in share])}")


def pair(path_a: str, path_b: str, share: set[str]) -> None:
    a = {r["case"]: r for r in load(path_a)}
    b = {r["case"]: r for r in load(path_b)}
    both = sorted(a.keys() & b.keys())
    print(f"A = {path_a}\nB = {path_b}\n{len(both)} cases in both")
    for name, ids in (("all", both), ("shared story table", [c for c in both if c in share]),
                      ("other cases", [c for c in both if c not in share])):
        only_a = sum(called_ordinary(a[c]) and not called_ordinary(b[c]) for c in ids)
        only_b = sum(called_ordinary(b[c]) and not called_ordinary(a[c]) for c in ids)
        ra = sum(guess(a[c]) == a[c]["kich_ban"] and guess(b[c]) != b[c]["kich_ban"] for c in ids)
        rb = sum(guess(b[c]) == b[c]["kich_ban"] and guess(a[c]) != a[c]["kich_ban"] for c in ids)
        print(f"  {name} ({len(ids)}): scams only A calls ordinary {only_a}, only B {only_b}; "
              f"right only in A {ra}, only in B {rb}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help") or (args[0] == "--pair" and len(args) != 3):
        print(USAGE)
        sys.exit(0 if args[:1] in (["-h"], ["--help"]) else 2)
    if args[0] == "--pair":
        pair(args[1], args[2], shared())
    else:
        lab, share = labels(), shared()
        for p in args:
            score(p, lab, share)
