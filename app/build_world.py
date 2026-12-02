"""Build the demo world (U3b): app/demo_world.json, about 300 synthetic accounts with their transfers, reports and
staff-confirmed red labels, cut from preset `base` of the E7 synthetic world as it stood at the end of day 70.

    python -m app.build_world [--src data/E7/base] [--transfers data/E7T/base/transfers.jsonl] [--out FILE]

The inputs are written by `python -m e7.gen_graph` and `python -m e7.gen_transfers` (e7/README.md).

Offline tool, not run in the image; the seed (app/seed.py) loads the file it writes. What is kept:
- six scam rings in different states (small rings only): the ring of an account the account graph warns about at
  the moment of the transfer, the most staff-confirmed red accounts, a middling number, one red account, none yet (2);
- the accounts one step from them: by a shared rare phone number or link in reports, and their transfer
  counterparties (up to TRANSFER_NEIGHBOURS per ring, scam flows first);
- three ordinary people for the logins user1..user3 with the people and shops they pay regularly;
- the two busiest old shops with some of their recent customers, a few accounts opened in the last week;
- ordinary accounts with some activity to fill.
Transfers: every one into a kept account (from any sender, so a receiver's profile counts all the money it got);
reports about kept accounts; nothing after day 70. Only staff-confirmed red labels are written: the app's own rules
derive the yellows when the seed loads the file. Fields starting with `gt_` are read to choose accounts and examples
and never written. Holder names and banks are invented here.

Times in the file are absolute days on the E7 clock (the end of day 70 is 70.0): a transfer's `t` in the source is a
fraction of its day (it happened at day - 1 + t), a report's `tao_luc` is already absolute. The seed turns them into
dates with the end of day 70 at the load time.

The choice of accounts was made with report times counted twice. The first version of this file added day - 1 to a
report's `tao_luc` as if it were a fraction of the day, so every report looked up to 69 days later than it was. That
wrong time decided which accounts were active before their opening (left out of the ordinary picks) and which
account the graph rule warns about at the end of day 70 (the first ring kept). With the true time the same code picks
another world, and the accounts the try-outs, tests and documents name would change, so choose() still reads the
report time as first counted (`at_choice`). Every time written to the file is the true one (`at`).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("demo_world.json")
END = 70  # last day kept; its end is "now" when the seed loads the file
SEED = 20261201
SIZE = 300
SMALL_RING = 12  # rings of at most this many members (opened by day 70) are candidates
TRANSFER_NEIGHBOURS = 10  # per ring
HUB_CAP = 45  # a phone number or link on more accounts than this links nothing (as M4's hub cap)
SHOP_CUSTOMERS = 15  # recent customers kept per busy shop
YOUNG = 4  # accounts opened in the last week
CUSTOMERS = ("user1", "user2", "user3")

BANKS = ("Vietcombank", "Techcombank", "MB Bank", "ACB", "VPBank", "BIDV", "Sacombank", "VietinBank", "TPBank",
         "Agribank", "SHB", "OCB", "HDBank", "VIB")
HO = ("NGUYEN", "TRAN", "LE", "PHAM", "HOANG", "HUYNH", "PHAN", "VU", "VO", "DANG", "BUI", "DO", "HO", "NGO", "DUONG",
      "LY")
DEM = ("VAN", "THI", "MINH", "THANH", "HOANG", "NGOC", "DUC", "THU", "QUANG", "HUU", "KIM", "XUAN", "GIA", "BAO")
TEN = ("AN", "BINH", "CUONG", "DUNG", "GIANG", "HA", "HAI", "HANH", "HIEU", "HOA", "HUNG", "HUONG", "KHANH", "LAN",
       "LINH", "LONG", "MAI", "NAM", "NGA", "NHUNG", "PHONG", "PHUONG", "QUAN", "SON", "TAM", "THAO", "TRANG", "TUAN",
       "VIET", "YEN")
SHOP = ("CUA HANG TAP HOA", "CUA HANG DIEN THOAI", "QUAN COM", "TIEM BANH", "SHOP THOI TRANG", "NHA THUOC",
        "CUA HANG MY PHAM", "QUAN CA PHE")
FIRM = ("CONG TY TNHH THUONG MAI", "CONG TY TNHH DICH VU", "CONG TY CP DAU TU", "CONG TY TNHH CONG NGHE")
FIRM_NAME = ("AN PHAT", "HOANG GIA", "MINH KHANG", "THANH DAT", "PHU QUY", "NAM VIET", "TAN TIEN", "HUNG THINH",
             "BAO AN", "KIM NGAN")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _at(day: int, frac: float) -> float:
    return day - 1 + frac


def _down4(x: float) -> float:
    """x rounded down to four decimals, so a written opening time is never after the first activity written with five
    (round first: a plain floor of x * 1e4 drops a unit when the product lands just below a whole number)."""
    r = round(x, 4)
    return r if r <= x else round(r - 1e-4, 4)


def load_source(src: Path, transfers: Path) -> dict[str, Any]:
    reports = [r for r in _jsonl(src / "reports.jsonl") if r["day"] <= END]
    for r in reports:
        r["at"] = r["tao_luc"]  # already absolute days on the E7 clock, within [day - 1, day]
        r["at_choice"] = _at(r["day"], r["tao_luc"])  # counted twice, read only to choose (module docstring)
    rows = [x for x in _jsonl(transfers) if x["day"] <= END]
    for x in rows:
        x["at"] = _at(x["day"], x["t"])
    public = json.loads((src / "public_entities.json").read_text(encoding="utf-8"))
    return {"accounts": {a["so_tk"]: a for a in _jsonl(src / "accounts.jsonl")}, "reports": reports,
            "events": _jsonl(src / "label_events.jsonl"), "transfers": rows,
            "public": {("phone" if e["type"] == "phone" else "domain", e["value"]) for e in public}}


def red_at_end(events: list[dict[str, Any]]) -> dict[str, float]:
    """Accounts whose last staff decision by the end of day END is a confirmed scam, with the time it was made."""
    last: dict[str, dict[str, Any]] = {}
    for e in sorted(events, key=lambda e: e["day"]):
        if e["by"] == "nhan_vien" and e["day"] <= END:
            last[e["so_tk"]] = e
    return {k: float(e["day"]) - 0.5 for k, e in last.items() if e["label"] == "da_xac_nhan"}


def first_activity(data: dict[str, Any], report_time: str = "at") -> dict[str, float]:
    """Each account's first transfer or report; report_time "at_choice" gives the report times the choice was made
    with (module docstring)."""
    first: dict[str, float] = {}
    for x in data["transfers"]:
        for k in (x["from"], x["to"]):
            first[k] = min(first.get(k, x["at"]), x["at"])
    for r in data["reports"]:
        first[r["so_tk"]] = min(first.get(r["so_tk"], r[report_time]), r[report_time])
    return first


def opened_at(acc: dict[str, Any], first: dict[str, float]) -> float:
    """The account's opening time: the start of its created_day, or its first transfer or report if earlier (some
    E7 reports predate created_day). Never after the first activity, so "opened N days ago" is never negative."""
    return min(float(acc["created_day"] - 1), first.get(acc["so_tk"], float("inf")))


def graph_ready(data: dict[str, Any], red: dict[str, float]) -> list[str]:
    """Accounts the app's persistent graph rule (e7/service.py ONE_STEP) turns yellow at the end of day END that the
    yellow of reports (REPORT_CUSTOMERS different customers with a scam verdict) does not reach first; best first.
    Read with the report times the choice was made with (module docstring)."""
    from e7.one_step import build_clue_index, persistent_score, qualifies
    from e7.service import DAY, ONE_STEP, PUBLIC, REPORT_CUSTOMERS

    rows = [{"so_tk": r["so_tk"], "sdt": r["sdt"], "link": r["link"], "tao_luc": r["at_choice"] * DAY,
             "session_id": r["session_id"]} for r in data["reports"]]
    idx = build_clue_index(rows, PUBLIC, day_seconds=DAY)
    scam = collections.Counter(r["so_tk"] for r in data["reports"] if r["muc"] == "giong_chieu_lua")
    out = []
    for k in sorted(idx.sessions):
        if k not in red and scam[k] < REPORT_CUSTOMERS:
            s = persistent_score(idx, k, set(red), float(END), ONE_STEP)
            if qualifies(s, ONE_STEP):
                out.append((s[0], k))
    return [k for _, k in sorted(out, key=lambda x: (-x[0], x[1]))]


def choose(data: dict[str, Any], size: int = SIZE, seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    accounts, red = data["accounts"], red_at_end(data["events"])
    first = first_activity(data, "at_choice")  # the choice keeps the report times it was made with
    skewed = {k for k, a in accounts.items() if first.get(k, float("inf")) < a["created_day"] - 1}

    def clean(k: str) -> bool:  # ordinary, and no activity before it was opened (an E7 generator quirk)
        return accounts[k]["gt_role"] in ("normal_personal", "normal_merchant") and k not in skewed

    alive = {k for k, a in accounts.items() if a["created_day"] <= END or k in first}
    kept: dict[str, str] = {}  # so_tk -> why it was kept (for the report; never written)

    def keep(k: str, why: str):
        if k in alive and k not in kept and len(kept) < size:
            kept[k] = why

    # rings and their states at the end of day END
    rings: dict[str, list[str]] = collections.defaultdict(list)
    for k, a in sorted(accounts.items()):
        if (a.get("gt_ring_id") or "").startswith("scam_ring") and k in alive:
            rings[a["gt_ring_id"]].append(k)
    n_rep = collections.Counter(r["so_tk"] for r in data["reports"])
    info = {g: {"red": sum(k in red for k in m), "rep": sum(n_rep[k] for k in m), "m": m}
            for g, m in rings.items() if len(m) <= SMALL_RING}
    by_red = sorted((g for g in info if info[g]["red"] >= 2), key=lambda g: (-info[g]["red"], g))
    one_red = sorted((g for g in info if info[g]["red"] == 1), key=lambda g: (-info[g]["rep"], g))
    no_red = sorted((g for g in info if info[g]["red"] == 0), key=lambda g: (-info[g]["rep"], g))
    # first the ring of an account the account graph warns about at the moment of the transfer: it meets the
    # persistent graph rule at the end of day END and has too few scam verdicts for the yellow of reports
    graph = [g for g in (accounts[k]["gt_ring_id"] for k in graph_ready(data, red)) if g in info]
    picked = list(dict.fromkeys(graph[:1] + by_red[:1] + by_red[len(by_red) // 2:len(by_red) // 2 + 1] + one_red[:1]
                                + no_red[:2]))[:6]
    for g in picked:
        for k in info[g]["m"]:
            keep(k, "ring")

    # one step from the rings: a shared rare clue in reports, then transfer counterparties
    by_clue: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for r in data["reports"]:
        for kind, vals in (("phone", r["sdt"]), ("domain", r["link"])):
            for v in vals:
                if (kind, v) not in data["public"]:
                    by_clue[(kind, v)].add(r["so_tk"])
    ring_accounts = {k for g in picked for k in info[g]["m"]}
    for _, accs in sorted(by_clue.items()):
        if len(accs) <= HUB_CAP and accs & ring_accounts:
            for k in sorted(accs - ring_accounts):
                keep(k, "clue")
    for g in picked:
        m = set(info[g]["m"])
        score: collections.Counter = collections.Counter()
        for x in data["transfers"]:
            for a, b in ((x["from"], x["to"]), (x["to"], x["from"])):
                if a in m and b not in m:
                    score[b] += 100 if x["gt_kind"].startswith("scam_") else 1
        for k, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:TRANSFER_NEIGHBOURS]:
            keep(k, "transfer")

    # the logins' own accounts and the people and shops they pay regularly
    regular: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for x in data["transfers"]:
        if x["gt_kind"] == "ord_regular":
            regular[x["from"]][x["to"]] += 1
    near = set(kept)
    cands = sorted(k for k, c in regular.items() if accounts[k]["gt_role"] == "normal_personal" and clean(k)
                   and accounts[k]["created_day"] <= 20 and k not in near
                   and sum(1 for p in c if clean(p) and p not in near) >= 3)
    customers = {}
    for ten, k in zip(CUSTOMERS, rng.sample(cands, min(len(CUSTOMERS), len(cands)))):
        customers[ten] = k
        keep(k, "customer")
        for p, _ in sorted(regular[k].items(), key=lambda kv: (-kv[1], kv[0])):
            if clean(p):
                keep(p, "customer_payee")

    # the busiest old shops with some recent customers; accounts opened in the last week
    senders: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for x in data["transfers"]:
        if x["day"] > END - 30:
            senders[x["to"]][x["from"]] += 1
    shops = sorted((k for k in alive if accounts[k]["gt_role"] == "normal_merchant" and clean(k)
                    and accounts[k]["created_day"] <= 10), key=lambda k: (-len(senders[k]), k))[:2]
    for s in shops:
        keep(s, "busy_shop")
        for p, _ in sorted(senders[s].items(), key=lambda kv: (-kv[1], kv[0]))[:SHOP_CUSTOMERS]:
            if clean(p):
                keep(p, "shop_customer")
    young = sorted(k for k in alive if clean(k) and END - 6 <= accounts[k]["created_day"] <= END and k in first)
    for k in rng.sample(young, min(YOUNG, len(young))):
        keep(k, "young")

    # fill with the ordinary accounts that trade most with those already kept, so profiles have something to count
    links: collections.Counter = collections.Counter()
    for x in data["transfers"]:
        for a, b in ((x["from"], x["to"]), (x["to"], x["from"])):
            if a in kept and b not in kept:
                links[b] += 1
    rest = sorted(k for k in alive if clean(k) and k in first and k not in kept)
    rng.shuffle(rest)  # ties in random order
    for k in sorted(rest, key=lambda k: -links[k]):
        if len(kept) >= size:
            break
        keep(k, "fill")
    return {"kept": kept, "customers": customers, "rings": picked, "shops": shops,
            "young": [k for k, w in kept.items() if w == "young"], "red": {k: t for k, t in red.items() if k in kept},
            "first": first_activity(data), "skewed": skewed}  # "first" on the true clock, for the opening times


def _name(so_tk: str, loai: str, shop: bool) -> tuple[str, str]:
    r = random.Random(f"{SEED}:{so_tk}")
    bank = r.choice(BANKS)
    if loai == "to_chuc":
        return bank, f"{r.choice(FIRM)} {r.choice(FIRM_NAME)}"
    person = f"{r.choice(HO)} {r.choice(DEM)} {r.choice(TEN)}"
    return bank, (f"{r.choice(SHOP)} {person.split(' ', 1)[1]}" if shop else person)


def world_file(data: dict[str, Any], pick: dict[str, Any]) -> dict[str, Any]:
    """The JSON the seed loads: no `gt_` field, times as absolute days (end of day END = END)."""
    accounts, kept = data["accounts"], pick["kept"]
    out_accounts = []
    for k in sorted(kept):
        a = accounts[k]
        bank, holder = _name(k, a["loai"], a["gt_role"] == "normal_merchant")
        out_accounts.append({"so_tk": k, "ngan_hang": bank, "chu_tk": holder, "loai": a["loai"],
                             "mo": _down4(opened_at(a, pick["first"]))})
    transfers = [[x["from"], x["to"], int(x["amount"]), round(x["at"], 5)] for x in data["transfers"]
                 if x["to"] in kept]  # all the money a kept account received; sent money only to kept accounts
    transfers.sort(key=lambda x: x[3])
    reports = []
    for r in data["reports"]:
        if r["so_tk"] not in kept:
            continue
        top = sorted(r["phan_phoi"].items(), key=lambda kv: -kv[1])[:6]
        reports.append({"session_id": f"the-gioi-{r['id']}", "so_tk": r["so_tk"], "t": round(r["at"], 5),
                        "muc": r["muc"], "kich_ban": r["kich_ban"], "nut": r["nut"], "sdt": r["sdt"], "link": r["link"],
                        "so_tien": r["so_tien"], "phan_phoi": {s: round(p, 4) for s, p in top}})
    return {"ghi_chu": "Synthetic demo world made by app/build_world.py from the E7 synthetic preset `base` (day 70) "
                       "and its mock transfers. No real person, account or phone number.",
            "ngay_cuoi": END, "tai_khoan": out_accounts,
            "do": [[k, t] for k, t in sorted(pick["red"].items())],
            "giao_dich": transfers, "bao_cao": reports, "khach": pick["customers"], "vi_du": []}


def pick_examples(world: dict[str, Any], pick: dict[str, Any], data: dict[str, Any]) -> list[dict[str, Any]]:
    """One account per behaviour a judge should see, read from a database seeded with this world by the app's own
    code, so each example shows what the shipped rules do with it."""
    from e7.service import is_graph_yellow, session_warning

    from .db import DB
    from .seed import seed

    with tempfile.TemporaryDirectory() as tmp:
        db = DB(Path(tmp) / "world.sqlite")
        seed(db, world=world)
        accs = {a["so_tk"]: a for a in db.accounts()}
        mine = {a["so_tk"] for a in world["tai_khoan"]}

        scam_reported = {r["so_tk"] for r in world["bao_cao"] if r["muc"] == "giong_chieu_lua"}

        def plain(k: str) -> bool:  # unlabelled after seeding, not light yellow, no E7 quirk
            return k in accs and accs[k]["nhan"] == "moi" and k not in scam_reported and k not in pick["skewed"]

        out = []
        graph = sorted(k for k in mine if is_graph_yellow(accs.get(k)))
        if graph:
            out.append({"so_tk": graph[0], "mo_ta": "cảnh báo ngay khi bấm chuyển: dùng chung số điện thoại hoặc "
                                                   "đường link với tài khoản đã bị xác nhận lừa đảo"})
        red = {k for k, _ in world["do"]}
        phones = sorted({v for r in world["bao_cao"] if r["so_tk"] in red for v in r["sdt"]})
        young = [k for k in pick["young"] if plain(k)]
        hit = next(((k, p) for k in young[1:] + sorted(k for k in mine if plain(k) and k not in young) for p in phones
                    if session_warning(db, k, [p], [])), None)
        if hit:
            out.append({"so_tk": hit[0], "sdt": hit[1],
                        "mo_ta": f"người nhận mới; trong lúc trò chuyện, nhập số điện thoại {hit[1]} sẽ hiện cảnh báo"})
        shop = next((k for k in pick["shops"] if plain(k)), None)
        if shop:
            out.append({"so_tk": shop, "mo_ta": "cửa hàng mở lâu, nhận tiền thường xuyên: vẫn mời kiểm tra như "
                                                "mọi người nhận mới"})
        if young:
            out.append({"so_tk": young[0], "mo_ta": "tài khoản mới mở vài ngày: tuổi tài khoản chỉ để xem, vẫn mời "
                                                    "kiểm tra như mọi người nhận mới"})
        u1 = world["khach"].get("user1")
        if u1:
            paid = collections.Counter(x[1] for x in world["giao_dich"] if x[0] == u1)
            payee = next((k for k, _ in sorted(paid.items(), key=lambda kv: (-kv[1], kv[0])) if plain(k)), None)
            if payee:
                out.append({"so_tk": payee, "dang_nhap": "user1",
                            "mo_ta": "user1 đã chuyển cho tài khoản này: người nhận quen với user1, không hỏi; "
                                     "với user2, user3 là người nhận mới"})
        db.conn.close()
    return out


def summary(world: dict[str, Any], pick: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    roles = collections.Counter(data["accounts"][a["so_tk"]]["gt_role"] for a in world["tai_khoan"])
    return {"accounts": len(world["tai_khoan"]), "by_role": dict(roles),
            "kept_because": dict(collections.Counter(pick["kept"].values())), "rings": pick["rings"],
            "red": len(world["do"]), "transfers": len(world["giao_dich"]), "reports": len(world["bao_cao"]),
            "scam_verdict_reports": sum(r["muc"] == "giong_chieu_lua" for r in world["bao_cao"]),
            "customers": world["khach"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, default=ROOT / "data/E7/base")
    ap.add_argument("--transfers", type=Path, default=ROOT / "data/E7T/base/transfers.jsonl")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--size", type=int, default=SIZE)
    a = ap.parse_args(argv)
    data = load_source(a.src, a.transfers)
    pick = choose(data, a.size)
    world = world_file(data, pick)
    world["vi_du"] = pick_examples(world, pick, data)
    a.out.write_text(json.dumps(world, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({**summary(world, pick, data), "examples": world["vi_du"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
