"""The money-flow experiment, rejected and not in the app (EXPERIMENTS.md, U3): the facts and rule (e7/money.py) on
small hand-made transfers, and the transfer generator (e7/gen_transfers.py) on a tiny hand-made world. Offline."""
from e7.gen_transfers import generate_transfers
from e7.money import build_index, has_paid, money_score, money_warns, profile

A, R, V, X = "A", "R", "V", "X"  # account, red account, someone else, another red-later account


def tr(day, t, src, dst, amount):
    return {"day": day, "t": t, "from": src, "to": dst, "amount": amount}


def test_money_sent_to_red_gives_zero():
    idx = build_index([tr(10, 0.5, A, R, 3_000_000)])
    assert money_score(idx, A, {R: 5.0}, 15.0) == 0


def test_received_minus_sent():
    idx = build_index([tr(10, 0.1, R, A, 2_000_000), tr(10, 0.2, A, R, 500_000), tr(11, 0.1, V, A, 9_000_000)])
    assert money_score(idx, A, {R: 5.0}, 15.0) == 1_500_000
    assert money_warns(1_500_000, 1_000_000) and not money_warns(1_500_000, 2_000_000)


def test_largest_over_red_accounts():
    idx = build_index([tr(10, 0.1, R, A, 700_000), tr(12, 0.1, X, A, 900_000)])
    assert money_score(idx, A, {R: 5.0, X: 5.0}, 20.0) == 900_000


def test_window():
    idx = build_index([tr(10, 0.5, R, A, 1_000_000), tr(40, 0.5, R, A, 200_000)])
    assert money_score(idx, A, {R: 5.0}, 45.0) == 200_000  # the day-10 transfer is out of the 30-day window
    assert money_score(idx, A, {R: 5.0}, 45.0, window=60) == 1_200_000
    assert money_score(idx, A, {R: 5.0}, 9.2) == 0  # nothing before the query time


def test_red_later_does_not_count_before_its_label_day():
    idx = build_index([tr(10, 0.5, X, A, 5_000_000)])
    assert money_score(idx, A, {X: 20.0}, 15.0) == 0
    assert money_score(idx, A, {X: 20.0}, 20.0) == 5_000_000
    assert money_score(idx, A, {}, 25.0) == 0  # not red: nothing


def test_has_paid():
    idx = build_index([tr(10, 0.5, A, V, 100_000)])
    assert not has_paid(idx, A, V, 9.4)
    assert has_paid(idx, A, V, 9.6)
    assert not has_paid(idx, V, A, 30.0)


def test_profile_counts():
    rows = [tr(3, 0.5, V, A, 1), tr(50, 0.1, V, A, 1), tr(51, 0.1, R, A, 1), tr(52, 0.1, A, V, 1)]
    p = profile(build_index(rows, [{"so_tk": A, "created_day": 2}]), A, 55.0)
    assert p == {"opened_days": 54, "in_30d_count": 2, "in_30d_senders": 2, "out_30d_count": 1, "first_seen_day": 3}
    assert profile(build_index(rows), A, 55.0)["opened_days"] == 53  # from the first transfer seen


def _world():
    acc = []

    def add(n, role, created, scam=0, ring=None, **kw):
        acc.append({"so_tk": n, "loai": "ca_nhan", "created_day": created, "gt_is_scam": scam, "gt_role": role,
                    "gt_ring_id": ring, "gt_is_heldout_ring": 0, **kw})

    for i in range(30):
        add(f"P{i:02d}", "normal_personal", 1 + 2 * i)
    for i in range(8):
        add(f"M{i}", "normal_merchant", 1 + 9 * i)
    add("O1", "scam_organizer", 5, 1, "ring1")
    add("U1", "scam_mule", 20, 1, "ring1")
    add("U2", "scam_mule", 40, 1, "ring1")
    add("H1", "hijacked_account", 3, 1, "ring1", gt_hijack_day=60)
    reports, k = [], 0
    for so_tk, days in (("U1", (25, 30, 33)), ("U2", (45, 50)), ("O1", (12,)), ("H1", (62, 66)), ("P05", (40,))):
        for d in days:
            k += 1
            reports.append({"id": k, "so_tk": so_tk, "day": d, "tao_luc": d - 0.5, "so_tien": 5_000_000,
                            "gt_is_scam": int(so_tk != "P05"), "gt_kich_ban": "ctv_online"})
    return {"seed": 7, "accounts": acc, "reports": reports}


def test_generator_deterministic_and_no_transfer_before_created_day():
    world = _world()
    a, b = generate_transfers(world), generate_transfers(world)
    assert a == b and len(a) > 100
    assert generate_transfers(world, seed=8) != a
    created = {x["so_tk"]: x["created_day"] for x in world["accounts"]}
    assert all(x["day"] >= created[x["from"]] and x["day"] >= created[x["to"]] for x in a)
    assert all(0 <= x["t"] < 1 and 1 <= x["day"] <= 90 for x in a)
    assert not any(x["gt_kind"].startswith("scam_") and "H1" in (x["from"], x["to"]) and x["day"] < 60 for x in a)
    assert any(x["gt_kind"] == "scam_victim" for x in a)
