"""The account-graph rule (e7/one_step.py) as pure functions, with the app's constants (e7/service.py ONE_STEP):
hub cap, time decay, dilution, the 2-customer rule for a graph yellow, and what a diluting report really does."""
import json
import math

import pytest

from e7.one_step import ClueIndex, build_clue_index, one_step_score, persistent_score, qualifies, session_score
from e7.service import DAY, ONE_STEP, PUBLIC

RED, X = "000100000001", "000100000002"
P1 = ("phone", "0987654321")  # rare phone shared by the red account and X


def w(deg: int, age: float = 0.0) -> float:
    """A phone clue's weight in the rule: exp(-decay * age) / log(1 + deg) ** rarity_power."""
    return math.exp(-ONE_STEP.decay_per_day * age) / math.log(1.0 + deg) ** ONE_STEP.rarity_power


def index(*rows: tuple[str, tuple[str, str], str, float]) -> ClueIndex:
    """rows: (account, clue, reporter, day)."""
    idx = ClueIndex()
    for so_tk, clue, who, day in rows:
        idx.add(so_tk, who, [clue], day)
    return idx


def others(clue: tuple[str, str], n: int, day: float = 10.0) -> list[tuple[str, tuple[str, str], str, float]]:
    """n ordinary accounts that also carry `clue`."""
    return [(f"0002{clue[1][-4:]}{i:04d}", clue, f"o{clue[1]}{i}", day) for i in range(n)]


def test_hub_cap_skips_a_clue_on_too_many_accounts():
    at_cap = index((RED, P1, "r", 10.0), (X, P1, "a", 10.0), *others(P1, ONE_STEP.hub_cap - 2))
    score, shared = one_step_score(at_cap, X, [P1], {RED}, 10.0, ONE_STEP)
    assert shared and shared[0]["so_tk_dung_chung"] == ONE_STEP.hub_cap
    assert score == pytest.approx(1 / (ONE_STEP.hub_cap - 1))  # one red among the other carriers
    over = index((RED, P1, "r", 10.0), (X, P1, "a", 10.0), *others(P1, ONE_STEP.hub_cap - 1))
    assert one_step_score(over, X, [P1], {RED}, 10.0, ONE_STEP) == (0.0, [])
    alone = index((X, P1, "a", 10.0))  # carried by X alone: links nothing
    assert one_step_score(alone, X, [P1], {RED}, 10.0, ONE_STEP) == (0.0, [])


def test_decay_lowers_an_old_red_clue_against_a_fresh_ordinary_one():
    q = ("phone", "0911000001")
    idx = index((RED, P1, "r", 10.0), (X, P1, "a", 10.0), (X, q, "b", 40.0), *others(q, 1, 40.0))
    s40, shared = one_step_score(idx, X, [P1], {RED}, 40.0, ONE_STEP, dilute=[q])
    assert shared[0]["trong_so"] == pytest.approx(w(2, age=30.0), abs=1e-5)
    assert s40 == pytest.approx(w(2, 30.0) / (w(2, 30.0) + w(2, 0.0)))
    assert one_step_score(idx, X, [P1], {RED}, 10.0, ONE_STEP, dilute=[q])[0] > s40  # P1 fresh: higher share


def test_dilute_clues_only_lower_the_score():
    q = ("phone", "0911000001")
    idx = index((RED, P1, "r", 10.0), (X, P1, "a", 10.0), (RED, q, "r", 10.0), (X, q, "a", 10.0))
    # q is shared with the red account too, but as a dilute clue it adds to the denominator only
    assert one_step_score(idx, X, [P1], {RED}, 10.0, ONE_STEP, dilute=[q])[0] == pytest.approx(0.5)
    assert one_step_score(idx, X, [P1, q], {RED}, 10.0, ONE_STEP)[0] == pytest.approx(1.0)


def test_graph_yellow_needs_two_different_reporters():
    one = index((RED, P1, "r", 10.0), (X, P1, "khach:user1", 10.0), (X, P1, "khach:user1", 11.0))
    assert persistent_score(one, X, {RED}, 11.0, ONE_STEP) == (0.0, [])  # the same customer twice: one reporter
    assert qualifies(session_score(one, X, {P1}, {RED}, 11.0, ONE_STEP), ONE_STEP)  # a session warning still fires
    two = index((RED, P1, "r", 10.0), (X, P1, "khach:user1", 10.0), (X, P1, "khach:user2", 11.0))
    assert qualifies(persistent_score(two, X, {RED}, 11.0, ONE_STEP), ONE_STEP)


def report(rid: int, so_tk: str, phones: list[str], khach: str | None, day: float) -> dict:
    return {"id": rid, "session_id": f"s{rid}", "so_tk": so_tk, "sdt": phones, "link": [], "khach": khach,
            "tao_luc": day * DAY}


def test_dilution_by_saved_reports_of_one_login():
    """What a diluting report really does, on saved-report rows as the app builds its index (build_clue_index).

    X shares a rare phone with a red account, reported by two customers: a graph yellow. Then one login (no second
    customer is needed: every saved clue of X dilutes, whatever its reporters) saves reports about X with other phone
    numbers. A number on no other account changes nothing. A number that other, unconfirmed accounts also carry adds
    to the denominator, and less the more accounts carry it (rarity weight); one such number at the hub cap leaves X
    above the threshold, two take it below. Then X no longer qualifies for a new graph yellow and later sessions that
    give the red-linked phone get no session warning. An existing graph yellow stays: it is recalled only when staff
    remove a red label (reconcile_auto_yellow_accounts)."""
    base = [report(1, RED, [P1[1]], None, 5.0), report(2, X, [P1[1]], "user1", 10.0),
            report(3, X, [P1[1]], "user2", 10.0)]
    hub = ONE_STEP.hub_cap - 1  # accounts other than X carrying each diluting number: deg = hub cap
    q1, q2 = "0911000001", "0911000002"
    crowd = [report(100 + i, f"0003000{i:05d}", [q], None, 10.0) for i, q in enumerate([q1] * hub + [q2] * hub)]

    def score(extra: list[dict]) -> tuple[float, list]:
        idx = build_clue_index(base + crowd + extra, PUBLIC, day_seconds=DAY)
        return persistent_score(idx, X, {RED}, 10.0, ONE_STEP)

    assert score([])[0] == pytest.approx(1.0)
    assert score([report(50, X, ["0922333444"], "attacker", 10.0)])[0] == pytest.approx(1.0)  # on no other account
    one = score([report(50, X, [q1], "attacker", 10.0)])
    assert one[0] == pytest.approx(w(2) / (w(2) + hub * w(hub + 1))) and qualifies(one, ONE_STEP)
    two_rows = [report(50, X, [q1], "attacker", 10.0), report(51, X, [q2], "attacker", 10.0)]
    two = score(two_rows)
    assert two[0] == pytest.approx(w(2) / (w(2) + 2 * hub * w(hub + 1))) and not qualifies(two, ONE_STEP)
    idx = build_clue_index(base + crowd + two_rows, PUBLIC, day_seconds=DAY)
    assert not qualifies(session_score(idx, X, {P1}, {RED}, 10.0, ONE_STEP), ONE_STEP)


def test_replays_refuse_data_without_the_v2_schema(tmp_path):
    """The replays of the shipped rule and the money-flow experiment need e7-synth-v2 data (what e7/gen_graph.py
    writes); older v1 data is refused with a clear message instead of failing on a missing field."""
    from e7.gen_graph import GenPreset, generate_dataset, require_v2, save_dataset
    from e7.onestep_replay import run

    manifest = save_dataset(generate_dataset(GenPreset(name="tiny", n_accounts=300), seed=7), tmp_path / "tiny")
    assert run(tmp_path / "tiny", ONE_STEP.threshold)["preset"] == "tiny"  # v2 passes
    old = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps({**old, "schema_version": "e7-synth-v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="e7.onestep_replay needs e7-synth-v2 data"):
        run(tmp_path / "tiny", ONE_STEP.threshold)
    require_v2({"schema_version": "e7-synth-v2"}, "x")
