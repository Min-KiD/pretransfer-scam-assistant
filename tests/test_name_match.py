"""E17 switch: `run_tu_do(name_match="unknown")` changes only the assistant's account line; the default keeps the prompt
of the measured runs byte for byte, and the simulated user always sees the case's real name-match value."""
import json

import pytest

from core import llm
from core.scenarios import load
from sim import run
from sim.cases import CASE_DIR

CASES = CASE_DIR.parent / "cases_v2"


class _Budget:
    def check(self):
        pass


@pytest.fixture(scope="module")
def scen():
    s, issues = load()
    assert not issues
    return s


def _session(monkeypatch, scen, case, **kw):
    """Two assistant turns (a question, then a stop) with a fake model and a fake user; returns prompts and the
    cases the user saw."""
    prompts, seen_by_user = [], []
    answers = iter([{"du_doan": case["kich_ban"], "cau_hoi": "Tên chủ tài khoản là ai?"},
                    {"du_doan": case["kich_ban"], "cau_hoi": ""}])

    def fake_generate(prompt, **_):
        prompts.append(prompt)
        o = next(answers)
        return llm.Result(o, json.dumps(o), 1, 1, 0.0, 0.0, "fake")

    def fake_user(c, _scen, _history):
        seen_by_user.append(c)
        return llm.Result(None, "Tên là Nguyễn Văn A.", 1, 1, 0.0, 0.0, "fake")

    monkeypatch.setattr(run.llm, "generate", fake_generate)
    run.run_tu_do(case, scen, _Budget(), model="fake", victim_fn=fake_user, **kw)
    return prompts, seen_by_user


@pytest.mark.parametrize("value,line", [("co", "khớp"), ("khong", "không khớp")])
def test_default_prompt_unchanged_and_unknown_changes_only_the_line(monkeypatch, scen, value, line):
    case = json.loads(next(p for p in sorted(CASES.glob("*__*.json"))
                           if json.loads(p.read_text())["tai_khoan"]["ten_khop_tu_xung"] == value).read_text())
    default, user_default = _session(monkeypatch, scen, case)
    unknown, user_unknown = _session(monkeypatch, scen, case, name_match="unknown")

    true_line = f"tên chủ tài khoản {line} với người/tổ chức họ tự xưng."
    unknown_line = "tên chủ tài khoản chưa rõ có khớp với người/tổ chức họ tự xưng."
    assert run.account_line(case).endswith(true_line)
    # Default: every prompt carries the case's line (the measured prompt), never the unknown one.
    assert all(run.account_line(case) in p and unknown_line not in p for p in default)
    # Unknown: the same prompts with only that line replaced.
    assert unknown == [p.replace(run.account_line(case), run.account_line(case).replace(true_line, unknown_line))
                       for p in default]
    # The simulated user still knows the real value in both arms.
    assert [c["tai_khoan"]["ten_khop_tu_xung"] for c in user_default + user_unknown] == [value, value]
    assert case["tai_khoan"]["ten_khop_tu_xung"] == value  # the case itself is not modified


# Digests of the 1,900 assistant prompts (475 cases of sim/cases_v2, turns with 0, 1, 2, 3 questions asked) and their
# schemas, built with the scripted assistant and user below. Computed on 1 Dec 2026 on the tree the E17 runs used
# (prompt still in sim/run.py) and on this tree (prompt in core/chat.py): equal on both, so the prompts the product
# sends are the same bytes as the prompts E17 measured. The question and the answer must stay exactly as written,
# or the digests change.
DIGESTS = {"case": "c6e0c6371b9f81e0abe506f8139b5ac53b7256926e56bfce440cea74690b80e9",
           "unknown": "305c9abb86d4eb4b2cf9523925fbb89e995d2daadee76cf58f45bfaa7367e169"}


@pytest.mark.parametrize("mode", ["case", "unknown"])
def test_prompts_are_the_bytes_e17_measured(monkeypatch, scen, mode):
    import hashlib
    from types import SimpleNamespace as NS

    got = []

    def fake(prompt, *_a, **k):
        got.append((prompt, json.dumps(k.get("schema"), sort_keys=True, ensure_ascii=False)))
        return NS(output={"du_doan": "chua_du_can_cu", "cau_hoi": "Người đó liên lạc với bạn qua đâu?"}, seconds=0.0,
                  tokens_in=0, tokens_out=0, usd=0.0, retries=0, tokens_thought=0, model="x", text="")

    def user(_case, _scen, _history):
        return NS(text="Qua Zalo, mình chưa gặp trực tiếp.", seconds=0.0, usd=0.0)

    monkeypatch.setattr(llm, "generate", fake)
    kw = {} if mode == "case" else {"name_match": "unknown"}
    h, prompts, unknown = hashlib.sha256(), 0, 0
    for p in sorted(CASES.glob("*.json")):
        if p.name.startswith("_"):
            continue
        got.clear()
        run.run_tu_do(json.loads(p.read_text(encoding="utf-8")), scen, _Budget(), model="x", victim_fn=user, **kw)
        for prompt, schema in got:
            h.update(prompt.encode()); h.update(b"\x00"); h.update(schema.encode()); h.update(b"\x00")  # noqa: E702
            unknown += "chưa rõ có khớp" in prompt
        prompts += len(got)
    assert prompts == 1900
    assert unknown == (0 if mode == "case" else 1900)
    assert h.hexdigest() == DIGESTS[mode]
