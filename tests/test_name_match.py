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
