"""core.chat: the prompt bytes the E13 LoRA was trained on, and the turn the model may return."""
import hashlib

import pytest
from pydantic import ValidationError

from core import chat, llm
from core.scenarios import load

SCEN, _ = load()
HIST = [{"role": "user", "text": "Shipper nhắn bảo đơn lỗi"}, {"role": "assistant", "text": "Ai nhắn trước?"},
        {"role": "user", "text": "Họ nhắn trước"}]
ACCOUNT = chat.account_line("moi", "ca_nhan", "khong")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def test_prompt_bytes_are_the_ones_e13_was_trained_on():
    # Taken from sim/run.py before the move (FREE_PROMPT, and one rendered prompt with the 25-scenario catalogue)
    assert sha(chat.FREE_PROMPT) == "11930b40cfdcd61d3085e3f546819edf56a94fb6a86ac6d6739ea189e04343e0"
    assert len(SCEN) == 25
    assert sha(chat.chat_prompt(HIST, SCEN, ACCOUNT, 1)) == \
        "8821f670ab08b9b9b34ac08ee08dd2121a106987529706e62545c0c7a2de6796"


def test_teacher_builds_the_same_prompt():
    from teacher import helper
    case = {"tai_khoan": {"nhan_tai_khoan": "moi", "loai_tai_khoan": "ca_nhan", "ten_khop_tu_xung": "khong"}}
    for asked in (1, 3):
        assert helper.build_prompt(case, HIST, asked, SCEN)[0] == chat.chat_prompt(HIST, SCEN, ACCOUNT, asked)


def test_last_question_and_screenshot_block():
    reading = {"messages": [{"order": 0, "side": "left", "text": "Đơn lỗi, chuyển phí"}], "accounts": [], "phones": [],
               "links": [], "amounts": ["30k"]}
    p = chat.chat_prompt(HIST, SCEN, ACCOUNT, 3, reading)
    assert chat.INSTRUCTION_LAST in p and chat.INSTRUCTION_ASK not in p
    assert p.index("<anh>") < p.index("Đơn lỗi, chuyển phí") < p.index("</anh>") < p.index("Đã hỏi 3/3 câu.")
    assert "<anh>" not in chat.chat_prompt(HIST, SCEN, ACCOUNT, 1)


def test_ask_next_limits_du_doan_to_the_catalogue(monkeypatch):
    seen = {}

    def gen(prompt, output=None, model=None, **k):
        seen.update(prompt=prompt, output=output, model=model)
        return llm.Result({}, "", 1, 1, 0.0, 0.0, model)

    monkeypatch.setattr(llm, "generate", gen)
    chat.ask_next(HIST, SCEN, ACCOUNT, 0)
    cls = seen["output"]
    assert seen["model"] == chat.CHAT_MODEL and issubclass(cls, chat.ChatTurn)
    sid = next(iter(SCEN))
    assert cls(du_doan=sid, cau_hoi="").du_doan == sid
    assert cls(du_doan=chat.CHUA_DU, cau_hoi="Ai nhắn trước?").cau_hoi
    with pytest.raises(ValidationError):
        cls(du_doan="khong_co", cau_hoi="")
