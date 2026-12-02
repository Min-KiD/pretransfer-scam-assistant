"""core.session (free asking) with the models stubbed: question cap, the table filled once at the end, the conclusion
taken from the chat model's guess, screenshots and the free confirmation question."""
import json
import time

import pytest

from core import chat, dialog, infer, llm, ocr_check, reader, session, settings
from core.scenarios import Scenario


def scen(sid, nhom, truong):
    return Scenario(id=sid, ten=f"ten {sid}", nhom=nhom, mo_ta="", truong=truong, dau_hieu=[f"dh {sid}"],
                    viec_can_kiem_tra=[f"kt {sid}"])


SC = {
    "ship": scen("ship", "lua_dao", {"tu_xung": {"shipper": 0.9}, "kenh": {"sms": 0.8}, "ly_do_tien": {"phi": 0.8}}),
    "ban": scen("ban", "binh_thuong", {"tu_xung": {"nguoi_ban": 0.9}, "kenh": {"zalo": 0.8}, "ly_do_tien": {"tra_hang": 0.8}}),
    "ca": scen("ca", "lua_dao", {"tu_xung": {"cong_an": 0.9}, "kenh": {"cuoc_goi": 0.8}, "ly_do_tien": {"tai_khoan_an_toan": 0.8}}),
}
SHIP = [{"truong": "tu_xung", "gia_tri": ["shipper"], "trich": "shipper"},
        {"truong": "kenh", "gia_tri": ["sms"], "trich": "sms"},
        {"truong": "ly_do_tien", "gia_tri": ["phi"], "trich": "phí"}]


def res(output=None, text=""):
    return llm.Result(output, text, 1, 1, 0.0, 0.0, "stub")


@pytest.fixture
def stub(monkeypatch):
    box = {"turns": [], "chat": [], "fills": [], "answers": {}, "kw": {}}

    def ask_next(history, scen, account, asked, reading=None, model=None, **k):
        box["kw"]["chat"] = k
        box["chat"].append({"history": list(history), "asked": asked, "reading": reading, "account": account})
        du_doan, q = box["turns"].pop(0) if box["turns"] else ("ship", "")
        r = res()
        r.parsed = chat.ChatTurn(du_doan=du_doan, cau_hoi=q)
        return r

    def dien_bang(text, field, history, **k):
        box["kw"]["dien_bang"] = k
        box["fills"].append((text, len(history)))
        return dialog.clean_fills(box["answers"].get(text, [])), res(), 0

    def viet_ket_luan(c, ten, table, **k):
        box["kw"]["ket_luan"] = k
        return res(text=f"kết luận {c.muc} {ten}")

    monkeypatch.setattr(chat, "ask_next", ask_next)
    monkeypatch.setattr(dialog, "dien_bang", dien_bang)
    monkeypatch.setattr(dialog, "viet_ket_luan", viet_ket_luan)
    for kind in ("chat", "reader", "dien_bang", "ket_luan"):  # one model each, whatever .env says
        monkeypatch.setitem(settings.MODELS, kind, [f"stub-{kind}"])
    return box


def test_opening_alone_can_conclude_and_table_is_filled_at_the_end(stub):
    stub["answers"]["shipper nhắn sms đòi phí"] = SHIP
    s = session.new_state("moi", "ca_nhan")
    turn = session.start(s, SC, "shipper nhắn sms đòi phí")
    assert turn["kind"] == "ket_luan" and s["done"] and s["asked"] == []
    c = s["conclusion"]
    assert c["muc"] == "giong_chieu_lua" and c["top"] == "ship" and c["dau_hieu"] == ["dh ship"]
    assert stub["fills"] == [("shipper nhắn sms đòi phí", 0)]
    assert {e["truong"] for e in c["can_cu"]} >= {"tu_xung"} and s["table"]["tu_xung"] == "shipper"
    assert stub["chat"][0]["account"] == chat.account_line("moi", "ca_nhan", None)


def test_opening_question_is_fixed_and_the_first_prompt_is_the_harness_one(stub):
    s = session.new_state("moi")
    turn = session.start(s, SC)
    assert turn["kind"] == "mo_dau" and turn["text"] == chat.OPENING_QUESTION
    assert stub["chat"] == [] and s["history"] == [] and s["asked"] == []  # no model call, not in the history
    session.answer(s, SC, "mình trả tiền hàng")
    assert stub["chat"][0]["history"] == [{"role": "user", "text": "mình trả tiền hàng"}]
    assert stub["chat"][0]["asked"] == 0


def test_three_question_cap_and_no_fill_until_the_end(stub):
    stub["turns"] = [("ship", "Ai nhắn trước?"), ("ship", "Qua kênh nào?"), ("ca", "Họ xưng là ai?"),
                     ("ca", "Thêm một câu?")]
    s = session.new_state("moi")
    assert session.start(s, SC)["kind"] == "mo_dau"
    for a in ("mình chuyển tiền", "không biết", "gọi điện", "công an"):
        assert stub["fills"] == [] and not s["done"]
        turn = session.answer(s, SC, a)
    assert [c["asked"] for c in stub["chat"]] == [0, 1, 2, 3]
    assert s["done"] and turn["kind"] == "ket_luan" and len(s["asked"]) == 3  # the 4th question is not asked
    assert s["conclusion"]["top"] == "ca" and s["guesses"] == ["ship", "ship", "ca", "ca"]
    assert [f[0] for f in stub["fills"]] == ["mình chuyển tiền", "không biết", "gọi điện", "công an"]
    assert [f[1] for f in stub["fills"]] == [0, 2, 4, 6]  # each message is read with the history before it
    with pytest.raises(ValueError):
        session.answer(s, SC, "nữa")


def test_not_enough_and_a_broken_turn_both_end_in_chua_du(stub, monkeypatch):
    stub["turns"] = [(chat.CHUA_DU, "")]
    s = session.new_state("moi")
    session.start(s, SC, "mình chuyển tiền")
    c = s["conclusion"]
    assert c["muc"] == "chua_du_can_cu" and c["thieu"] and c["viec_can_kiem_tra"]

    def broken(*a, **k):
        raise llm.LLMError("no valid reply")

    monkeypatch.setattr(chat, "ask_next", broken)
    s = session.new_state("moi")
    assert session.start(s, SC, "x")["kind"] == "ket_luan" and s["conclusion"]["muc"] == "chua_du_can_cu"
    failed = [x for x in s["calls"] if x["kind"] == "chat" and not x["ok"]]
    assert [x["failed"] for x in failed] == [[{"model": "stub-chat", "reason": "error"}]]
    assert s["conclusion"]["loi_mo_hinh"] == ["chat"]  # a failure, not a model decision


def test_whole_fill_is_one_call_over_the_conversation(stub, monkeypatch):
    monkeypatch.setattr(settings, "TABLE_FILL", "whole")
    calls = []

    def whole(conv, **k):
        calls.append(conv)
        return [{"truong": "tu_xung", "gia_tri": "shipper", "trich": "shipper", "tin": 0},
                {"truong": "kenh", "gia_tri": "sms", "trich": "sms", "tin": 2}], res(), 1

    monkeypatch.setattr(dialog, "dien_bang_ca_cuoc", whole)
    stub["turns"] = [("ship", "Qua kênh nào?"), ("ship", "")]
    s = new()
    session.start(s, SC, "shipper đòi phí")
    session.answer(s, SC, "sms")
    assert stub["fills"] == [] and calls == [[{"role": "user", "text": "shipper đòi phí"},
                                              {"role": "assistant", "text": "Qua kênh nào?"},
                                              {"role": "user", "text": "sms"}]]
    t = s["table"]
    assert t["tu_xung"] == "shipper" and t["kenh"] == "sms"
    assert {e["truong"]: e["nguon"] for e in t["bang_chung"] if e["truong"] in ("tu_xung", "kenh")} == \
        {"tu_xung": "tin_mo_dau", "kenh": "tra_loi"}
    assert s["fill_log"] == [{"nguon": "ca_cuoc", "dien": 2, "bo": 1}]
    assert [c["kind"] for c in s["calls"]].count("dien_bang") == 1


def broken(*a, **k):
    raise llm.LLMError("down", "timeout")


def test_failed_fill_and_wording_keep_the_verdict(stub, monkeypatch):
    monkeypatch.setattr(dialog, "dien_bang", broken)
    monkeypatch.setattr(dialog, "viet_ket_luan", broken)
    s = session.new_state("moi", "ca_nhan")
    turn = session.start(s, SC, "shipper nhắn sms đòi phí")
    c = s["conclusion"]
    assert turn["kind"] == "ket_luan" and s["done"] and (c["muc"], c["top"]) == ("giong_chieu_lua", "ship")
    assert turn["text"] == c["loi"] and "ten ship" in c["loi"] and "dh ship" in c["loi"] and "kt ship" in c["loi"]
    assert [x["kind"] for x in s["calls"] if not x["ok"]] == ["dien_bang", "ket_luan"]
    assert c["loi_mo_hinh"] == ["dien_bang", "ket_luan"]


def test_template_conclusion_for_not_enough(stub, monkeypatch):
    monkeypatch.setattr(dialog, "viet_ket_luan", broken)
    stub["turns"] = [(chat.CHUA_DU, "")]
    s = session.new_state("moi")
    session.start(s, SC, "mình chuyển tiền")
    c = s["conclusion"]
    assert c["muc"] == "chua_du_can_cu" and c["loi"].startswith(session.TEMPLATE["chua_du_can_cu"].format(ten=""))
    assert infer.GENERIC_CHECKS[0] in c["loi"]


def test_template_conclusion_lists_the_usual_signs_except_under_looks_ordinary():
    signs, checks = ["dấu hiệu một"], ["việc một"]
    for muc, shown in (("giong_chieu_lua", True), ("chua_du_can_cu", True), ("giong_binh_thuong", False)):
        text = session.template_conclusion(infer.Conclusion(muc, "ship", 0.9, {}, signs, checks), "Tên")
        assert ("Dấu hiệu thường gặp của kiểu tình huống này: dấu hiệu một." in text) is shown, muc
        assert "Trước khi chuyển, bạn nên: việc một." in text


def test_writer_gets_no_bare_transfer_request_as_the_reason_for_an_ordinary_verdict():
    ask = {"truong": "yeu_cau", "gia_tri": ["chuyen_tien"], "llr": 1.589}
    ask_link = {"truong": "yeu_cau", "gia_tri": ["chuyen_tien", "bam_link"], "llr": 1.589}
    weak = {"truong": "loai_tai_khoan", "gia_tri": "ca_nhan", "llr": 0.03}
    strong = {"truong": "ly_do_tien", "gia_tri": "tra_hang", "llr": 0.9}
    bare = {"bang_chung": []}
    said = {"bang_chung": [{"truong": "yeu_cau", "nguon": "tra_loi", "trich": "chuyển tiền trả cặp kính"}]}

    def points(muc, can_cu, table):
        return dialog.matched_points(infer.Conclusion(muc, "x", 0.9, {}, can_cu=can_cu), table)

    def words(c):
        return {"dieu": dialog.point_words(c["truong"], c["gia_tri"])}

    ordinary, scam = "giong_binh_thuong", "giong_chieu_lua"
    assert points(ordinary, [ask], bare) == []
    assert points(ordinary, [ask, weak], bare) == []  # the weak one behind it is not promoted to "the strongest"
    assert points(ordinary, [ask, strong, weak], bare) == [words(strong)]
    assert points(ordinary, [ask, weak], said) == [{**words(ask), "loi_ban_ke": "chuyển tiền trả cặp kính"}]
    assert points(ordinary, [ask_link], bare) == [words(ask_link)]  # more than the transfer itself: kept
    assert points(scam, [ask, weak], bare) == [words(ask)]
    assert points(scam, [ask], bare) == [words(ask)]


def test_reader_failure_continues_as_text(stub, monkeypatch):
    monkeypatch.setattr(reader, "READERS", [broken])
    stub["turns"] = [("ship", "Ai nhắn trước?"), ("ship", "Qua kênh nào?")]
    s = new()
    session.start(s, SC)
    turn = session.answer(s, SC, "", image=b"img")  # nothing to go on: ask for words, no chat call, nothing counted
    assert turn["kind"] == "doc_anh_loi" and turn["text"] == session.IMAGE_UNREAD and stub["chat"] == []
    assert s["history"] == [] and s["reading"] is None and not s["co_anh"]
    turn = session.answer(s, SC, "shipper nhắn", image=b"img")
    assert turn["kind"] == "cau_hoi" and turn["text"] == session.IMAGE_UNREAD_THEN + " Ai nhắn trước?"
    assert stub["chat"][0]["history"] == [{"role": "user", "text": "shipper nhắn"}] and stub["chat"][0]["reading"] is None
    assert s["history"][-1] == {"role": "assistant", "text": "Ai nhắn trước?"}  # the notice is not in the history
    assert [x["kind"] for x in s["calls"] if not x["ok"]] == ["reader", "reader"]


@pytest.mark.parametrize("wording_works", [True, False])
def test_confirmed_scam_account_never_ends_ordinary(stub, monkeypatch, wording_works):
    if not wording_works:
        monkeypatch.setattr(dialog, "viet_ket_luan", broken)
    stub["turns"] = [("ban", "")]  # an ordinary guess
    s = session.new_state("da_xac_nhan", "ca_nhan")
    session.start(s, SC, "mua hàng của người bán")
    c = s["conclusion"]
    assert c["muc"] == "chua_du_can_cu" and s["floor"] is True
    assert c["loi"].startswith(session.FLOOR_TEXT) and c["loi"] != session.FLOOR_TEXT


def test_floor_leaves_other_verdicts_alone(stub):
    stub["turns"] = [("ship", "")]
    s = session.new_state("da_xac_nhan", "ca_nhan")
    session.start(s, SC, "shipper nhắn")
    assert s["conclusion"]["muc"] == "giong_chieu_lua" and s["floor"] is False
    stub["turns"] = [("ban", "")]
    s = session.new_state("dang_bi_bao_cao", "ca_nhan")
    session.start(s, SC, "mua hàng")
    assert s["conclusion"]["muc"] == "giong_binh_thuong" and s["floor"] is False


def test_usage_log_one_line_per_call_without_text_or_account(stub, monkeypatch):
    monkeypatch.setitem(settings.MODELS, "chat", ["local:x", "stub-chat"])
    monkeypatch.setattr(session, "LOCAL", {"down_until": 0.0})
    stubbed = chat.ask_next

    def ask(history, scen, account, asked, reading=None, model=None, **k):
        if model == "local:x":
            raise llm.LLMError("down", "refused")
        return stubbed(history, scen, account, asked, reading, model=model, **k)

    monkeypatch.setattr(chat, "ask_next", ask)
    s = session.new_state("moi", "ca_nhan")
    s["sid"], s["so_tk"] = "abc123", "000123450007"
    session.start(s, SC, "shipper bí mật nhắn")
    raw = open(settings.USAGE_LOG, encoding="utf-8").read()
    got = [json.loads(x) for x in raw.splitlines()]
    assert [x["kind"] for x in got] == ["chat", "dien_bang", "ket_luan"]
    keys = {"time", "sid", "kind", "ok", "model", "failed", "tokens_in", "tokens_out", "usd", "seconds"}
    assert all(set(x) == keys and x["sid"] == "abc123" for x in got)
    assert got[0]["model"] == "stub-chat" and got[0]["failed"] == [{"model": "local:x", "reason": "refused"}]
    assert "bí mật" not in raw and "000123450007" not in raw and "kết luận" not in raw


def image(monkeypatch, fields=None, account=(), messages=(), seen=None):
    out = {"messages": list(messages), "accounts": [{"number": a, "bank": None, "holder": None} for a in account],
           "phones": [], "links": [], "amounts": [], "kenh": "khong_ro"}
    rd = reader.Reading("vlm", dict(fields or {}), result=res(output=out))
    rd.strings["account"] = list(account)

    def read(img, model=None, **k):
        if seen is not None:
            seen["reader"] = k
        return rd

    monkeypatch.setattr(reader, "READERS", [read])


def test_app_calls_use_the_short_timeouts(stub, monkeypatch):
    image(monkeypatch, {"kenh": "sms"}, ["000123450007"], seen=stub["kw"])
    stub["turns"] = [("ship", "Ai nhắn trước?"), ("ship", "")]
    s = new()
    session.start(s, SC, "shipper nhắn")
    session.answer(s, SC, "họ nhắn trước", image=b"img")
    limits = {kind: {k: kw[k] for k in ("timeout", "retries")} for kind, kw in stub["kw"].items()}
    assert limits == {"chat": {"timeout": 20, "retries": 1}, "reader": {"timeout": 30, "retries": 1},
                      "dien_bang": {"timeout": 20, "retries": 1}, "ket_luan": {"timeout": 20, "retries": 1}}


def ocr_job(monkeypatch, lines=None, error=None):
    from concurrent.futures import Future
    job = Future()
    job.set_exception(error) if error else job.set_result(lines)
    job.t0 = time.perf_counter()
    monkeypatch.setattr(ocr_check, "start", lambda image: job)


def test_ocr_repair_reaches_the_chat_model_and_is_logged(stub, monkeypatch):
    image(monkeypatch, {"kenh": "zalo"}, ["2619 1818 301"])  # the reader dropped a digit
    ocr_job(monkeypatch, ["Chuyển vào STK 2619 1818 3031 TPBank"])
    stub["turns"] = [("ship", "Ai nhắn trước?"), ("ship", "")]
    s = new("261918183031")
    session.start(s, SC, "shipper nhắn")
    session.answer(s, SC, "đây", image=b"img")
    assert s["reading"]["accounts"] == [{"number": "261918183031", "bank": None, "holder": None}]
    assert stub["chat"][-1]["reading"]["accounts"][0]["number"] == "261918183031"
    assert s["table"]["chuoi_trich"]["account"] == ["261918183031"] and s["confirm"] is None
    ocr = [c for c in s["calls"] if c["kind"] == "ocr"]
    assert len(ocr) == 1 and ocr[0]["ok"] and ocr[0]["model"] == "ocr" and ocr[0]["usd"] == 0.0


def test_ocr_down_keeps_the_reading_and_is_not_a_model_failure(stub, monkeypatch):
    image(monkeypatch, {"kenh": "zalo"}, ["2619 1818 301"])
    ocr_job(monkeypatch, error=ConnectionRefusedError("down"))
    stub["turns"] = [("ship", "")]
    s = new()
    session.start(s, SC)
    session.answer(s, SC, "shipper nhắn", image=b"img")
    assert s["reading"]["accounts"][0]["number"] == "2619 1818 301"
    assert [c["failed"] for c in s["calls"] if c["kind"] == "ocr"] == [[{"model": "ocr", "reason": "refused"}]]
    assert s["conclusion"]["loi_mo_hinh"] == []


def new(so_tk="000123450007"):
    s = session.new_state("dang_bi_bao_cao", "ca_nhan")
    s["so_tk"] = so_tk
    return s


def test_screenshot_goes_to_the_chat_model_and_its_fields_to_the_table(stub, monkeypatch):
    msg = {"order": 0, "side": "left", "text": "Đơn lỗi, chuyển phí"}
    image(monkeypatch, {"kenh": "sms", "tu_xung": "shipper"}, ["000123450007"], [msg])
    stub["turns"] = [("ship", "")]
    s = new()
    session.start(s, SC)
    turn = session.answer(s, SC, "", image=b"img")
    reading = stub["chat"][0]["reading"]
    assert set(reading) == set(session.READING_KEYS) and reading["messages"] == [msg]  # no story fields
    assert s["history"][-2] == {"role": "user", "text": "[ảnh]"} and turn["doc_anh"]["truong"] == ["kenh", "tu_xung"]
    t = s["table"]
    assert t["kenh"] == "sms" and t["tu_xung"] == "shipper" and t["mau_thuan_loi_ke_va_anh"] == "khong"


def test_story_and_image_disagree_sets_contradiction(stub, monkeypatch):
    image(monkeypatch, {"tu_xung": "cong_an"}, ["000123450007"])
    stub["answers"]["shipper nhắn"] = SHIP[:1]
    stub["turns"] = [("ship", "Có ảnh không?"), ("ship", "")]
    s = new()
    session.start(s, SC, "shipper nhắn")
    session.answer(s, SC, "", image=b"img")
    t = s["table"]
    assert t["tu_xung"] == "shipper" and t["mau_thuan_loi_ke_va_anh"] == "co"


def test_one_char_off_account_asks_once_without_using_a_question(stub, monkeypatch):
    image(monkeypatch, {"kenh": "sms"}, ["000123450001"])
    stub["turns"] = [("ship", "Ai nhắn trước?"), ("ship", "Qua kênh nào?")]
    s = new()
    session.start(s, SC)
    turn = session.answer(s, SC, "", image=b"img")
    assert turn["kind"] == "xac_nhan" and "000123450001" in turn["text"] and len(s["asked"]) == 0
    assert "chuoi:account" in s["table"]["khong_chac"] and len(stub["chat"]) == 0
    turn = session.answer(s, SC, "đúng là số 0007")
    assert turn["kind"] == "cau_hoi" and len(s["asked"]) == 1 and "chuoi:account" not in s["table"]["khong_chac"]
