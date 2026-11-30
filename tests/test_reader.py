"""Screenshot reader: reply mapping and output validation; image path with the reader stubbed: merge of sources, one-character account rule, contradictions, confirmation."""
import pytest

from core import llm, reader


def res():
    return llm.Result({}, "", 1, 1, 0.0, 0.0, "stub")


def reading(src="vlm", fields=None, account=(), link=()):
    r = reader.Reading(src, dict(fields or {}), result=res())
    r.strings["account"] = list(account)
    r.strings["link"] = list(link)
    return r


def test_domain_only():
    assert reader.domain("https://WWW.Giaohang-Nhanh.top/don/AbC12") == "giaohang-nhanh.top"


def test_one_char_off():
    assert reader.one_char_off("000123450007", "000123450001")
    assert reader.one_char_off("00012345007", "000123450007")  # one digit dropped
    assert not reader.one_char_off("000123450007", "000123450007")
    assert not reader.one_char_off("000123450007", "000123459901")


def test_vlm_reader_maps_the_reply_and_drops_unknown(monkeypatch):
    reply = {"messages": [{"order": 0, "side": "left", "text": "Chuyển phí ship nhé"}],
             "accounts": [{"number": "0001 2345 0007", "bank": None, "holder": None}],
             "phones": ["0912 345 678"], "links": ["https://www.Giaohang-Nhanh.top/don/1"], "amounts": ["30.000đ"],
             "kenh": "sms", "tu_xung": "shipper", "ai_bat_dau": "khong_ro", "ap_luc": [], "yeu_cau": [],
             "ly_do_tien": "khong_ro"}
    sent = {}

    def fake_generate(prompt, image=None, output=None, model=None, **k):
        sent.update(prompt=prompt, image=image, output=output, model=model)
        parsed = output.model_validate(reply)
        return llm.Result(parsed.model_dump(mode="json"), "", 1, 1, 0.0, 0.0, model, parsed=parsed)

    monkeypatch.setattr(llm, "generate", fake_generate)
    rd = reader.vlm_reader(b"img")
    assert sent == {"prompt": reader.READER_PROMPT, "image": b"img", "output": reader.ScreenshotReading,
                    "model": reader.READER_MODEL}
    assert rd.fields == {"kenh": "sms", "tu_xung": "shipper"}  # khong_ro and empty lists are not readings
    assert rd.strings == {"account": ["0001 2345 0007"], "phone": ["0912 345 678"], "link": ["giaohang-nhanh.top"],
                          "amount": ["30.000đ"]}


def test_screenshot_reading_rejects_a_value_outside_the_field(monkeypatch):
    with pytest.raises(ValueError):
        reader.ScreenshotReading.model_validate({"messages": [], "accounts": [], "phones": [], "links": [], "amounts": [],
                                                 "kenh": "fax", "tu_xung": "khong_ro", "ai_bat_dau": "khong_ro",
                                                 "ap_luc": [], "yeu_cau": [], "ly_do_tien": "khong_ro"})


def test_second_reader_disagreement_goes_to_khong_chac():
    a = reading("vlm", {"tu_xung": "shipper", "kenh": "sms"}, account=["0001 2345 0007"])
    b = reading("ocr", {"tu_xung": "shipper", "kenh": "zalo"}, account=["000123450001"])
    fields, strings, unsure = reader.merge([a, b])
    assert fields == {"tu_xung": "shipper"}
    assert "kenh" in unsure and "chuoi:account" in unsure
    assert strings["account"] == ["000123450001", "000123450007"]
