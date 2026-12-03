"""U4: the "Gợi ý dùng thử" content (web/samples) against the real demo world, and the per-turn technical details
("Xem chi tiết kỹ thuật") that the page shows: model names, fallbacks and seconds only."""
import json
from pathlib import Path

from tests.test_u3b import app_db, login  # noqa: F401  (fixture and helper reused)

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "web/samples"
TRYOUTS = json.loads((SAMPLES / "tryouts.json").read_text(encoding="utf-8"))


def test_tryouts_fit_the_demo_world(app_db):  # noqa: F811
    """Every try-out opens the chat for user1..3 as a new receiver would (none familiar, none already warned), its
    sample exists, and try-out 5's phone number is tied to a staff-confirmed account (the in-session graph warning)."""
    from app import seed
    from e7.service import extract_backup_accounts, extract_clues_from_text, session_warning
    app, db = app_db
    seed.seed(db)
    assert [t["id"] for t in TRYOUTS] == [1, 2, 3, 4, 5, 6, 7]
    for u in ("user1", "user2", "user3"):
        c = login(app, u)
        for t in TRYOUTS:
            v = c.post("/transfer/check", json={"so_tk": t["so_tk"], "so_tien": t["so_tien"]}).json()
            assert (v["tro_chuyen"], v["canh_bao"], v["vang_nhat"], v["quen_voi_khach"]) == (
                "moi_kiem_tra", None, False, False), (u, t["id"])
    for t in TRYOUTS:
        assert t["cau_chuyen"] and t["tieu_de"] and t["mong_doi"]
        if t.get("anh"):
            assert (SAMPLES / t["anh"]).read_bytes()[:4] == b"\x89PNG"
    # Try-out 5 (shared phone), 6 (backup account tk_phu), 7 (shared scam domain) all fire GBDT session_warning
    for idx in (4, 5, 6):
        t = TRYOUTS[idx]
        phones, domains = extract_clues_from_text(t["cau_chuyen"], exclude_account=t["so_tk"])
        backups = extract_backup_accounts(t["cau_chuyen"], exclude_account=t["so_tk"], exclude_phones=phones)
        assert session_warning(db, t["so_tk"], phones, domains, backups), t["id"]


def test_turn_technical_details_carry_names_and_seconds_only(app_db, monkeypatch):  # noqa: F811
    from app import seed
    from core import session as S
    app, db = app_db
    seed.seed(db)
    monkeypatch.setitem(S.settings.MODELS, "chat", ["local:stub-down", "stub-chat"])
    real = S.chat.ask_next

    def ask(history, *a, model=None, **k):
        if model.startswith("local:"):
            raise S.llm.LLMError("down", "refused")
        return real(history, *a, model=model, **k)
    monkeypatch.setattr(S.chat, "ask_next", ask)
    c = login(app, "user1")
    s = c.post("/sessions", json={"so_tk": TRYOUTS[1]["so_tk"], "so_tien": 1000}).json()
    assert s["ky_thuat"] == []  # the opening question is fixed text: no model call
    t = c.post(f"/sessions/{s['session_id']}/messages", data={"text": "shipper nhắn"}).json()
    assert t["ky_thuat"] == [{"loai": "chat", "mo_hinh": "stub-chat",
                              "du_phong_sau": [{"model": "local:stub-down", "reason": "refused"}],
                              "giay": t["ky_thuat"][0]["giay"]}]
    t2 = c.post(f"/sessions/{s['session_id']}/messages", data={"text": "không rõ"}).json()
    assert [x["loai"] for x in t2["ky_thuat"]][0] == "chat"  # this turn's calls only, the local model skipped
    assert t2["ky_thuat"][0]["du_phong_sau"] == [{"model": "local:stub-down", "reason": "skipped"}]
