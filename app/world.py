"""The demo world (U3b) in the app: loading app/demo_world.json (made by app/build_world.py) into the database, the
receiver's profile shown at the moment of the transfer, and each login's own account.

The profile is facts only, for display: how old the account is, how often it received money in the last 30 days and
from how many people, and how many times this customer paid it. It never softens a warning, skips a question or
changes a verdict: an old, busy account can be bought or rented. The one thing that changes the flow is "familiar"
(familiar() below, used by app.main._receiver): an unlabelled receiver is familiar for a customer only when the
customer paid it in the world's history, or paid it after their own check about it concluded giong_binh_thuong.
Yellow, red and light yellow override familiar. A skip, or "Vẫn chuyển" after giong_chieu_lua or chua_du_can_cu
(early stop too), is recorded but never makes a receiver familiar: task scams ask for small transfers first, so a
receiver paid once without a clean check is exactly where the app must keep asking.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .db import DB

WORLD_FILE = Path(__file__).with_name("demo_world.json")
DAY = 86400.0
RED_BY = "nhan_vien"
# The profile with nothing to say: the app knows nothing about the account; or it knows its holder and bank (shown on
# the page right above) but has no opening date or transfer for it (the hand-made demo accounts).
UNKNOWN = "Chưa có thông tin về tài khoản này."
NO_HISTORY = "Chưa có lịch sử giao dịch của tài khoản này."
# Where a demo transfer came from (transfers.nguon): a skip of the check; a transfer to a receiver already familiar;
# "Vẫn chuyển" after the customer's own check (session in transfers.phien) that concluded giong_binh_thuong, or
# giong_chieu_lua / chua_du_can_cu; anything else (no check found, e.g. after a staff reset deleted the reports).
SKIP, TO_FAMILIAR, AFTER_NORMAL, AFTER_WARNING, OTHER = "bo_qua", "quen", "sau_binh_thuong", "sau_canh_bao", "khac"
# The hand-made demo accounts (core.lookup.SEED_ACCOUNTS) on the page's "Tài khoản thử" list, before the world's
# examples (demo_world.json "vi_du").
HAND_MADE = [
    {"so_tk": "000123450007", "mo_ta": "đang bị nghi ngờ lừa đảo: cảnh báo vàng, luôn hỏi"},
    {"so_tk": "000123450010", "mo_ta": "nhân viên đã xác nhận lừa đảo: cảnh báo đỏ, luôn hỏi"},
]


def read_world(path: Path = WORLD_FILE) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load(db: DB, world: dict[str, Any], now: float | None = None) -> list[str]:
    """Write the world into an emptied database (the seed calls it when no world transfer is there): accounts with
    their opening date, staff-confirmed red labels, transfers, reports, the logins' own accounts. The end of the
    world's last day is `now`. Returns the accounts with a report that ended giong_chieu_lua, for the seed to apply the
    app's label rules to."""
    now = time.time() if now is None else now
    end = float(world["ngay_cuoi"])

    def at(t: float) -> float:
        return now + (float(t) - end) * DAY

    red = {k: t for k, t in world["do"]}
    with db.transaction():  # joins the reset's transaction when app/seed.py calls it
        c = db.conn
        c.executemany(
            "INSERT OR IGNORE INTO account_labels (so_tk, ngan_hang, chu_tk, loai, nhan, dat_boi, cap_nhat, mo_luc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(a["so_tk"], a["ngan_hang"], a["chu_tk"], a["loai"], "da_xac_nhan" if a["so_tk"] in red else "moi",
              RED_BY if a["so_tk"] in red else "the_gioi", at(red.get(a["so_tk"], a["mo"])), at(a["mo"]))
             for a in world["tai_khoan"]])
        c.executemany("INSERT INTO transfers (tu, den, so_tien, tao_luc, loai) VALUES (?,?,?,?,'the_gioi')",
                      [(tu, den, so_tien, at(t)) for tu, den, so_tien, t in world["giao_dich"]])
        c.executemany(
            "INSERT OR IGNORE INTO reports (session_id, so_tk, muc, kich_ban, nut, sdt, link, noi_dung, tao_luc) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            [(r["session_id"], r["so_tk"], r["muc"], r["kich_ban"], r["nut"], json.dumps(r["sdt"]),
              json.dumps(r["link"]), json.dumps(_content(r), ensure_ascii=False), at(r["t"]))
             for r in world["bao_cao"]])
        c.executemany("INSERT OR REPLACE INTO khach_tk VALUES (?,?)", sorted(world["khach"].items()))
    return sorted({r["so_tk"] for r in world["bao_cao"] if r["muc"] == "giong_chieu_lua"})


def _content(r: dict[str, Any]) -> dict[str, Any]:
    """A world report has no chat: its staff report detail shows its verdict, scenario and distribution only."""
    return {"the_gioi": True, "bang_cau_chuyen": {"bang_chung": [], "khong_chac": [], "chuoi_trich": {}},
            "phan_phoi": r["phan_phoi"], "ket_luan": {"muc": r["muc"], "top": r["kich_ban"]}, "cau_da_hoi": [],
            "hoi_thoai": [], "so_tien": r["so_tien"]}


def own_account(db: DB, khach: str) -> str:
    """The login's own account in the world; without a world, a stand-in id that is no account number."""
    return db.own_account(khach) or f"khach:{khach}"


def familiar(db: DB, so_tk: str, khach: str) -> bool:
    """Whether the customer paid so_tk in the world's history or after their own check that concluded
    giong_binh_thuong. Labels are the caller's (app.main._receiver): yellow, red and light yellow override it."""
    return bool(db.q("SELECT 1 FROM transfers WHERE tu=? AND den=? AND (loai='the_gioi' OR nguon=?) LIMIT 1",
                     (own_account(db, khach), so_tk, AFTER_NORMAL)))


def profile(db: DB, so_tk: str, khach: str | None = None, now: float | None = None) -> dict[str, Any]:
    """Facts about a receiver, with the sentences the pages show (`cau`). khach: the logged-in customer, for "you
    paid it N times" (staff: None)."""
    now = time.time() if now is None else now
    acc = db.account(so_tk)
    f = db.transfer_facts(so_tk, now - 30 * DAY, own_account(db, khach) if khach else None)
    mo = acc.get("mo_luc") if acc else None
    days = None if mo is None else max(0, int((now - mo) // DAY))
    out = {"mo_ngay_truoc": days, "nhan_30_ngay": f["nhan"], "nguoi_gui_30_ngay": f["nguoi_gui"],
           "ban_da_chuyen": f["da_chuyen"] if khach else None}
    if days is None and not f["co_giao_dich"]:
        return {**out, "cau": [NO_HISTORY if acc and (acc.get("chu_tk") or acc.get("ngan_hang")) else UNKNOWN]}
    cau = []
    if days is not None:
        cau.append("Tài khoản mở hôm nay." if days == 0 else f"Tài khoản mở {days} ngày trước.")
    cau.append(f"30 ngày qua nhận tiền {f['nhan']} lần từ {f['nguoi_gui']} người." if f["nhan"]
               else "30 ngày qua chưa nhận tiền lần nào.")
    if f["da_chuyen"]:
        cau.append(f"Bạn đã chuyển cho tài khoản này {f['da_chuyen']} lần.")
    return {**out, "cau": cau}


def examples(world: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The page's "Tài khoản thử" list: the hand-made yellow and red accounts, then one world account per behaviour."""
    return HAND_MADE + list((world or {}).get("vi_du", []))
