"""FastAPI backend: the 7 endpoints of design doc section 8, plus the static web pages.

    uvicorn app.main:app   (or ./run_app.sh)
"""
from __future__ import annotations

import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import infer as I
from core import session as S
from core.lookup import CHAT, WARNING, normalise_account
from core.scenarios import load
from core.schema import FIELDS, set_value
from e7.service import (
    build_staff_clusters,
    evaluate_account_and_promote,
    extract_clues_from_text,
    promote_related_accounts,
    reconcile_auto_yellow_accounts,
)

from .db import DB

app = FastAPI(title="Trợ lý hỏi lại trước khi chuyển tiền")
SCEN, SCEN_ISSUES = load()
db = DB()
WEB = Path(__file__).resolve().parent.parent / "web"


def scen_names() -> dict:
    return {k: v.ten for k, v in SCEN.items()}


class TransferIn(BaseModel):
    so_tk: str
    so_tien: int
    sdt: list[str] = Field(default_factory=list)
    link: list[str] = Field(default_factory=list)


@app.post("/transfer/check")
def transfer_check(body: TransferIn):
    so_tk = normalise_account(body.so_tk)
    if not so_tk:
        raise HTTPException(400, "số tài khoản trống")
    graph_info = evaluate_account_and_promote(db, so_tk, extra_phones=body.sdt, extra_domains=body.link)
    acc = db.account(so_tk) or {"so_tk": so_tk, "ngan_hang": None, "chu_tk": None, "loai": None, "nhan": "moi"}
    return {"so_tk": so_tk, "ngan_hang": acc["ngan_hang"], "chu_tk": acc["chu_tk"], "loai": acc["loai"],
            "nhan": acc["nhan"], "canh_bao": WARNING[acc["nhan"]], "tro_chuyen": CHAT[acc["nhan"]],
            "loi_moi": "Lần đầu chuyển cho người này. Kiểm tra nhanh 30 giây?" if acc["nhan"] == "moi" else None,
            "do_thi": graph_info}


class SessionIn(BaseModel):
    so_tk: str
    so_tien: int
    tin_mo_dau: str | None = None


def _turn_out(sid: str, turn: dict, state: dict) -> dict:
    out = {"session_id": sid, "text": turn["text"], "kind": turn["kind"], "done": state["done"],
           "so_cau_da_hoi": len(state["asked"]), "phan_phoi": turn.get("phan_phoi", {}), "ten_kich_ban": scen_names()}
    if turn["kind"] == "cau_hoi":
        tr = state["trace"][-1]
        out["vi_sao"] = {"truong": turn["truong"], "y_nghia": FIELDS[turn["truong"]].label, "loi_ich": tr["loi_ich"]}
    elif turn["kind"] == "xac_nhan":
        out["vi_sao"] = {"truong": "xac_nhan_so_tai_khoan", "y_nghia": "Ảnh và số đang nhập lệch một ký tự; câu xác "
                         "nhận này không tính vào 3 câu hỏi", "loi_ich": {}}
    else:
        c = state["conclusion"]
        out["ket_luan"] = {k: c[k] for k in ("muc", "top", "ten", "nhom", "top_p", "dau_hieu", "viec_can_kiem_tra",
                                             "can_cu", "thieu")}
    if "doc_anh" in turn:
        out["doc_anh"] = turn["doc_anh"]
    return out


@app.post("/sessions")
def create_session(body: SessionIn):
    so_tk = normalise_account(body.so_tk)
    txt_phones, txt_domains = extract_clues_from_text(body.tin_mo_dau or "", exclude_account=so_tk)
    graph_info = evaluate_account_and_promote(db, so_tk, extra_phones=txt_phones, extra_domains=txt_domains)
    acc = db.account(so_tk) or {"nhan": "moi", "loai": None}
    state = S.new_state(acc["nhan"], acc["loai"], None, body.so_tien)
    state["so_tk"] = so_tk
    if txt_phones:
        state["table"]["chuoi_trich"]["phone"] = sorted(set(state["table"]["chuoi_trich"]["phone"]) | set(txt_phones))
    if txt_domains:
        state["table"]["chuoi_trich"]["link"] = sorted(set(state["table"]["chuoi_trich"]["link"]) | set(txt_domains))
    sid = uuid.uuid4().hex[:12]
    if body.tin_mo_dau:
        db.add_message(sid, "user", body.tin_mo_dau)
    turn = S.start(state, SCEN, body.tin_mo_dau)
    db.add_message(sid, "assistant", turn["text"])
    db.save_session(sid, so_tk, body.so_tien, state)
    out = _turn_out(sid, turn, state)
    if graph_info.get("tu_dong_chuyen_vang"):
        out["canh_bao_do_thi"] = {"nhan": "dang_bi_bao_cao", "canh_bao": "vang", "do_thi": graph_info}
    return out


@app.post("/sessions/{sid}/messages")
async def post_message(sid: str, text: str = Form(""), image: UploadFile | None = File(None)):
    row = db.session(sid)
    if not row:
        raise HTTPException(404, "không có phiên này")
    state = row["state"]
    if state["done"]:
        raise HTTPException(409, "phiên đã kết luận")
    data = await image.read() if image is not None else None
    if not text.strip() and not data:
        raise HTTPException(400, "cần chữ hoặc ảnh")
    if data and len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "ảnh quá 8 MB")

    # 1. Extract clues from plain text BEFORE Bayesian inference so auto-yellow feeds into posterior immediately
    graph_alert = None
    txt_phones, txt_domains = extract_clues_from_text(text, exclude_account=row["so_tk"])
    if txt_phones or txt_domains:
        ct = state["table"]["chuoi_trich"]
        ct["phone"] = sorted(set(ct["phone"]) | set(txt_phones))
        ct["link"] = sorted(set(ct["link"]) | set(txt_domains))
        g_pre = evaluate_account_and_promote(db, row["so_tk"], extra_phones=ct["phone"], extra_domains=ct["link"])
        if g_pre.get("tu_dong_chuyen_vang"):
            reason = "; ".join(g_pre["bang_chung"]) or "đồ thị rủi ro phát hiện liên kết với tài khoản lừa đảo"
            state["table"] = set_value(state["table"], "nhan_tai_khoan", "dang_bi_bao_cao", "do_thi_tu_dong", reason)
            graph_alert = {"nhan": "dang_bi_bao_cao", "canh_bao": "vang", "do_thi": g_pre}

    db.add_message(sid, "user", (text + " [ảnh]" if data else text).strip())
    turn = S.answer(state, SCEN, text, image=data)
    db.add_message(sid, "assistant", turn["text"])

    # 2. If screenshot added new phones/links, run live graph check & sync posterior/conclusion if promoted
    strings = state["table"]["chuoi_trich"]
    if data and (strings["phone"] or strings["link"]) and graph_alert is None:
        g_post = evaluate_account_and_promote(
            db, row["so_tk"], extra_phones=strings["phone"], extra_domains=strings["link"],
        )
        if g_post.get("tu_dong_chuyen_vang"):
            reason = "; ".join(g_post["bang_chung"]) or "đồ thị rủi ro phát hiện liên kết với tài khoản lừa đảo"
            state["table"] = set_value(state["table"], "nhan_tai_khoan", "dang_bi_bao_cao", "do_thi_tu_dong", reason)
            post = I.posterior(state["table"], SCEN)
            turn["phan_phoi"] = {k: round(v, 4) for k, v in sorted(post.items(), key=lambda x: -x[1])[:5]}
            if state["done"] and state.get("conclusion"):
                c_new = I.conclude(state["table"], SCEN, state["asked"])
                state["conclusion"] = {
                    **asdict(c_new),
                    "ten": SCEN[c_new.top].ten,
                    "nhom": SCEN[c_new.top].nhom,
                    "loi": state["conclusion"].get("loi", turn["text"]),
                }
            graph_alert = {"nhan": "dang_bi_bao_cao", "canh_bao": "vang", "do_thi": g_post}

    db.save_session(sid, row["so_tk"], row["so_tien"], state)
    out = _turn_out(sid, turn, state)
    if graph_alert is not None:
        out["canh_bao_do_thi"] = graph_alert
    return out


class DecisionIn(BaseModel):
    nut: Literal["dung_lai", "kiem_tra_them", "van_chuyen"]


@app.post("/sessions/{sid}/decision")
def decision(sid: str, body: DecisionIn):
    row = db.session(sid)
    if not row:
        raise HTTPException(404, "không có phiên này")
    state = row["state"]
    if not state["done"]:
        raise HTTPException(409, "phiên chưa kết luận")
    c = state["conclusion"]
    content = {"bang_cau_chuyen": state["table"], "phan_phoi": c["phan_phoi"], "ket_luan": c,
               "cau_da_hoi": state["asked"], "hoi_thoai": db.messages(sid), "so_tien": row["so_tien"]}
    strings = state["table"]["chuoi_trich"]
    rid = db.add_report(sid, row["so_tk"], c["muc"], c["top"], body.nut, sorted(set(strings["phone"])),
                        sorted(set(strings["link"])), content)
    acc = db.account(row["so_tk"])
    if c["muc"] == "giong_chieu_lua" and (not acc or acc["nhan"] != "da_xac_nhan"):
        db.set_label(row["so_tk"], "dang_bi_bao_cao", "bao_cao_tu_dong")
    promoted = promote_related_accounts(db)
    cur_acc = db.account(row["so_tk"]) or {"nhan": "moi"}
    return {"report_id": rid, "nhan_tai_khoan": cur_acc["nhan"], "do_thi_chuyen_vang": promoted}


@app.get("/staff/clusters")
def clusters():
    """Hub-filtered Louvain clusters with Red-only PPR graph risk scores & masked evidence paths."""
    return build_staff_clusters(db, SCEN)


@app.get("/staff/reports/{rid}")
def report(rid: int):
    r = next((x for x in db.reports() if x["id"] == rid), None)
    if not r:
        raise HTTPException(404, "không có báo cáo này")
    r["tai_khoan"] = db.account(r["so_tk"])
    r["ten_kich_ban"] = scen_names()
    return r


class LabelIn(BaseModel):
    hanh_dong: Literal["duyet", "go"]


@app.post("/staff/accounts/{so_tk}/label")
def set_label(so_tk: str, body: LabelIn):
    so_tk = normalise_account(so_tk)
    promoted = []
    reverted = []
    db.delete_graph_alert(so_tk)
    if body.hanh_dong == "duyet":
        db.set_label(so_tk, "da_xac_nhan", "nhan_vien")
        promoted = promote_related_accounts(db)
    else:  # "không phải lừa đảo": back to an unlabelled receiver (staff-cleared barrier for graph)
        db.set_label(so_tk, "moi", "nhan_vien_go")
        reverted = reconcile_auto_yellow_accounts(db)
    return {
        **(db.account(so_tk) or {"so_tk": so_tk, "nhan": "moi"}),
        "do_thi_chuyen_vang": promoted,
        "do_thi_go_vang": reverted,
    }


@app.get("/")
def index():
    return RedirectResponse("/web/index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")
