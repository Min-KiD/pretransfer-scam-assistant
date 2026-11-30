"""Runtime Graph Classification service bridging `e7/graph_engine.py` into the FastAPI app.

Operational safety & practicality policy:
- Graph risk scoring can AUTOMATICALLY promote an unlabelled / newly created account (`moi`)
  to YELLOW (`dang_bi_bao_cao`, `dat_boi="do_thi_tu_dong"`) so downstream warning & chat open
  immediately for customers — triggered by prior reports, live `/transfer/check` clues,
  plain chat text clues (`extract_clues_from_text`), or screenshot clues.
- Promotion spreads ONLY from staff-confirmed RED accounts (`da_xac_nhan`), filtering out
  well-known Vietnamese public platforms/hotlines (`DEFAULT_PUBLIC_ENTITIES` + subdomains like
  `m.shopee.vn`, `chat.zalo.me`) and hubs above `hub_degree_cap`.
- Auto-promoted yellow accounts are persisted into `graph_alerts` so even 0-report brand-new
  accounts stay visible to staff on `/staff/clusters` and keep full masked evidence for later
  customers.
- Staff-cleared accounts (`nhan == "moi"` with `dat_boi == "nhan_vien_go"`) act as absorbing
  0-barriers: risk never spreads through them and the graph never auto-promotes them back.
- If staff revokes a RED account (`go`), any collateral `do_thi_tu_dong` account that no longer
  connects to any remaining RED account is automatically reverted to `moi` (`do_thi_go_tu_dong`).
- Known familiar accounts (`quen`) are never touched.
- Promoting an account to RED (`da_xac_nhan`) ALWAYS requires explicit human staff review.
"""
from __future__ import annotations

import re
import time
from typing import Any

from core.lookup import normalise_account
from e7.graph_engine import (
    GraphRiskConfig,
    build_bipartite_graph,
    extract_louvain_communities,
    normalise_domain,
    normalise_phone,
    score_account_graph,
)

# Common Vietnamese public platforms & customer hotlines (subdomain-matched in graph_engine)
DEFAULT_PUBLIC_ENTITIES: tuple[tuple[str, str], ...] = (
    ("domain", "shopee.vn"),
    ("domain", "shp.ee"),
    ("domain", "facebook.com"),
    ("domain", "fb.com"),
    ("domain", "zalo.me"),
    ("domain", "zalo.vn"),
    ("domain", "tiki.vn"),
    ("domain", "lazada.vn"),
    ("domain", "sendo.vn"),
    ("domain", "tiktok.com"),
    ("domain", "chotot.com"),
    ("domain", "ghn.vn"),
    ("domain", "viettelpost.vn"),
    ("domain", "vnpost.vn"),
    ("domain", "jtexpress.vn"),
    ("domain", "grab.com"),
    ("domain", "momo.vn"),
    ("domain", "zalopay.vn"),
    ("domain", "vnpay.vn"),
    ("phone", "19001221"),
    ("phone", "1900636677"),
    ("phone", "19008095"),
    ("phone", "19001088"),
    ("phone", "1900545413"),
    ("phone", "1800588822"),
    ("phone", "1900545415"),
    ("phone", "19006035"),
    ("phone", "19002345"),
    ("phone", "18006789"),
)

# Calibrated to the E7_ver2 `flow_ppr_balanced` operating point (tau ~ 0.20, hub_cap=45, rarity_power=2.0)
DEFAULT_GRAPH_CONFIG = GraphRiskConfig(
    hub_degree_cap=45,
    rarity_power=2.0,
    ppr_alpha=0.70,
    max_hops=3,
    abstain_min_support=0.05,
    flag_threshold=0.20,
    time_decay_per_day=0.015,
)

# Strict Vietnamese phone & URL/domain extractors for plain chat messages (avoids matching VND amounts or STK)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:(?:\+?84|0)(?:[35789](?:[\s.\-]?\d){8}|2\d(?:[\s.\-]?\d){8})|1[89]00(?:[\s.\-]?\d){4,6})(?!\d)"
)
_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'(),;]+|"
    r"(?<![@\w.-])[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9-]{1,63})*"
    r"\.(?:vn|com|net|org|site|xyz|vip|top|cc|me|io|info|shop|online|app|pro|club|click|link|store|co|biz|gov|ee)(?:/[^\s<>\"'(),;]*)?",
    re.IGNORECASE,
)


def extract_clues_from_text(text: str, *, exclude_account: str = "") -> tuple[list[str], list[str]]:
    """Extract normalised Vietnamese phone numbers and link domains from plain user text."""
    if not text or not text.strip():
        return [], []
    excl = normalise_account(exclude_account) if exclude_account else ""
    phones = sorted({
        p for m in _PHONE_RE.findall(text)
        if (p := normalise_phone(m)) and p != excl
    })
    domains = sorted({
        d for m in _URL_RE.findall(text)
        if (d := normalise_domain(m.rstrip(".,;:!?)]}")))
    })
    return phones, domains


def _extract_seeds(accounts: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Extract staff-confirmed RED seeds and staff-cleared (`nhan_vien_go`) barrier accounts."""
    confirmed_red = {
        normalise_account(str(a["so_tk"]))
        for a in accounts
        if a.get("nhan") == "da_xac_nhan"
    }
    verified_normal = {
        normalise_account(str(a["so_tk"]))
        for a in accounts
        if a.get("nhan") == "moi" and a.get("dat_boi") == "nhan_vien_go"
    } - confirmed_red
    return confirmed_red, verified_normal


def _can_auto_promote_yellow(acc: dict[str, Any] | None) -> bool:
    """Only brand-new accounts or unreviewed `moi` accounts can be auto-promoted to yellow."""
    if acc is None:
        return True
    if acc.get("nhan") != "moi":
        return False
    if acc.get("dat_boi") == "nhan_vien_go":
        return False
    return True


def _live_ref_ts(reports: list[dict[str, Any]]) -> float:
    """Use wall-clock time when reports carry Unix epoch timestamps (> 1e8), else latest report ts."""
    max_ts = max((float(r.get("tao_luc", 0.0)) for r in reports), default=0.0)
    if max_ts == 0.0 or max_ts > 1e8:
        return max(time.time(), max_ts)
    return max_ts


def _graph_payload(entry: dict[str, Any], *, promoted: bool, filtered_hubs: list[dict[str, Any]]) -> dict[str, Any]:
    paths = entry.get("evidence_paths", [])
    return {
        "tu_dong_chuyen_vang": promoted,
        "diem": entry.get("score", 0.0),
        "trang_thai": entry.get("status", "chua_du_can_cu"),
        "ly_do_tu_choi": entry.get("abstain_reason"),
        "bang_chung": [p["summary"] for p in paths],
        "chi_tiet_bang_chung": paths,
        "so_hub_da_loc": len(filtered_hubs),
    }


def _saved_alert_payload(alert: dict[str, Any]) -> dict[str, Any]:
    return {
        "tu_dong_chuyen_vang": False,
        "tu_do_thi_truoc_do": True,
        "diem": round(float(alert.get("diem", 0.0)), 5),
        "trang_thai": "can_nhan_vien_xem",
        "ly_do_tu_choi": None,
        "bang_chung": list(alert.get("bang_chung") or []),
        "chi_tiet_bang_chung": [],
        "so_hub_da_loc": 0,
    }


def evaluate_account_and_promote(
    db: Any,
    so_tk: str,
    *,
    extra_phones: list[str] | tuple[str, ...] = (),
    extra_domains: list[str] | tuple[str, ...] = (),
    config: GraphRiskConfig = DEFAULT_GRAPH_CONFIG,
    public_entities: Any = DEFAULT_PUBLIC_ENTITIES,
) -> dict[str, Any]:
    """Run hub-safe Red-only PPR for `so_tk` (including optional live clues) and auto-promote `moi` -> `vang`.

    - Never promotes any account to RED (`da_xac_nhan`).
    - Never overrides `quen` or staff-cleared `nhan_vien_go`.
    - For already-yellow accounts, returns live or saved graph evidence so customers & UI always see why.
    """
    norm_tk = normalise_account(so_tk)
    if not norm_tk:
        return {"tu_dong_chuyen_vang": False, "diem": 0.0, "trang_thai": "chua_du_can_cu", "bang_chung": []}

    acc = db.account(norm_tk)
    accounts = db.accounts()
    reports = db.reports()
    confirmed_red, verified_normal = _extract_seeds(accounts)

    if acc is not None and (
        acc.get("nhan") in ("da_xac_nhan", "quen")
        or (acc.get("nhan") == "moi" and acc.get("dat_boi") == "nhan_vien_go")
    ):
        return {
            "tu_dong_chuyen_vang": False,
            "diem": 1.0 if norm_tk in confirmed_red else 0.0,
            "trang_thai": "confirmed_seed" if norm_tk in confirmed_red else "verified_normal_seed",
            "bang_chung": [],
        }

    saved_alert = db.graph_alert(norm_tk) if hasattr(db, "graph_alert") else None
    if not confirmed_red:
        if acc is not None and acc.get("nhan") == "dang_bi_bao_cao" and saved_alert:
            return _saved_alert_payload(saved_alert)
        return {"tu_dong_chuyen_vang": False, "diem": 0.0, "trang_thai": "chua_du_can_cu", "bang_chung": []}

    # Include transient live clues (e.g. from newly uploaded screenshot, plain text, or check payload)
    live_phones = sorted({p for raw in extra_phones if (p := normalise_phone(raw))})
    live_domains = sorted({d for raw in extra_domains if (d := normalise_domain(raw))})
    eval_accounts = list(accounts)
    if acc is None:
        eval_accounts.append({"so_tk": norm_tk, "loai": None, "nhan": "moi"})

    eval_reports = list(reports)
    ref_ts = _live_ref_ts(reports)
    if live_phones or live_domains:
        eval_reports.append({
            "id": 0,
            "so_tk": norm_tk,
            "tao_luc": ref_ts,
            "sdt": live_phones,
            "link": live_domains,
            "muc": "chua_du_can_cu",
        })
    elif saved_alert and (saved_alert.get("sdt") or saved_alert.get("link")):
        eval_reports.append({
            "id": 0,
            "so_tk": norm_tk,
            "tao_luc": float(saved_alert.get("tao_luc") or ref_ts),
            "sdt": saved_alert.get("sdt", []),
            "link": saved_alert.get("link", []),
            "muc": "chua_du_can_cu",
        })

    if not eval_reports:
        if acc is not None and acc.get("nhan") == "dang_bi_bao_cao" and saved_alert:
            return _saved_alert_payload(saved_alert)
        return {"tu_dong_chuyen_vang": False, "diem": 0.0, "trang_thai": "chua_du_can_cu", "bang_chung": []}

    res = score_account_graph(
        eval_accounts,
        eval_reports,
        confirmed_scam_ids=confirmed_red,
        verified_normal_ids=verified_normal,
        public_entities=public_entities,
        method="ppr",
        cutoff_ts=ref_ts,
        config=config,
    )
    entry = res.account_scores.get(norm_tk, {"score": 0.0, "status": "chua_du_can_cu", "evidence_paths": []})
    promoted = False
    if entry.get("status") == "can_nhan_vien_xem" and _can_auto_promote_yellow(acc):
        db.set_label(norm_tk, "dang_bi_bao_cao", "do_thi_tu_dong")
        promoted = True
        if hasattr(db, "save_graph_alert"):
            db.save_graph_alert(
                norm_tk,
                float(entry.get("score", 0.0)),
                live_phones,
                live_domains,
                [p["summary"] for p in entry.get("evidence_paths", [])],
            )
    elif acc is not None and acc.get("nhan") == "dang_bi_bao_cao":
        if entry.get("status") != "can_nhan_vien_xem" and saved_alert:
            return _saved_alert_payload(saved_alert)
        if entry.get("status") == "can_nhan_vien_xem" and hasattr(db, "save_graph_alert") and (live_phones or live_domains):
            prev_ph = saved_alert.get("sdt", []) if saved_alert else []
            prev_dm = saved_alert.get("link", []) if saved_alert else []
            db.save_graph_alert(
                norm_tk,
                float(entry.get("score", 0.0)),
                sorted(set(prev_ph) | set(live_phones)),
                sorted(set(prev_dm) | set(live_domains)),
                [p["summary"] for p in entry.get("evidence_paths", [])],
            )
    payload = _graph_payload(entry, promoted=promoted, filtered_hubs=res.filtered_hubs)
    if acc is not None and acc.get("dat_boi") == "do_thi_tu_dong" and not promoted:
        payload["tu_do_thi_truoc_do"] = True
    return payload


def promote_related_accounts(
    db: Any,
    *,
    config: GraphRiskConfig = DEFAULT_GRAPH_CONFIG,
    public_entities: Any = DEFAULT_PUBLIC_ENTITIES,
) -> list[dict[str, Any]]:
    """Re-score the live graph and auto-promote any newly risky `moi` accounts to YELLOW (`dang_bi_bao_cao`).

    Called after a new report is persisted or after staff approves an account as RED (`da_xac_nhan`).
    """
    accounts = db.accounts()
    reports = db.reports()
    confirmed_red, verified_normal = _extract_seeds(accounts)
    if not confirmed_red or not reports:
        return []

    acc_by_id = {normalise_account(str(a["so_tk"])): a for a in accounts}
    ref_ts = _live_ref_ts(reports)
    res = score_account_graph(
        accounts,
        reports,
        confirmed_scam_ids=confirmed_red,
        verified_normal_ids=verified_normal,
        public_entities=public_entities,
        method="ppr",
        cutoff_ts=ref_ts,
        config=config,
    )

    promoted: list[dict[str, Any]] = []
    for sid, entry in res.account_scores.items():
        if entry.get("status") != "can_nhan_vien_xem":
            continue
        if _can_auto_promote_yellow(acc_by_id.get(sid)):
            db.set_label(sid, "dang_bi_bao_cao", "do_thi_tu_dong")
            summaries = [p["summary"] for p in entry.get("evidence_paths", [])]
            if hasattr(db, "save_graph_alert"):
                db.save_graph_alert(sid, float(entry["score"]), [], [], summaries)
            promoted.append({
                "so_tk": sid,
                "diem": entry["score"],
                "bang_chung": summaries,
            })
    return promoted


def reconcile_auto_yellow_accounts(
    db: Any,
    *,
    config: GraphRiskConfig = DEFAULT_GRAPH_CONFIG,
    public_entities: Any = DEFAULT_PUBLIC_ENTITIES,
) -> list[str]:
    """Revert collateral `do_thi_tu_dong` yellow accounts back to `moi` if their RED seed(s) were revoked.

    Never touches accounts flagged by chat (`bao_cao_tu_dong`) or staff (`da_xac_nhan`, `nhan_vien_go`).
    """
    accounts = db.accounts()
    auto_yellows = [
        a for a in accounts
        if a.get("nhan") == "dang_bi_bao_cao" and a.get("dat_boi") == "do_thi_tu_dong"
    ]
    if not auto_yellows:
        return []

    reports = db.reports()
    confirmed_red, verified_normal = _extract_seeds(accounts)
    scam_reported = {
        normalise_account(str(r["so_tk"]))
        for r in reports
        if r.get("muc") == "giong_chieu_lua"
    }

    eval_reports = list(reports)
    alerts = db.graph_alerts() if hasattr(db, "graph_alerts") else []
    alert_by_tk = {normalise_account(str(al["so_tk"])): al for al in alerts}
    ref_ts = _live_ref_ts(reports)
    syn_id = 0
    for al in alerts:
        if al.get("sdt") or al.get("link"):
            syn_id -= 1
            eval_reports.append({
                "id": syn_id,
                "so_tk": normalise_account(str(al["so_tk"])),
                "tao_luc": float(al.get("tao_luc") or ref_ts),
                "sdt": al.get("sdt", []),
                "link": al.get("link", []),
                "muc": "chua_du_can_cu",
            })

    still_flagged: set[str] = set()
    if confirmed_red and eval_reports:
        res = score_account_graph(
            accounts,
            eval_reports,
            confirmed_scam_ids=confirmed_red,
            verified_normal_ids=verified_normal,
            public_entities=public_entities,
            method="ppr",
            cutoff_ts=ref_ts,
            config=config,
        )
        still_flagged = {
            sid for sid, entry in res.account_scores.items()
            if entry.get("status") == "can_nhan_vien_xem"
        }

    reverted: list[str] = []
    for a in auto_yellows:
        sid = normalise_account(str(a["so_tk"]))
        if sid in still_flagged or sid in scam_reported:
            continue
        db.set_label(sid, "moi", "do_thi_go_tu_dong")
        if hasattr(db, "delete_graph_alert") and sid in alert_by_tk:
            db.delete_graph_alert(sid)
        reverted.append(sid)
    return reverted


def build_staff_clusters(
    db: Any,
    scen_map: dict[str, Any],
    *,
    config: GraphRiskConfig = DEFAULT_GRAPH_CONFIG,
    public_entities: Any = DEFAULT_PUBLIC_ENTITIES,
) -> dict[str, Any]:
    """Build hub-filtered Louvain clusters + Red-only PPR risk scores for `/staff/clusters`.

    Also surfaces 0-report brand-new accounts auto-flagged yellow by the graph (`cho_duyet_tu_do_thi`)
    so human staff can always review and decide whether to approve RED (`duyet`) or clear (`go`).
    """
    accounts = db.accounts()
    acc_by_id = {normalise_account(str(a["so_tk"])): a for a in accounts}
    reps = db.reports()
    alerts = db.graph_alerts() if hasattr(db, "graph_alerts") else []

    reported_accs = {normalise_account(str(r["so_tk"])) for r in reps}
    # Accounts auto-flagged yellow by graph that do NOT yet have any completed report in `reports`
    pending_graph_only: list[dict[str, Any]] = []
    seen_alert_tks: set[str] = set()
    for al in alerts:
        sid = normalise_account(str(al["so_tk"]))
        meta = acc_by_id.get(sid)
        if not meta or meta.get("nhan") != "dang_bi_bao_cao" or sid in reported_accs:
            continue
        seen_alert_tks.add(sid)
        pending_graph_only.append({
            "so_tk": sid,
            "nhan": meta["nhan"],
            "dat_boi": meta.get("dat_boi"),
            "chu_tk": meta.get("chu_tk"),
            "diem_do_thi": round(float(al.get("diem", 0.0)), 4),
            "sdt": al.get("sdt", []),
            "link": al.get("link", []),
            "bang_chung_do_thi": al.get("bang_chung", []),
            "tao_luc": al.get("tao_luc"),
        })
    for sid, meta in acc_by_id.items():
        if meta.get("nhan") == "dang_bi_bao_cao" and meta.get("dat_boi") == "do_thi_tu_dong":
            if sid not in reported_accs and sid not in seen_alert_tks:
                pending_graph_only.append({
                    "so_tk": sid,
                    "nhan": meta["nhan"],
                    "dat_boi": meta.get("dat_boi"),
                    "chu_tk": meta.get("chu_tk"),
                    "diem_do_thi": 0.0,
                    "sdt": [],
                    "link": [],
                    "bang_chung_do_thi": [],
                    "tao_luc": meta.get("cap_nhat"),
                })

    if not reps:
        return {
            "cum": [],
            "co_the_la_chieu_moi": [],
            "cho_duyet_tu_do_thi": pending_graph_only,
            "hub_da_loc": [],
        }

    confirmed_red, verified_normal = _extract_seeds(accounts)
    ref_ts = _live_ref_ts(reps)
    graph = build_bipartite_graph(
        accounts, reps, cutoff_ts=ref_ts, config=config, public_entities=public_entities,
    )
    risk = score_account_graph(
        accounts,
        reps,
        confirmed_scam_ids=confirmed_red,
        verified_normal_ids=verified_normal,
        public_entities=public_entities,
        method="ppr",
        cutoff_ts=ref_ts,
        config=config,
        prebuilt_graph=graph,
    )
    louv_clusters = extract_louvain_communities(graph, resolution=1.75, seed=42)

    out: list[dict[str, Any]] = []
    for cl in louv_clusters:
        rs = cl["reports"]
        accs = cl["accounts"]
        acc_rows = []
        max_sc = 0.0
        for a in accs:
            meta = acc_by_id.get(a) or {"nhan": "moi", "chu_tk": None, "dat_boi": None}
            sc_info = risk.account_scores.get(a, {})
            sc_val = float(sc_info.get("score", 0.0))
            if meta["nhan"] != "da_xac_nhan":
                max_sc = max(max_sc, sc_val)
            acc_rows.append({
                "so_tk": a,
                "nhan": meta["nhan"],
                "dat_boi": meta.get("dat_boi"),
                "chu_tk": meta.get("chu_tk"),
                "diem_do_thi": round(sc_val, 4),
                "bang_chung_do_thi": [p["summary"] for p in sc_info.get("evidence_paths", [])],
            })
        out.append({
            "tai_khoan": acc_rows,
            "sdt": cl["phones"],
            "link": cl["domains"],
            "bao_cao": [
                {
                    "id": r["id"],
                    "muc": r["muc"],
                    "kich_ban": scen_map[r["kich_ban"]].ten if r["kich_ban"] in scen_map else r["kich_ban"],
                    "nut": r["nut"],
                    "tao_luc": r["tao_luc"],
                }
                for r in rs
            ],
            "so_bao_cao": len(rs),
            "giong_chieu_lua": sum(r["muc"] == "giong_chieu_lua" for r in rs),
            "diem_do_thi": round(max_sc, 4),
            "hub_da_loc": cl["hubs_filtered_out"],
        })

    out.sort(key=lambda g: (-g["diem_do_thi"], -g["giong_chieu_lua"], -g["so_bao_cao"]))
    new_tricks = [
        {"id": r["id"], "so_tk": r["so_tk"], "tao_luc": r["tao_luc"]}
        for r in reps
        if r["muc"] == "chua_du_can_cu"
    ]
    visible_clusters = [
        g for g in out
        if g["giong_chieu_lua"]
        or g["diem_do_thi"] >= config.flag_threshold
        or not all(b["muc"] == "chua_du_can_cu" for b in g["bao_cao"])
    ]
    return {
        "cum": visible_clusters,
        "co_the_la_chieu_moi": new_tricks,
        "cho_duyet_tu_do_thi": pending_graph_only,
        "hub_da_loc": risk.filtered_hubs,
    }
