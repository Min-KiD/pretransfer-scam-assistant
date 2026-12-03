"""The upgraded multi-relation account graph inside the app:
- 4 edge types: shared rare phones, link domains, secondary/backup accounts (`tk_phu`), and directed money transfers.
- 2-layer engine: multi-relation absorbing-seed PPR + Dijkstra evidence + weighted multi-layer Louvain (`e7/multigraph.py`),
  combined by ONE trained `HistGradientBoostingClassifier` GBDT scorer (`e7/scorer.py`) over 8 graph + 4 report features.
- Execution (`e7/worker.py`): a customer's check scores one live row in RAM; every change (report, transfer, label)
  loads the whole graph again from the database, so a score does not depend on the path that computed it; a
  background worker and a timer refresh the Louvain clusters.

Safety rules preserved:
- Only staff make an account red (`da_xac_nhan`). The graph alone raises an account at most to yellow (`do_thi_tu_dong`).
- A session warning writes no label and no report (`session_warning_holds`: a link to a confirmed account in this
  session and the trained score at the stored session threshold).
- Persistent graph yellow requires saved reports from at least 2 distinct customers (`ONE_STEP.min_sessions`) and
  either the one-step rule (`one_step.qualifies`) or a backup-account edge straight to a confirmed account (either
  account named the other in a saved report) with `ppr_backup >= 0.18` and the trained score over the promote
  threshold. Money flow (transfers, shared receivers) never promotes an account.
  `quen` and staff-cleared (`nhan_vien_go`) accounts are never touched.
- Known abuses of the one-step path (pinned by `tests/test_m4.py::test_persistent_yellow_needs_saved_reports_of_two_
  customers` and `tests/test_one_step.py::test_dilution_by_saved_reports_of_one_login`; no rule was changed): two logins
  can turn an honest account yellow by typing a confirmed account's phone number into checks about it, and one login
  can lower a scam-linked account's one-step score by saving reports that carry widely shared numbers. Reports are
  trusted per login; a yellow never becomes red without staff. Whether the trained score resists the second abuse
  was not tested.
- Customers only ever receive booleans and fixed Vietnamese sentences; scores, clues, model attributions and evidence
  paths go to staff only.
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterable

from core.lookup import normalise_account
from e7.graph_engine import (
    GraphRiskConfig,
    mask_entity,
    normalise_domain,
    normalise_phone,
)
from e7.multigraph import (
    extract_backup_accounts_from_text,
    normalise_backup_accounts,
)
from e7.one_step import (
    ClueIndex,
    OneStepRule,
    PublicFilter,
    build_clue_index,
    persistent_score,
    qualifies,
)
from e7.worker import GraphRuntime, get_runtime, reset_runtime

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
PUBLIC = PublicFilter(DEFAULT_PUBLIC_ENTITIES)

ONE_STEP = OneStepRule(threshold=0.1667, min_sessions=2, hub_cap=45, rarity_power=2.0, decay_per_day=0.015)

STAFF_GRAPH_CONFIG = GraphRiskConfig(
    hub_degree_cap=45,
    rarity_power=2.0,
    ppr_alpha=0.70,
    max_hops=3,
    abstain_min_support=0.05,
    flag_threshold=0.20,
    time_decay_per_day=0.015,
)

# Customer-facing fixed sentences (never include internal words, clues, scores, or other account numbers)
GRAPH_WARNING = ("Tài khoản này có dấu hiệu liên quan tới một tài khoản đã bị xác nhận lừa đảo. "
                 "Bạn nên kiểm tra kỹ trước khi chuyển.")
SESSION_GRAPH_WARNING = ("Thông tin liên hệ hoặc tài khoản phụ trong câu chuyện của bạn từng xuất hiện liên quan tới "
                         "một tài khoản đã bị xác nhận lừa đảo. Bạn nên kiểm tra kỹ trước khi chuyển.")

RED, YELLOW, BY_GRAPH, CLEARED_BY = "da_xac_nhan", "dang_bi_bao_cao", "do_thi_tu_dong", "nhan_vien_go"
DAY = 86400.0
REPORT_CUSTOMERS = 2
BY_REPORTS = "bao_cao_tu_dong"


def _reporter(r: dict[str, Any]) -> str:
    return f"khach:{r['khach']}" if r.get("khach") else f"phien:{r.get('session_id') or r.get('id')}"


def _cleared_at(acc: dict[str, Any] | None) -> float:
    return float(acc["cap_nhat"]) if acc and acc.get("dat_boi") == CLEARED_BY else 0.0


def _scam_reporters(rows: list[dict[str, Any]], so_tk: str, since: float = 0.0) -> set[str]:
    """Customers whose session about so_tk ended giong_chieu_lua after `since` (the last staff clear)."""
    return {_reporter(r) for r in rows
            if r["so_tk"] == so_tk and r["muc"] == "giong_chieu_lua" and float(r["tao_luc"] or 0.0) > since}


def _all_reporters(rows: list[dict[str, Any]], so_tk: str, since: float = 0.0) -> set[str]:
    """Distinct customers who have any saved report about so_tk after `since`."""
    return {_reporter(r) for r in rows if r["so_tk"] == so_tk and float(r["tao_luc"] or 0.0) > since}


def _publicly_flagged(acc: dict[str, Any] | None) -> bool:
    """Red, or yellow of any kind (reports, graph, demo data): light yellow has nothing to add."""
    return bool(acc) and acc["nhan"] in (RED, YELLOW)


def apply_report_label(db: Any, so_tk: str) -> bool:
    """After a saved report: yellow for everyone once giong_chieu_lua reports about so_tk come from REPORT_CUSTOMERS
    different customers."""
    acc = db.account(so_tk)
    if acc and (acc["nhan"] == RED or acc.get("dat_boi") == CLEARED_BY or (acc["nhan"] == YELLOW
                                                                         and not is_graph_yellow(acc))):
        return False
    if len(_scam_reporters(db.report_clues(), so_tk)) < REPORT_CUSTOMERS:
        return False
    db.set_label(so_tk, YELLOW, BY_REPORTS)
    return True


def light_yellow_reporters(db: Any, so_tk: str) -> set[str]:
    """Customers for whom so_tk is light yellow."""
    acc = db.account(so_tk)
    if _publicly_flagged(acc):
        return set()
    return _scam_reporters(db.report_clues(), so_tk, _cleared_at(acc))


def is_light_yellow_for(db: Any, so_tk: str, khach: str | None) -> bool:
    return bool(khach) and f"khach:{khach}" in light_yellow_reporters(db, normalise_account(so_tk))


def light_yellow_pending(db: Any) -> list[dict[str, Any]]:
    rows = db.report_clues()
    acc_by_id = {a["so_tk"]: a for a in db.accounts()}
    out = []
    for so_tk in sorted({r["so_tk"] for r in rows if r["muc"] == "giong_chieu_lua"}):
        acc = acc_by_id.get(so_tk)
        if _publicly_flagged(acc):
            continue
        who = _scam_reporters(rows, so_tk, _cleared_at(acc))
        if not who:
            continue
        if acc and acc.get("dat_boi") == CLEARED_BY:
            ly_do = (f"Nhân viên đã gỡ; sau đó {len(who)} khách có phiên kết luận \"giống chiêu lừa\". "
                     "Không tự gắn vàng lại.")
        else:
            ly_do = (f"{len(who)} khách có phiên kết luận \"giống chiêu lừa\"; khách đó được nhắc lại, chưa gắn vàng "
                     f"cho mọi người (cần {REPORT_CUSTOMERS} khách khác nhau).")
        out.append({"so_tk": so_tk, "chu_tk": (acc or {}).get("chu_tk"), "nhan": (acc or {}).get("nhan", "moi"),
                    "dat_boi": (acc or {}).get("dat_boi"), "so_khach": len(who),
                    "khach": sorted(w.removeprefix("khach:") for w in who if w.startswith("khach:")), "ly_do": ly_do})
    return out


# Vietnamese phone numbers and link domains in plain chat text (not money amounts, not account numbers)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:(?:\+?84|0)(?:[35789](?:[\s.\-]?\d){8}|2\d(?:[\s.\-]?\d){8})|1[89]00(?:[\s.\-]?\d){4,6})(?!\d)"
)
_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'(),;]+|"
    r"(?<![@\w.-])[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9-]{1,63})*"
    r"\.(?:vn|com|net|org|site|xyz|vip|top|cc|me|io|info|shop|online|app|pro|club|click|link|store|co|biz|gov|ee)"
    r"(?![a-zA-Z0-9-])(?:/[^\s<>\"'(),;]*)?",
    re.IGNORECASE,
)
_WORD_TLDS = (".co", ".me")


def extract_clues_from_text(text: str, *, exclude_account: str = "") -> tuple[list[str], list[str]]:
    """Normalised Vietnamese phone numbers and link domains in plain user text."""
    if not text or not text.strip():
        return [], []
    excl = normalise_account(exclude_account) if exclude_account else ""
    phones = sorted({p for m in _PHONE_RE.findall(text) if (p := normalise_phone(m)) and p != excl})
    domains = set()
    for m in _URL_RE.findall(text):
        m = m.rstrip(".,;:!?)]}")
        bare = not re.match(r"(?i)(?:https?://|www\.)", m) and "/" not in m
        if bare and m.lower().endswith(_WORD_TLDS):
            continue
        if d := normalise_domain(m):
            domains.add(d)
    return phones, sorted(domains)


def extract_backup_accounts(
    text: str,
    *,
    exclude_account: str = "",
    exclude_phones: Iterable[str] = (),
    exclude_accounts: Iterable[str] = (),
) -> list[str]:
    """Secondary/backup bank accounts referenced in plain chat text."""
    return extract_backup_accounts_from_text(text, exclude_account=exclude_account, exclude_phones=exclude_phones,
                                             exclude_accounts=exclude_accounts)


# ------------------------------------------------------------------ GraphRuntime lifecycle helpers
def runtime(db: Any) -> GraphRuntime:
    return get_runtime(db, PUBLIC)


def start_graph_runtime(db: Any) -> GraphRuntime:
    rt = runtime(db)
    rt.start()
    return rt


def stop_graph_runtime(db: Any) -> None:
    runtime(db).stop()


def flush_graph_runtime(db: Any, timeout: float = 5.0) -> None:
    runtime(db).flush(timeout=timeout)


def rebuild_graph_runtime(db: Any) -> GraphRuntime:
    return reset_runtime(db, PUBLIC)


def on_transfer_recorded(db: Any, src: str, dst: str, amount: int | float, ts: float | None = None) -> None:
    """Push newly recorded transfer to the sequential background worker (non-blocking)."""
    runtime(db).enqueue_transfer(src, dst, amount, ts)


def precomputed_account_risk(db: Any, so_tk: str) -> dict[str, Any] | None:
    """Hot-path read of precomputed node score (from RAM / graph_node_scores)."""
    return runtime(db).precomputed_node_score(so_tk)


# ------------------------------------------------------------------ core warning, promotion, recall & staff view
def _index(db: Any) -> ClueIndex:
    return build_clue_index(db.report_clues(), PUBLIC, day_seconds=DAY)


def _red(accounts: list[dict[str, Any]]) -> set[str]:
    return {a["so_tk"] for a in accounts if a["nhan"] == RED}


def _promotable(acc: dict[str, Any] | None) -> bool:
    return acc is None or (acc["nhan"] == "moi" and acc.get("dat_boi") != CLEARED_BY)


def is_graph_yellow(acc: dict[str, Any] | None) -> bool:
    return bool(acc) and acc["nhan"] == YELLOW and acc.get("dat_boi") == BY_GRAPH


def session_warning(
    db: Any,
    so_tk: str,
    phones: list[str],
    domains: list[str],
    backup_accounts: Iterable[str] = (),
) -> bool:
    """Warning for this session only: one live row scored in RAM; writes no label and no report. If the database changed
    since the graph was last loaded, the graph is first loaded again (`GraphRuntime.ensure_synced`), which rewrites the
    stored edges and node scores.

    Fires by `session_warning_holds`: a phone, link or backup account of this session is linked straight to a
    confirmed account, or a backup account carries enough propagation from one, and the trained score is at the
    stored session threshold.
    """
    so_tk = normalise_account(so_tk)
    clues = PUBLIC.clues(phones, domains)
    backups = normalise_backup_accounts(backup_accounts, exclude_account=so_tk, exclude_phones=phones)
    if not so_tk or (not clues and not backups):
        return False
    acc = db.account(so_tk)
    if acc and (acc["nhan"] in (RED, "quen") or acc.get("dat_boi") == CLEARED_BY):
        return False

    rt = runtime(db)
    with rt.lock:  # one hold: a rebuild between the scoring and the read of the confirmed set must not hide a warning
        res = rt.hot_score_session(so_tk, phones, domains, backups)
        any_red = bool(rt.graph.red_accounts)
        threshold = rt.scorer.session_warn_threshold
    return session_warning_holds(
        direct_red=bool(res.direct_red_clues or res.direct_red_backups),
        has_backups=bool(backups),
        ppr_backup=res.features["ppr_backup"],
        risk=res.risk_score,
        threshold=threshold,
        any_red=any_red,
    )


BACKUP_SESSION_PPR = 0.25  # a backup account that leads into a confirmed-linked account, without a direct link


def session_warning_holds(*, direct_red: bool, has_backups: bool, ppr_backup: float, risk: float, threshold: float,
                          any_red: bool) -> bool:
    """The session rule, as one function the app and `e7/shipped_replay.py` both call. There must be a confirmed
    account at all. Then either a phone, link or backup account of this session is directly linked to a confirmed
    account and the trained score is at the stored session threshold, or a backup account of the session carries
    at least BACKUP_SESSION_PPR of propagation from a confirmed account and the score is at the threshold."""
    if not any_red:
        return False
    if direct_red:
        return risk >= threshold
    return has_backups and ppr_backup >= BACKUP_SESSION_PPR and risk >= threshold


def _evidence_for_alert(
    idx: ClueIndex,
    so_tk: str,
    shared: list[dict[str, Any]],
    node_entry: dict[str, Any] | None,
) -> list[str]:
    """Staff-only evidence lines combining Dijkstra multi-relation paths, clue shares, and GBDT attribution."""
    out: list[str] = []
    if node_entry and node_entry.get("evidence"):
        out.extend(node_entry["evidence"])
    for s in shared:
        n = len(idx.sessions.get(so_tk, {}).get((s["loai"], s["gia_tri"]), ()))
        what = "SĐT" if s["loai"] == "phone" else "Link"
        line = (f"{what} {mask_entity(s['loai'], s['gia_tri'])}: dùng chung với TK đã xác nhận "
                f"{', '.join(s['tk_do'])} ({s['so_tk_dung_chung']} TK dùng chung; {n} khách báo cáo về TK này)")
        if line not in out:
            out.append(line)
    if node_entry and node_entry.get("contributions"):
        c = node_entry["contributions"]
        parts = []
        if c.get("do_thi_tong"):
            parts.append(f"từ các mối nối +{c['do_thi_tong']:.2f}")
        if c.get("bao_cao_chat"):
            parts.append(f"từ báo cáo của khách +{c['bao_cao_chat']:.2f}")
        for key, lbl in (("tk_phu", "TK phụ"), ("dong_tien", "dòng tiền"), ("sdt", "SĐT"), ("link", "link")):
            if c.get(key):
                parts.append(f"{lbl} +{c[key]:.2f}")
        if parts:
            out.append("Điểm gồm: " + ", ".join(parts))
    return out


def _qualifies_persistent(
    so_tk: str,
    idx: ClueIndex,
    red: set[str],
    now_days: float,
    rows: list[dict[str, Any]],
    acc: dict[str, Any] | None,
    node_entry: dict[str, Any] | None,
    promote_threshold: float,
    backup_adj: dict[str, set[str]],
) -> tuple[bool, float, list[dict[str, Any]]]:
    """Check whether `so_tk` qualifies for persistent graph yellow (`do_thi_tu_dong`).

    Requires saved reports from >= 2 distinct customers and one of two paths: the one-step rule over shared phones
    and links, or a backup account (`tk_phu`) edge to a confirmed account with the trained score over the promote
    threshold. Money flow is never a path.
    """
    score_1step, shared = persistent_score(idx, so_tk, red, now_days, ONE_STEP)
    if qualifies((score_1step, shared), ONE_STEP):
        gbdt_sc = float(node_entry["risk_score"]) if node_entry else score_1step
        return True, round(max(gbdt_sc, score_1step), 4), shared

    # Backup-account path: a backup-account edge straight to a confirmed account (either account named the other in a
    # saved report), 2 distinct customers' saved reports, backup propagation of at least 0.18 and the trained score
    # over the promote threshold. A transfer from a confirmed account is not an edge of this path.
    if node_entry:
        f = node_entry.get("features") or {}
        gbdt_sc = float(node_entry.get("risk_score", 0.0))
        reporters = _all_reporters(rows, so_tk, _cleared_at(acc))
        if (
            len(reporters) >= ONE_STEP.min_sessions
            and any(b in red for b in backup_adj.get(so_tk, ()))
            and float(f.get("ppr_backup", 0.0)) >= 0.18
            and gbdt_sc >= promote_threshold
        ):
            return True, round(gbdt_sc, 4), shared
    return False, 0.0, []


def promote_related_accounts(db: Any, *, seed_accounts: Iterable[str] | None = None) -> list[str]:
    """After a saved report or staff confirmation: load the graph again (when `seed_accounts` is given) and promote
    newly qualifying unlabelled accounts to graph yellow (`do_thi_tu_dong`)."""
    accounts = db.accounts()
    red = _red(accounts)
    rt = runtime(db)
    now = time.time()

    if seed_accounts is not None:
        seeds = [normalise_account(s) for s in seed_accounts if normalise_account(s)]
        if seeds:
            with rt.lock:
                rt.ensure_synced(build_clusters=False)
                updated_nodes = rt._recompute_neighborhood_locked(seeds, now)
                rt._watermark = db.graph_watermark()
            rt.enqueue_clusters_refresh()
            candidates = sorted(updated_nodes.keys())
        else:
            candidates = []
    else:
        with rt.lock:
            rt.ensure_synced(build_clusters=False)
            candidates = sorted(set(rt.graph.report_rows.keys()) | set(rt.graph.node_scores.keys()))

    if not red:
        return []

    acc_by_id = {a["so_tk"]: a for a in accounts}
    rows = db.report_clues()
    idx, now_days = build_clue_index(rows, PUBLIC, day_seconds=DAY), now / DAY
    promoted: list[str] = []

    with rt.lock:  # one snapshot of what the loop reads from the graph; entries are replaced, never edited
        entries = {tk: rt.graph.node_scores.get(tk) for tk in candidates}
        backups = {tk: set(rt.graph.backup_adj.get(tk, ())) for tk in candidates}
        promote_threshold = rt.scorer.promote_threshold
    for so_tk in candidates:
        if so_tk in red or not _promotable(acc_by_id.get(so_tk)):
            continue
        ok, final_score, shared = _qualifies_persistent(
            so_tk, idx, red, now_days, rows, acc_by_id.get(so_tk), entries[so_tk], promote_threshold, backups,
        )
        if ok:
            db.set_label(so_tk, YELLOW, BY_GRAPH)
            with rt.lock:
                rt.graph.set_account_label(so_tk, YELLOW, BY_GRAPH, cap_nhat=now)
            phones = sorted({s["gia_tri"] for s in shared if s["loai"] == "phone"})
            domains = sorted({s["gia_tri"] for s in shared if s["loai"] == "domain"})
            db.save_graph_alert(
                so_tk,
                final_score,
                phones,
                domains,
                _evidence_for_alert(idx, so_tk, shared, entries[so_tk]),
            )
            promoted.append(so_tk)

    if promoted:
        with rt.lock:
            rt._watermark = db.graph_watermark()
        rt.enqueue_clusters_refresh()
    return promoted


def reconcile_auto_yellow_accounts(db: Any, *, seed_accounts: Iterable[str] | None = None) -> list[str]:
    """After staff remove a red label: score the accounts around it again and recall every graph yellow that
    no longer qualifies."""
    accounts = db.accounts()
    autos = [a["so_tk"] for a in accounts if is_graph_yellow(a)]
    rt = runtime(db)
    now = time.time()

    if seed_accounts is not None:
        seeds = [normalise_account(s) for s in seed_accounts if normalise_account(s)]
        if seeds:
            with rt.lock:
                rt.ensure_synced(build_clusters=False)
                rt._recompute_neighborhood_locked(seeds, now)
                rt._watermark = db.graph_watermark()
            rt.enqueue_clusters_refresh()
    else:
        rt.ensure_synced(build_clusters=False)

    if not autos:
        return []

    red = _red(accounts)
    rows = db.report_clues()
    idx, now_days = build_clue_index(rows, PUBLIC, day_seconds=DAY), now / DAY
    acc_by_id = {a["so_tk"]: a for a in accounts}
    recalled: list[str] = []

    with rt.lock:
        entries = {tk: rt.graph.node_scores.get(tk) for tk in autos}
        backups = {tk: set(rt.graph.backup_adj.get(tk, ())) for tk in autos}
        promote_threshold = rt.scorer.promote_threshold
    for so_tk in autos:
        ok, _, _ = (
            _qualifies_persistent(
                so_tk, idx, red, now_days, rows, acc_by_id.get(so_tk), entries[so_tk], promote_threshold, backups,
            )
            if red
            else (False, 0.0, [])
        )
        if ok:
            continue
        db.delete_graph_alert(so_tk)
        if len(_scam_reporters(rows, so_tk, _cleared_at(acc_by_id.get(so_tk)))) >= REPORT_CUSTOMERS:
            db.set_label(so_tk, YELLOW, BY_REPORTS)
            with rt.lock:
                rt.graph.set_account_label(so_tk, YELLOW, BY_REPORTS, cap_nhat=now)
        else:
            db.set_label(so_tk, "moi", "do_thi_go_tu_dong")
            with rt.lock:
                rt.graph.set_account_label(so_tk, "moi", "do_thi_go_tu_dong", cap_nhat=now)
        recalled.append(so_tk)

    if recalled:
        with rt.lock:
            rt._watermark = db.graph_watermark()
        rt.enqueue_clusters_refresh()
    return recalled


def build_staff_clusters(db: Any, scen_map: dict[str, Any], *, config: GraphRiskConfig = STAFF_GRAPH_CONFIG) -> dict:
    """`/staff/clusters`: reads cached multi-layer Louvain clusters & GBDT `graph_node_scores` from GraphRuntime."""
    accounts = db.accounts()
    acc_by_id = {a["so_tk"]: a for a in accounts}
    alerts = {a["so_tk"]: a for a in db.graph_alerts()}

    rt = runtime(db)
    clusters, node_scores, filtered_hubs = rt.get_clusters_snapshot()

    pending = []
    for a in accounts:
        if not is_graph_yellow(a):
            continue
        al = alerts.get(a["so_tk"], {})
        ns = node_scores.get(a["so_tk"], {})
        score_val = float(al.get("diem") or ns.get("risk_score") or 0.0)
        pending.append({
            "so_tk": a["so_tk"],
            "nhan": a["nhan"],
            "dat_boi": a["dat_boi"],
            "chu_tk": a.get("chu_tk"),
            "diem_do_thi": round(score_val, 4),
            "sdt": al.get("sdt", []),
            "link": al.get("link", []),
            "bang_chung_do_thi": al.get("bang_chung") or ns.get("evidence", []),
            "dong_gop_mo_hinh": ns.get("contributions", {}),
            "tao_luc": al.get("tao_luc", a.get("cap_nhat")),
        })
    pending.sort(key=lambda p: -p["diem_do_thi"])

    reps = db.report_clues()
    if not reps and not clusters:
        return {
            "cum": [],
            "co_the_la_chieu_moi": [],
            "cho_duyet_tu_do_thi": pending,
            "cho_duyet_vang_nhat": [],
            "hub_da_loc": filtered_hubs,
            "mo_hinh_do_thi": rt.scorer.model_version,
        }

    out = []
    for cl in clusters:
        acc_rows, max_sc = [], 0.0
        for a in cl["accounts"]:
            meta = acc_by_id.get(a) or {"nhan": "moi", "chu_tk": None, "dat_boi": None}
            ns = node_scores.get(a, {})
            sc = float(ns.get("risk_score", 0.0))
            if meta["nhan"] != RED:
                max_sc = max(max_sc, sc)
            acc_rows.append({
                "so_tk": a,
                "nhan": meta["nhan"],
                "dat_boi": meta.get("dat_boi"),
                "chu_tk": meta.get("chu_tk"),
                "diem_do_thi": round(sc, 4),
                "bang_chung_do_thi": list(ns.get("evidence", [])),
                "dong_gop_mo_hinh": dict(ns.get("contributions", {})),
                "duong_toi_do": list(ns.get("paths", [])),  # structured: the groups page writes the sentence
            })
        rs = cl["reports"]
        out.append({
            "tai_khoan": acc_rows,
            "sdt": cl["phones"],
            "link": cl["domains"],
            "tk_phu": cl.get("backup_accounts", []),
            "dong_tien": cl.get("transfers", []),
            "bao_cao": [
                {
                    "id": r["id"],
                    "muc": r["muc"],
                    "nut": r["nut"],
                    "tao_luc": r["tao_luc"],
                    "kich_ban": scen_map[r["kich_ban"]].ten if r["kich_ban"] in scen_map else r["kich_ban"],
                }
                for r in rs
            ],
            "so_bao_cao": len(rs),
            "giong_chieu_lua": sum(r["muc"] == "giong_chieu_lua" for r in rs),
            "diem_do_thi": round(max_sc, 4),
            "hub_da_loc": cl["hubs_filtered_out"],
        })

    out.sort(key=lambda g: (-g["diem_do_thi"], -g["giong_chieu_lua"], -g["so_bao_cao"]))
    visible = [
        g for g in out
        if g["giong_chieu_lua"]
        or g["diem_do_thi"] >= config.flag_threshold
        or (g["bao_cao"] and not all(b["muc"] == "chua_du_can_cu" for b in g["bao_cao"]))
        or any(a["nhan"] == RED for a in g["tai_khoan"])
    ]
    new = [
        {"id": r["id"], "so_tk": r["so_tk"], "tao_luc": r["tao_luc"]}
        for r in reps
        if r["muc"] == "chua_du_can_cu" and not r.get("san_kho_phan_biet")
    ]
    return {
        "cum": visible,
        "co_the_la_chieu_moi": new,
        "cho_duyet_tu_do_thi": pending,
        "cho_duyet_vang_nhat": light_yellow_pending(db),
        "hub_da_loc": filtered_hubs,
        "mo_hinh_do_thi": rt.scorer.model_version,
    }
