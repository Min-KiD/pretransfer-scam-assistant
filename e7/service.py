"""The account graph inside the app (EXPERIMENTS.md, M4): graph warnings for customers, graph yellows, the staff view.

Rules:
- Only staff make an account red (`da_xac_nhan`: the staff label route in app/main.py; the demo world's red accounts
  are loaded as staff-confirmed). The system alone raises an account at most to yellow (`dang_bi_bao_cao`), and a
  graph yellow carries `dat_boi = "do_thi_tu_dong"` so its wording differs from the yellow of users' reports
  (`bao_cao_tu_dong`).
- Risk comes from red accounts only, one step: a rare, non-public phone number or link domain shared directly with a
  red account (e7/one_step.py). Never through a yellow or unconfirmed account, never from a staff-cleared one.
- Clues of the current session (screenshot strings, chat text) give a warning for this session only: returned in the
  payload, nothing written.
- A graph yellow is written only from saved reports: the clue shared with a red account must be carried by saved
  reports of at least 2 different customers about this account (ONE_STEP.min_sessions; a report without a customer
  counts as its own). Staff-cleared (`nhan_vien_go`) and `quen` accounts are never touched. When staff remove a red
  label, every graph yellow that no longer qualifies is recalled.
- The multi-hop PPR score and the Louvain groups only order and group the staff view.
- The customer gets a boolean and one fixed sentence (SESSION_GRAPH_WARNING for this session's clues, GRAPH_WARNING
  for a graph-yellow receiver); clue values, scores and evidence go to staff only.
  Staff see full account numbers and raw clues (graph alerts' `sdt`/`link`, the groups' phones and links; evidence
  lines mask the clue, not the red account); customers never do (tests/test_m4.py,
  test_customer_json_has_no_other_number_and_no_internal_word).

Trust model: a reporter is a logged-in customer here (`khach`; one customer's reports count once), and would be a
verified wallet user in a real wallet. Nothing goes above yellow without staff: every graph yellow waits in the staff
list (`cho_duyet_tu_do_thi`) and every report behind a report yellow is in the staff report queue. So two logins can
make an honest account yellow by typing a red account's phone number into sessions about it (tests/test_m4.py,
test_persistent_yellow_needs_saved_reports_of_two_customers), and the clues of any saved report dilute an account's
score from the first report on (tests/test_one_step.py shows when that takes a red-linked account below the
threshold).

Cost: every session warning (session start and each message), every promotion (after a saved report or a staff
confirmation) and every recall rebuilds the clue index from all saved reports (`build_clue_index`), O(reports). That
is fine for the demo world; a wallet would need an incremental index.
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
    mask_entity,
    normalise_domain,
    normalise_phone,
    score_account_graph,
)
from e7.one_step import (
    ClueIndex,
    OneStepRule,
    PublicFilter,
    build_clue_index,
    persistent_score,
    qualifies,
    session_score,
)

# Common Vietnamese public platforms & customer hotlines (subdomain-matched). This list also holds the four hubs that
# the synthetic world plants but leaves out of its own public list to test hidden hubs (tiktok.com, chotot.com,
# 19002345, 18006789; the other extra entries do not occur in that data). The replay e7/onestep_replay.py filters
# with the dataset's own list (`public_entities.json`), so ONE_STEP's threshold was measured with those four hubs
# unfiltered (the hub cap and rarity weight applied to them as to any clue).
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

# The rule that warns and labels. Threshold: e7/onestep_replay.py was run on the three presets of the synthetic world
# (base, s2_high_heterophily, holdout_mixed). On each, a threshold was set from days 56-70 alone, as e7/flow_eval.py
# does: the (1 - 2%) quantile of the session scores of accounts neither red nor yellow at entry nor by day 70, floor
# 0.05, no `gt_*` field read. The app takes the largest of the three, which came from s2_high_heterophily.
# holdout_mixed's threshold was computed and compared in that choice; it was not the binding value, but holdout_mixed
# is no longer unseen for this rule. Per-preset thresholds and the day 71-90 results: EXPERIMENTS.md, M4.
ONE_STEP = OneStepRule(threshold=0.1667, min_sessions=2, hub_cap=45, rarity_power=2.0, decay_per_day=0.015)

# Staff view only (ordering and grouping): red-only PPR at the first graph design's operating point (EXPERIMENTS.md,
# E7).
STAFF_GRAPH_CONFIG = GraphRiskConfig(
    hub_degree_cap=45,
    rarity_power=2.0,
    ppr_alpha=0.70,
    max_hops=3,
    abstain_min_support=0.05,
    flag_threshold=0.20,
    time_decay_per_day=0.015,
)

# A graph yellow comes from the account's own saved reports: their clues are shared with a red account's reports.
GRAPH_WARNING = ("Tài khoản này dùng chung số điện thoại hoặc đường link với một tài khoản đã bị xác nhận lừa đảo. "
                 "Bạn nên kiểm tra kỹ trước khi chuyển.")
# A session warning only knows that a phone number or link the customer typed, or a screenshot showed, appears in a
# red account's reports; not that it belongs to the receiving account.
SESSION_GRAPH_WARNING = ("Số điện thoại hoặc đường link trong câu chuyện của bạn từng xuất hiện trong báo cáo về một "
                         "tài khoản đã bị xác nhận lừa đảo. Bạn nên kiểm tra kỹ trước khi chuyển.")
RED, YELLOW, BY_GRAPH, CLEARED_BY = "da_xac_nhan", "dang_bi_bao_cao", "do_thi_tu_dong", "nhan_vien_go"
DAY = 86400.0

# Users' reports (U2). A session that ends giong_chieu_lua is a report against the receiving account. While the
# reports since the last staff clear come from one customer, the account is "vàng nhạt" (light yellow): that customer
# is warned again, staff see it in their pending list, other customers see nothing. From REPORT_CUSTOMERS different
# customers it is yellow for everyone (BY_REPORTS). A report without a customer (before login) counts as its own
# customer. Staff "không phải lừa đảo" (CLEARED_BY) resets the count and the account is never raised again by reports.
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


def _publicly_flagged(acc: dict[str, Any] | None) -> bool:
    """Red, or yellow of any kind (reports, graph, demo data): light yellow has nothing to add."""
    return bool(acc) and acc["nhan"] in (RED, YELLOW)


def apply_report_label(db: Any, so_tk: str) -> bool:
    """After a saved report: yellow for everyone once giong_chieu_lua reports about so_tk come from REPORT_CUSTOMERS
    different customers. A graph yellow becomes a report yellow; red, report yellow and staff-cleared accounts are
    left alone. Returns whether the label changed."""
    acc = db.account(so_tk)
    if acc and (acc["nhan"] == RED or acc.get("dat_boi") == CLEARED_BY or (acc["nhan"] == YELLOW
                                                                         and not is_graph_yellow(acc))):
        return False
    if len(_scam_reporters(db.report_clues(), so_tk)) < REPORT_CUSTOMERS:
        return False
    db.set_label(so_tk, YELLOW, BY_REPORTS)
    return True


def light_yellow_reporters(db: Any, so_tk: str) -> set[str]:
    """The customers for whom so_tk is light yellow (as `khach:<name>` / `phien:<id>`): those with a giong_chieu_lua
    session about it since the last staff clear, while it is neither red nor yellow. Empty: not light yellow."""
    acc = db.account(so_tk)
    if _publicly_flagged(acc):
        return set()
    return _scam_reporters(db.report_clues(), so_tk, _cleared_at(acc))


def is_light_yellow_for(db: Any, so_tk: str, khach: str | None) -> bool:
    """Whether so_tk is light yellow for this logged-in customer. The app reads light_yellow_reporters directly
    (app/main.py); tests use this shortcut."""
    return bool(khach) and f"khach:{khach}" in light_yellow_reporters(db, normalise_account(so_tk))


def light_yellow_pending(db: Any) -> list[dict[str, Any]]:
    """Staff pending list: every light-yellow account, with the reason in plain words."""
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
# A link that starts with http://, https:// or www. is always caught, whatever its top-level domain. A bare domain
# counts only with one of the listed top-level domains, so "file.txt" or "3.5tr" give nothing; the price is that a
# bare scam domain on another one ("lua-dao.ru", even with a path) is missed unless typed with a scheme or www.
_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'(),;]+|"
    r"(?<![@\w.-])[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9-]{1,63})*"
    r"\.(?:vn|com|net|org|site|xyz|vip|top|cc|me|io|info|shop|online|app|pro|club|click|link|store|co|biz|gov|ee)"
    r"(?![a-zA-Z0-9-])(?:/[^\s<>\"'(),;]*)?",
    re.IGNORECASE,
)
# Bare (no scheme, no www, no path) ".co" / ".me" read as Vietnamese typed without accents ("roi.co gi" = "rồi có
# gì", "roi.me" = "rồi mẹ"), so those count only with a scheme, www or a path.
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


def _index(db: Any) -> ClueIndex:
    return build_clue_index(db.report_clues(), PUBLIC, day_seconds=DAY)


def _red(accounts: list[dict[str, Any]]) -> set[str]:
    return {a["so_tk"] for a in accounts if a["nhan"] == RED}


def _promotable(acc: dict[str, Any] | None) -> bool:
    """Unlabelled accounts only: not red, yellow, `quen`, nor cleared by staff."""
    return acc is None or (acc["nhan"] == "moi" and acc.get("dat_boi") != CLEARED_BY)


def is_graph_yellow(acc: dict[str, Any] | None) -> bool:
    return bool(acc) and acc["nhan"] == YELLOW and acc.get("dat_boi") == BY_GRAPH


def session_warning(db: Any, so_tk: str, phones: list[str], domains: list[str]) -> bool:
    """Warning for this session only, from the clues the customer gave in it. Writes nothing."""
    so_tk = normalise_account(so_tk)
    clues = PUBLIC.clues(phones, domains)
    if not so_tk or not clues:
        return False
    acc = db.account(so_tk)
    if acc and (acc["nhan"] in (RED, "quen") or acc.get("dat_boi") == CLEARED_BY):
        return False
    red = _red(db.accounts())
    if not red:
        return False
    return qualifies(session_score(_index(db), so_tk, clues, red, time.time() / DAY, ONE_STEP), ONE_STEP)


def _evidence(idx: ClueIndex, so_tk: str, shared: list[dict[str, Any]]) -> list[str]:
    """Staff-only lines: which clue, which red account, how many accounts carry it, how many customers reported it."""
    out = []
    for s in shared:
        n = len(idx.sessions.get(so_tk, {}).get((s["loai"], s["gia_tri"]), ()))
        what = "SĐT" if s["loai"] == "phone" else "Link"
        out.append(f"{what} {mask_entity(s['loai'], s['gia_tri'])}: dùng chung với TK đã xác nhận "
                   f"{', '.join(s['tk_do'])} ({s['so_tk_dung_chung']} TK dùng chung; {n} khách báo cáo về TK này)")
    return out


def promote_related_accounts(db: Any) -> list[str]:
    """After a saved report or a staff confirmation: unlabelled accounts that now meet the persistent rule turn
    yellow (graph), each with a staff alert. Returns the accounts promoted."""
    accounts = db.accounts()
    red = _red(accounts)
    if not red:
        return []
    acc_by_id = {a["so_tk"]: a for a in accounts}
    idx, now = _index(db), time.time() / DAY
    promoted = []
    for so_tk in sorted(idx.sessions):
        if so_tk in red or not _promotable(acc_by_id.get(so_tk)):
            continue
        score, shared = persistent_score(idx, so_tk, red, now, ONE_STEP)
        if qualifies((score, shared), ONE_STEP):
            db.set_label(so_tk, YELLOW, BY_GRAPH)
            db.save_graph_alert(so_tk, score, sorted(s["gia_tri"] for s in shared if s["loai"] == "phone"),
                                sorted(s["gia_tri"] for s in shared if s["loai"] == "domain"),
                                _evidence(idx, so_tk, shared))
            promoted.append(so_tk)
    return promoted


def reconcile_auto_yellow_accounts(db: Any) -> list[str]:
    """After staff remove a red label: every graph yellow that no longer meets the rule is recalled, back to `moi`
    (`do_thi_go_tu_dong`), or to the yellow of users' reports if REPORT_CUSTOMERS different customers reported it.
    Returns the accounts recalled."""
    accounts = db.accounts()
    autos = [a["so_tk"] for a in accounts if is_graph_yellow(a)]
    if not autos:
        return []
    red = _red(accounts)
    rows = db.report_clues()
    idx, now = build_clue_index(rows, PUBLIC, day_seconds=DAY), time.time() / DAY
    acc_by_id = {a["so_tk"]: a for a in accounts}
    recalled = []
    for so_tk in autos:
        if red and qualifies(persistent_score(idx, so_tk, red, now, ONE_STEP), ONE_STEP):
            continue
        db.delete_graph_alert(so_tk)
        if len(_scam_reporters(rows, so_tk, _cleared_at(acc_by_id.get(so_tk)))) >= REPORT_CUSTOMERS:
            db.set_label(so_tk, YELLOW, BY_REPORTS)
        else:
            db.set_label(so_tk, "moi", "do_thi_go_tu_dong")
        recalled.append(so_tk)
    return recalled


def _extract_seeds(accounts: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Staff-confirmed red seeds and staff-cleared barrier accounts."""
    red = _red(accounts)
    cleared = {a["so_tk"] for a in accounts if a["nhan"] == "moi" and a.get("dat_boi") == CLEARED_BY} - red
    return red, cleared


def _path_words(p: dict, acc_by_id: dict[str, dict]) -> dict:
    """One evidence path of the staff graph as fields the staff page writes a sentence from: the red account it reaches
    (`tk_do`, its holder), the steps from that red account to this one (`qua`: each a masked phone or link, the account
    on the red side of it and the reports that name it), and the step count."""
    return {"so_buoc": p["hops"], "tk_do": p["seed_account"], "chu_tk_do": acc_by_id.get(p["seed_account"], {}).get("chu_tk"),
            "qua": [{"loai": "sdt" if v["entity_type"] == "phone" else "link", "gia_tri": v["entity_masked"],
                     "tu_tk": v["from_account"], "bao_cao": v["report_ids"]} for v in p["via"]]}


def build_staff_clusters(db: Any, scen_map: dict[str, Any], *, config: GraphRiskConfig = STAFF_GRAPH_CONFIG) -> dict:
    """`/staff/clusters`: every graph-yellow account pending review (`cho_duyet_tu_do_thi`), every light-yellow
    account (`cho_duyet_vang_nhat`, U2), Louvain groups of
    reports ordered by the multi-hop red-only PPR score (ordering only, it labels nothing), the reports that ended
    in `chua_du_can_cu` (possible new tricks) except those the look-alike floor lowered (the model chose an ordinary
    scenario there; core.session.LOOK_ALIKE_TEXT), and the filtered hubs."""
    accounts = db.accounts()
    acc_by_id = {a["so_tk"]: a for a in accounts}
    alerts = {a["so_tk"]: a for a in db.graph_alerts()}
    pending = []
    for a in accounts:
        if not is_graph_yellow(a):
            continue
        al = alerts.get(a["so_tk"], {})
        pending.append({"so_tk": a["so_tk"], "nhan": a["nhan"], "dat_boi": a["dat_boi"], "chu_tk": a.get("chu_tk"),
                        "diem_do_thi": round(float(al.get("diem", 0.0)), 4), "sdt": al.get("sdt", []),
                        "link": al.get("link", []), "bang_chung_do_thi": al.get("bang_chung", []),
                        "tao_luc": al.get("tao_luc", a.get("cap_nhat"))})
    pending.sort(key=lambda p: -p["diem_do_thi"])

    reps = db.report_clues()
    if not reps:
        return {"cum": [], "co_the_la_chieu_moi": [], "cho_duyet_tu_do_thi": pending, "cho_duyet_vang_nhat": [],
                "hub_da_loc": []}

    red, cleared = _extract_seeds(accounts)
    graph = build_bipartite_graph(accounts, reps, config=config, public_entities=DEFAULT_PUBLIC_ENTITIES)
    risk = score_account_graph(accounts, reps, confirmed_scam_ids=red, verified_normal_ids=cleared, method="ppr",
                               config=config, prebuilt_graph=graph, with_clusters=False)
    out = []
    for cl in extract_louvain_communities(graph, resolution=1.75, seed=42):
        acc_rows, max_sc = [], 0.0
        for a in cl["accounts"]:
            meta = acc_by_id.get(a) or {"nhan": "moi", "chu_tk": None, "dat_boi": None}
            info = risk.account_scores.get(a, {})
            sc = float(info.get("score", 0.0))
            if meta["nhan"] != RED:
                max_sc = max(max_sc, sc)
            acc_rows.append({"so_tk": a, "nhan": meta["nhan"], "dat_boi": meta.get("dat_boi"),
                             "chu_tk": meta.get("chu_tk"), "diem_do_thi": round(sc, 4),
                             "bang_chung_do_thi": [p["summary"] for p in info.get("evidence_paths", [])],
                             "duong_toi_do": [_path_words(p, acc_by_id) for p in info.get("evidence_paths", [])]})
        rs = cl["reports"]
        out.append({
            "tai_khoan": acc_rows, "sdt": cl["phones"], "link": cl["domains"],
            "bao_cao": [{"id": r["id"], "muc": r["muc"], "nut": r["nut"], "tao_luc": r["tao_luc"],
                         "kich_ban": scen_map[r["kich_ban"]].ten if r["kich_ban"] in scen_map else r["kich_ban"]}
                        for r in rs],
            "so_bao_cao": len(rs), "giong_chieu_lua": sum(r["muc"] == "giong_chieu_lua" for r in rs),
            "diem_do_thi": round(max_sc, 4), "hub_da_loc": cl["hubs_filtered_out"],
        })
    out.sort(key=lambda g: (-g["diem_do_thi"], -g["giong_chieu_lua"], -g["so_bao_cao"]))
    visible = [g for g in out if g["giong_chieu_lua"] or g["diem_do_thi"] >= config.flag_threshold
               or not all(b["muc"] == "chua_du_can_cu" for b in g["bao_cao"])]
    new = [{"id": r["id"], "so_tk": r["so_tk"], "tao_luc": r["tao_luc"]} for r in reps
           if r["muc"] == "chua_du_can_cu" and not r.get("san_kho_phan_biet")]
    return {"cum": visible, "co_the_la_chieu_moi": new, "cho_duyet_tu_do_thi": pending,
            "cho_duyet_vang_nhat": light_yellow_pending(db), "hub_da_loc": risk.filtered_hubs}
