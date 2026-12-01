"""Story table ("bảng câu chuyện"), design doc section 5.2.

Every field has a closed value list that always ends with `khac`. A single-select field holds one value or None;
a multi-select field holds a list of values (empty list = unknown). Besides the scored fields the table keeps
`bang_chung` (where each value came from), `khong_chac` (fields whose sources disagree; not scored until the user
confirms) and `chuoi_trich` (strings read from images: accounts, phones, links, amounts).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    name: str
    values: tuple[str, ...]  # always ends with "khac"
    multi: bool = False
    code_filled: bool = False  # filled by lookups / code, never asked
    image_checkable: bool = False  # can be read from a chat screenshot (tie-break rule in 5.4)
    label: str = ""  # short Vietnamese description, used in prompts and the UI


def _f(name, values, label, multi=False, code=False, image=False):
    return Field(name, tuple(values) + ("khac",), multi, code, image, label)


CO_KHONG = ("co", "khong")
FIELDS: dict[str, Field] = {f.name: f for f in (
    _f("nguoi_lien_lac", ("nguoi_la", "nguoi_quen", "tu_tim_den"),
       "người nhận tiền là người lạ, người quen, hay do mình tự tìm đến"),
    _f("kenh", ("cuoc_goi", "sms", "zalo", "messenger", "telegram", "truc_tiep"),
       "liên lạc qua kênh nào", image=True),
    _f("tu_xung", ("shipper", "cong_an", "ngan_hang", "co_quan_nha_nuoc", "nguoi_than", "nguoi_ban", "nha_tuyen_dung",
                   "san_dau_tu", "giao_vien_y_te", "dich_vu_thu_hoi_tien", "nguoi_chuyen_nham", "nguoi_quen_qua_mang",
                   "khach_dat_hang", "to_chuc_dich_vu", "chinh_minh"),
       "người kia tự xưng là ai (cong_an gồm viện kiểm sát, tòa án; co_quan_nha_nuoc gồm thuế, điện lực, VNeID; "
       "nguoi_than gồm bạn bè, cấp trên; nguoi_quen_qua_mang là người chỉ quen qua mạng, chưa gặp bao giờ; "
       "khach_dat_hang là người đặt mua hàng của mình; to_chuc_dich_vu gồm trường học, bệnh viện, điện nước, công ty "
       "du lịch, trung tâm đào tạo; chinh_minh là tài khoản của chính mình)", image=True),
    _f("ai_bat_dau", ("ho_truoc", "minh_truoc"), "ai liên lạc trước", image=True),
    _f("ap_luc", ("hoi_thuc", "doa", "hua_loi", "giu_bi_mat", "khong_co"),
       "người kia có hối thúc, dọa, hứa lợi, bảo giữ bí mật không", multi=True, image=True),
    _f("yeu_cau", ("chuyen_tien", "cai_app", "doc_otp", "bam_link", "nap_them_de_rut", "lien_he_so_ho_dua"),
       "người kia yêu cầu làm gì", multi=True, image=True),
    _f("ly_do_tien", ("phi", "dat_coc", "tai_khoan_an_toan", "hoan_tien", "dau_tu", "tra_hang", "muon_tien",
                      "vien_phi", "nhiem_vu", "khac_phuc_loi", "hoa_don", "tra_no", "mung_gop_quy", "chuyen_noi_bo",
                      "tien_vay_chuyen_di"),
       "lý do phải chuyển tiền (khac_phuc_loi gồm hủy đăng ký, sửa lỗi giao dịch, mở khóa, xác minh; hoa_don gồm học "
       "phí, tiền điện nước, lệ phí theo thông báo chính thức; tra_no là trả góp, trả thẻ, trả khoản vay đã nhận; "
       "mung_gop_quy gồm tiền mừng cưới, phúng viếng, quỹ chung; chuyen_noi_bo là chuyển giữa các tài khoản của chính "
       "mình; tien_vay_chuyen_di là tiền vừa vay hoặc được ứng, chuyển tiếp cho người khác theo lời họ)", image=True),
    _f("loai_tai_khoan", ("ca_nhan", "to_chuc"), "tài khoản nhận là cá nhân hay tổ chức", code=True),
    _f("ten_khop_tu_xung", CO_KHONG, "tên chủ tài khoản có khớp với người/tổ chức họ tự xưng không", code=True),
    _f("da_gap_truc_tiep", CO_KHONG, "đã gặp trực tiếp người nhận tiền chưa"),
    _f("duoc_dan_cach_tra_loi", CO_KHONG, "có ai dặn trước phải trả lời thế nào nếu bị hỏi không"),
    _f("da_chuyen_truoc_do", CO_KHONG, "đã chuyển cho chính người/nhóm này trước đó, giờ bị đòi chuyển thêm"),
    _f("mau_thuan_loi_ke_va_anh", CO_KHONG, "lời kể và ảnh có mâu thuẫn nhau không", code=True),
    _f("nhan_tai_khoan", ("quen", "moi", "dang_bi_bao_cao", "da_xac_nhan"), "nhãn của tài khoản nhận", code=True),
)}
assert len(FIELDS) == 14
CODE_FIELDS = tuple(n for n, f in FIELDS.items() if f.code_filled)
ASKABLE = tuple(n for n, f in FIELDS.items() if not f.code_filled)
GROUPS = ("lua_dao", "binh_thuong")
STRING_TYPES = ("account", "phone", "link", "amount")

# Plain Vietnamese for staff pages (the app's report detail): every value of every field, worded for staff reading
# about a customer ("khách"). The stored table and the prompts keep the ids. sim/gia_tri_bang_loi.yaml is separate:
# the simulated customer's own first-person wording, simulation input only.
CO_KHONG_VI = {"co": "có", "khong": "không", "khac": "khác"}
VALUE_LABELS: dict[str, dict[str, str]] = {
    "nguoi_lien_lac": {"nguoi_la": "người lạ", "nguoi_quen": "người quen",
                       "tu_tim_den": "khách tự tìm đến (cửa hàng, công ty, dịch vụ)", "khac": "khác"},
    "kenh": {"cuoc_goi": "gọi điện thoại", "sms": "tin nhắn SMS", "zalo": "Zalo", "messenger": "Facebook Messenger",
             "telegram": "Telegram", "truc_tiep": "gặp trực tiếp", "khac": "kênh khác"},
    "tu_xung": {"shipper": "shipper, nhân viên giao hàng", "cong_an": "công an, viện kiểm sát hoặc tòa án",
                "ngan_hang": "nhân viên ngân hàng, ví điện tử hoặc công ty tài chính",
                "co_quan_nha_nuoc": "cán bộ cơ quan nhà nước (thuế, điện lực, VNeID...)",
                "nguoi_than": "người thân, bạn bè hoặc cấp trên",
                "nguoi_ban": "người bán hàng, chủ shop, chủ nhà hoặc thợ",
                "nha_tuyen_dung": "bên tuyển dụng, tuyển cộng tác viên", "san_dau_tu": "sàn đầu tư, chuyên gia đầu tư",
                "giao_vien_y_te": "giáo viên, bác sĩ hoặc nhân viên y tế",
                "dich_vu_thu_hoi_tien": "luật sư hoặc dịch vụ nhận lấy lại tiền bị mất",
                "nguoi_chuyen_nham": "người nói đã chuyển nhầm tiền cho khách",
                "nguoi_quen_qua_mang": "người chỉ quen qua mạng, chưa gặp bao giờ",
                "khach_dat_hang": "người đặt mua hàng của khách",
                "to_chuc_dich_vu": "trường học, bệnh viện, điện nước, công ty du lịch hoặc trung tâm đào tạo",
                "chinh_minh": "không có ai khác, tài khoản nhận là của chính khách", "khac": "khác"},
    "ai_bat_dau": {"ho_truoc": "người kia liên lạc trước", "minh_truoc": "khách liên lạc trước", "khac": "khác"},
    "ap_luc": {"hoi_thuc": "hối thúc, giục chuyển nhanh", "doa": "đe dọa", "hua_loi": "hứa hẹn lợi ích",
               "giu_bi_mat": "bảo giữ bí mật", "khong_co": "không hối thúc, không dọa, không hứa hẹn gì",
               "khac": "khác"},
    "yeu_cau": {"chuyen_tien": "chuyển tiền", "cai_app": "cài một ứng dụng", "doc_otp": "đọc mã OTP",
                "bam_link": "bấm vào đường link", "nap_them_de_rut": "nạp thêm tiền thì mới rút được tiền",
                "lien_he_so_ho_dua": "liên hệ số điện thoại do họ đưa", "khac": "khác"},
    "ly_do_tien": {"phi": "đóng một khoản phí hoặc lệ phí", "dat_coc": "đặt cọc",
                   "tai_khoan_an_toan": "chuyển vào tài khoản an toàn, tài khoản tạm giữ để xác minh",
                   "hoan_tien": "hoàn lại tiền người ta nói đã chuyển nhầm", "dau_tu": "đầu tư",
                   "tra_hang": "trả tiền mua hàng hoặc dịch vụ", "muon_tien": "cho mượn tiền, gửi tiền giúp",
                   "vien_phi": "viện phí", "nhiem_vu": "làm nhiệm vụ để nhận hoa hồng",
                   "khac_phuc_loi": "sửa lỗi giao dịch, hủy đăng ký, mở khóa hoặc xác minh",
                   "hoa_don": "đóng hóa đơn (học phí, điện nước, lệ phí) theo thông báo",
                   "tra_no": "trả góp, trả nợ thẻ hoặc khoản vay đã nhận",
                   "mung_gop_quy": "tiền mừng cưới, phúng viếng hoặc góp quỹ chung",
                   "chuyen_noi_bo": "chuyển giữa các tài khoản của chính khách",
                   "tien_vay_chuyen_di": "tiền vừa vay hoặc vừa được ứng, chuyển tiếp cho người khác",
                   "khac": "lý do khác"},
    "loai_tai_khoan": {"ca_nhan": "cá nhân", "to_chuc": "tổ chức", "khac": "khác"},
    "ten_khop_tu_xung": CO_KHONG_VI,
    "da_gap_truc_tiep": CO_KHONG_VI,
    "duoc_dan_cach_tra_loi": CO_KHONG_VI,
    "da_chuyen_truoc_do": CO_KHONG_VI,
    "mau_thuan_loi_ke_va_anh": CO_KHONG_VI,
    "nhan_tai_khoan": {"quen": "quen", "moi": "mới", "dang_bi_bao_cao": "đang bị báo cáo",
                       "da_xac_nhan": "đã xác nhận lừa đảo", "khac": "khác"},
}
assert all(set(VALUE_LABELS[n]) == set(f.values) for n, f in FIELDS.items())
# Where a value came from (`bang_chung[].nguon`, written by core.session) and the strings read from images.
SOURCE_LABELS = {"tin_mo_dau": "khách kể ở tin đầu", "tra_loi": "khách trả lời câu hỏi", "anh": "đọc từ ảnh",
                 "tra_cuu": "tra cứu tài khoản", "so_sanh_anh": "so ảnh với lời kể"}
STRING_LABELS = {"account": "số tài khoản", "phone": "số điện thoại", "link": "đường link", "amount": "số tiền"}


def empty_table() -> dict:
    t = {n: ([] if f.multi else None) for n, f in FIELDS.items()}
    t.update(bang_chung=[], khong_chac=[], chuoi_trich={k: [] for k in STRING_TYPES})
    return t


def is_filled(table: dict, name: str) -> bool:
    v = table.get(name)
    return bool(v) if FIELDS[name].multi else v is not None


def set_value(table: dict, name: str, value, source: str = "", quote: str = "") -> dict:
    """Validated write; returns a new table. Multi-select values are a list (deduplicated, order kept)."""
    f = FIELDS[name]
    vals = list(dict.fromkeys(value)) if f.multi else [value]
    bad = [v for v in vals if v not in f.values]
    if bad:
        raise ValueError(f"{name}: {bad} not in {f.values}")
    t = copy.deepcopy(table)
    t[name] = vals if f.multi else value
    if source or quote:
        t["bang_chung"].append({"truong": name, "gia_tri": t[name], "nguon": source, "trich": quote})
    return t


def scored_fields(table: dict) -> list[str]:
    """Fields that take part in scoring: filled and not in khong_chac."""
    return [n for n in FIELDS if is_filled(table, n) and n not in table.get("khong_chac", [])]


def field_name(name: str) -> str:
    """A field's short Vietnamese name: its label without the id glossary in brackets, capitalised."""
    f = FIELDS.get(name)
    if not f:  # a field no longer in the catalogue (an old saved table)
        return name
    s = f.label.split(" (")[0]
    return s[:1].upper() + s[1:]


def value_label(name: str, value):
    """A value in plain Vietnamese (a list for a multi-select value); an id no longer in the catalogue stays as is."""
    words = VALUE_LABELS.get(name, {})
    return [words.get(v, v) for v in value] if isinstance(value, list) else words.get(value, value)


def labelled(table: dict) -> dict:
    """The story table with Vietnamese labels next to the ids, for staff pages: the filled fields in catalogue order
    (dong) with where each value came from, the evidence (bang_chung), the fields whose sources disagree
    (khong_chac) and the strings read from images (chuoi_trich)."""
    def src(n):
        return list(dict.fromkeys(e["nguon"] for e in table.get("bang_chung", []) if e["truong"] == n))

    def unsure(k):
        kind = k.removeprefix("chuoi:")
        return f"{STRING_LABELS.get(kind, kind)} trong ảnh" if k.startswith("chuoi:") else field_name(k)

    return {
        "dong": [{"truong": n, "ten_truong": field_name(n), "gia_tri": table[n],
                  "nhan_gia_tri": value_label(n, table[n]), "nguon": src(n),
                  "nhan_nguon": [SOURCE_LABELS.get(s, s) for s in src(n)]}
                 for n in FIELDS if is_filled(table, n)],
        "bang_chung": [{**e, "ten_truong": field_name(e["truong"]),
                        "nhan_gia_tri": value_label(e["truong"], e["gia_tri"]),
                        "nhan_nguon": SOURCE_LABELS.get(e["nguon"], e["nguon"])} for e in table.get("bang_chung", [])],
        "khong_chac": [{"truong": k, "ten_truong": unsure(k)} for k in table.get("khong_chac", [])],
        "chuoi_trich": [{"loai": k, "ten": STRING_LABELS.get(k, k), "gia_tri": v}
                        for k, v in (table.get("chuoi_trich") or {}).items() if v],
    }
