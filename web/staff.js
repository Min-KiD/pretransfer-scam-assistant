// Shared by the four staff pages (staff.html "Tổng quan", staff-reports.html "Báo cáo", staff-approvals.html "Phê
// duyệt", staff-groups.html "Nhóm liên quan"): the API's codes in words, the fetch helper, the buttons of the top bar, the label action, the detail panel
// and the pager. Code only: every piece of data comes from the /staff/* routes, which need the admin login.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
// The account's facts (U3b): age, money received in 30 days. Facts only: an old, busy account can be bought or rented.
const facts = (a) => a.ho_so ? ` <small class="muted">(${esc(a.ho_so.cau.join(" "))})</small>` : "";
// Codes from the API in words, verdicts as coloured tags for scanning; amounts as "30.000 đ".
const MUC = {giong_chieu_lua: "Giống chiêu lừa", chua_du_can_cu: "Chưa đủ căn cứ", giong_binh_thuong: "Giống bình thường"};
const NUT = {dung_lai: "Dừng lại", kiem_tra_them: "Sẽ kiểm tra thêm", van_chuyen: "Vẫn chuyển"};
const NHAN = {moi: "Mới", dang_bi_bao_cao: "Đang bị nghi ngờ lừa đảo", da_xac_nhan: "Đã xác nhận lừa đảo"};
const muc = (m) => `<span class="tag ${esc(m)}">${esc(MUC[m] || m)}</span>`;
const nut = (n) => n ? esc(NUT[n] || n) : "Chưa chọn";
const nhan = (n) => `<span class="tag ${esc(n)}">${esc(NHAN[n] || n)}</span>`;
const money = (v) => v == null ? "-" : `${String(Math.round(v)).replace(/\B(?=(\d{3})+(?!\d))/g, ".")} đ`;
const time = (t) => new Date(t * 1000).toLocaleString("vi-VN");
const gbdtScore = (v) => v == null ? "-" : (Number(v) >= 0.5 ? `<b style="color:var(--red)">${Number(v).toFixed(4)}</b>` : Number(v).toFixed(4));
let NAMES = {};
// The account-graph floor lowered an ordinary guess to "chưa đủ căn cứ": say so, with the chat model's own guess.
const floor = (on, g) => on ? `<br><span class="tag floor">Hạ do cảnh báo đồ thị</span> <small class="muted">Lời đoán gốc: ${
  esc(NAMES[g] || g || "không có")}</small>` : "";
// The look-alike floor lowered the model's ordinary pick to "chưa đủ căn cứ": say so, with the scam it looks like.
const similar = (name) => name ? `<br><span class="tag floor">Hạ do khó phân biệt</span> <small class="muted">Chỉ qua lời kể không phân biệt được với: ${
  esc(name)}</small>` : "";
// Where a report's scenario comes from: the chat model's pick, or (fromTable) for "chưa đủ căn cứ" when the model picked
// none, the top of the story table's distribution, a reference only, shown next to the model's own last guess.
const guess = (g, names) => g === "chua_du_can_cu" ? "chưa đủ căn cứ" : esc(names[g] || g || "không có");
const scenario = (fromTable, ten, g, names) => fromTable
  ? `gần nhất theo bảng câu chuyện (tham khảo): ${esc(ten)}; mô hình đoán: ${guess(g, names)}`
  : `do mô hình chọn: ${esc(ten)}`;
async function call(path, body) {  // GET, or POST with a JSON body; logged out (the login expired): the login page
  const r = await fetch(path, body === undefined ? {}
    : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (r.status === 401) { location.href = "/web/login.html"; throw new Error("đăng nhập hết hạn"); }
  if (!r.ok) {  // a refusal or a server error: its detail when it is a sentence, else the status
    const detail = await r.json().then(j => j.detail, () => null);
    throw new Error(typeof detail === "string" ? detail : `HTTP ${r.status}`);
  }
  return r.json();
}
// Scenario names for the floor tag's original guess (du_doan is a key): any report's detail carries the list.
async function loadNames(q) {
  if (q.length && !Object.keys(NAMES).length) NAMES = (await call(`/staff/reports/${q[0].id}`)).ten_kich_ban || {};
}

// One line at the top when a part of the page could not be loaded; the rest of the page keeps what it had.
const showError = (e) => { $("loi").textContent = `Không tải được dữ liệu trang nhân viên (${e.message}). Bấm Tải lại để thử lại.`; };
let parts = [];
function refresh() { $("loi").textContent = ""; for (const p of parts) p().catch(showError); }
// Each page passes the functions that load its parts; "Tải lại" and a label action run them again (a table keeps its
// page), and so does "Khôi phục dữ liệu mẫu" once it has reset the data (it also closes an open detail).
function startPage(loaders) {
  parts = loaders;
  $("reload").onclick = refresh;
  $("reset").onclick = async () => {
    if (!confirm("Khôi phục dữ liệu mẫu? Nhãn tài khoản, báo cáo, giao dịch, lượt bỏ qua và lựa chọn \"không nhắc lại\" của mọi khách sẽ về như ban đầu.")) return;
    let r;
    try { r = await call("/staff/reset", {}); } catch (e) { alert(`Chưa khôi phục được: ${e.message}`); return; }
    alert(`Đã khôi phục: ${r.bao_cao_mau} báo cáo mẫu.`);
    closeDetail();
    refresh();
  };
  refresh();
}
// red: an account already confirmed as a scam gets no "approve red" (it would change nothing), only the way back
const labelButtons = (so_tk, red = false) => `${red ? "" : `<button onclick="label('${esc(so_tk)}','duyet')" aria-label="Duyệt nhãn lừa đảo (Đỏ) cho tài khoản ${
  esc(so_tk)}">Duyệt nhãn lừa đảo (Đỏ)</button>`}
  <button class="quiet" onclick="label('${esc(so_tk)}','go')" aria-label="Tài khoản ${esc(so_tk)} không phải lừa đảo">Không phải lừa đảo</button>`;
async function label(so_tk, act) {
  try { await call(`/staff/accounts/${so_tk}/label`, {hanh_dong: act}); } catch (e) { alert(e.message); return; }
  closeDetail();
  refresh();
}

// The detail panel: a dialog at the right edge, over the page, closed with its button or Esc. A link inside a detail
// (a report of an account or a cluster) opens over it, with "Quay lại" back to the one before.
const stack = [];
function panel() {
  let d = $("detail");
  if (d) return d;
  d = document.createElement("dialog");
  d.id = "detail";
  d.className = "panel";
  d.setAttribute("aria-labelledby", "d_title");
  d.innerHTML = `<div class="panel-head"><button type="button" id="d_back" class="ghost">‹ Quay lại</button>
    <h2 id="d_title"></h2><button type="button" id="d_close">Đóng</button></div><div id="d_body" class="panel-body"></div>`;
  document.body.appendChild(d);
  $("d_close").onclick = closeDetail;
  $("d_back").onclick = () => { stack.pop(); render(); };
  d.addEventListener("close", () => { stack.length = 0; });
  return d;
}
function render() {
  const top = stack[stack.length - 1];
  $("d_title").textContent = top.title;
  $("d_body").innerHTML = top.html;
  $("d_back").classList.toggle("hidden", stack.length < 2);
  $("d_body").scrollTop = 0;
}
// Show a detail; over: on top of the open one (a link inside it), else in its place.
function showDetail(title, html, over = false) {
  const d = panel();
  if (!over || !d.open) stack.length = 0;
  stack.push({title, html});
  render();
  if (!d.open) d.showModal();
}
function closeDetail() { const d = $("detail"); if (d && d.open) d.close(); }
async function openReport(id, over = false) {
  let r;
  try { r = await call(`/staff/reports/${id}`); } catch (e) { alert(e.message); return; }
  const n = r.noi_dung, k = n.ket_luan, names = r.ten_kich_ban;
  const L = r.bang_cau_chuyen_nhan;  // the story table with Vietnamese names for fields, values and sources
  const words = (v) => esc(Array.isArray(v) ? v.join(", ") : v);
  const rows = L.dong.map(d => `<tr><td>${esc(d.ten_truong)}</td><td>${words(d.nhan_gia_tri)}</td>
    <td class="muted">${words(d.nhan_nguon)}</td></tr>`).join("");
  const ev = L.bang_chung.map(e => `<li><b>${esc(e.ten_truong)}</b>: ${words(e.nhan_gia_tri)} (${esc(e.nhan_nguon)})${
    e.trich ? `: "${esc(e.trich)}"` : ""}</li>`).join("");
  showDetail(`Báo cáo #${r.id} - tài khoản ${r.so_tk}`, `
    <dl class="fact-rows">
      <dt>Kết luận</dt><dd>${muc(k.muc)}${r.dung_som ? " (khách dừng sớm)" : ""}${floor(k.san_do_thi, k.du_doan)}${
        similar(k.san_kho_phan_biet && (names[k.san_kho_phan_biet] || k.san_kho_phan_biet))}</dd>
      <dt>Tình huống</dt><dd>${scenario(k.muc === "chua_du_can_cu" && !k.san_kho_phan_biet, names[k.top] || k.top, k.du_doan, names)}</dd>
      <dt>Người dùng bấm</dt><dd><b>${nut(r.nut)}</b></dd>
      <dt>Số tiền</dt><dd>${money(n.so_tien)}</dd>
      <dt>Tài khoản</dt><dd>${esc(r.ho_so.cau.join(" "))}</dd>
      <dt>Điểm gần TK lừa đảo (0-1)</dt><dd>${r.diem_do_thi == null ? "chưa có" : gbdtScore(r.diem_do_thi)}</dd>
      <dt>Điểm tham khảo (Jev)</dt><dd>${r.jev_diem == null ? "chưa có" : `${r.jev_diem.toFixed(2)}; Jev chọn: ${esc(names[r.jev_chon] || r.jev_chon)} (${(100 * r.jev_p).toFixed(0)}%), ${esc(r.jev_model)}`}</dd>
    </dl>
    <h3>Bảng câu chuyện</h3>${rows ? `<table><tr><th>Trường</th><th>Giá trị</th><th>Nguồn</th></tr>${rows}</table>`
      : "<p class='muted'>Báo cáo mẫu, không có hội thoại.</p>"}
    ${L.khong_chac.length ? `<p>Chưa chắc (các nguồn lệch nhau): ${L.khong_chac.map(x => esc(x.ten_truong)).join(", ")}</p>` : ""}
    ${L.chuoi_trich.length ? `<p>Chuỗi trích từ ảnh: ${L.chuoi_trich.map(c => `${esc(c.ten)}: ${words(c.gia_tri)}`).join("; ")}</p>` : ""}
    ${ev ? `<h3>Bằng chứng</h3><ul>${ev}</ul>` : ""}
    <h3>Phân phối kịch bản theo bảng câu chuyện (tham khảo)</h3><table>${Object.entries(n.phan_phoi).slice(0, 6).map(([s, p]) =>
      `<tr><td>${esc(names[s] || s)}</td><td>${(100 * p).toFixed(1)}%</td></tr>`).join("")}</table>
    ${n.hoi_thoai.length ? `<h3>Hội thoại</h3>${n.hoi_thoai.map(m => `<div class="bubble ${m.role}">${esc(m.text)}${m.co_anh ? " [ảnh]" : ""}</div>`).join("")}` : ""}`, over);
}
// A report link inside a detail opens over it; elsewhere it opens a fresh detail.
const reportLink = (id, over = false) => `<a href="#" onclick="openReport(${id}, ${over});return false">#${id}</a>`;
// Reports inside a detail panel: a table, one report a row (its link opens the report over the panel).
const reportTable = (reps) => reps.length ? `<table class="rows panel-table"><tr><th>Báo cáo</th><th>Kết luận</th>
  <th>Tình huống</th><th>Người dùng bấm</th></tr>${reps.map(b => `<tr><td>${reportLink(b.id, true)}</td><td>${muc(b.muc)}</td>
  <td>${esc(b.kich_ban)}</td><td class="nowrap">${nut(b.nut)}</td></tr>`).join("")}</table>` : "<p class='muted'>Không có.</p>";

// Tables in pages of `size` rows: page (from 0) clamped to the rows there are; the pager reads "x-y / n".
function slice(items, page, size) {
  const pages = Math.max(1, Math.ceil(items.length / size));
  page = Math.min(Math.max(0, page), pages - 1);
  return {rows: items.slice(page * size, (page + 1) * size), page, pages, from: items.length ? page * size + 1 : 0,
          to: Math.min(items.length, (page + 1) * size), n: items.length};
}
// The pager under a list: "26-50 / 415", then previous, page numbers (the first, the last, two around the current one,
// "…" for the rest) and next. One page: nothing.
function pageNumbers(at, pages) {
  const keep = new Set([0, pages - 1, at - 1, at, at + 1].filter(p => p >= 0 && p < pages));
  const out = [];
  [...keep].sort((a, b) => a - b).forEach((p, i, a) => { if (i && p - a[i - 1] > 1) out.push(null); out.push(p); });
  return out;
}
function pager(el, s, go) {
  if (s.pages < 2) { el.innerHTML = ""; return; }
  el.innerHTML = `<span class="range">${s.from}-${s.to} / ${s.n}</span><nav class="pages" aria-label="Trang">
    <button type="button" data-p="${s.page - 1}" ${s.page === 0 ? "disabled" : ""} aria-label="Trang trước">‹</button>${
    pageNumbers(s.page, s.pages).map(p => p === null ? '<span class="gap" aria-hidden="true">…</span>'
      : `<button type="button" data-p="${p}" ${p === s.page ? 'aria-current="page"' : ""} aria-label="Trang ${p + 1}">${p + 1}</button>`).join("")}
    <button type="button" data-p="${s.page + 1}" ${s.page >= s.pages - 1 ? "disabled" : ""} aria-label="Trang sau">›</button></nav>`;
  for (const b of el.querySelectorAll("button[data-p]")) b.onclick = () => go(+b.dataset.p);
}
// Filters kept in the address, so a link (from "Tổng quan") or a reload opens the same view: each control's id without
// "f_" is its key. A change saves them and calls apply(); "Xoá lọc" (#f_clear) shows only while one is set.
function urlFilters(ids, apply) {
  const p = new URLSearchParams(location.search);
  for (const id of ids) if (p.has(id.slice(2))) $(id).value = p.get(id.slice(2));
  const active = () => ids.some(id => $(id).value.trim());
  const save = () => {
    const out = new URLSearchParams();
    for (const id of ids) if ($(id).value.trim()) out.set(id.slice(2), $(id).value.trim());
    history.replaceState(null, "", (String(out) ? `?${out}` : location.pathname) + location.hash);
    $("f_clear")?.classList.toggle("hidden", !active());
  };
  for (const id of ids) $(id)[$(id).tagName === "INPUT" ? "oninput" : "onchange"] = () => { save(); apply(); };
  if ($("f_clear")) $("f_clear").onclick = () => { for (const id of ids) $(id).value = ""; save(); apply(); };
  save();
  return {active};
}
const shortTime = (t) => new Date(t * 1000).toLocaleString("vi-VN", {day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit"});
// Each cell of a row table gets its column's name (data-label): on a phone the table stacks, one block per row,
// and the name shows above the value. Any table.rows a page draws is labelled when it lands in the page.
function labelRows(t) {
  const heads = [...t.querySelectorAll("tr:first-child > th")].map(th => th.textContent.trim());
  for (const tr of t.querySelectorAll("tr:not(:first-child)")) [...tr.children].forEach((td, i) => {
    if (heads[i]) td.dataset.label = heads[i];
  });
}
new MutationObserver(() => document.querySelectorAll("table.rows").forEach(labelRows))
  .observe(document.body, {childList: true, subtree: true});
// A click anywhere on a table row opens its detail (open(row)); buttons in the row keep their own action.
function rowClicks(el, open) {
  el.onclick = (e) => {
    const tr = e.target.closest("tr[data-k]");
    if (!tr || e.target.closest("button")) return;
    e.preventDefault();
    open(tr.dataset.k);
  };
}
