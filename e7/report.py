"""Render the results of e7/eval.py (EXPERIMENTS.md, E7) into a Markdown report next to its results.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def write_report(results: dict[str, Any], out_path: Path) -> Path:
    lines: list[str] = [
        "# Báo cáo thí nghiệm E7: So sánh các phương pháp Đồ thị rủi ro & Phân loại cụm",
        "",
        "> **Ranh giới trung thực:** Toàn bộ số liệu dưới đây đo trên bộ đồ thị giả lập 90 ngày có kiểm soát "
        "(`e7/gen_graph.py`), nhằm kiểm chứng cơ chế, sức chống chịu trước siêu nút (`shopee.vn`, tổng đài), "
        "nhiễu trích xuất và đường dây mới — **không phải** độ chính xác trên tài khoản ngân hàng thật.",
        "",
    ]

    preset_names = list(results.keys())
    if len(preset_names) > 1:
        arm_names = [r["arm"] for r in results[preset_names[0]]["aggregate"]["node_summary"]]
        lines += [
            "## Tổng hợp nhanh PR-AUC (Node-level) trên tất cả kịch bản",
            "",
            "| Phương pháp | " + " | ".join(f"`{p}`" for p in preset_names) + " |",
            "|---|" + "---:|" * len(preset_names),
        ]
        for aname in arm_names:
            cells = []
            for p in preset_names:
                row = next(r for r in results[p]["aggregate"]["node_summary"] if r["arm"] == aname)
                cells.append(f"{row['pr_auc']:.3f}")
            lines.append(f"| `{aname}` | " + " | ".join(cells) + " |")
        lines.append("")

        cl_arm_names = [r["arm"] for r in results[preset_names[0]]["aggregate"]["cluster_summary"]]
        lines += [
            "## Tổng hợp nhanh Cluster PR-AUC (Graph/Subgraph Classification)",
            "",
            "| Phương pháp | " + " | ".join(f"`{p}`" for p in preset_names) + " |",
            "|---|" + "---:|" * len(preset_names),
        ]
        for aname in cl_arm_names:
            cells = []
            for p in preset_names:
                row = next(r for r in results[p]["aggregate"]["cluster_summary"] if r["arm"] == aname)
                cells.append(f"{row['cluster_pr_auc']:.3f}")
            lines.append(f"| `{aname}` | " + " | ".join(cells) + " |")
        lines.append("")

        if all(results[p]["aggregate"].get("flow_metrics") for p in preset_names):
            pol_names = list(results[preset_names[0]]["aggregate"]["flow_metrics"]["customer_facing"]["policies"].keys())
            lines += [
                "## Tổng hợp nhanh Luồng phiên khách D71–90 (Chặn lừa / Cảnh báo nhầm phiên thường)",
                "",
                "| Chính sách | " + " | ".join(f"`{p}`" for p in preset_names) + " |",
                "|---|" + "---:|" * len(preset_names),
            ]
            for pol in pol_names:
                cells = []
                for p in preset_names:
                    pm = results[p]["aggregate"]["flow_metrics"]["customer_facing"]["policies"][pol]
                    cells.append(f"{_pct(pm['scam_warn_all'])} / {_pct(pm['ord_warn'])}")
                lines.append(f"| `{pol}` | " + " | ".join(cells) + " |")
            lines.append("")

            q_names = list(results[preset_names[0]]["aggregate"]["flow_metrics"].get("staff_queue_replay", {}).keys())
            if q_names:
                lines += [
                    "## Tổng hợp nhanh Mô phỏng hàng đợi nhân viên (Độ chính xác duyệt D56–90 / Chặn lừa PPR D71–90)",
                    "",
                    "| Hàng đợi | " + " | ".join(f"`{p}`" for p in preset_names) + " |",
                    "|---|" + "---:|" * len(preset_names),
                ]
                for qn in q_names:
                    cells = []
                    for p in preset_names:
                        qm = results[p]["aggregate"]["flow_metrics"]["staff_queue_replay"][qn]
                        cells.append(f"{_pct(qm['staff_scam_precision'])} / {_pct(qm['ppr_strict_scam_warn'])}")
                    lines.append(f"| `{qn}` | " + " | ".join(cells) + " |")
                lines.append("")

    for pname, payload in results.items():
        agg = payload["aggregate"]
        sc = agg["split_counts_mean"]
        schema_v = agg.get("schema_version", "e7-synth-v1")
        val_src = agg.get("val_label_source", "v1_gt_fallback")
        lines += [
            f"## Kịch bản `{pname}` (schema `{schema_v}`, seeds `{agg['seeds']}`, val tuning: `{val_src}`)",
            "",
            f"- Train (Ngày 1–55): **{sc['train_reported']:.0f}** TK có báo cáo "
            f"(tem đỏ nhân viên: **{sc['train_pos_seeds']:.0f}**, tem xanh: **{sc['train_neg_seeds']:.0f}**"
            + (f", chờ duyệt vàng: **{sc['train_pending_yellow']:.0f}**)" if "train_pending_yellow" in sc else ")"),
            f"- Validation (Ngày 56–70): **{sc['val_accounts']:.0f}** TK (**{sc['val_scams']:.0f}** lừa đảo"
            + (f"; nhãn nhân viên mới D56–70: **{sc['val_new_staff_red']:.0f}** đỏ)" if "val_new_staff_red" in sc else ")"),
            f"- Test mù (Ngày 71–90): **{sc['test_accounts']:.0f}** TK (**{sc['test_scams']:.0f}** lừa đảo = "
            f"**{sc['test_seen_ring_scams']:.0f}** băng cũ + **{sc['test_unseen_ring_scams']:.0f}** băng mới tinh; "
            f"số hub bị cắt: **{sc['filtered_hubs_at_test']:.0f}**)",
            "",
            "### 1. Chấm điểm từng tài khoản (Node Classification / Ranking)",
            "",
            "| Phương pháp | PR-AUC | P@20 | P@50 | Recall@FPR≤1% | Bắt oan Shop | Bắt băng cũ | Bắt băng mới | Abstain | CPU ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in agg["node_summary"]:
            lines.append(
                f"| `{r['arm']}` | {r['pr_auc']:.3f} ± {r['pr_auc_std']:.3f} | {_pct(r['p_at_20'])} | "
                f"{_pct(r['p_at_50'])} | {_pct(r['recall_at_fpr1'])} | {_pct(r['honest_shop_fpr'])} | "
                f"{_pct(r['seen_ring_recall'])} | {_pct(r['unseen_ring_recall'])} | "
                f"{_pct(r['abstain_rate'])} | {r['infer_ms']:.1f} |"
            )

        lines += [
            "",
            "### 2. Phân loại cả cụm vụ việc (Subgraph / Graph Classification cho `/staff/clusters`)",
            "",
            "| Phương pháp | Cluster PR-AUC | P@10 | P@20 | F1 | Bắt cụm mới tinh | Bắt oan cụm thường | Độ tinh khiết | Cụm lớn nhất | CPU ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in agg["cluster_summary"]:
            lines.append(
                f"| `{r['arm']}` | {r['cluster_pr_auc']:.3f} ± {r['cluster_pr_auc_std']:.3f} | "
                f"{_pct(r['cluster_p_at_10'])} | {_pct(r['cluster_p_at_20'])} | {r['cluster_f1']:.3f} | "
                f"{_pct(r['unseen_ring_cluster_recall'])} | {_pct(r['benign_cluster_fpr'])} | "
                f"{_pct(r['mean_purity'])} | {r['max_cluster_size']:.0f} | {r['infer_ms']:.1f} |"
            )

        fm = agg.get("flow_metrics")
        if fm:
            cf = fm["customer_facing"]
            lines += [
                "",
                f"### 3. Đánh giá luồng phiên khách hàng Ngày 71–90 (chỉ lan từ tem đỏ, ngưỡng PPR chọn trên D56–70: `{cf['ppr_taus']}`)",
                "",
                "| Chính sách cảnh báo khách | Chặn phiên lừa (tổng) | Băng cũ | Băng mới (sau D55) | Cảnh báo nhầm phiên thường | Số phiên thường bị cảnh báo |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for pol_name, pm in cf["policies"].items():
                lines.append(
                    f"| `{pol_name}` | {_pct(pm['scam_warn_all'])} | {_pct(pm['scam_warn_seen'])} | "
                    f"{_pct(pm['scam_warn_unseen'])} | {_pct(pm['ord_warn'])} | {pm['n_ord_warned']} |"
                )

            sq = fm.get("staff_queue_replay") or {}
            if sq:
                lines += [
                    "",
                    "### 4. Mô phỏng sắp xếp hàng đợi nhân viên Ngày 56–90 → Tác động lên phiên khách Ngày 71–90",
                    "",
                    "| Thứ tự hàng đợi nhân viên | Độ chính xác duyệt (D56–90) | Số băng có tem đỏ (đến D70) | Cảnh báo đỏ khi nhập STK | Cảnh báo đỏ+vàng khi nhập STK | Sau ảnh (1-step cap60: Lừa / Nhầm) | Sau ảnh (PPR strict: Lừa / Nhầm) |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
                for qname, qm in sq.items():
                    lines.append(
                        f"| `{qname}` | {_pct(qm['staff_scam_precision'])} | {qm['distinct_scam_rings_red_by_d70']} | "
                        f"{_pct(qm['entry_scam_red'])} | {_pct(qm['entry_scam_warn'])} | "
                        f"{_pct(qm['onestep60_scam_warn'])} / {_pct(qm['onestep60_ord_warn'])} | "
                        f"{_pct(qm['ppr_strict_scam_warn'])} / {_pct(qm['ppr_strict_ord_warn'])} |"
                    )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    from e7.eval import OUT_DIR

    p = OUT_DIR / "results.json"
    write_report(json.loads(p.read_text(encoding="utf-8")), OUT_DIR / "report.md")
