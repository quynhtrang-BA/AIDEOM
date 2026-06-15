# -*- coding: utf-8 -*-
"""
pages/03_Bài_3_Priority_10_Ngành.py
BÀI 3 — Chỉ số ưu tiên ngành Priority_i
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.utils import page_config, inject_css, page_header, sidebar_info, CHART_COLORS
from modules.bai3_logic import (
    load_data,
    get_normalized_matrix,
    compute_priority,
    sensitivity_a6,
    compare_policy_weights,
    COL_LABELS,
)

page_config("Bài 3 — Priority 10 ngành", "🟡")
inject_css()
sidebar_info()

page_header(
    "BÀI 3",
    "Chỉ số ưu tiên ngành Priority_i",
    "10 ngành kinh tế Việt Nam 2024 — xếp hạng theo tốc độ tăng trưởng, năng suất, tiềm năng số hóa"
)

# ── Upload dữ liệu (đặt trước để các tab dùng chung) ─────────────────────────
with st.sidebar:
    st.divider()
    st.markdown("##### 📁 Dữ liệu Bài 3")
    bai3_file = st.file_uploader(
        "Upload `vietnam_sectors_2024.xlsx`", type=["xlsx"], key="bai3_uploader"
    )
    if bai3_file:
        st.success(f"✅ {bai3_file.name}")
    else:
        st.caption("Đang dùng dữ liệu mặc định (10 ngành).")

df = load_data(bai3_file)


def medal(rank: int) -> str:
    return {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"#{rank}")


tab1, tab2, tab3, tab4 = st.tabs([
    "🧮 Câu 1 — Chuẩn hóa Min-Max",
    "🏆 Câu 2 — Xếp hạng Priority",
    "📡 Câu 3 — Độ nhạy a₆",
    "⚖️ Câu 4 — So sánh chính sách",
])

# ============================================================
# CÂU 3.4.1 — CHUẨN HÓA MIN-MAX
# ============================================================
with tab1:
    st.markdown("""
<div class="result-box">
<h4>Câu 3.4.1 — Chuẩn hóa Min-Max 7 tiêu chí</h4>
<p>Đưa 7 tiêu chí (6 tiêu chí "tốt" + 1 tiêu chí "rủi ro" đảo dấu) về thang điểm 0 → 1
để có thể so sánh và tổng hợp giữa các ngành.</p>
</div>
""", unsafe_allow_html=True)

    X_norm = get_normalized_matrix(df)

    st.markdown("**Ma trận chuẩn hóa (0 = thấp nhất, 1 = cao nhất trong nhóm):**")
    st.dataframe(
        X_norm.style.format("{:.3f}").background_gradient(
            cmap="RdYlGn", vmin=0, vmax=1, axis=None
        ),
        use_container_width=True,
    )
    st.caption("📌 Cột **Rủi ro (đảo)**: rủi ro tự động hóa thấp → điểm chuẩn hóa cao.")

    # Heatmap Plotly
    fig = go.Figure(data=go.Heatmap(
        z=X_norm.values,
        x=X_norm.columns.tolist(),
        y=X_norm.index.tolist(),
        colorscale="RdYlGn",
        zmin=0, zmax=1,
        text=X_norm.round(3).values,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorbar=dict(title="Điểm<br>chuẩn hóa"),
    ))
    fig.update_layout(
        title="Ma trận chuẩn hóa Min-Max — 10 ngành Việt Nam 2024",
        height=500,
        template="plotly_dark",
        margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#f1f5f9"),
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
<div class="result-box">
<h4>Dữ liệu gốc (7 tiêu chí)</h4>
<p>Bảng số liệu thô trước chuẩn hóa, đã bổ sung cột năng suất lao động
(triệu VND/lao động) theo Bảng 3.3.</p>
</div>
""", unsafe_allow_html=True)

    cols_show = ["sector_name_vi", "growth_rate_2024_pct", "labor_productivity",
                  "spillover_coef_0_1", "export_billion_USD",
                  "labor_million", "ai_readiness_0_100", "automation_risk_pct"]
    show_labels = ["Ngành", "Tăng trưởng (%)", "Năng suất (tr.VND/LĐ)",
                    "Lan tỏa (0-1)", "Xuất khẩu (tỷ USD)",
                    "Việc làm (triệu)", "AI Readiness (0-100)", "Rủi ro tự động (%)"]
    df_show = df[cols_show].copy()
    df_show.columns = show_labels
    st.dataframe(df_show, use_container_width=True, hide_index=True)


# ============================================================
# CÂU 3.4.2 — TÍNH PRIORITY VÀ XẾP HẠNG
# ============================================================
with tab2:
    w = np.array([0.15, 0.15, 0.20, 0.15, 0.10, 0.20])
    w_risk = 0.15

    st.markdown(f"""
<div class="result-box">
<h4>Câu 3.4.2 — Chỉ số Priority & Xếp hạng (trọng số mặc định)</h4>
<p>Priority<sub>i</sub> = Σ wₖ · xₖᵢ − w<sub>risk</sub> · x<sub>risk,i</sub>,
với tổng trọng số = {w.sum() + w_risk:.2f}</p>
</div>
""", unsafe_allow_html=True)

    weight_cols = st.columns(7)
    for c, lbl, wi in zip(weight_cols[:6], COL_LABELS[:6], w):
        c.metric(lbl, f"{wi:.2f}")
    weight_cols[6].metric("Rủi ro (trừ)", f"{w_risk:.2f}")

    df_ranked, Xg, Xb = compute_priority(df, w, w_risk)

    # Metrics top 3
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("🥇 Hạng 1", df_ranked["sector_name_vi"].iloc[0],
                  f"Priority = {df_ranked['Priority'].iloc[0]:.4f}")
    with m2:
        st.metric("🥈 Hạng 2", df_ranked["sector_name_vi"].iloc[1],
                  f"Priority = {df_ranked['Priority'].iloc[1]:.4f}")
    with m3:
        st.metric("🥉 Hạng 3", df_ranked["sector_name_vi"].iloc[2],
                  f"Priority = {df_ranked['Priority'].iloc[2]:.4f}")
    with m4:
        st.metric("⬇️ Thấp nhất", df_ranked["sector_name_vi"].iloc[-1],
                  f"Priority = {df_ranked['Priority'].iloc[-1]:.4f}")

    # Bảng xếp hạng
    st.markdown("**Bảng xếp hạng đầy đủ:**")
    table = df_ranked[["sector_name_vi", "Priority"]].copy()
    table.insert(0, "Hạng", [medal(r) for r in table.index])
    table.columns = ["Hạng", "Ngành", "Priority"]
    st.dataframe(
        table.style.format({"Priority": "{:.4f}"}).background_gradient(
            subset=["Priority"], cmap="RdYlGn"
        ),
        use_container_width=True, hide_index=True,
    )

    # Biểu đồ cột ngang Plotly
    mean_p = df_ranked["Priority"].mean()
    bar_colors = []
    for r in df_ranked.index:
        if r <= 3:
            bar_colors.append(CHART_COLORS[1])   # xanh lá — ưu tiên
        elif r >= 9:
            bar_colors.append(CHART_COLORS[7])   # đỏ — thấp
        else:
            bar_colors.append(CHART_COLORS[0])   # xanh dương — trung bình

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_ranked["Priority"][::-1],
        y=df_ranked["sector_name_vi"][::-1],
        orientation="h",
        marker_color=bar_colors[::-1],
        text=[f"{v:.4f}" for v in df_ranked["Priority"][::-1]],
        textposition="outside",
    ))
    fig.add_vline(
        x=mean_p, line_dash="dash", line_color=CHART_COLORS[3],
        annotation_text=f"Trung bình = {mean_p:.4f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Xếp hạng Priority 10 ngành — Trọng số mặc định",
        xaxis_title="Chỉ số Priority",
        height=520,
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#f1f5f9"),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# CÂU 3.4.3 — PHÂN TÍCH ĐỘ NHẠY TRỌNG SỐ a6 (AI READINESS)
# ============================================================
with tab3:
    st.markdown("""
<div class="result-box">
<h4>Câu 3.4.3 — Phân tích độ nhạy trọng số a₆ (AI Readiness)</h4>
<p>Cho a₆ thay đổi từ 0.05 đến 0.40 (bước 0.05); 5 trọng số còn lại được co giãn
tỷ lệ để tổng trọng số luôn bằng 1. Kiểm tra Top-3 ngành có ổn định không.</p>
</div>
""", unsafe_allow_html=True)

    rank_df, top3_per_a6, top3_sets, all_same, a6_values = sensitivity_a6(df)

    status_class = "status-ok" if all_same else "status-err"
    status_text = "ỔN ĐỊNH ✅" if all_same else "CÓ THAY ĐỔI ⚠️"
    st.markdown(f"""
<div class="result-box">
<h4>Kết luận độ nhạy</h4>
<p>Top-3 ngành <span class="{status_class}">{status_text}</span>
khi a₆ thay đổi từ 0.05 đến 0.40.</p>
</div>
""", unsafe_allow_html=True)

    # Bảng Top-1/2/3 theo từng a6
    top3_table = pd.DataFrame(
        top3_per_a6,
        columns=["Top-1", "Top-2", "Top-3"],
        index=[f"{v:.2f}" for v in a6_values],
    )
    top3_table.index.name = "a₆"
    st.markdown("**Top-3 ngành theo từng giá trị a₆:**")
    st.dataframe(top3_table, use_container_width=True)

    # Heatmap xếp hạng Plotly
    fig = go.Figure(data=go.Heatmap(
        z=rank_df.values,
        x=rank_df.columns.tolist(),
        y=rank_df.index.tolist(),
        colorscale="RdYlGn_r",
        zmin=1, zmax=10,
        text=rank_df.values,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorbar=dict(title="Xếp hạng<br>(1=tốt nhất)"),
    ))
    fig.update_layout(
        title="Heatmap xếp hạng theo trọng số a₆ (AI Readiness)",
        xaxis_title="Trọng số a₆",
        height=520,
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#f1f5f9"),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# CÂU 3.4.4 — SO SÁNH 2 BỘ TRỌNG SỐ CHÍNH SÁCH
# ============================================================
with tab4:
    st.markdown("""
<div class="result-box">
<h4>Câu 3.4.4 — So sánh 2 bộ trọng số chính sách</h4>
<p><b>Bộ A — Định hướng tăng trưởng:</b> ưu tiên tăng trưởng, năng suất, xuất khẩu.<br>
<b>Bộ B — Định hướng bao trùm:</b> ưu tiên việc làm, lan tỏa, giảm rủi ro tự động hóa.</p>
</div>
""", unsafe_allow_html=True)

    df_cmp, rank_A, rank_B, common, diff, weight_table = compare_policy_weights(df)

    st.markdown("**Bảng trọng số 2 bộ chính sách:**")
    st.dataframe(
        weight_table.style.format({"Bộ A — Tăng trưởng": "{:.2f}", "Bộ B — Bao trùm": "{:.2f}"}),
        use_container_width=True, hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.metric("🥇 Top-1 — Bộ A (Tăng trưởng)", rank_A["sector_name_vi"].iloc[0],
                  f"Priority = {rank_A['Priority_A'].iloc[0]:.4f}")
        st.dataframe(
            rank_A[["sector_name_vi", "Priority_A"]].rename(
                columns={"sector_name_vi": "Ngành", "Priority_A": "Priority A"}
            ).style.format({"Priority A": "{:.4f}"}),
            use_container_width=True,
        )
    with c2:
        st.metric("🥇 Top-1 — Bộ B (Bao trùm)", rank_B["sector_name_vi"].iloc[0],
                  f"Priority = {rank_B['Priority_B'].iloc[0]:.4f}")
        st.dataframe(
            rank_B[["sector_name_vi", "Priority_B"]].rename(
                columns={"sector_name_vi": "Ngành", "Priority_B": "Priority B"}
            ).style.format({"Priority B": "{:.4f}"}),
            use_container_width=True,
        )

    common_text = ", ".join(common) if common else "Không có"
    diff_text = ", ".join(diff) if diff else "Không có"
    st.markdown(f"""
<div class="result-box">
<h4>Tổng hợp Top-3</h4>
<p>👉 Ngành <b>chung</b> trong Top-3 của cả 2 bộ: <b>{common_text}</b><br>
👉 Ngành <b>khác nhau</b> giữa 2 bộ: <b>{diff_text}</b></p>
</div>
""", unsafe_allow_html=True)

    # Bar chart so sánh
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        x=df_cmp["sector_name_vi"], y=df_cmp["Priority_A"],
        name="Bộ A — Tăng trưởng", marker_color=CHART_COLORS[2],
    ))
    fig1.add_trace(go.Bar(
        x=df_cmp["sector_name_vi"], y=df_cmp["Priority_B"],
        name="Bộ B — Bao trùm", marker_color=CHART_COLORS[1],
    ))
    fig1.update_layout(
        title="Priority theo 2 bộ trọng số chính sách",
        yaxis_title="Chỉ số Priority",
        barmode="group",
        height=480,
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#f1f5f9"),
        margin=dict(l=10, r=10, t=60, b=10),
        xaxis=dict(tickangle=-30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Scatter tương quan
    top3_default_names = set(compute_priority(df)[0]["sector_name_vi"].iloc[:3])
    scatter_colors = [
        CHART_COLORS[7] if name in top3_default_names else CHART_COLORS[0]
        for name in df_cmp["sector_name_vi"]
    ]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df_cmp["Priority_A"], y=df_cmp["Priority_B"],
        mode="markers+text",
        text=df_cmp["sector_name_vi"],
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(size=12, color=scatter_colors, line=dict(width=1, color="#0f172a")),
        showlegend=False,
    ))
    fig2.update_layout(
        title="Tương quan Priority giữa 2 bộ trọng số (Đỏ = Top-3 trọng số mặc định)",
        xaxis_title="Priority — Bộ A (Tăng trưởng)",
        yaxis_title="Priority — Bộ B (Bao trùm)",
        height=480,
        template="plotly_dark",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#f1f5f9"),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig2, use_container_width=True)
