# -*- coding: utf-8 -*-
"""
pages/01_Bài_1_Cobb_Douglas.py
BÀI 1 — Hàm sản xuất Cobb-Douglas mở rộng (5 yếu tố)
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import plotly.graph_objects as go
from modules.utils import page_config, inject_css, page_header, sidebar_info, CHART_COLORS
from modules.bai1_logic import run_all

page_config("Bài 1 — Cobb-Douglas + AI", "🔴")
inject_css()
sidebar_info()

page_header(
    "BÀI 1",
    "Dự báo kinh tế Cobb-Douglas + AI",
    "Hàm sản xuất mở rộng 5 yếu tố: K, L, D, AI, H — Việt Nam 2020–2025 → dự báo 2030"
)

# ── Upload dữ liệu (tùy chọn) ───────────────────────────────────────────────
with st.expander("📁 Tải dữ liệu CSV (tùy chọn — bỏ qua sẽ dùng dữ liệu mặc định 2020-2025)"):
    uploaded_file = st.file_uploader("Chọn file CSV", type="csv", key="bai1_upload")

results = run_all(uploaded_file)
df = results["df"]
params = results["params"]

with st.expander("📋 Log đọc dữ liệu"):
    for log in results["logs"]:
        st.write(log)

# ── Tabs nội dung ──────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📐 Câu 1.4.1 — TFP",
    "📈 Câu 1.4.2 — Dự báo GDP",
    "🔬 Câu 1.4.3 — Phân rã tăng trưởng",
    "🎯 Câu 1.4.4 — Kịch bản 2030",
])

# =============================================================================
# TAB 1 — TFP
# =============================================================================
with tab1:
    st.markdown(f"""
<div class="result-box">
    <h4>M1 — Tính TFP (Năng suất nhân tố tổng hợp)</h4>
    <p>Aₜ = Yₜ / (Kₜ^α · Lₜ^β · Dₜ^γ · AIₜ^δ · Hₜ^θ) &nbsp;|&nbsp;
    α={params['alpha']}, β={params['beta']}, γ={params['gamma']}, δ={params['delta']}, θ={params['theta']}</p>
</div>
""", unsafe_allow_html=True)

    st.dataframe(
        df[["Year", "Y", "K", "L", "D", "AI", "H", "A_t"]]
          .rename(columns={"A_t": "TFP (Aₜ)"})
          .round(4),
        use_container_width=True, hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["A_t"], mode="lines+markers",
        name="TFP (Aₜ)", line=dict(color=CHART_COLORS[0], width=3),
        marker=dict(size=8),
    ))
    fig.update_layout(
        title="Diễn biến TFP (Aₜ) giai đoạn 2020–2025",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Năm", yaxis_title="Aₜ", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("TFP trung bình (A_mean)", f"{results['A_mean']:.4f}")
    c2.metric("Tăng TFP 2020→2025", f"{(df['A_t'].iloc[-1] / df['A_t'].iloc[0] - 1) * 100:.2f}%")

# =============================================================================
# TAB 2 — DỰ BÁO GDP & MAPE
# =============================================================================
with tab2:
    st.markdown(f"""
<div class="result-box">
    <h4>M1 — Dự báo GDP với A_mean cố định</h4>
    <p>Ŷₜ = A_mean · (Kₜ^α · Lₜ^β · Dₜ^γ · AIₜ^δ · Hₜ^θ) — A_mean = {results['A_mean']:.4f}</p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("A_mean", f"{results['A_mean']:.4f}")
    c2.metric("MAPE", f"{results['MAPE']:.2f}%")
    c3.metric("GDP 2025 thực tế", f"{df['Y'].iloc[-1]:,.1f} ng.tỷ")

    st.dataframe(
        df[["Year", "Y", "Y_forecast", "APE"]]
          .rename(columns={"Y": "GDP thực tế", "Y_forecast": "GDP dự báo", "APE": "Sai số APE (%)"})
          .round(2),
        use_container_width=True, hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Y"], mode="lines+markers",
        name="GDP thực tế", line=dict(color=CHART_COLORS[0], width=3),
    ))
    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Y_forecast"], mode="lines+markers",
        name="GDP dự báo (A_mean)", line=dict(color=CHART_COLORS[1], width=3, dash="dash"),
    ))
    fig.update_layout(
        title="GDP thực tế vs. GDP dự báo (A_mean cố định)",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Năm", yaxis_title="GDP (nghìn tỷ VND)", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# TAB 3 — PHÂN RÃ TĂNG TRƯỞNG
# =============================================================================
with tab3:
    df_decomp = results["df_decomp"]
    avg = results["avg_decomp"]

    st.markdown("""
<div class="result-box">
    <h4>M1 — Phân rã tăng trưởng (Growth Accounting)</h4>
    <p>Δln Y = α·ΔlnK + β·ΔlnL + γ·ΔlnD + δ·ΔlnAI + θ·ΔlnH + ΔlnA</p>
</div>
""", unsafe_allow_html=True)

    st.dataframe(
        df_decomp[["Year", "dln_Y", "contrib_K", "contrib_L", "contrib_D",
                   "contrib_AI", "contrib_H", "contrib_TFP", "total_contrib"]]
          .round(3),
        use_container_width=True, hide_index=True,
    )

    fig = go.Figure(go.Bar(
        x=avg["labels"], y=avg["values"],
        marker_color=CHART_COLORS[:len(avg["labels"])],
        text=[f"{v:.2f}" for v in avg["values"]], textposition="outside",
    ))
    fig.update_layout(
        title="Đóng góp trung bình vào tăng trưởng GDP (điểm % / năm)",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        yaxis_title="Điểm % đóng góp", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Tổng đóng góp trung bình ≈ {avg['total']:.2f} điểm %/năm "
               f"(≈ tốc độ tăng trưởng GDP bình quân giai đoạn)")

# =============================================================================
# TAB 4 — KỊCH BẢN 2030
# =============================================================================
with tab4:
    df_2030 = results["df_2030"]

    st.markdown("""
<div class="result-box">
    <h4>M1 — Kịch bản 2030</h4>
    <p>3 kịch bản tăng trưởng (Cơ sở / Tích cực / Tiêu cực) chiếu GDP đến 2030 từ gốc 2025</p>
</div>
""", unsafe_allow_html=True)

    st.dataframe(df_2030, use_container_width=True, hide_index=True)

    year_cols = [c for c in df_2030.columns if c.isdigit()]
    fig = go.Figure()
    for i, (_, row) in enumerate(df_2030.iterrows()):
        fig.add_trace(go.Scatter(
            x=[int(c) for c in year_cols],
            y=[row[c] for c in year_cols],
            mode="lines+markers", name=row["Kịch bản"],
            line=dict(color=CHART_COLORS[i % len(CHART_COLORS)], width=3),
        ))
    fig.update_layout(
        title="Dự báo GDP 2026–2030 theo 3 kịch bản",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Năm", yaxis_title="GDP (nghìn tỷ VND)", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.metric("GDP 2030 — Kịch bản cơ sở", f"{results['Y_2030_base']:,.1f} nghìn tỷ VND")
