# -*- coding: utf-8 -*-
"""
pages/08_Bài_8_Động_2026_2035.py
BÀI 8 — Tối ưu động liên thời gian 2026-2035 (AIDEOM-VN)
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from modules.utils import page_config, inject_css, page_header, sidebar_info, CHART_COLORS
from modules.bai8_logic import run_all, YEARS, SHOCK_YEAR_DEFAULT, SHOCK_F_DEFAULT

page_config("Bài 8 — Động 2026-2035", "🏆")
inject_css()
sidebar_info()

page_header(
    "BÀI 8",
    "Tối ưu Động Liên thời gian 2026–2035",
    "SLSQP tối ưu phân bổ K, D, AI, H theo từng năm — tăng trưởng TFP nội sinh có lan tỏa, "
    "ràng buộc ngân sách hàng năm"
)

# ── Tham số cú sốc (dùng cho Câu 8.3.3) ──────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    shock_year = st.number_input("Năm xảy ra cú sốc", value=SHOCK_YEAR_DEFAULT,
                                  min_value=YEARS[0], max_value=YEARS[-1], step=1)
with col2:
    shock_pct = st.number_input("Mức giảm GDP do cú sốc (%)", value=(1 - SHOCK_F_DEFAULT) * 100,
                                 min_value=0.0, max_value=50.0, step=1.0)
shock_f = 1 - shock_pct / 100


@st.cache_data(show_spinner="⏳ Đang giải SLSQP (10 năm × 5 biến phân bổ)...")
def get_results(shock_year, shock_f):
    return run_all(shock_year, shock_f)


results = get_results(shock_year, shock_f)
base = results["base"]
shock = results["shock"]
strategies = results["strategies"]
years = results["years"]
sim = base["sim"]

# ── Tabs nội dung ──────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "⚙️ Câu 8.3.1 — Giải tối ưu",
    "📈 Câu 8.3.2 — Quỹ đạo tối ưu",
    "⚡ Câu 8.3.3 — Cú sốc 2028",
    "🆚 Câu 8.3.4 — So sánh chiến lược",
])

# =============================================================================
# TAB 1 — GIẢI TỐI ƯU (SLSQP)
# =============================================================================
with tab1:
    st.markdown(f"""
<div class="result-box">
    <h4>M8 — Tối ưu động 2026–2035 (SLSQP)</h4>
    <p>max W = Σ ρᵗ·ln(Cₜ), ρ=0.97, với Yₜ = Aₜ·Kₜ^α·L₀^β·Dₜ^γ·AIₜ^δ·Hₜ^θ
    và ràng buộc Σ(sK+sD+sAI+sH+sC) = 1 mỗi năm</p>
    <p><b>Trạng thái solver:</b> {base['message']}</p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("W* (tổng phúc lợi chiết khấu)", f"{base['W']:.4f}")
    c2.metric("GDP 2026 → 2035", f"{sim['Y'][0]:,.0f} → {sim['Y'][-1]:,.0f} ng.tỷ")
    c3.metric("Tăng trưởng GDP 10 năm", f"{(sim['Y'][-1]/sim['Y'][0]-1)*100:,.1f}%")

    df_main = pd.DataFrame({
        "Năm": years,
        "Y (GDP)": sim["Y"],
        "C (tiêu dùng)": sim["C"],
        "C/Y": sim["C"] / sim["Y"],
        "I_K": sim["I_K"],
        "I_D": sim["I_D"],
        "I_AI": sim["I_AI"],
        "I_H": sim["I_H"],
    })
    st.dataframe(
        df_main.style.format({
            "Y (GDP)": "{:,.0f}", "C (tiêu dùng)": "{:,.0f}", "C/Y": "{:.3f}",
            "I_K": "{:,.0f}", "I_D": "{:,.0f}", "I_AI": "{:,.0f}", "I_H": "{:,.0f}",
        }),
        use_container_width=True, hide_index=True,
    )

    st.markdown(f"""
<div class="result-box">
    <h4>Vốn và năng suất cuối kỳ (2035)</h4>
    <p>K₂₀₃₅ = {sim['K'][-1]:,.0f} nghìn tỷ VND &nbsp;|&nbsp;
    D₂₀₃₅ = {sim['D'][-1]:,.2f} &nbsp;|&nbsp;
    AI₂₀₃₅ = {sim['AI'][-1]:,.1f} &nbsp;|&nbsp;
    H₂₀₃₅ = {sim['H'][-1]:,.2f}</p>
    <p>A₂₀₃₅ = {sim['A'][-1]:.2f} — TFP tăng <b>{(sim['A'][-1]/sim['A'][0]-1)*100:.1f}%</b>
    so với 2026 (A₂₀₂₆ = {sim['A'][0]:.2f})</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# TAB 2 — QUỸ ĐẠO TỐI ƯU 2026-2035
# =============================================================================
with tab2:
    st.markdown("""
<div class="result-box">
    <h4>M8 — Quỹ đạo tối ưu các biến trạng thái</h4>
    <p>Diễn biến GDP, tiêu dùng và 4 loại vốn (vật chất, hạ tầng số, AI, nhân lực số)
    theo phương án phân bổ tối ưu 2026–2035</p>
</div>
""", unsafe_allow_html=True)

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=("GDP (Yₜ)", "Tiêu dùng (Cₜ)", "Vốn vật chất (Kₜ)",
                         "Hạ tầng số (Dₜ)", "Năng lực AI", "Nhân lực số (Hₜ)"),
    )

    series = [
        (sim["Y"], 1, 1), (sim["C"], 1, 2), (sim["K"][:-1], 1, 3),
        (sim["D"][:-1], 2, 1), (sim["AI"][:-1], 2, 2), (sim["H"][:-1], 2, 3),
    ]
    for i, (y, row, col) in enumerate(series):
        fig.add_trace(
            go.Scatter(x=years, y=y, mode="lines+markers",
                       line=dict(color=CHART_COLORS[i % len(CHART_COLORS)], width=2.5),
                       fill="tozeroy", showlegend=False),
            row=row, col=col,
        )

    fig.update_layout(
        title="Quỹ đạo tối ưu các biến trạng thái — Việt Nam 2026–2035",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        height=620,
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# TAB 3 — PHÂN TÍCH CÚ SỐC
# =============================================================================
with tab3:
    sim_s = shock["sim"]
    shock_t = shock["shock_t"]

    st.markdown(f"""
<div class="result-box">
    <h4>M8 — Phân tích cú sốc {shock['shock_year']} (-{(1-shock_f)*100:.0f}% GDP)</h4>
    <p>Cú sốc làm GDP năm {shock['shock_year']} giảm {(1-shock_f)*100:.0f}%, sau đó lan truyền
    qua kênh tích lũy vốn (K, D, AI, H) sang mọi năm tiếp theo, vì mô hình giải lại toàn bộ
    bài toán tối ưu với cú sốc này.</p>
</div>
""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("W* kịch bản gốc", f"{base['W']:.4f}")
    c2.metric("W* kịch bản sốc", f"{shock['W']:.4f}")
    c3.metric("Tổn thất welfare", f"-{shock['loss']:.4f}", delta=f"-{shock['loss_pct']:.2f}%")

    df_cmp = pd.DataFrame({
        "Năm": years,
        "Y gốc": sim["Y"], "Y cú sốc": sim_s["Y"], "ΔY": sim_s["Y"] - sim["Y"],
        "C gốc": sim["C"], "C cú sốc": sim_s["C"], "ΔC": sim_s["C"] - sim["C"],
    })
    st.dataframe(
        df_cmp.style.format({c: "{:,.0f}" for c in df_cmp.columns if c != "Năm"}),
        use_container_width=True, hide_index=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=sim["Y"], mode="lines+markers", name="Kịch bản gốc",
                              line=dict(color=CHART_COLORS[0], width=3)))
    fig.add_trace(go.Scatter(x=years, y=sim_s["Y"], mode="lines+markers", name=f"Cú sốc {shock['shock_year']}",
                              line=dict(color=CHART_COLORS[3], width=3, dash="dash")))
    fig.add_vrect(x0=shock["shock_year"] - 0.5, x1=shock["shock_year"] + 0.5,
                   fillcolor="red", opacity=0.15, line_width=0,
                   annotation_text="Năm cú sốc", annotation_position="top left")
    fig.update_layout(
        title="GDP — Có vs. Không cú sốc",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Năm", yaxis_title="GDP (nghìn tỷ VND)", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    inv_base = sim["I_K"] + sim["I_D"] + sim["I_AI"] + sim["I_H"]
    inv_shock = sim_s["I_K"] + sim_s["I_D"] + sim_s["I_AI"] + sim_s["I_H"]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=years, y=inv_base, mode="lines+markers", name="Đầu tư gốc",
                               line=dict(color=CHART_COLORS[2], width=3)))
    fig2.add_trace(go.Scatter(x=years, y=inv_shock, mode="lines+markers", name="Đầu tư cú sốc",
                               line=dict(color=CHART_COLORS[3], width=3, dash="dash")))
    fig2.add_vrect(x0=shock["shock_year"] - 0.5, x1=shock["shock_year"] + 0.5,
                    fillcolor="red", opacity=0.15, line_width=0)
    fig2.update_layout(
        title="Tổng đầu tư — Phản ứng sau cú sốc",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Năm", yaxis_title="Tổng đầu tư (nghìn tỷ VND)", height=420,
    )
    st.plotly_chart(fig2, use_container_width=True)

    df_resp = pd.DataFrame({
        "Năm": years[shock_t + 1:],
        "ΔI_K": sim_s["I_K"][shock_t + 1:] - sim["I_K"][shock_t + 1:],
        "ΔI_D": sim_s["I_D"][shock_t + 1:] - sim["I_D"][shock_t + 1:],
        "ΔI_AI": sim_s["I_AI"][shock_t + 1:] - sim["I_AI"][shock_t + 1:],
        "ΔI_H": sim_s["I_H"][shock_t + 1:] - sim["I_H"][shock_t + 1:],
    })
    st.markdown("**Phản ứng phân bổ đầu tư sau cú sốc**")
    st.dataframe(
        df_resp.style.format({c: "{:+,.0f}" for c in df_resp.columns if c != "Năm"}),
        use_container_width=True, hide_index=True,
    )

# =============================================================================
# TAB 4 — SO SÁNH CHIẾN LƯỢC
# =============================================================================
with tab4:
    A, B, C = strategies["A"], strategies["B"], strategies["C"]

    st.markdown(f"""
<div class="result-box">
    <h4>M8 — So sánh 3 chiến lược đầu tư</h4>
    <p><b>A — Đầu tư đều</b>: 10%/năm cho mỗi hạng mục (K, D, AI, H), tổng 40% GDP.<br>
    <b>B — Front-load</b>: đầu tư 50% GDP (2026–2028) → 35% (2029–2031) → 25% (2032–2035),
    ưu tiên K (35%) và H (25%).<br>
    <b>C — Tối ưu</b>: nghiệm SLSQP từ Câu 8.3.1.</p>
</div>
""", unsafe_allow_html=True)

    df_w = pd.DataFrame({
        "Chiến lược": [A["name"], B["name"], C["name"]],
        "W (welfare)": [A["W"], B["W"], C["W"]],
        "Chênh lệch so với tối ưu": [A["W"] - C["W"], B["W"] - C["W"], 0.0],
        "% so với tối ưu": [(A["W"] - C["W"]) / abs(C["W"]) * 100,
                             (B["W"] - C["W"]) / abs(C["W"]) * 100, 0.0],
        "GDP 2035 (ng.tỷ)": [A["sim"]["Y"][-1], B["sim"]["Y"][-1], C["sim"]["Y"][-1]],
        "Tổng tiêu dùng 10 năm (ng.tỷ)": [A["sim"]["C"].sum(), B["sim"]["C"].sum(), C["sim"]["C"].sum()],
    })
    st.dataframe(
        df_w.style.format({
            "W (welfare)": "{:.4f}", "Chênh lệch so với tối ưu": "{:+.4f}",
            "% so với tối ưu": "{:+.2f}%", "GDP 2035 (ng.tỷ)": "{:,.0f}",
            "Tổng tiêu dùng 10 năm (ng.tỷ)": "{:,.0f}",
        }),
        use_container_width=True, hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        for key, name, color in [("A", "A — Đều", CHART_COLORS[0]),
                                  ("B", "B — Front-load", CHART_COLORS[1]),
                                  ("C", "C — Tối ưu", CHART_COLORS[2])]:
            fig.add_trace(go.Scatter(x=years, y=strategies[key]["sim"]["Y"], mode="lines+markers",
                                      name=name, line=dict(color=color, width=3)))
        fig.update_layout(
            title="So sánh GDP theo 3 chiến lược",
            template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            xaxis_title="Năm", yaxis_title="GDP (nghìn tỷ VND)", height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()
        for key, name, color in [("A", "A — Đều", CHART_COLORS[0]),
                                  ("B", "B — Front-load", CHART_COLORS[1]),
                                  ("C", "C — Tối ưu", CHART_COLORS[2])]:
            fig.add_trace(go.Scatter(x=years, y=strategies[key]["sim"]["C"], mode="lines+markers",
                                      name=name, line=dict(color=color, width=3)))
        fig.update_layout(
            title="So sánh Tiêu dùng (Cₜ) theo 3 chiến lược",
            template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            xaxis_title="Năm", yaxis_title="Tiêu dùng (nghìn tỷ VND)", height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

    reason = ("Front-load tích lũy vốn sớm → GDP tăng nhanh hơn → tiêu dùng cao hơn về sau"
              if B["W"] > A["W"] else
              "Đầu tư đều giữ tiêu dùng ổn định → ít biến động → welfare cao hơn nhờ hàm log")

    st.markdown(f"""
<div class="result-box">
    <h4>Kết luận</h4>
    <p>Chiến lược <b>{strategies['winner']}</b> có welfare cao hơn giữa 2 chiến lược cố định
    (nhưng cả hai vẫn thấp hơn nghiệm tối ưu SLSQP).</p>
    <p>Lý do: {reason}.</p>
</div>
""", unsafe_allow_html=True)
