# -*- coding: utf-8 -*-
"""
pages/02_Bài_2_LP_Ngân_Sách.py
BÀI 2 — Quy hoạch tuyến tính phân bổ ngân sách số
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import plotly.graph_objects as go
from modules.utils import page_config, inject_css, page_header, sidebar_info, CHART_COLORS
from modules.bai2_logic import run_all, LABELS, B_DEFAULT

page_config("Bài 2 — LP Ngân sách số", "🟠")
inject_css()
sidebar_info()

page_header(
    "BÀI 2",
    "LP Phân bổ Ngân sách Số",
    "Tối ưu hóa tuyến tính phân bổ ngân sách vào 4 hạng mục: Hạ tầng, AI, Nhân lực, R&D"
)

# ── Tham số đầu vào ──────────────────────────────────────────────────────────
B = st.number_input("Ngân sách tổng B (nghìn tỷ VND)", value=float(B_DEFAULT),
                     min_value=70.0, max_value=300.0, step=5.0)

results = run_all(B)
short_labels = [l.split("(")[0].strip() for l in LABELS]

# ── Tabs nội dung ──────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "⚖️ Câu 2.4.1 — Tối ưu LP",
    "💡 Câu 2.4.2 — Shadow Price",
    "📊 Câu 2.4.3 — Độ nhạy",
    "🔒 Câu 2.4.4 — Ràng buộc mới",
])

# =============================================================================
# TAB 1 — TỐI ƯU LP (SCIPY)
# =============================================================================
with tab1:
    sol = results["scipy"]

    st.markdown(f"""
<div class="result-box">
    <h4>M2 — Giải bài toán LP (scipy.optimize.linprog)</h4>
    <p>max Z = 0.85x₁ + 1.20x₂ + 0.95x₃ + 1.35x₄ &nbsp;|&nbsp; B = {B:.0f} nghìn tỷ VND</p>
</div>
""", unsafe_allow_html=True)

    if sol["x"] is None:
        st.error(f"❌ Bài toán không khả thi: {sol['message']}")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Z* (GDP tăng kỳ vọng)", f"{sol['Z']:.4f} ng.tỷ")
        c2.metric("Tổng phân bổ", f"{sol['total']:.2f} ng.tỷ")
        ok = "✅" if sol["tech_ratio"] >= 35 else "❌"
        c3.metric("Tỷ trọng công nghệ chiến lược (C6)", f"{sol['tech_ratio']:.1f}% {ok}")

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure(go.Bar(
                x=short_labels, y=sol["x"],
                marker_color=CHART_COLORS[:4],
                text=[f"{v:.1f}" for v in sol["x"]], textposition="outside",
            ))
            fig.update_layout(
                title="Phân bổ ngân sách tối ưu",
                template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                yaxis_title="Nghìn tỷ VND", height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure(go.Pie(
                labels=short_labels, values=sol["x"],
                marker=dict(colors=CHART_COLORS[:4]),
                hole=0.35, textinfo="label+percent",
            ))
            fig.update_layout(
                title=f"Tỷ trọng phân bổ — Z* = {sol['Z']:.2f} ng.tỷ",
                template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

        df_show = {"Hạng mục": LABELS, "Phân bổ (nghìn tỷ VND)": [round(v, 2) for v in sol["x"]]}
        st.dataframe(df_show, use_container_width=True, hide_index=True)

# =============================================================================
# TAB 2 — SHADOW PRICE (PULP)
# =============================================================================
with tab2:
    pulp_sol = results["pulp"]

    st.markdown(f"""
<div class="result-box">
    <h4>M2 — Giá đối ngẫu (Shadow Price)</h4>
    <p>Giải lại bằng PuLP/CBC để trích xuất shadow price của từng ràng buộc — Z* = {pulp_sol['Z']:.4f} nghìn tỷ VND</p>
</div>
""", unsafe_allow_html=True)

    st.dataframe(pulp_sol["shadow_prices"], use_container_width=True, hide_index=True)

    c1_shadow = pulp_sol["shadow_prices"].iloc[0]["Shadow price"]
    st.markdown(f"""
<div class="result-box">
    <h4>Giải thích</h4>
    <p>• Shadow price của <b>Ngân sách tổng (C1)</b> = {c1_shadow:.4f} → tăng ngân sách thêm
    1 nghìn tỷ VND sẽ làm Z* tăng thêm {c1_shadow:.4f} nghìn tỷ VND.</p>
    <p>• Shadow price ≈ 0 → ràng buộc đó còn dư (slack &gt; 0), không ảnh hưởng tới nghiệm tối ưu.</p>
    <p>• Shadow price &lt; 0 ở ràng buộc sàn (≥) → ràng buộc này đang "ghì" nghiệm tối ưu;
    nới lỏng (giảm mức sàn) sẽ giúp Z* tăng thêm đúng bằng |shadow price| cho mỗi đơn vị nới.</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# TAB 3 — ĐỘ NHẠY NGÂN SÁCH
# =============================================================================
with tab3:
    df_sens = results["df_sens"]

    st.markdown("""
<div class="result-box">
    <h4>M2 — Phân tích độ nhạy ngân sách tổng (B)</h4>
    <p>Quét B từ 70 → 200 nghìn tỷ VND, giải lại LP cho từng mức B để xem Z*(B) thay đổi thế nào</p>
</div>
""", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_sens["B"], y=df_sens["Z"], mode="lines+markers",
        name="Z*(B)", line=dict(color=CHART_COLORS[0], width=3),
    ))
    for B_target, color in [(100, CHART_COLORS[2]), (120, CHART_COLORS[3]), (140, CHART_COLORS[4])]:
        row = df_sens[df_sens["B"] == B_target]
        if not row.empty:
            fig.add_trace(go.Scatter(
                x=row["B"], y=row["Z"], mode="markers+text",
                marker=dict(size=12, color=color),
                text=[f"B={B_target}<br>Z*={row['Z'].values[0]:.1f}"],
                textposition="top center", showlegend=False,
            ))
    fig.update_layout(
        title="Đường cong Z*(B) — GDP tăng kỳ vọng theo ngân sách",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Ngân sách tổng B (nghìn tỷ VND)", yaxis_title="Z* (nghìn tỷ VND)", height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Stacked bar phân bổ theo B
    B_show = [b for b in [80, 90, 100, 110, 120, 130, 140, 150, 160] if b in df_sens["B"].values]
    df_show = df_sens[df_sens["B"].isin(B_show)]

    fig2 = go.Figure()
    for i, col in enumerate(["x1", "x2", "x3", "x4"]):
        fig2.add_trace(go.Bar(
            x=df_show["B"].astype(str), y=df_show[col],
            name=short_labels[i], marker_color=CHART_COLORS[i],
        ))
    fig2.update_layout(
        barmode="stack",
        title="Cơ cấu phân bổ tối ưu theo ngân sách B",
        template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        xaxis_title="Ngân sách tổng B (nghìn tỷ VND)", yaxis_title="Nghìn tỷ VND", height=420,
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        df_sens[df_sens["B"].isin([100, 120, 140])][["B", "Z", "delta_Z"]]
            .rename(columns={"B": "Ngân sách B", "Z": "Z*", "delta_Z": "Tăng so với B trước (+5)"})
            .round(4),
        use_container_width=True, hide_index=True,
    )

# =============================================================================
# TAB 4 — RÀNG BUỘC ƯU TIÊN NHÂN LỰC SỐ (x3 >= 30)
# =============================================================================
with tab4:
    change = results["change"]

    st.markdown("""
<div class="result-box">
    <h4>M2 — Thêm ràng buộc ưu tiên nhân lực số (x₃ ≥ 30)</h4>
    <p>So sánh nghiệm tối ưu khi sàn nhân lực số tăng từ 20 lên 30 nghìn tỷ VND</p>
</div>
""", unsafe_allow_html=True)

    if not change["feasible"]:
        st.error("❌ Bài toán không khả thi với ràng buộc x₃ ≥ 30")
    else:
        st.dataframe(change["df"], use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Z* gốc (x₃≥20)", f"{change['Z_old']:.4f} ng.tỷ")
        c2.metric("Z* mới (x₃≥30)", f"{change['Z_new']:.4f} ng.tỷ")
        c3.metric("Chi phí kinh tế (ΔZ)", f"-{change['loss']:.4f} ng.tỷ",
                  delta=f"-{change['loss_pct']:.2f}%")

        df_comp = change["df"][change["df"]["Hạng mục"] != "Z* (GDP gain)"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=short_labels, y=df_comp.iloc[:, 1], name="Gốc (x₃≥20)",
                              marker_color=CHART_COLORS[0]))
        fig.add_trace(go.Bar(x=short_labels, y=df_comp.iloc[:, 2], name="Mới (x₃≥30)",
                              marker_color=CHART_COLORS[3]))
        fig.update_layout(
            barmode="group",
            title="So sánh phân bổ: Gốc vs. Ràng buộc mới",
            template="plotly_dark", paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            yaxis_title="Nghìn tỷ VND", height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
<div class="result-box">
    <h4>Ý nghĩa chính sách</h4>
    <p>Ưu tiên đào tạo nhân lực số (x₃ ≥ 30) khiến GDP kỳ vọng giảm
    <b>{change['loss']:.4f} nghìn tỷ VND ({change['loss_pct']:.2f}%)</b> so với phương án tối ưu gốc —
    đây chính là <b>chi phí kinh tế</b> của việc ưu tiên chính sách phát triển nhân lực số.</p>
</div>
""", unsafe_allow_html=True)
