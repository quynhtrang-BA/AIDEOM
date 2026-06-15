# -*- coding: utf-8 -*-
"""
pages/10_Bài_10_Stochastic_SP.py
BÀI 10 — Quy hoạch Ngẫu nhiên 2 Giai đoạn (Stochastic Programming)
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from modules.utils import (
    page_config, inject_css, page_header, sidebar_info, COLORS, CHART_COLORS
)
from modules.bai10_logic import (
    run_all, run_sp,
    ITEMS, SCENARIOS, ITEM_NAMES, SCEN_NAMES, PROB,
    BUDGET1, BUDGET2, LB, BETA, BETA_S, AI_H_LINK,
)

page_config("Bài 10 — Stochastic SP", "🎲")
inject_css()
sidebar_info()

page_header(
    "BÀI 10",
    "Quy hoạch Ngẫu nhiên 2 Giai đoạn",
    "Pyomo + GLPK — phân bổ ngân sách số quốc gia 2026–2030 dưới bất định. "
    "VSS, EVPI, EEV & Minimax Regret (QĐ 749/411)"
)

with st.expander("📖 Ký hiệu & Tham số bài toán", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Hạng mục đầu tư (J)**")
        for k, v in ITEM_NAMES.items():
            st.markdown(f"- **{k}**: {v}")
    with c2:
        st.markdown("**Kịch bản (S) & xác suất**")
        for s, name in SCEN_NAMES.items():
            st.markdown(f"- **{s}** {name}: p={PROB[s]}")
    with c3:
        st.markdown("**Ngân sách & ràng buộc**")
        st.markdown(f"- B₁ = **{BUDGET1:,.0f} tỷ** (GĐ1)")
        st.markdown(f"- B₂ = **{BUDGET2:,.0f} tỷ** (Recourse)")
        st.markdown(f"- AI+D ≥ 35% × B₁")
        st.markdown(f"- y_AI ≤ {AI_H_LINK} × x_H")

# ── Chạy solver (cached) ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cached_run_all():
    return run_all()

with st.spinner("⚙️  Đang giải tối ưu... (GLPK)"):
    try:
        res, sp_full = cached_run_all()
        ERROR = None
    except Exception as e:
        ERROR = str(e)

if ERROR:
    st.error(f"❌ Lỗi solver: {ERROR}")
    st.info("Hãy cài `sudo apt-get install glpk-utils` (Linux) hoặc `brew install glpk` (macOS) rồi restart.")
    st.stop()

x_SP  = res.x_sp
x_EV  = res.x_ev
x_ROB = res.x_rob

# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🎲 Câu 10.5.1 — Two-Stage SP",
    "📐 Câu 10.5.2 — EV vs SP",
    "📊 Câu 10.5.3 — VSS & EVPI",
    "🛡️  Câu 10.5.4 — Minimax Regret",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Mô hình Two-Stage Stochastic Program (SP)")
    st.markdown(
        "Tối đa hoá lợi ích kỳ vọng tổng hợp hai giai đoạn, "
        "với ràng buộc sàn tối thiểu theo QĐ 749/411."
    )

    total_x = sum(x_SP.values())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Z(SP) — Lợi ích kỳ vọng", f"{res.z_sp:,.1f} tỷ")
    m2.metric("Tổng phân bổ GĐ1", f"{total_x:,.0f} tỷ",
              delta=f"Dư {BUDGET1 - total_x:,.0f} tỷ")
    m3.metric("Ngân sách GĐ1", f"{BUDGET1:,.0f} tỷ")
    m4.metric("Recourse (GĐ2)", f"{BUDGET2:,.0f} tỷ")

    st.divider()
    col_tbl, col_chart = st.columns([1.15, 1.85])

    with col_tbl:
        st.markdown("#### Phân bổ First-Stage (x\u002a)")
        rows = []
        for j in ITEMS:
            pct    = x_SP[j] / BUDGET1 * 100
            margin = x_SP[j] - LB[j]
            rows.append({
                "Hạng mục":  ITEM_NAMES[j],
                "x* (tỷ)":   f"{x_SP[j]:,.1f}",
                "Tỷ trọng":  f"{pct:.1f}%",
                "Sàn (tỷ)":  f"{LB[j]:,.0f}",
                "Biên sàn":  f"+{margin:,.0f}",
            })
        rows.append({
            "Hạng mục":  "TỔNG",
            "x* (tỷ)":   f"{total_x:,.1f}",
            "Tỷ trọng":  "100%",
            "Sàn (tỷ)":  "",
            "Biên sàn":  "",
        })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        tong_san = sum(LB.values())
        st.markdown(
            f'<div class="result-box">'
            f'<h4>📋 Tổng sàn tối thiểu</h4>'
            f'<p>{tong_san:,.0f} tỷ = 63% ngân sách<br>'
            f'<span style="color:#22c55e">Còn {BUDGET1 - tong_san:,.0f} tỷ phân bổ tự do</span></p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_chart:
        fig_x = go.Figure()
        fig_x.add_trace(go.Bar(
            x=[ITEM_NAMES[j] for j in ITEMS],
            y=[x_SP[j] for j in ITEMS],
            marker_color=CHART_COLORS[:4],
            text=[f"{x_SP[j]/1000:.1f}K" for j in ITEMS],
            textposition="outside",
            name="x* (SP)",
        ))
        fig_x.add_trace(go.Bar(
            x=[ITEM_NAMES[j] for j in ITEMS],
            y=[LB[j] for j in ITEMS],
            marker_color=["rgba(255,255,255,0.12)"] * 4,
            marker_line_color=["#94a3b8"] * 4,
            marker_line_width=1.5,
            name="Sàn tối thiểu",
        ))
        fig_x.update_layout(
            barmode="overlay",
            title="Phân bổ First-Stage vs Sàn tối thiểu",
            yaxis_title="Tỷ VND",
            plot_bgcolor="#1e293b",
            paper_bgcolor="#1e293b",
            font_color="#f1f5f9",
            legend=dict(bgcolor="#0f172a"),
            height=350,
        )
        st.plotly_chart(fig_x, use_container_width=True)

    st.divider()
    st.markdown("#### Phân bổ Recourse Second-Stage (y\u002a) theo kịch bản")

    y_data = []
    for s in SCENARIOS:
        row = {"Kịch bản": f"{SCEN_NAMES[s]} (p={PROB[s]})"}
        total_y = 0.0
        for j in ITEMS:
            val = sp_full.y.get((s, j), 0.0)
            row[ITEM_NAMES[j]] = f"{val:,.1f}"
            total_y += val
        row["Tổng (tỷ)"] = f"{total_y:,.1f}"
        y_data.append(row)
    st.dataframe(pd.DataFrame(y_data), use_container_width=True, hide_index=True)

    fig_y = go.Figure()
    for j, col in zip(ITEMS, CHART_COLORS):
        fig_y.add_trace(go.Bar(
            name=ITEM_NAMES[j],
            x=[SCEN_NAMES[s] for s in SCENARIOS],
            y=[sp_full.y.get((s, j), 0.0) for s in SCENARIOS],
            marker_color=col,
        ))
    fig_y.update_layout(
        barmode="stack",
        title="Phân bổ Second-Stage theo Kịch bản",
        yaxis_title="Tỷ VND",
        plot_bgcolor="#1e293b",
        paper_bgcolor="#1e293b",
        font_color="#f1f5f9",
        legend=dict(bgcolor="#0f172a"),
        height=350,
    )
    st.plotly_chart(fig_y, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### So sánh EV (Expected Value) vs SP (Stochastic Program)")
    st.markdown(
        "**EV model** dùng hệ số β kỳ vọng trung bình để giải bài toán xác định. "
        "**SP model** xử lý đầy đủ tính bất định qua 4 kịch bản."
    )

    beta_ev = {j: sum(PROB[s] * BETA_S[s, j] for s in SCENARIOS) for j in ITEMS}

    col_bev, col_diff = st.columns(2)
    with col_bev:
        st.markdown("#### Hệ số β kỳ vọng (EV)")
        bev_rows = []
        for j in ITEMS:
            bev_rows.append({
                "Hạng mục":   ITEM_NAMES[j],
                "β(GĐ1)":     f"{BETA[j]:.3f}",
                "β_EV(GĐ2)":  f"{beta_ev[j]:.4f}",
                "Δ β":        f"{beta_ev[j] - BETA[j]:+.4f}",
            })
        st.dataframe(pd.DataFrame(bev_rows), use_container_width=True, hide_index=True)

    with col_diff:
        st.markdown("#### So sánh x: EV vs SP")
        cmp_rows = []
        for j in ITEMS:
            diff = x_SP[j] - x_EV[j]
            arrow = "▲" if diff > 1 else ("▼" if diff < -1 else "=")
            cmp_rows.append({
                "Hạng mục":   ITEM_NAMES[j],
                "x_EV (tỷ)":  f"{x_EV[j]:,.1f}",
                "x_SP (tỷ)":  f"{x_SP[j]:,.1f}",
                "Δ (SP−EV)":  f"{arrow} {abs(diff):,.1f}",
            })
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    st.divider()
    col_bar, col_radar = st.columns([1.6, 1.4])

    with col_bar:
        fig_cmp = go.Figure()
        for vals, name, col in [
            (x_EV, "EV", CHART_COLORS[0]),
            (x_SP, "SP", CHART_COLORS[1]),
        ]:
            fig_cmp.add_trace(go.Bar(
                name=name,
                x=[ITEM_NAMES[j] for j in ITEMS],
                y=[vals[j] for j in ITEMS],
                marker_color=col,
                text=[f"{vals[j]/1000:.1f}K" for j in ITEMS],
                textposition="outside",
            ))
        fig_cmp.update_layout(
            barmode="group",
            title="Phân bổ First-Stage: EV vs SP",
            yaxis_title="Tỷ VND",
            plot_bgcolor="#1e293b",
            paper_bgcolor="#1e293b",
            font_color="#f1f5f9",
            legend=dict(bgcolor="#0f172a"),
            height=400,
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    with col_radar:
        cats = [ITEM_NAMES[j] for j in ITEMS] + [ITEM_NAMES[ITEMS[0]]]
        max_v = max(max(x_EV.values()), max(x_SP.values()))
        fig_radar = go.Figure()
        for vals, name, col in [
            (x_EV, "EV", CHART_COLORS[0]),
            (x_SP, "SP", CHART_COLORS[1]),
        ]:
            r = [vals[j] / max_v for j in ITEMS] + [vals[ITEMS[0]] / max_v]
            fig_radar.add_trace(go.Scatterpolar(
                r=r, theta=cats, fill="toself",
                name=name, line_color=col,
            ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="#1e293b",
                radialaxis=dict(visible=True, color="#94a3b8"),
                angularaxis=dict(color="#f1f5f9"),
            ),
            paper_bgcolor="#1e293b",
            font_color="#f1f5f9",
            legend=dict(bgcolor="#0f172a"),
            title="Radar — Cơ cấu EV vs SP",
            height=400,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown(
        f'<div class="result-box">'
        f'<h4>📊 Nhận xét EV vs SP</h4>'
        f'<p>Z(EV) thực tế = <strong>{res.z_ev:,.1f} tỷ</strong> &nbsp;|&nbsp; '
        f'Z(SP) = <strong>{res.z_sp:,.1f} tỷ</strong><br>'
        f'Trong bài toán này x_EV = x_SP vì ràng buộc sàn (63%) và tech_floor (35%) '
        f'buộc cả hai mô hình về cùng đỉnh tối ưu. '
        f'<span class="status-ok">VSS = 0</span> — ràng buộc chiếm ưu thế hơn thông tin ngẫu nhiên.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### VSS & EVPI")

    st.markdown("""
| Chỉ số | Định nghĩa | Ý nghĩa |
|---|---|---|
| **Z(EV)** | Đánh giá x_EV qua recourse thực tế | Hiệu quả khi bỏ qua bất định |
| **Z(SP)** | Lợi ích Recourse Problem đầy đủ | Chuẩn với mô hình ngẫu nhiên |
| **Z(PI)** | Kỳ vọng lợi ích nếu biết trước kịch bản | Giới chặn trên lý thuyết |
| **VSS** | Z(SP) − Z(EV) | Giá trị của mô hình SP so với EV |
| **EVPI** | Z(PI) − Z(SP) | Sẵn lòng trả để biết tương lai |
""")

    st.divider()
    st.markdown("#### Z(PI) theo từng kịch bản")
    pi_rows = []
    for s in SCENARIOS:
        z = res.z_pi_per[s]
        pi_rows.append({
            "Kịch bản":  SCEN_NAMES[s],
            "p":         f"{PROB[s]:.2f}",
            "Z_PI (tỷ)": f"{z:,.1f}",
            "Z_PI × p":  f"{PROB[s]*z:,.1f}",
        })
    pi_rows.append({
        "Kịch bản":  "Kỳ vọng Z(PI)",
        "p":         "1.00",
        "Z_PI (tỷ)": "",
        "Z_PI × p":  f"{res.z_pi:,.1f}",
    })
    st.dataframe(pd.DataFrame(pi_rows), use_container_width=True, hide_index=True)

    st.divider()
    col_wf, col_kpi = st.columns([2, 1])

    with col_kpi:
        for lbl, val, color in [
            ("Z(EV)",               res.z_ev,  "#3b82f6"),
            ("Z(SP) — RP",          res.z_sp,  "#22c55e"),
            ("Z(PI) — Perfect Info", res.z_pi, "#f97316"),
            ("VSS = Z(SP)−Z(EV)",   res.vss,   "#22c55e"),
            ("EVPI = Z(PI)−Z(SP)",  res.evpi,  "#a855f7"),
        ]:
            st.markdown(
                f'<div class="result-box" style="border-color:{color};margin-bottom:6px">'
                f'<h4>{lbl}</h4>'
                f'<p style="color:{color}"><strong>{val:,.1f} tỷ VND</strong></p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with col_wf:
        z_vals = [res.z_ev, res.vss, res.z_sp, max(res.evpi, 0), res.z_pi]
        z_bot  = [0, res.z_ev, 0, res.z_sp, 0]
        z_lbls = ["Z(EV)", "VSS", "Z(SP)", "EVPI", "Z(PI)"]
        z_cols = [CHART_COLORS[0], CHART_COLORS[1], CHART_COLORS[2], CHART_COLORS[4], CHART_COLORS[3]]

        fig_wf = go.Figure()
        for lbl, bot, ht, col in zip(z_lbls, z_bot, z_vals, z_cols):
            fig_wf.add_trace(go.Bar(
                name=lbl, x=[lbl], y=[ht], base=bot,
                marker_color=col,
                text=[f"{ht:,.0f}"], textposition="outside",
                showlegend=False,
            ))
        fig_wf.update_layout(
            title="Waterfall: Z(EV) → Z(SP) → Z(PI)",
            yaxis_title="Tỷ VND",
            plot_bgcolor="#1e293b",
            paper_bgcolor="#1e293b",
            font_color="#f1f5f9",
            height=430,
            barmode="overlay",
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    if abs(res.vss) < 1:
        vss_text = (
            "Bằng 0 — ràng buộc sàn (63%) và tech_floor (35%) buộc cả EV lẫn SP "
            "về cùng nghiệm. Thông tin ngẫu nhiên không tạo thêm lợi ích so với bài toán xác định."
        )
    else:
        vss_text = f"Dùng SP thay EV mang lại thêm {res.vss:,.1f} tỷ lợi ích kỳ vọng."

    if abs(res.evpi) < 1:
        evpi_text = (
            "Bằng 0 — nghiệm SP đã đạt giới chặn Perfect Information. "
            "Không cần trả thêm chi phí dự báo kịch bản."
        )
    else:
        evpi_text = f"Sẵn sàng trả tối đa {res.evpi:,.1f} tỷ để biết trước kịch bản xảy ra."

    st.markdown(
        f'<div class="result-box">'
        f'<h4>💡 Diễn giải kết quả</h4>'
        f'<p><strong>VSS = {res.vss:,.1f} tỷ</strong>: {vss_text}<br>'
        f'<strong>EVPI = {res.evpi:,.1f} tỷ</strong>: {evpi_text}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("### Robust Optimization — Minimax Regret")
    st.markdown(
        "Tìm quyết định **x*** tối thiểu hoá **regret tối đa** (worst-case opportunity loss) "
        "qua tất cả kịch bản, **không** phụ thuộc vào xác suất kịch bản."
    )
    st.latex(r"\min_{x}\; R^* \quad\text{s.t.}\quad R^* \geq Z^{PI}(s) - Z(x,s) \;\forall s")

    st.divider()
    st.markdown("#### So sánh ba chiến lược First-Stage")

    three_rows = []
    for j in ITEMS:
        diff_sp_ev  = x_SP[j]  - x_EV[j]
        diff_rob_sp = x_ROB[j] - x_SP[j]
        three_rows.append({
            "Hạng mục":    ITEM_NAMES[j],
            "EV (tỷ)":     f"{x_EV[j]:,.0f}",
            "SP (tỷ)":     f"{x_SP[j]:,.0f}",
            "Robust (tỷ)": f"{x_ROB[j]:,.0f}",
            "SP vs EV":    f"{'▲' if diff_sp_ev > 1 else ('▼' if diff_sp_ev < -1 else '=')} {abs(diff_sp_ev):,.0f}",
            "Rob vs SP":   f"{'▲' if diff_rob_sp > 1 else ('▼' if diff_rob_sp < -1 else '=')} {abs(diff_rob_sp):,.0f}",
        })
    st.dataframe(pd.DataFrame(three_rows), use_container_width=True, hide_index=True)

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Z(EV)",           f"{res.z_ev:,.1f} tỷ")
    col_m2.metric("Z(SP)",           f"{res.z_sp:,.1f} tỷ")
    col_m3.metric("Z(Robust)",       f"{res.z_rob:,.1f} tỷ")
    col_m4.metric("Max Regret (R*)", f"{res.r_star:,.1f} tỷ", delta_color="inverse")

    st.divider()
    st.markdown("#### Regret từng kịch bản theo chiến lược")

    reg_rows = []
    for s in SCENARIOS:
        row = {"Kịch bản": SCEN_NAMES[s]}
        for strat in ["EV", "SP", "Robust"]:
            row[f"Regret {strat} (tỷ)"] = f"{res.regrets[s][strat]:,.1f}"
        reg_rows.append(row)
    reg_rows.append({
        "Kịch bản":            "Max Regret",
        "Regret EV (tỷ)":     f"{max(res.regrets[s]['EV'] for s in SCENARIOS):,.1f}",
        "Regret SP (tỷ)":     f"{max(res.regrets[s]['SP'] for s in SCENARIOS):,.1f}",
        "Regret Robust (tỷ)": f"{res.r_star:,.1f}",
    })
    st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

    col_rbar, col_radar = st.columns([1.6, 1.4])

    with col_rbar:
        fig_reg = go.Figure()
        for strat, col in [
            ("EV",     CHART_COLORS[0]),
            ("SP",     CHART_COLORS[1]),
            ("Robust", CHART_COLORS[3]),
        ]:
            fig_reg.add_trace(go.Bar(
                name=strat,
                x=[SCEN_NAMES[s] for s in SCENARIOS],
                y=[res.regrets[s][strat] for s in SCENARIOS],
                marker_color=col,
                text=[f"{res.regrets[s][strat]:,.0f}" for s in SCENARIOS],
                textposition="outside",
            ))
        fig_reg.update_layout(
            barmode="group",
            title="Regret theo Kịch bản — EV vs SP vs Robust",
            yaxis_title="Regret (tỷ VND)",
            plot_bgcolor="#1e293b",
            paper_bgcolor="#1e293b",
            font_color="#f1f5f9",
            legend=dict(bgcolor="#0f172a"),
            height=380,
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    with col_radar:
        cats3 = [ITEM_NAMES[j] for j in ITEMS] + [ITEM_NAMES[ITEMS[0]]]
        max_v3 = max(max(x_EV.values()), max(x_SP.values()), max(x_ROB.values()))
        fig_r3 = go.Figure()
        for vals, name, col in [
            (x_EV,  "EV",     CHART_COLORS[0]),
            (x_SP,  "SP",     CHART_COLORS[1]),
            (x_ROB, "Robust", CHART_COLORS[3]),
        ]:
            r = [vals[j] / max_v3 for j in ITEMS] + [vals[ITEMS[0]] / max_v3]
            fig_r3.add_trace(go.Scatterpolar(
                r=r, theta=cats3, fill="toself",
                name=name, line_color=col,
            ))
        fig_r3.update_layout(
            polar=dict(
                bgcolor="#1e293b",
                radialaxis=dict(visible=True, color="#94a3b8", range=[0, 1]),
                angularaxis=dict(color="#f1f5f9"),
            ),
            paper_bgcolor="#1e293b",
            font_color="#f1f5f9",
            legend=dict(bgcolor="#0f172a"),
            title="Radar — Cơ cấu 3 Chiến lược",
            height=380,
        )
        st.plotly_chart(fig_r3, use_container_width=True)

    if res.r_star < 1:
        rob_text = (
            "Với R* = 0, chiến lược SP đã là Robust-optimal — "
            "nghiệm tối ưu ngẫu nhiên đồng thời là tối ưu worst-case. "
            "Ràng buộc sàn và tech_floor tạo vùng khả thi đủ hẹp để loại bỏ sự đánh đổi."
        )
    else:
        rob_text = (
            f"Đánh đổi: Robust giảm lợi ích kỳ vọng xuống {res.z_rob:,.1f} tỷ "
            f"(thay vì {res.z_sp:,.1f} tỷ của SP) "
            f"để đổi lấy bảo vệ trước kịch bản xấu nhất."
        )

    st.markdown(
        f'<div class="result-box" style="border-color:#a855f7">'
        f'<h4>🛡️  Kết luận Minimax Regret</h4>'
        f'<p>Chiến lược <strong>Robust</strong> đảm bảo max regret '
        f'≤ <strong>{res.r_star:,.1f} tỷ</strong> trong mọi kịch bản.<br>'
        f'{rob_text}<br>'
        f'Lựa chọn chiến lược phụ thuộc vào mức độ <em>risk-averse</em> của nhà hoạch định chính sách.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
