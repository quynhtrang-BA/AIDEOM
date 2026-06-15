# -*- coding: utf-8 -*-
"""
pages/09_Bài_9_Lao_Động_AI.py
BÀI 9 — Phân bổ ngân sách AI & Đào tạo lại 8 ngành
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd

from modules.utils import (
    page_config, inject_css, page_header, sidebar_info,
    COLORS, CHART_COLORS,
)
from modules.bai9_logic import (
    get_dataframe, solve_lp,
    analyze_sector2_threshold, get_sankey_data, compare_solutions,
    BUDGET, SECTOR_CAP, SECTOR_FLOOR,
)

# ── Cấu hình trang ────────────────────────────────────────────────────────────
page_config("Bài 9 — Lao động & AI", "🤖")
inject_css()
sidebar_info()

page_header(
    "BÀI 9",
    "Phân bổ Ngân sách AI & Đào tạo lại — 8 ngành",
    "Tối thiểu hóa thất nghiệp công nghệ · Cân bằng đầu tư AI vs tái đào tạo lao động Việt Nam",
)

# ── Sidebar tham số ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("---")
    st.markdown("#### ⚙️ Tham số mô hình")
    budget_input = st.number_input(
        "Ngân sách tổng (tỷ đồng)", value=int(BUDGET), step=1000,
        min_value=5000, max_value=100000,
    )
    cap_pct = st.slider("Trần ngân sách mỗi ngành (%)", 10, 50, 30, step=5)
    floor_input = st.number_input(
        "Sàn tối thiểu mỗi ngành (tỷ)", value=int(SECTOR_FLOOR),
        step=50, min_value=0, max_value=1000,
    )

# ── Tính toán (cache theo tham số) ────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def compute_all(budget, cap_pct_val, floor_val):
    import importlib, modules.bai9_logic as bmod
    # Override constants dynamically
    bmod.BUDGET       = float(budget)
    bmod.SECTOR_CAP   = cap_pct_val / 100.0 * float(budget)
    bmod.SECTOR_FLOOR = float(floor_val)

    df = get_dataframe()
    r_base = solve_lp(df, add_5pct_cap=False)
    r_5pct = solve_lp(df, add_5pct_cap=True)
    s2     = analyze_sector2_threshold(df)
    return df, r_base, r_5pct, s2

df, r_base, r_5pct, s2 = compute_all(budget_input, cap_pct, floor_input)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 9.4.1 Phân bổ tối ưu",
    "📐 9.4.2 Ngưỡng đào tạo",
    "🔀 9.4.3 Dịch chuyển lao động",
    "🛡️ 9.4.4 Ràng buộc 5%",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CÂU 9.4.1: PHÂN BỔ TỐI ƯU
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if not r_base["success"]:
        st.error(f"❌ LP không tìm được nghiệm: {r_base.get('message','')}")
        st.stop()

    res_df = r_base["res_df"]
    total_nj   = r_base["total_netjob"]
    total_bud  = r_base["total_budget"]

    # ── Metrics tổng quan ──────────────────────────────────────────────────
    st.markdown("#### 📊 Tổng quan kết quả tối ưu")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng NetJob tối đa",  f"{total_nj:,.0f}", "việc làm ròng")
    m2.metric("Ngân sách sử dụng",   f"{total_bud:,.0f} tỷ",
              f"/ {budget_input:,} tỷ")
    m3.metric("Tổng việc mới (NewJob)",
              f"{res_df['NewJob'].sum():,.0f}", "việc")
    m4.metric("Tổng bị thay thế",
              f"{res_df['DisplacedJob'].sum():,.0f}", "việc")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Bảng kết quả chi tiết ─────────────────────────────────────────────
    st.markdown("#### 📋 Bảng phân bổ tối ưu theo ngành")

    display_df = res_df[["Icon", "Ngành", "x_AI (tỷ)", "x_H (tỷ)", "Tổng (tỷ)",
                          "NewJob", "UpgradeJob", "DisplacedJob", "NetJob", "%AI"]].copy()
    display_df.insert(0, "STT", range(1, len(display_df)+1))

    # Style bảng
    def color_netjob(val):
        if isinstance(val, (int, float)):
            color = "#22c55e" if val > 0 else "#ef4444"
            return f"color: {color}; font-weight: bold"
        return ""

    styled = (
        display_df.style
        .format({
            "x_AI (tỷ)":  "{:,.0f}",
            "x_H (tỷ)":   "{:,.0f}",
            "Tổng (tỷ)":  "{:,.0f}",
            "NewJob":      "{:,.0f}",
            "UpgradeJob":  "{:,.0f}",
            "DisplacedJob":"{:,.0f}",
            "NetJob":      "{:,.0f}",
            "%AI":         "{:.1f}%",
        })
        .applymap(color_netjob, subset=["NetJob"])
        .set_properties(**{"background-color": COLORS["card"], "color": COLORS["text"]})
        .set_table_styles([{
            "selector": "th",
            "props": [("background-color", COLORS["bg"]), ("color", COLORS["muted"]),
                      ("font-size", "0.8rem"), ("text-transform", "uppercase")]
        }])
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Biểu đồ grouped bar: xAI vs xH ───────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        fig_alloc = go.Figure()
        short_names = [n.replace("CN chế biến chế tạo", "CN chế biến")
                        .replace("Nông-Lâm-Thủy sản", "Nông-Lâm-TS")
                        .replace("Tài chính-Ngân hàng", "Tài chính-NH")
                        .replace("Logistics-Vận tải", "Logistics")
                        .replace("CNTT-Truyền thông", "CNTT")
                        .replace("Giáo dục-Đào tạo", "Giáo dục")
                        .replace("Bán buôn-bán lẻ", "Bán lẻ")
                       for n in res_df["Ngành"]]
        fig_alloc.add_trace(go.Bar(
            name="Đầu tư AI (x_AI)",
            x=short_names, y=res_df["x_AI (tỷ)"],
            marker_color=CHART_COLORS[0],
            text=res_df["x_AI (tỷ)"].apply(lambda v: f"{v:,.0f}"),
            textposition="inside", textfont_size=10,
        ))
        fig_alloc.add_trace(go.Bar(
            name="Đào tạo lại (x_H)",
            x=short_names, y=res_df["x_H (tỷ)"],
            marker_color=CHART_COLORS[1],
            text=res_df["x_H (tỷ)"].apply(lambda v: f"{v:,.0f}"),
            textposition="inside", textfont_size=10,
        ))
        fig_alloc.update_layout(
            title="Phân bổ ngân sách AI vs Đào tạo (tỷ đồng)",
            barmode="stack",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color=COLORS["text"],
            legend=dict(orientation="h", y=-0.2),
            height=380,
            margin=dict(t=50, b=60, l=40, r=20),
            xaxis=dict(tickfont_size=10, gridcolor=COLORS["border"]),
            yaxis=dict(gridcolor=COLORS["border"], title="Tỷ đồng"),
        )
        st.plotly_chart(fig_alloc, use_container_width=True)

    with col_right:
        fig_job = go.Figure()
        fig_job.add_trace(go.Bar(
            name="NewJob",      x=short_names, y=res_df["NewJob"],
            marker_color=CHART_COLORS[1],
        ))
        fig_job.add_trace(go.Bar(
            name="UpgradeJob",  x=short_names, y=res_df["UpgradeJob"],
            marker_color=CHART_COLORS[3],
        ))
        fig_job.add_trace(go.Bar(
            name="DisplacedJob (−)", x=short_names, y=-res_df["DisplacedJob"],
            marker_color=CHART_COLORS[4],
        ))
        fig_job.update_layout(
            title="Cấu trúc việc làm theo ngành",
            barmode="relative",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color=COLORS["text"],
            legend=dict(orientation="h", y=-0.2),
            height=380,
            margin=dict(t=50, b=60, l=40, r=20),
            xaxis=dict(tickfont_size=10, gridcolor=COLORS["border"]),
            yaxis=dict(gridcolor=COLORS["border"], title="Việc làm", zeroline=True,
                       zerolinecolor=COLORS["border"]),
        )
        st.plotly_chart(fig_job, use_container_width=True)

    # ── NetJob waterfall ───────────────────────────────────────────────────
    fig_wf = go.Figure(go.Waterfall(
        name="NetJob", orientation="v",
        x=[f"{row['Icon']} {row['Ngành']}" for _, row in res_df.iterrows()] + ["TỔNG"],
        measure=["relative"] * len(res_df) + ["total"],
        y=list(res_df["NetJob"]) + [None],
        connector={"line": {"color": COLORS["border"]}},
        increasing={"marker": {"color": CHART_COLORS[1]}},
        decreasing={"marker": {"color": CHART_COLORS[4]}},
        totals={"marker": {"color": CHART_COLORS[0]}},
        text=[f"{v:,.0f}" for v in res_df["NetJob"]] + [f"{total_nj:,.0f}"],
        textposition="outside",
    ))
    fig_wf.update_layout(
        title="Waterfall — NetJob ròng từng ngành & tổng tích lũy",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=COLORS["text"],
        height=380,
        margin=dict(t=50, b=40, l=40, r=20),
        xaxis=dict(tickfont_size=10, gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], title="Việc làm"),
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    # ── Kết luận result-box ────────────────────────────────────────────────
    st.markdown(f"""
<div class="result-box">
    <h4>✅ Kết luận Câu 9.4.1</h4>
    <p>
    Nghiệm tối ưu (HiGHS LP) với ngân sách <strong style="color:{COLORS['text']}">{budget_input:,} tỷ đồng</strong>
    tạo ra tổng <strong style="color:{CHART_COLORS[1]}">{total_nj:,.0f} NetJob</strong> ròng.
    Ngân sách sử dụng <strong>{total_bud:,.0f}/{budget_input:,} tỷ</strong> (100%).
    Ràng buộc đa dạng hóa (trần {cap_pct}%, sàn {floor_input:,} tỷ/ngành) ngăn dồn toàn bộ vào 1 ngành.
    Ngành <strong style="color:{CHART_COLORS[0]}">CNTT-Truyền thông</strong> &
    <strong style="color:{CHART_COLORS[0]}">Tài chính-Ngân hàng</strong>
    có hệ số coef_AI cao nhất, hưởng phân bổ AI ưu tiên.
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CÂU 9.4.2: NGƯỠNG ĐÀO TẠO TỐI THIỂU NGÀNH 2
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### 📐 Ngưỡng x_H tối thiểu — Ngành 2: CN chế biến chế tạo")

    # Metrics hệ số
    c1_, c2_, c3_, c4_ = st.columns(4)
    c1_.metric("a₁ (AI → NewJob)", f"{s2['a1']:.1f}", "việc/tỷ đồng")
    c2_.metric("c₁·risk (AI → Displaced)", f"{s2['c1']*s2['risk_dec']:.2f}",
               f"= {s2['c1']}×{s2['risk']}%")
    c3_.metric("coef_AI = a₁ − c₁·risk", f"{s2['coef_AI']:.3f}",
               "✅ Dương" if s2['coef_AI'] >= 0 else "⚠️ Âm")
    c4_.metric("coef_H = a₂ + b₁", f"{s2['coef_H']:.1f}", "việc/tỷ đồng")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Result boxes ──────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        if not s2["netjob_binding"]:
            st.markdown(f"""
<div class="result-box">
    <h4>🔍 Ràng buộc NetJob ≥ 0</h4>
    <p>
    <strong style="color:{CHART_COLORS[1]}">coef_AI = {s2['coef_AI']:.3f} > 0</strong> →
    Đầu tư AI ở ngành 2 tự thân đã tạo nhiều việc mới hơn số việc mất
    (<em>a₁={s2['a1']} > c₁·risk={s2['c1']*s2['risk_dec']:.2f}</em>).<br>
    <strong>x_H_min = 0</strong> (về điều kiện NetJob ≥ 0).
    </p>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="result-box">
    <h4>⚠️ Ràng buộc NetJob ≥ 0</h4>
    <p>
    coef_AI = {s2['coef_AI']:.3f} &lt; 0 →
    <strong>x_H ≥ {s2['x_H_netjob']:,.0f} tỷ</strong> khi x_AI = {budget_input:,} tỷ.
    </p>
</div>
""", unsafe_allow_html=True)

    with col_b:
        st.markdown(f"""
<div class="result-box">
    <h4>⚙️ Ràng buộc RetrainingCapacity</h4>
    <p>
    DisplacedJob₂ ≤ d₁·x_H₂ &nbsp;⟺&nbsp;
    c₁·risk·x_AI₂ ≤ d₁·x_H₂<br>
    Với x_AI₂ = {budget_input:,} tỷ (worst-case):<br>
    <strong style="color:{CHART_COLORS[2]}">x_H₂ ≥ {s2['x_H_retrain_worstcase']:,.1f} tỷ đồng</strong><br>
    <em>(= {s2['c1']}×{s2['risk_dec']:.2f}×{budget_input:,} / {s2['d1']})</em>
    </p>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Biểu đồ sensitivity ───────────────────────────────────────────────
    xai_r  = s2["xai_range"]
    xh_ret = s2["xh_min_retrain"]
    xh_nj  = s2["xh_min_netjob"]
    xh_eff = np.maximum(xh_ret, xh_nj)  # ràng buộc binding thực tế

    fig_s2 = go.Figure()
    fig_s2.add_trace(go.Scatter(
        x=xai_r, y=xh_ret, mode="lines", name="x_H min (RetrainingCap)",
        line=dict(color=CHART_COLORS[2], width=2.5),
        fill="tozeroy", fillcolor="rgba(249,115,22,0.08)",
    ))
    if s2["netjob_binding"]:
        fig_s2.add_trace(go.Scatter(
            x=xai_r, y=xh_nj, mode="lines", name="x_H min (NetJob ≥ 0)",
            line=dict(color=CHART_COLORS[4], width=2, dash="dash"),
        ))
    fig_s2.add_trace(go.Scatter(
        x=xai_r, y=xh_eff, mode="lines", name="x_H min (ràng buộc binding)",
        line=dict(color=CHART_COLORS[0], width=3),
    ))
    # Điểm nghiệm tối ưu câu 9.4.1
    opt_xai = r_base["xAI"][1]
    opt_xh  = r_base["xH"][1]
    fig_s2.add_trace(go.Scatter(
        x=[opt_xai], y=[opt_xh], mode="markers",
        name=f"Nghiệm tối ưu 9.4.1 ({opt_xai:,.0f}, {opt_xh:,.0f})",
        marker=dict(color=CHART_COLORS[1], size=12, symbol="star"),
    ))
    fig_s2.add_annotation(
        x=opt_xai, y=opt_xh,
        text=f"★ ({opt_xai:,.0f} tỷ, {opt_xh:,.0f} tỷ)",
        showarrow=True, arrowhead=2,
        arrowcolor=CHART_COLORS[1], font=dict(color=CHART_COLORS[1], size=11),
        bgcolor=COLORS["card"], bordercolor=COLORS["border"], borderpad=4,
    )
    fig_s2.update_layout(
        title="Sensitivity: x_H_min theo x_AI — Ngành 2 (CN chế biến chế tạo)",
        xaxis_title="x_AI₂ (tỷ đồng)",
        yaxis_title="x_H₂ tối thiểu (tỷ đồng)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=COLORS["text"],
        legend=dict(orientation="h", y=-0.25),
        height=420,
        margin=dict(t=60, b=80, l=60, r=20),
        xaxis=dict(gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"]),
    )
    st.plotly_chart(fig_s2, use_container_width=True)

    # ── Bảng hệ số tất cả ngành ───────────────────────────────────────────
    st.markdown("#### 📋 Hệ số coef_AI và coef_H toàn bộ 8 ngành")
    coef_df = df[["Icon", "Ngành", "a1", "c1", "risk", "coef_AI", "a2", "b1", "coef_H"]].copy()
    coef_df["risk"] = coef_df["risk"].astype(str) + "%"
    coef_df["c1·risk"] = (df["c1"] * df["risk_dec"]).round(2)
    styled_coef = (
        coef_df.style
        .format({"a1": "{:.1f}", "c1": "{:.1f}", "coef_AI": "{:.3f}",
                 "a2": "{:.1f}", "b1": "{:.1f}", "coef_H": "{:.1f}", "c1·risk": "{:.2f}"})
        .applymap(lambda v: f"color:{CHART_COLORS[1]};font-weight:bold" if isinstance(v, float) and v > 0
                  else (f"color:{CHART_COLORS[4]};font-weight:bold" if isinstance(v, float) and v < 0 else ""),
                  subset=["coef_AI"])
        .set_properties(**{"background-color": COLORS["card"], "color": COLORS["text"]})
        .set_table_styles([{"selector": "th",
                            "props": [("background-color", COLORS["bg"]),
                                      ("color", COLORS["muted"]), ("font-size", "0.8rem")]}])
    )
    st.dataframe(styled_coef, use_container_width=True, hide_index=True)

    st.markdown(f"""
<div class="result-box">
    <h4>✅ Kết luận Câu 9.4.2</h4>
    <p>
    CN chế biến chế tạo có <strong>risk = {s2['risk']}%</strong> (cao thứ 2) nhưng
    <strong style="color:{CHART_COLORS[1]}">coef_AI = {s2['coef_AI']:.3f} > 0</strong>
    (a₁={s2['a1']} > c₁·risk={s2['c1']*s2['risk_dec']:.2f}),
    nghĩa là đầu tư AI thuần vẫn tạo NetJob dương — <em>không cần ngưỡng x_H tối thiểu
    để thỏa NetJob ≥ 0</em>.
    Tuy nhiên, ràng buộc <strong>RetrainingCapacity</strong> đòi hỏi x_H₂ ≥ c₁·risk·x_AI₂/d₁
    (tăng tuyến tính theo x_AI₂). Với nghiệm tối ưu câu 9.4.1,
    x_H₂ = <strong>{opt_xh:,.0f} tỷ</strong> ≥ ngưỡng {s2['c1']*s2['risk_dec']*opt_xai/s2['d1']:,.1f} tỷ ✅.
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — CÂU 9.4.3: SANKEY DỊCH CHUYỂN LAO ĐỘNG
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("#### 🔀 Dịch chuyển lao động — Ngành 1 (Nông-Lâm-TS), 3 (Xây dựng), 4 (Bán lẻ)")

    sk = get_sankey_data(r_base["res_df"])

    fig_sk = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            label=sk["labels"],
            color=sk["node_colors"],
            pad=20, thickness=18,
            line=dict(color=COLORS["border"], width=0.5),
        ),
        link=dict(
            source=sk["source"],
            target=sk["target"],
            value=sk["value"],
            color=sk["link_colors"],
        ),
    )])
    fig_sk.update_layout(
        title="Sankey — Luồng dịch chuyển lao động 3 ngành dễ bị ảnh hưởng",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], size=12),
        height=480,
        margin=dict(t=60, b=40, l=20, r=20),
    )
    st.plotly_chart(fig_sk, use_container_width=True)

    # ── Bảng chi tiết 3 ngành ─────────────────────────────────────────────
    st.markdown("#### 📋 Chi tiết số liệu 3 ngành (từ nghiệm câu 9.4.1)")
    v_df = r_base["res_df"].iloc[[0, 2, 3]][[
        "Icon", "Ngành", "x_AI (tỷ)", "x_H (tỷ)", "NewJob",
        "UpgradeJob", "DisplacedJob", "NetJob",
    ]].copy()
    v_df["→ Đào tạo lại (60%)"] = (v_df["DisplacedJob"] * 0.6).round(0)
    v_df["→ Tạm thất nghiệp (40%)"] = (v_df["DisplacedJob"] * 0.4).round(0)

    styled_v = (
        v_df.style
        .format({c: "{:,.0f}" for c in v_df.columns if c not in ["Icon","Ngành"]})
        .applymap(lambda v: f"color:{CHART_COLORS[1]};font-weight:bold"
                  if isinstance(v, float) and v > 0 else "", subset=["NetJob"])
        .set_properties(**{"background-color": COLORS["card"], "color": COLORS["text"]})
        .set_table_styles([{"selector": "th",
                            "props": [("background-color", COLORS["bg"]),
                                      ("color", COLORS["muted"]), ("font-size","0.8rem")]}])
    )
    st.dataframe(styled_v, use_container_width=True, hide_index=True)

    # ── Stacked bar 3 ngành ───────────────────────────────────────────────
    v3_names   = ["🌾 Nông-Lâm-TS", "🏗️ Xây dựng", "🛒 Bán buôn-bán lẻ"]
    v3_rows    = r_base["res_df"].iloc[[0, 2, 3]]
    retrain60  = (v3_rows["DisplacedJob"] * 0.6).values
    unemp40    = (v3_rows["DisplacedJob"] * 0.4).values
    keep_up    = v3_rows["UpgradeJob"].values
    new_jobs   = v3_rows["NewJob"].values

    fig_v3 = go.Figure()
    fig_v3.add_trace(go.Bar(name="Việc làm mới (NewJob)",  x=v3_names, y=new_jobs,
                             marker_color=CHART_COLORS[1]))
    fig_v3.add_trace(go.Bar(name="Giữ việc (UpgradeJob)",  x=v3_names, y=keep_up,
                             marker_color=CHART_COLORS[3]))
    fig_v3.add_trace(go.Bar(name="→ Đào tạo lại (60%)",    x=v3_names, y=-retrain60,
                             marker_color=CHART_COLORS[5]))
    fig_v3.add_trace(go.Bar(name="→ Tạm thất nghiệp (40%)",x=v3_names, y=-unemp40,
                             marker_color=CHART_COLORS[4]))
    fig_v3.update_layout(
        title="Cấu trúc dịch chuyển lao động — 3 ngành dễ bị ảnh hưởng",
        barmode="relative",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=COLORS["text"],
        legend=dict(orientation="h", y=-0.25),
        height=380,
        margin=dict(t=50, b=80, l=60, r=20),
        xaxis=dict(gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], title="Việc làm", zeroline=True,
                   zerolinecolor=COLORS["muted"]),
    )
    st.plotly_chart(fig_v3, use_container_width=True)

    total_disp_3 = v3_rows["DisplacedJob"].sum()
    st.markdown(f"""
<div class="result-box">
    <h4>✅ Kết luận Câu 9.4.3</h4>
    <p>
    Ba ngành dễ bị ảnh hưởng tạo tổng
    <strong style="color:{CHART_COLORS[4]}">{total_disp_3:,.0f} lao động bị thay thế</strong>.
    Giả định <strong>60% ({total_disp_3*0.6:,.0f} người)</strong> được
    chuyển sang đào tạo lại để làm việc tại CNTT/Logistics —
    những ngành có NetJob dương mạnh và nhu cầu lao động mới cao.
    <strong>40% ({total_disp_3*0.4:,.0f} người)</strong> tạm thất nghiệp trong thời gian đào tạo.
    Cơ chế UpgradeJob (nâng cấp kỹ năng tại chỗ) giữ lại
    <strong style="color:{CHART_COLORS[1]}">{v3_rows['UpgradeJob'].sum():,.0f} lao động</strong>
    trong ngành cũ.
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — CÂU 9.4.4: RÀNG BUỘC 5%
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### 🛡️ Thêm ràng buộc: DisplacedJob_i ≤ 5% × L_i")

    if not r_5pct["success"]:
        st.error("❌ LP với ràng buộc 5% không tìm được nghiệm (Infeasible).")
        st.markdown("""
<div class="result-box">
    <h4>⚠️ Bài toán trở nên vô nghiệm</h4>
    <p>Ràng buộc 5% quá chặt với tham số ngân sách/sàn hiện tại.
    Thử giảm sàn mỗi ngành hoặc tăng ngân sách tổng ở sidebar.</p>
</div>
""", unsafe_allow_html=True)
    else:
        nj_base = r_base["total_netjob"]
        nj_5pct = r_5pct["total_netjob"]
        delta    = nj_5pct - nj_base

        # ── Metrics so sánh ───────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("NetJob (gốc 9.4.1)",   f"{nj_base:,.0f}", "không có ràng buộc 5%")
        m2.metric("NetJob (có 5% cap)",    f"{nj_5pct:,.0f}",
                  f"{delta:+,.0f}" if abs(delta) > 1 else "Không đổi ✅")
        m3.metric("Chi phí ràng buộc",
                  f"{abs(delta):,.0f} việc" if abs(delta) > 1 else "0",
                  "NetJob mất đi" if delta < -1 else "Miễn phí")
        binding_count = sum(
            r_5pct["res_df"].loc[i, "DisplacedJob"] >= 0.05 * df.loc[i, "L"] * 1_000_000 * 0.999
            for i in range(len(df))
        )
        m4.metric("Ngành bị ràng buộc (binding)", str(binding_count), "ngành")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Bảng so sánh ─────────────────────────────────────────────────
        st.markdown("#### 📋 So sánh phân bổ: Baseline vs 5% Cap")
        comp_df = compare_solutions(r_base, r_5pct)

        # Friendly display
        disp_comp = pd.DataFrame({
            "Icon":       df["Icon"],
            "Ngành":      df["Ngành"],
            "xAI base":   comp_df["xAI_base"].round(0),
            "xAI 5%":     comp_df["xAI_5pct"].round(0),
            "Δ xAI":      (comp_df["xAI_5pct"] - comp_df["xAI_base"]).round(0),
            "xH base":    comp_df["xH_base"].round(0),
            "xH 5%":      comp_df["xH_5pct"].round(0),
            "Displaced base": comp_df["Disp_base"].round(0),
            "Displaced 5%":   comp_df["Disp_5pct"].round(0),
            "Trần 5%×L":  (0.05 * df["L"] * 1_000_000).round(0),
            "NJ base":    comp_df["NJ_base"].round(0),
            "NJ 5%":      comp_df["NJ_5pct"].round(0),
            "Δ NetJob":   comp_df["ΔNetJob"].round(0),
        })

        def color_delta(val):
            if isinstance(val, float):
                if val > 0: return f"color:{CHART_COLORS[1]};font-weight:bold"
                if val < 0: return f"color:{CHART_COLORS[4]};font-weight:bold"
            return ""

        styled_comp = (
            disp_comp.style
            .format({c: "{:,.0f}" for c in disp_comp.columns if c not in ["Icon","Ngành"]})
            .applymap(color_delta, subset=["Δ xAI", "Δ NetJob"])
            .set_properties(**{"background-color": COLORS["card"], "color": COLORS["text"]})
            .set_table_styles([{"selector": "th",
                                "props": [("background-color", COLORS["bg"]),
                                          ("color", COLORS["muted"]), ("font-size","0.8rem")]}])
        )
        st.dataframe(styled_comp, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Biểu đồ so sánh Displaced vs Trần ───────────────────────────
        col_l, col_r = st.columns(2)

        with col_l:
            cap5_vals  = [0.05 * df.loc[i, "L"] * 1_000_000 for i in range(len(df))]
            disp_base  = r_base["res_df"]["DisplacedJob"].tolist()
            disp_5pct_ = r_5pct["res_df"]["DisplacedJob"].tolist()
            short_n    = [f"{row['Icon']} {row['Ngành'][:12]}" for _, row in df.iterrows()]

            fig_cap = go.Figure()
            fig_cap.add_trace(go.Bar(name="Displaced (gốc)", x=short_n, y=disp_base,
                                      marker_color=CHART_COLORS[2], opacity=0.7))
            fig_cap.add_trace(go.Bar(name="Displaced (5% cap)", x=short_n, y=disp_5pct_,
                                      marker_color=CHART_COLORS[0]))
            fig_cap.add_trace(go.Scatter(
                name="Trần 5%×L_i", x=short_n, y=cap5_vals,
                mode="lines+markers",
                line=dict(color=CHART_COLORS[4], width=2.5, dash="dot"),
                marker=dict(size=8, symbol="diamond"),
            ))
            fig_cap.update_layout(
                title="DisplacedJob vs Trần 5%×L_i",
                barmode="group",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color=COLORS["text"],
                legend=dict(orientation="h", y=-0.25),
                height=400,
                margin=dict(t=50, b=80, l=60, r=20),
                xaxis=dict(tickfont_size=9, gridcolor=COLORS["border"]),
                yaxis=dict(gridcolor=COLORS["border"], title="Việc làm"),
            )
            st.plotly_chart(fig_cap, use_container_width=True)

        with col_r:
            # NetJob so sánh
            nj_base_arr = r_base["res_df"]["NetJob"].tolist()
            nj_5pct_arr = r_5pct["res_df"]["NetJob"].tolist()

            fig_nj = go.Figure()
            fig_nj.add_trace(go.Bar(name="NetJob (gốc)", x=short_n, y=nj_base_arr,
                                     marker_color=CHART_COLORS[1], opacity=0.7))
            fig_nj.add_trace(go.Bar(name="NetJob (5% cap)", x=short_n, y=nj_5pct_arr,
                                     marker_color=CHART_COLORS[0]))
            fig_nj.update_layout(
                title="So sánh NetJob: Baseline vs 5% Cap",
                barmode="group",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color=COLORS["text"],
                legend=dict(orientation="h", y=-0.25),
                height=400,
                margin=dict(t=50, b=80, l=60, r=20),
                xaxis=dict(tickfont_size=9, gridcolor=COLORS["border"]),
                yaxis=dict(gridcolor=COLORS["border"], title="Việc làm", zeroline=True,
                           zerolinecolor=COLORS["muted"]),
            )
            st.plotly_chart(fig_nj, use_container_width=True)

        # ── Kết luận ──────────────────────────────────────────────────────
        if abs(delta) < 1:
            conclusion_text = f"""
Bài toán <strong class="status-ok">VẪN KHẢ THI (Optimal)</strong>.
Tổng NetJob <strong>KHÔNG ĐỔI</strong> ({nj_base:,.0f} việc) vì nghiệm tối ưu gốc
đã không khai thác x_AI đến mức gây DisplacedJob vượt 5% lao động ở bất kỳ ngành nào.
Ràng buộc 5% <em>không binding</em> tại nghiệm tối ưu — chính sách này có thể
được áp dụng <strong>miễn phí</strong> về mặt hiệu quả kinh tế.
"""
        else:
            conclusion_text = f"""
Bài toán <strong class="status-ok">VẪN KHẢ THI (Optimal)</strong>.
Tổng NetJob <strong style="color:{CHART_COLORS[4]}">giảm {abs(delta):,.0f} việc</strong>
(từ {nj_base:,.0f} → {nj_5pct:,.0f}) do ràng buộc 5% <em>có binding</em> ở một số ngành,
buộc mô hình hạn chế tự động hóa nhanh và phân bổ lại ngân sách sang đào tạo.
Chi phí cơ hội: {abs(delta)/nj_base*100:.2f}% NetJob để đổi lấy bảo vệ xã hội.
"""
        st.markdown(f"""
<div class="result-box">
    <h4>✅ Kết luận Câu 9.4.4</h4>
    <p>{conclusion_text}</p>
</div>
""", unsafe_allow_html=True)