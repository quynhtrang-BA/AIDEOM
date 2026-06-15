# -*- coding: utf-8 -*-
"""
pages/04_Bài_4_LP_Ngành_Vùng.py
BÀI 4 — LP tối ưu phân bổ ngân sách ngành-vùng có ràng buộc C5
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from modules.utils import page_config, inject_css, page_header, sidebar_info, COLORS, CHART_COLORS

page_config("Bài 4 — LP Ngành-Vùng", "🟢")
inject_css()
sidebar_info()

page_header(
    "BÀI 4",
    "LP Tối ưu Ngành-Vùng (PuLP & CVXPY)",
    "Phân bổ 50.000 tỷ VND tối ưu theo ngành × vùng — ràng buộc C5 công bằng, so sánh solver, heatmap, chi phí công bằng"
)

# ── Chạy model một lần, cache kết quả ────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Đang giải mô hình LP…")
def load_results():
    from modules.bai4_logic import get_results
    return get_results()

res = load_results()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "⚖️ Câu 4.4.1 — Mô hình C5",
    "🔁 Câu 4.4.2 — PuLP vs CVXPY",
    "🗺️ Câu 4.4.3 — Heatmap",
    "💸 Câu 4.4.4 — Chi phí công bằng",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MÔ HÌNH C5 (PuLP)
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### ⚖️ Mô hình tối ưu LP có ràng buộc C5 (PuLP)")

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng ngân sách", "50.000 tỷ VND")
    c2.metric("Z* tối ưu (PuLP)", f"{res['z_co']:,.0f}")
    c3.metric("Trạng thái", res["status_pulp"])
    c4.metric("λ công bằng", "0.65")

    st.markdown("<br>", unsafe_allow_html=True)

    # Bảng phân bổ
    st.markdown('<div class="result-box"><h4>📋 Bảng phân bổ ngân sách tối ưu — PuLP (đơn vị: tỷ VND)</h4></div>',
                unsafe_allow_html=True)

    df_show = res["df_pulp"].copy()
    st.dataframe(
        df_show.style
            .format("{:,.1f}")
            .background_gradient(cmap="YlOrRd", subset=list(df_show.columns[:-1]))
            .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Kiểm tra C5
    st.markdown('<div class="result-box"><h4>✅ Kiểm tra ràng buộc công bằng C5 (CĐS Doanh nghiệp)</h4></div>',
                unsafe_allow_html=True)

    df_c5 = res["df_c5_pulp"].copy()
    st.dataframe(
        df_c5.style.set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True, hide_index=True,
    )

    st.markdown(
        f'<div class="result-box"><h4>Tóm tắt</h4>'
        f'<p>maxD = <strong style="color:{CHART_COLORS[0]}">{res["maxD_pulp"]:.2f}</strong> &nbsp;|&nbsp; '
        f'Ngưỡng λ = <strong style="color:{CHART_COLORS[1]}">0.65</strong> &nbsp;|&nbsp; '
        f'Tổng NS sử dụng = <strong style="color:{CHART_COLORS[2]}">'
        f'{res["mat_co"].sum():,.1f} / 50.000</strong> tỷ VND</p></div>',
        unsafe_allow_html=True,
    )

    # Mô tả mô hình
    with st.expander("📐 Cấu trúc mô hình LP — 5 ràng buộc chính sách"):
        st.markdown("""
**Biến quyết định:** `x[v][h]` — ngân sách phân bổ cho vùng `v`, hạng mục `h` (≥ 0)

**Hàm mục tiêu:**
$$\\max Z = \\sum_{v} \\sum_{h} \\beta_{vh} \\cdot x_{vh}$$

| Ký hiệu | Ràng buộc | Mô tả |
|---------|-----------|-------|
| C1 | $\\sum x_{vh} \\leq 50.000$ | Tổng ngân sách quốc gia |
| C2 | $\\sum_h x_{vh} \\geq 5.000$ | Ngân sách tối thiểu mỗi vùng |
| C3 | $\\sum_h x_{vh} \\leq 12.000$ | Ngân sách tối đa mỗi vùng |
| C4 | $\\sum_v x_{v,\\text{NhanLuc}} \\geq 12.000$ | Sàn nhân lực số toàn quốc |
| C5 | $d_v \\geq \\lambda \\cdot \\max_v d_v$ | Công bằng điểm số hóa (λ = 0.65) |

với $d_v = \\text{điểm}_{v}^{0} + \\gamma \\cdot x_{v,\\text{CDS\\_DN}}$, $\\gamma = 0.002$
""")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SO SÁNH PuLP vs CVXPY
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🔁 So sánh kết quả PuLP và CVXPY")

    # KPI so sánh
    c1, c2, c3 = st.columns(3)
    c1.metric("Z* PuLP",  f"{res['z_co']:,.2f}")
    c2.metric("Z* CVXPY", f"{res['z_cvx']:,.2f}",
              delta=f"{res['z_cvx'] - res['z_co']:+.2f}")
    match = abs(res["z_co"] - res["z_cvx"]) < 1.0
    c3.metric("Kết quả", "✅ Giống nhau" if match else "⚠️ Khác nhau")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="result-box"><h4>📋 Phân bổ PuLP (tỷ VND)</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df_pulp"].style.format("{:,.1f}")
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True,
        )

    with col_r:
        st.markdown('<div class="result-box"><h4>📋 Phân bổ CVXPY (tỷ VND)</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df_cvx"].style.format("{:,.1f}")
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Kiểm tra C5 CVXPY
    st.markdown('<div class="result-box"><h4>✅ Kiểm tra ràng buộc C5 — CVXPY</h4></div>',
                unsafe_allow_html=True)
    st.dataframe(
        res["df_c5_cvx"].style.set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True, hide_index=True,
    )

    # Chênh lệch phân bổ
    import pandas as pd
    import numpy as np
    diff_mat = res["mat_co"] - res["mat_cvx"]
    max_diff = np.max(np.abs(diff_mat))

    st.markdown("<br>", unsafe_allow_html=True)
    if max_diff < 2.0:
        st.success(f"✅ Hai solver cho ma trận phân bổ **giống nhau** (chênh lệch tối đa: {max_diff:.4f} tỷ VND)")
    else:
        st.warning(f"⚠️ Chênh lệch tối đa giữa 2 solver: **{max_diff:.2f} tỷ VND**")

    TEN_COT_BASE = ["Hạ tầng số", "CĐS Doanh nghiệp", "Năng lực AI", "Nhân lực số"]
    TEN_VUNG_LBL = ["TDMNPB", "ĐBSH", "BTB & ĐHTB", "Tây Nguyên", "ĐNB", "ĐBSCL"]
    df_diff = pd.DataFrame(diff_mat, index=TEN_VUNG_LBL, columns=TEN_COT_BASE)
    df_diff.index.name = "Vùng"
    st.markdown('<div class="result-box"><h4>Bảng chênh lệch PuLP − CVXPY (tỷ VND)</h4></div>',
                unsafe_allow_html=True)
    st.dataframe(
        df_diff.style.format("{:+,.1f}")
            .background_gradient(cmap="RdBu_r", axis=None)
            .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True,
    )

    st.markdown(
        f'<div class="result-box"><h4>Nhận xét</h4>'
        f'<p>PuLP (CBC) và CVXPY (ECOS/SCS) đều giải đúng bài toán LP tuyến tính. '
        f'Sự khác biệt nhỏ ({"< 2 tỷ" if max_diff < 2 else f"≈ {max_diff:.0f} tỷ"} VND) '
        f'là do sai số làm tròn số thực của từng solver, không ảnh hưởng đến giá trị Z* và kết luận chính sách.</p></div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🗺️ Heatmap phân bổ ngân sách tối ưu (PuLP)")

    from modules.bai4_logic import fig_heatmap

    col_info, col_gap = st.columns([3, 1])
    with col_info:
        st.markdown(
            '<div class="result-box"><h4>Đọc biểu đồ</h4>'
            '<p>Màu đậm = ngân sách cao hơn. Đơn vị: <strong>nghìn tỷ VND</strong>. '
            'Mỗi ô hiển thị giá trị phân bổ tối ưu cho cặp (Vùng × Hạng mục).</p></div>',
            unsafe_allow_html=True,
        )

    st.pyplot(fig_heatmap(res["mat_co"],
                          "Phân bổ ngân sách tối ưu theo vùng & hạng mục (nghìn tỷ VND)"),
              use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Bảng tóm tắt theo cột (tổng hạng mục)
    import pandas as pd
    TEN_COT_BASE = ["Hạ tầng số", "CĐS Doanh nghiệp", "Năng lực AI", "Nhân lực số"]
    tong_hang_muc = res["mat_co"].sum(axis=0)
    df_tong = pd.DataFrame({
        "Hạng mục": TEN_COT_BASE,
        "Tổng phân bổ (tỷ VND)": tong_hang_muc,
        "Tỷ trọng (%)": tong_hang_muc / tong_hang_muc.sum() * 100,
    })
    st.markdown('<div class="result-box"><h4>📊 Tổng phân bổ theo hạng mục</h4></div>',
                unsafe_allow_html=True)
    st.dataframe(
        df_tong.style.format({"Tổng phân bổ (tỷ VND)": "{:,.1f}", "Tỷ trọng (%)": "{:.1f}%"})
            .bar(subset=["Tỷ trọng (%)"], color=CHART_COLORS[0])
            .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True, hide_index=True,
    )

    # Nhận xét phân tích
    idx_max_col = int(tong_hang_muc.argmax())
    idx_min_col = int(tong_hang_muc.argmin())
    st.markdown(
        f'<div class="result-box"><h4>🔍 Nhận xét</h4><p>'
        f'Hạng mục được phân bổ nhiều nhất: <strong style="color:{CHART_COLORS[0]}">{TEN_COT_BASE[idx_max_col]}</strong> '
        f'({tong_hang_muc[idx_max_col]:,.0f} tỷ VND). '
        f'Hạng mục phân bổ ít nhất: <strong style="color:{CHART_COLORS[7]}">{TEN_COT_BASE[idx_min_col]}</strong> '
        f'({tong_hang_muc[idx_min_col]:,.0f} tỷ VND). '
        f'Ràng buộc C5 buộc mô hình phân bổ đều hơn cho CĐS Doanh nghiệp ở các vùng có điểm số hóa thấp '
        f'(Tây Nguyên, TDMNPB), thay vì tập trung toàn bộ vào ĐNB và ĐBSH.</p></div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — CHI PHÍ CÔNG BẰNG
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 💸 Chi phí kinh tế của sự công bằng (PuLP)")

    # KPI
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Z* không C5", f"{res['z_ko']:,.0f}")
    c2.metric("Z* có C5",    f"{res['z_co']:,.0f}",
              delta=f"{res['z_co'] - res['z_ko']:+,.0f}")
    c3.metric("ΔZ (chi phí công bằng)", f"{res['chi_phi']:,.0f}")
    c4.metric("Tổn thất hiệu quả", f"{res['pct']:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    from modules.bai4_logic import fig_cong_bang
    st.pyplot(
        fig_cong_bang(res["z_ko"], res["z_co"],
                      res["chi_phi"], res["pct"],
                      res["mat_ko"], res["mat_co"]),
        use_container_width=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # So sánh bảng phân bổ
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<div class="result-box"><h4>📋 Phân bổ tối ưu — Không C5 (tỷ VND)</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df_ko"].style.format("{:,.1f}")
                .background_gradient(cmap="Blues", subset=list(res["df_ko"].columns[:-1]))
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True,
        )
    with col_r:
        st.markdown('<div class="result-box"><h4>📋 Phân bổ tối ưu — Có C5 λ=0.65 (tỷ VND)</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df_pulp"].style.format("{:,.1f}")
                .background_gradient(cmap="Greens", subset=list(res["df_pulp"].columns[:-1]))
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True,
        )

    # Kết luận chính sách
    st.markdown(
        f'<div class="result-box"><h4>🏛️ Hàm ý chính sách</h4><p>'
        f'Ràng buộc công bằng C5 (λ = 0.65) làm giảm giá trị mục tiêu tổng hợp đi '
        f'<strong style="color:{CHART_COLORS[7]}">{res["chi_phi"]:,.0f} tỷ VND '
        f'({res["pct"]:.2f}%)</strong>. '
        f'Đây là "chi phí cơ hội" mà nền kinh tế chấp nhận để đảm bảo không có vùng nào bị tụt hậu '
        f'quá mức trong chuyển đổi số. Mức tổn thất này được coi là '
        f'<strong style="color:{CHART_COLORS[1]}">{"chấp nhận được" if res["pct"] < 5 else "đáng kể"}</strong> '
        f'trong bối cảnh mục tiêu phát triển bền vững và toàn diện của Việt Nam 2026–2035.</p></div>',
        unsafe_allow_html=True,
    )

    with st.expander("📐 Diễn giải ΔZ và λ sensitivity"):
        st.markdown(f"""
**ΔZ = Z\*\_không\_C5 − Z\*\_có\_C5 = {res['z_ko']:,.0f} − {res['z_co']:,.0f} = {res['chi_phi']:,.0f} tỷ VND**

- Khi **λ → 0**: ràng buộc C5 gần như vô hiệu → phân bổ giống không C5 → ΔZ → 0
- Khi **λ → 1**: yêu cầu tất cả vùng đạt điểm bằng vùng tốt nhất → ràng buộc rất chặt → ΔZ lớn
- Tại **λ = {LAMDA}**: ΔZ = {res['chi_phi']:,.0f} tỷ ({res['pct']:.2f}%) — mức cân bằng hợp lý

**Khuyến nghị:** Thử nghiệm λ từ 0.5 đến 0.8 để tìm điểm Pareto giữa hiệu quả và công bằng.
""")
