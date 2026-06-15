# -*- coding: utf-8 -*-
"""
pages/05_Bài_5_MIP_15_Dự_Án.py
BÀI 5 — Quy hoạch nguyên hỗn hợp (MIP) lựa chọn 15 dự án chuyển đổi số
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from modules.utils import (page_config, inject_css, page_header,
                            sidebar_info, COLORS, CHART_COLORS)

page_config("Bài 5 — MIP 15 dự án", "🔵")
inject_css()
sidebar_info()

page_header(
    "BÀI 5",
    "MIP — Lựa chọn tối ưu 15 dự án đầu tư số",
    "Quy hoạch nguyên hỗn hợp: biến nhị phân y_i ∈ {0,1}, tối đa Σ NPV · y | ràng buộc ngân sách, phụ thuộc, công bằng"
)


# ── Cache model ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Đang giải 4 kịch bản MIP (CBC solver)…")
def load_results():
    from modules.bai5_logic import get_results
    return get_results()

res = load_results()


# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Câu 5.4.1 — Mô hình gốc 80k",
    "📈 Câu 5.4.2 — Nới ngân sách 100k",
    "⚠️ Câu 5.4.3 — Redundancy P1+P2",
    "🎲 Câu 5.4.4 — Tối đa E[Z]",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MÔ HÌNH GỐC 80.000 TỶ
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 🎯 Mô hình MIP gốc — Ngân sách 80.000 tỷ đồng")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ngân sách", "80.000 tỷ")
    c2.metric("Trạng thái", res["st1"])
    c3.metric("Dự án chọn", f"{len(res['chon1'])}/15")
    c4.metric("Z* (tổng NPV)", f"{res['npv1']:,.0f} tỷ")
    c5.metric("CP năm 1–2", f"{res['tong_cp12_1']:,.0f} / 40.000 tỷ")

    st.markdown("<br>", unsafe_allow_html=True)

    # Bảng dự án
    st.markdown('<div class="result-box"><h4>📋 Danh sách dự án được chọn</h4></div>',
                unsafe_allow_html=True)
    st.dataframe(
        res["df1"].style
            .format({"Chi phí (tỷ)": "{:,.0f}", "NPV (tỷ)": "{:,.0f}", "CP 1-2 (tỷ)": "{:,.0f}"})
            .background_gradient(cmap="Blues", subset=["NPV (tỷ)"])
            .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True, hide_index=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        from modules.bai5_logic import fig_danh_muc
        st.pyplot(fig_danh_muc(res["chon1"], "Chi phí vs NPV — Kịch bản 80k"),
                  use_container_width=True)
    with col_r:
        from modules.bai5_logic import fig_nhom_pie
        st.pyplot(fig_nhom_pie(res["chon1"], "Phân bổ chi phí theo nhóm — 80k"),
                  use_container_width=True)

    # Tổng kết + ràng buộc
    npv_bien = res["npv1"] / res["cp1"] if res["cp1"] else 0
    st.markdown(
        f'<div class="result-box"><h4>📊 Tổng kết kịch bản gốc</h4>'
        f'<p>Tổng chi phí sử dụng: <strong style="color:{CHART_COLORS[0]}">'
        f'{res["cp1"]:,.0f} tỷ</strong> / 80.000 tỷ'
        f' &nbsp;|&nbsp; NPV biên (Z*/CP): <strong style="color:{CHART_COLORS[1]}">'
        f'{npv_bien:.4f}</strong> (đồng NPV / đồng đầu tư)</p></div>',
        unsafe_allow_html=True,
    )

    with st.expander("📐 Cấu trúc mô hình MIP — 7 ràng buộc"):
        st.markdown("""
**Biến quyết định:** $y_i \\in \\{0,1\\}$ — chọn (1) hoặc không chọn (0) dự án $i$

**Hàm mục tiêu:**
$$\\max Z = \\sum_{i=1}^{15} \\text{NPV}_i \\cdot y_i$$

| Ký hiệu | Ràng buộc | Mô tả |
|---------|-----------|-------|
| C1 | $\\sum CP_i \\cdot y_i \\leq 80.000$ | Tổng ngân sách |
| C2 | $\\sum CP_{12,i} \\cdot y_i \\leq 40.000$ | Chi phí năm 1–2 |
| C3 | $y_1 + y_2 \\leq 1$ | Tối đa 1 TTDL quốc gia |
| C4 | $y_8 \\leq y_{12}$ | TT AI QG phụ thuộc Đào tạo |
| C5 | $y_{13} \\leq y_{12}$ | Khu CN bán dẫn phụ thuộc Đào tạo |
| C6a | $y_4 + y_5 \\geq 1$ | Ít nhất 1 Cổng chính phủ số |
| C6b | $y_{14} = 1$ | An ninh mạng QG bắt buộc |
| C7 | $7 \\leq \\sum y_i \\leq 11$ | Quy mô danh mục |
""")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — NỚI NGÂN SÁCH 100.000 TỶ
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📈 Phân tích nới ngân sách — 100.000 tỷ đồng")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ngân sách", "100.000 tỷ")
    c2.metric("Dự án chọn", f"{len(res['chon2'])}/15")
    c3.metric("Z* (NPV)", f"{res['npv2']:,.0f} tỷ")
    c4.metric("Tăng NPV vs 80k", f"{res['npv2']-res['npv1']:+,.0f} tỷ",
              delta_color="normal")
    c5.metric("CP năm 1–2", f"{res['tong_cp12_2']:,.0f} / 40.000 tỷ")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<div class="result-box"><h4>📋 Phân bổ 80k (gốc)</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df1"].style
                .format({"Chi phí (tỷ)": "{:,.0f}", "NPV (tỷ)": "{:,.0f}", "CP 1-2 (tỷ)": "{:,.0f}"})
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True, hide_index=True,
        )
    with col_r:
        st.markdown('<div class="result-box"><h4>📋 Phân bổ 100k (mở rộng)</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df2"].style
                .format({"Chi phí (tỷ)": "{:,.0f}", "NPV (tỷ)": "{:,.0f}", "CP 1-2 (tỷ)": "{:,.0f}"})
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True, hide_index=True,
        )

    # Phân tích thay đổi tập dự án
    from modules.bai5_logic import MA_DA, TEN_DA, XAC_SUAT_P
    them_vao = sorted(set(res["chon2"]) - set(res["chon1"]))
    loai_bo  = sorted(set(res["chon1"]) - set(res["chon2"]))

    if them_vao:
        ds_them = ", ".join(f"**{MA_DA[i]}** – {TEN_DA[i]}" for i in them_vao)
        st.success(f"✚ Dự án được THÊM VÀO khi nới NS: {ds_them}")
    else:
        st.info("✚ Không có dự án mới được thêm vào (ràng buộc C7_max hoặc C2 đã bão hòa).")
    if loai_bo:
        ds_loai = ", ".join(f"**{MA_DA[i]}** – {TEN_DA[i]}" for i in loai_bo)
        st.warning(f"✖ Dự án bị LOẠI BỎ: {ds_loai}")

    from modules.bai5_logic import fig_npv_waterfall
    col_a, col_b = st.columns(2)
    with col_a:
        st.pyplot(fig_npv_waterfall(res["chon1"], "NPV từng dự án — 80k"),
                  use_container_width=True)
    with col_b:
        st.pyplot(fig_npv_waterfall(res["chon2"], "NPV từng dự án — 100k"),
                  use_container_width=True)

    st.markdown(
        f'<div class="result-box"><h4>🔍 Nhận xét phân tích độ nhạy ngân sách</h4>'
        f'<p>Tăng ngân sách từ 80.000 → 100.000 tỷ (+25%) tạo thêm '
        f'<strong style="color:{CHART_COLORS[1]}">{res["npv2"]-res["npv1"]:+,.0f} tỷ NPV</strong>. '
        f'Ràng buộc binding thực sự là '
        f'<strong style="color:{CHART_COLORS[2]}">C2 (chi phí năm 1–2 ≤ 40.000 tỷ)</strong> '
        f'và <strong style="color:{CHART_COLORS[2]}">C7 (max 11 dự án)</strong> — '
        f'không phải tổng ngân sách — nên mức tăng NPV có thể bị giới hạn bởi các ràng buộc này.</p></div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — REDUNDANCY: BẮT BUỘC P1 & P2
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### ⚠️ Ràng buộc Redundancy — Bắt buộc chọn cả P1 và P2")

    from modules.bai5_logic import MA_DA, TEN_DA, NPV as NPV_LIST, CHI_PHI as CP_LIST

    feasible = res["st3"] == "Optimal" and len(res["chon3"]) > 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trạng thái", res["st3"])
    if feasible:
        delta_z = res["npv3"] - res["npv1"]
        c2.metric("Dự án chọn", f"{len(res['chon3'])}/15")
        c3.metric("Z* mới", f"{res['npv3']:,.0f} tỷ")
        c4.metric("ΔZ* vs gốc", f"{delta_z:+,.0f} tỷ",
                  delta_color="normal")
    else:
        c2.metric("Dự án chọn", "—")
        c3.metric("Z* mới", "Infeasible")
        c4.metric("ΔZ* vs gốc", "—")

    st.markdown("<br>", unsafe_allow_html=True)

    if feasible:
        st.markdown('<div class="result-box"><h4>📋 Danh sách dự án — kịch bản Redundancy</h4></div>',
                    unsafe_allow_html=True)
        st.dataframe(
            res["df3"].style
                .format({"Chi phí (tỷ)": "{:,.0f}", "NPV (tỷ)": "{:,.0f}", "CP 1-2 (tỷ)": "{:,.0f}"})
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True, hide_index=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.pyplot(fig_danh_muc(res["chon3"], "Chi phí vs NPV — Redundancy"),
                      use_container_width=True)
        with col_b:
            st.pyplot(fig_nhom_pie(res["chon3"], "Phân bổ chi phí theo nhóm — Redundancy"),
                      use_container_width=True)

        delta_z = res["npv3"] - res["npv1"]
        p1_idx, p2_idx = 0, 1
        extra_cp = CP_LIST[p1_idx] + CP_LIST[p2_idx]

        st.markdown(
            f'<div class="result-box"><h4>📌 Nhận xét Redundancy</h4>'
            f'<p>Bắt buộc chọn đồng thời <strong style="color:{CHART_COLORS[0]}">P1 (TTDL QG Hòa Lạc)</strong> '
            f'và <strong style="color:{CHART_COLORS[0]}">P2 (TTDL QG phía Nam)</strong> '
            f'tiêu tốn <strong>{extra_cp:,.0f} tỷ</strong> cho hạ tầng dữ liệu (vi phạm C3 gốc). '
            f'Z* thay đổi <strong style="color:{"#22c55e" if delta_z >= 0 else "#ef4444"}">'
            f'{delta_z:+,.0f} tỷ</strong> so với kịch bản tối ưu (không có chính sách bắt buộc). '
            f'Đây là "<em>chi phí chính sách</em>" — khoản tổn thất hiệu quả khi ưu tiên '
            f'mục tiêu địa lý / dự phòng thay vì thuần tối ưu NPV.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.error(
            "❌ Bài toán **INFEASIBLE** — Bắt buộc P1 + P2 cùng lúc vi phạm một hoặc nhiều ràng buộc:\n"
            "- C2: CP năm 1–2 của P1+P2 = 8.500+7.500 = **16.000 tỷ** chiếm 40% hạn mức\n"
            "- C7: Kết hợp với P14 bắt buộc và phụ thuộc C4/C5 có thể vượt giới hạn số dự án\n\n"
            "→ Kịch bản này **không khả thi** trong không gian ràng buộc hiện tại."
        )

    with st.expander("🔎 Redundancy trong thực tế chính sách"):
        st.markdown("""
**Redundancy** (dư thừa bắt buộc) xảy ra khi chính sách yêu cầu chọn song song các hạng mục
mà mô hình tối ưu thuần túy sẽ loại bỏ bớt.

**Ví dụ thực tế:** Việt Nam có thể quyết định xây dựng cả hai TTDL quốc gia (Hòa Lạc + phía Nam)
đồng thời vì lý do **dự phòng thảm họa**, **phân tán rủi ro địa lý**, và **yêu cầu độ trễ thấp**
cho cả hai miền — dù tối ưu kinh tế thuần túy chỉ chọn một.

→ ΔZ* là **chi phí cơ hội của sự dự phòng**, không phải lãng phí.
""")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — TỐI ĐA E[Z] VỚI RỦI RO
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🎲 Tối đa hóa lợi ích kỳ vọng — Max E[Z] = Σ(p_i × NPV_i × y_i)")

    from modules.bai5_logic import ENPV, XAC_SUAT_P as P_LIST

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Trạng thái", res["st4"])
    c2.metric("Dự án chọn", f"{len(res['chon4'])}/15")
    c3.metric("E[Z*] tối ưu", f"{res['enpv4']:,.1f} tỷ")
    c4.metric("NPV danh nghĩa", f"{res['npv4']:,.0f} tỷ")
    c5.metric("So với 5.4.1 (NPV)", f"{res['npv4']-res['npv1']:+,.0f} tỷ",
              delta_color="normal")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="result-box"><h4>📋 Danh sách dự án — mục tiêu E[Z]</h4></div>',
                unsafe_allow_html=True)
    st.dataframe(
        res["df4"].style
            .format({"Chi phí (tỷ)": "{:,.0f}", "NPV (tỷ)": "{:,.0f}",
                     "CP 1-2 (tỷ)": "{:,.0f}", "E[NPV] (tỷ)": "{:,.1f}",
                     "Xác suất p": "{:.0%}"})
            .background_gradient(cmap="Greens", subset=["E[NPV] (tỷ)"])
            .background_gradient(cmap="RdYlGn", subset=["Xác suất p"])
            .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
        use_container_width=True, hide_index=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.pyplot(fig_danh_muc(res["chon4"], "Chi phí vs NPV — E[Z] tối ưu"),
                  use_container_width=True)
    with col_r:
        # So sánh 4 kịch bản
        from modules.bai5_logic import fig_so_sanh_scenarios
        st.pyplot(fig_so_sanh_scenarios(res), use_container_width=True)

    # Phân tích thay đổi so với 5.4.1
    them_4  = sorted(set(res["chon4"]) - set(res["chon1"]))
    loai_4  = sorted(set(res["chon1"]) - set(res["chon4"]))
    giong_4 = sorted(set(res["chon4"]) & set(res["chon1"]))

    if set(res["chon4"]) == set(res["chon1"]):
        nhan_xet = (
            "Tập dự án <strong>không thay đổi</strong> so với 5.4.1. "
            "Các dự án rủi ro cao (P8 AI QG, P13 Khu CN bán dẫn, p=0.65) vẫn được chọn "
            "vì NPV tuyệt đối vượt trội; ràng buộc phụ thuộc C4–C5 đảm bảo tính nhất quán. "
            "→ Mô hình E[Z] và Z* hội tụ về cùng danh mục tối ưu tại ngưỡng ngân sách này."
        )
    else:
        lines = []
        for i in loai_4:
            lines.append(f"<strong style='color:{CHART_COLORS[7]}'>{MA_DA[i]}</strong> "
                         f"({TEN_DA[i]}, p={P_LIST[i]}) bị loại: E[NPV]={ENPV[i]:,.0f} tỷ "
                         f"kém hấp dẫn khi tính rủi ro.")
        for i in them_4:
            lines.append(f"<strong style='color:{CHART_COLORS[1]}'>{MA_DA[i]}</strong> "
                         f"({TEN_DA[i]}, p={P_LIST[i]}) được thêm: E[NPV]={ENPV[i]:,.0f} tỷ "
                         f"tốt hơn khi điều chỉnh rủi ro.")
        lines.append("⇒ Mô hình E[Z] <strong>tránh xa dự án rủi ro cao</strong>, "
                     "ưu tiên xác suất thành công cao hơn NPV danh nghĩa.")
        nhan_xet = "<br>".join(lines)

    st.markdown(
        f'<div class="result-box"><h4>🔍 Phân tích so sánh 5.4.4 vs 5.4.1</h4>'
        f'<p>{nhan_xet}</p></div>',
        unsafe_allow_html=True,
    )

    # Bảng so sánh E[NPV] từng dự án
    with st.expander("📊 Bảng E[NPV] đầy đủ 15 dự án (xếp theo E[NPV] giảm dần)"):
        import pandas as pd
        from modules.bai5_logic import MA_DA as MA, TEN_DA as TEN, NPV as NPV_ALL
        from modules.bai5_logic import CHI_PHI as CP_ALL, XAC_SUAT_P as P_ALL, ENPV as ENPV_ALL
        df_all = pd.DataFrame({
            "Mã DA": MA, "Tên dự án": TEN,
            "Chi phí (tỷ)": CP_ALL, "NPV (tỷ)": NPV_ALL,
            "Xác suất p": P_ALL, "E[NPV] (tỷ)": [round(e, 1) for e in ENPV_ALL],
            "Chọn 5.4.1": ["✅" if i in res["chon1"] else "—" for i in range(15)],
            "Chọn E[Z]":  ["✅" if i in res["chon4"] else "—" for i in range(15)],
        }).sort_values("E[NPV] (tỷ)", ascending=False)
        st.dataframe(
            df_all.style
                .format({"Chi phí (tỷ)": "{:,.0f}", "NPV (tỷ)": "{:,.0f}",
                         "E[NPV] (tỷ)": "{:,.1f}", "Xác suất p": "{:.0%}"})
                .background_gradient(cmap="Greens", subset=["E[NPV] (tỷ)"])
                .set_properties(**{"color": "#f1f5f9", "background-color": "#1e293b"}),
            use_container_width=True, hide_index=True,
        )

    with st.expander("📐 Lý thuyết mô hình E[Z]"):
        st.markdown(f"""
**Hàm mục tiêu điều chỉnh rủi ro:**
$$\\max E[Z] = \\sum_{{i=1}}^{{15}} p_i \\cdot \\text{{NPV}}_i \\cdot y_i$$

Trong đó $p_i$ là xác suất thành công của dự án $i$:

| Nhóm | Dự án | $p_i$ | Lý do |
|------|-------|--------|-------|
| Hạ tầng số | P1, P2, P3 | 0.85 | Công nghệ đã chín muồi |
| Chính phủ số | P4, P5 | 0.75 | Phụ thuộc cải cách hành chính |
| AI & Bán dẫn | P8, P13 | 0.65 | Rủi ro công nghệ cao, thị trường mới |
| Còn lại | P6,P7,P9–P12,P14,P15 | 0.80 | Rủi ro trung bình |

**Ràng buộc:** Giữ nguyên C1–C7 như mô hình gốc 5.4.1.

**Hệ quả:** $E[Z^*] \\leq Z^*$ do $p_i \\leq 1$. Khoảng cách $Z^* - E[Z^*]$ phản ánh tổng rủi ro danh mục.
""")
