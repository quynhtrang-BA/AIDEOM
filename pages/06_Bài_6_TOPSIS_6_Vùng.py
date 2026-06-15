# -*- coding: utf-8 -*-
"""
pages/06_Bài_6_TOPSIS_6_Vùng.py
BÀI 6 — TOPSIS: Xếp hạng 6 vùng kinh tế Việt Nam theo mức độ ưu tiên đầu tư AI
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import pandas as pd

from modules.utils import page_config, inject_css, page_header, sidebar_info, CHART_COLORS
from modules import bai6_logic as logic

page_config("Bài 6 — TOPSIS 6 vùng", "🟣")
inject_css()
sidebar_info()

page_header(
    "BÀI 6",
    "TOPSIS — Xếp hạng 6 vùng kinh tế theo mức độ ưu tiên đầu tư AI",
    "Kỹ thuật ra quyết định đa tiêu chí TOPSIS — 6 vùng kinh tế × 8 tiêu chí "
    "(GRDP/người, FDI, Digital Index, AI Readiness, Lao động đào tạo, R&D/GRDP, Internet, Gini)"
)

# ── Dữ liệu & tính toán dùng chung ─────────────────────────────────────────────
X            = logic.X
W_EXPERT     = logic.W_EXPERT
LOAI_TIEU_CHI = logic.LOAI_TIEU_CHI
VUNG_LIST    = logic.VUNG_LIST
TIEU_CHI     = logic.TIEU_CHI

res_expert  = logic.topsis(X, W_EXPERT, LOAI_TIEU_CHI)
ent         = logic.entropy_weight(X)
res_entropy = logic.topsis(X, ent["w"], LOAI_TIEU_CHI)
ahp         = logic.ahp_eigenvector(logic.get_ahp_pcm())
res_ahp     = logic.topsis(X, ahp["w"], LOAI_TIEU_CHI)
df_sens     = logic.sensitivity_analysis(X, W_EXPERT, LOAI_TIEU_CHI)
gap         = logic.gap_analysis(df_sens)

tab1, tab2, tab3, tab4 = st.tabs([
    "📐 6.4.1 — TOPSIS Trọng số Chuyên gia",
    "🔬 6.4.2 — TOPSIS Trọng số Entropy",
    "📈 6.4.3 — Phân tích độ nhạy w_AI",
    "⚖️ 6.4.4 — So sánh Expert · Entropy · AHP",
])

# ================================================================
# CÂU 6.4.1 — TOPSIS VỚI TRỌNG SỐ CHUYÊN GIA
# ================================================================
with tab1:
    st.markdown("#### 📋 Dữ liệu đầu vào — Ma trận quyết định (6 vùng × 8 tiêu chí)")
    st.dataframe(logic.get_input_dataframe().style.format("{:.3f}"), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Trọng số chuyên gia (Expert)**")
        st.dataframe(logic.get_weight_dataframe(W_EXPERT).style.format("{:.2f}"), use_container_width=True)
        st.caption(f"Tổng trọng số = {W_EXPERT.sum():.2f}")
    with c2:
        st.markdown("**Loại tiêu chí**")
        st.dataframe(logic.get_criteria_type_dataframe(), use_container_width=True)

    st.divider()
    st.markdown("#### 🧮 Quy trình TOPSIS — 5 bước")

    with st.expander("📌 Bước 1 — Ma trận chuẩn hóa vector (R = X / √Σx²)", expanded=False):
        st.dataframe(res_expert["df_R"].style.format("{:.4f}"), use_container_width=True)

    with st.expander("📌 Bước 2 — Ma trận trọng số (V = w × R)", expanded=False):
        st.dataframe(res_expert["df_V"].style.format("{:.4f}"), use_container_width=True)

    with st.expander("📌 Bước 3 — Nghiệm lý tưởng A* và A-", expanded=False):
        st.dataframe(res_expert["df_ideal"].style.format("{:.4f}"), use_container_width=True)
        st.markdown(
            "<small style='color:#94a3b8'>⚠️ <b>Gini</b> là tiêu chí <b>MIN</b> → A* (tốt nhất) = giá trị "
            "nhỏ nhất, A- (tệ nhất) = giá trị lớn nhất trong cột V[:, Gini].</small>",
            unsafe_allow_html=True,
        )

    st.markdown("##### 📌 Bước 4 & 5 — Khoảng cách Euclid và hệ số tương đồng C*")
    st.dataframe(res_expert["df_result"].style.format(
        {"S*": "{:.4f}", "S-": "{:.4f}", "C*": "{:.4f}", "Xếp hạng": "{:.0f}"}
    ), use_container_width=True)

    st.divider()
    c1, c2 = st.columns([1, 1.4])
    with c1:
        ranking_html = "<br>".join(logic.ranking_lines(res_expert["df_result"]))
        st.markdown(f"""
<div class="result-box">
    <h4>🏆 Thứ hạng đầu tư AI — Trọng số chuyên gia</h4>
    <p>{ranking_html}</p>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.plotly_chart(
            logic.fig_bar_c_star(res_expert["df_result"], CHART_COLORS,
                                  "C* theo vùng — Trọng số Chuyên gia"),
            use_container_width=True,
        )

# ================================================================
# CÂU 6.4.2 — TOPSIS TRỌNG SỐ ENTROPY + SO SÁNH
# ================================================================
with tab2:
    st.markdown("#### 🔬 Trọng số Entropy")
    st.markdown(
        "<small style='color:#94a3b8'>"
        "p<sub>ij</sub> = x<sub>ij</sub> / Σx<sub>ij</sub> &nbsp;·&nbsp; "
        "E<sub>j</sub> = −k·Σp<sub>ij</sub>·ln(p<sub>ij</sub>), k = 1/ln(m) &nbsp;·&nbsp; "
        "w<sub>j</sub> = (1 − E<sub>j</sub>) / Σ(1 − E<sub>j</sub>)"
        "</small>", unsafe_allow_html=True,
    )
    st.dataframe(ent["df_detail"].style.format({
        "E_j (Entropy)": "{:.4f}", "1 - E_j": "{:.4f}", "w_Entropy": "{:.4f}",
    }), use_container_width=True, hide_index=True)
    st.caption(f"Tổng w_Entropy = {ent['w'].sum():.4f}")

    st.divider()
    st.markdown("#### 🧮 Kết quả TOPSIS — Trọng số Entropy")
    st.dataframe(res_entropy["df_result"].style.format(
        {"S*": "{:.4f}", "S-": "{:.4f}", "C*": "{:.4f}", "Xếp hạng": "{:.0f}"}
    ), use_container_width=True)

    st.divider()
    st.markdown("#### 📊 So sánh xếp hạng — Expert vs Entropy")
    df_compare = pd.DataFrame({
        "C* Expert": res_expert["df_result"]["C*"],
        "Hạng (Expert)": res_expert["df_result"]["Xếp hạng"],
        "C* Entropy": res_entropy["df_result"]["C*"],
        "Hạng (Entropy)": res_entropy["df_result"]["Xếp hạng"],
    })
    df_compare["Thay đổi hạng"] = (df_compare["Hạng (Expert)"] - df_compare["Hạng (Entropy)"]).astype(int)
    st.dataframe(df_compare.style.format({
        "C* Expert": "{:.4f}", "Hạng (Expert)": "{:.0f}",
        "C* Entropy": "{:.4f}", "Hạng (Entropy)": "{:.0f}", "Thay đổi hạng": "{:+d}",
    }), use_container_width=True)

    top3_expert  = set(res_expert["df_result"][res_expert["df_result"]["Xếp hạng"] <= 3].index)
    top3_entropy = set(res_entropy["df_result"][res_entropy["df_result"]["Xếp hạng"] <= 3].index)
    top3_same = top3_expert == top3_entropy
    tieu_chi_max = TIEU_CHI[ent["w"].argmax()]
    w_max = ent["w"].max()

    c1, c2 = st.columns([1, 1.4])
    with c1:
        if top3_same:
            top3_msg = "Top 3 vùng <b>dẫn đầu KHÔNG thay đổi</b> giữa 2 bộ trọng số."
        else:
            diff = top3_expert.symmetric_difference(top3_entropy)
            top3_msg = f"Top 3 <b>CÓ SỰ THAY ĐỔI</b>: {', '.join(diff)}"
        st.markdown(f"""
<div class="result-box">
    <h4>💬 Nhận xét — Expert vs Entropy</h4>
    <p>→ {top3_msg}</p>
    <p>→ Trọng số Entropy nhấn mạnh tiêu chí có độ phân tán dữ liệu cao nhất:
       <b>{tieu_chi_max}</b> (w = {w_max:.4f}).</p>
    <p>→ Phương pháp Entropy phản ánh <b>khách quan dữ liệu</b>, trong khi trọng số
       Chuyên gia phản ánh <b>ưu tiên chính sách</b> (AI Readiness = 0.20 cao nhất).</p>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.plotly_chart(
            logic.fig_grouped_bar_compare(
                df_compare, ["C* Expert", "C* Entropy"], ["TOPSIS – Expert", "TOPSIS – Entropy"],
                CHART_COLORS, "So sánh C* — Expert vs Entropy",
            ),
            use_container_width=True,
        )

# ================================================================
# CÂU 6.4.3 — PHÂN TÍCH ĐỘ NHẠY w_AI
# ================================================================
with tab3:
    st.markdown("#### 📈 Phân tích độ nhạy C* theo trọng số AI Readiness (w_AI)")
    st.markdown(
        "<small style='color:#94a3b8'>w_AI tăng từ 0.10 → 0.40, phần trọng số còn lại "
        "(7 tiêu chí khác) được co dãn theo tỷ lệ ban đầu để tổng trọng số luôn = 1.</small>",
        unsafe_allow_html=True,
    )

    st.dataframe(df_sens.style.format("{:.4f}"), use_container_width=True)

    st.plotly_chart(
        logic.fig_sensitivity_line(df_sens, CHART_COLORS),
        use_container_width=True,
    )

    st.divider()

    # Kiểm tra tính ổn định của Top 3
    top3_sets = [set(df_sens.loc[w].nlargest(3).index) for w in df_sens.index]
    stable = all(s == top3_sets[0] for s in top3_sets)

    changes_html = ""
    for i, w_val in enumerate(df_sens.index[1:], 1):
        if top3_sets[i] != top3_sets[i - 1]:
            changes_html += f"<p>→ w_AI = {w_val:.2f} → Top 3 thay đổi thành: {', '.join(top3_sets[i])}</p>"

    if stable:
        top3_str = ", ".join(top3_sets[0])
        stability_html = (
            f"<p>✅ <b>Top 3 vùng ({top3_str}) KHÔNG THAY ĐỔI</b> khi w_AI tăng từ 0.10 đến 0.40.</p>"
        )
    else:
        stability_html = (
            "<p>⚠️ <b>Top 3 CÓ SỰ THAY ĐỔI</b> khi w_AI tăng — thứ hạng nhạy cảm với "
            "mức ưu tiên AI Readiness.</p>" + changes_html
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
<div class="result-box">
    <h4>🏆 Kết luận — Tính ổn định Top 3</h4>
    <p>w_AI = 0.10 → Top 3: {", ".join(top3_sets[0])}</p>
    {stability_html}
</div>
""", unsafe_allow_html=True)

    with c2:
        ratio_txt = f"~{gap['ratio']:.1f} lần" if pd.notna(gap["ratio"]) else "—"
        st.markdown(f"""
<div class="result-box">
    <h4>📐 Khoảng cách C*(ĐNB) − C*(ĐBSH)</h4>
    <p>• w_AI = {df_sens.index[0]:.2f} → gap = {gap['gap_start']:+.4f}
       (2 vùng cạnh tranh sát nút)</p>
    <p>• w_AI = {df_sens.index[-1]:.2f} → gap = {gap['gap_end']:+.4f}
       (ĐNB vượt xa ĐBSH, tăng {ratio_txt})</p>
</div>
""", unsafe_allow_html=True)

    st.dataframe(gap["df_gap"].style.format("{:.4f}"), use_container_width=True)

    st.markdown("""
<div class="result-box">
    <h4>💬 Nhận xét chuyên sâu</h4>
    <p>→ Mặc dù Top 3 không đổi thứ tự, khoảng cách nội bộ giữa hạng 1 (ĐNB) và
       hạng 2 (ĐBSH) thay đổi đáng kể khi w_AI tăng.</p>
    <p>→ Nguyên nhân: ĐNB có AI Readiness = 75 (cao nhất), ĐBSH = 68. Khi w_AI tăng,
       lợi thế này của ĐNB được khuếch đại mạnh.</p>
    <p>→ ĐBSH bù đắp bằng FDI và GRDP/người vượt trội, nhưng khi w_AI chiếm tỷ trọng
       lớn, ưu thế đó bị lu mờ dần.</p>
    <p>→ <b>Kết luận chính sách:</b> nếu ưu tiên AI Readiness cao (w_AI &gt; 0.25),
       ĐNB là lựa chọn rõ ràng hơn hẳn; dưới mức đó, ĐBSH là đối thủ cạnh tranh
       ngang ngửa.</p>
</div>
""", unsafe_allow_html=True)

# ================================================================
# CÂU 6.4.4 — SO SÁNH TOPSIS (EXPERT) | TOPSIS (ENTROPY) | AHP
# ================================================================
with tab4:
    st.markdown("#### ⚖️ Ma trận so sánh cặp AHP (8×8) — Thang đo Saaty")
    st.markdown(
        "<small style='color:#94a3b8'>Giả định chuyên gia ưu tiên: "
        "AI Readiness &gt; Digital Index ≈ R&D/GRDP ≈ LĐ ĐT &gt; FDI ≈ GRDP/người &gt; Internet ≈ Gini</small>",
        unsafe_allow_html=True,
    )
    st.dataframe(ahp["df_pcm"].style.format("{:.3f}"), use_container_width=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Trọng số AHP (Eigenvector)**")
        st.dataframe(ahp["df_weight"].style.format({"w_AHP": "{:.4f}"}),
                     use_container_width=True, hide_index=True)
    with c2:
        cr_ok = ahp["CR"] < 0.10
        cr_status = '<span class="status-ok">✅ Nhất quán (CR &lt; 0.10)</span>' if cr_ok \
            else '<span class="status-err">⚠️ CR ≥ 0.10 — cần điều chỉnh PCM</span>'
        st.markdown(f"""
<div class="result-box">
    <h4>📐 Chỉ số nhất quán AHP</h4>
    <p>λ_max = {ahp['lambda_max']:.4f}</p>
    <p>CI = {ahp['CI']:.4f}</p>
    <p>CR = {ahp['CR']:.4f}</p>
    <p>{cr_status}</p>
</div>
""", unsafe_allow_html=True)

    st.divider()
    st.markdown("#### 🧮 Kết quả TOPSIS — Trọng số AHP")
    st.dataframe(res_ahp["df_result"].style.format(
        {"S*": "{:.4f}", "S-": "{:.4f}", "C*": "{:.4f}", "Xếp hạng": "{:.0f}"}
    ), use_container_width=True)

    st.divider()
    st.markdown("#### 📊 Bảng so sánh thứ hạng — 3 kịch bản trọng số")
    df_final = pd.DataFrame({
        "C* Expert": res_expert["df_result"]["C*"],
        "Hạng (Expert)": res_expert["df_result"]["Xếp hạng"],
        "C* Entropy": res_entropy["df_result"]["C*"],
        "Hạng (Entropy)": res_entropy["df_result"]["Xếp hạng"],
        "C* AHP": res_ahp["df_result"]["C*"],
        "Hạng (AHP)": res_ahp["df_result"]["Xếp hạng"],
    })
    st.dataframe(df_final.style.format({
        "C* Expert": "{:.4f}", "Hạng (Expert)": "{:.0f}",
        "C* Entropy": "{:.4f}", "Hạng (Entropy)": "{:.0f}",
        "C* AHP": "{:.4f}", "Hạng (AHP)": "{:.0f}",
    }), use_container_width=True)

    st.plotly_chart(
        logic.fig_grouped_bar_compare(
            df_final, ["C* Expert", "C* Entropy", "C* AHP"],
            ["TOPSIS – Expert", "TOPSIS – Entropy", "TOPSIS – AHP"],
            CHART_COLORS, "So sánh hệ số C* theo 3 kịch bản trọng số",
        ),
        use_container_width=True,
    )

    st.divider()

    # Tóm tắt huy chương theo từng kịch bản
    medal_cols = st.columns(3)
    for col, (name, res) in zip(medal_cols, [
        ("Expert", res_expert), ("Entropy", res_entropy), ("AHP", res_ahp),
    ]):
        df_r = res["df_result"]
        top1 = df_r["Xếp hạng"].idxmin()
        top2 = df_r[df_r["Xếp hạng"] == 2].index[0]
        top3 = df_r[df_r["Xếp hạng"] == 3].index[0]
        with col:
            st.markdown(f"""
<div class="result-box">
    <h4>{name}</h4>
    <p>🥇 {top1}</p>
    <p>🥈 {top2}</p>
    <p>🥉 {top3}</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="result-box">
    <h4>💬 Nhận xét tổng hợp</h4>
    <p>→ <b>ĐNB</b> (Đông Nam Bộ) và <b>ĐBSH</b> (Đồng bằng sông Hồng) nhất quán dẫn đầu
       ở cả 3 kịch bản nhờ vượt trội về FDI, Digital Index, AI Readiness và tỷ lệ
       lao động đào tạo.</p>
    <p>→ <b>Tây Nguyên</b> và <b>TDMNPB</b> xếp cuối bảng ở mọi kịch bản, phản ánh
       khoảng cách lớn về hạ tầng số và năng lực AI Readiness.</p>
    <p>→ Kịch bản <b>AHP</b> nhấn mạnh AI Readiness hơn, làm tăng khoảng cách C* giữa
       nhóm dẫn đầu (ĐNB, ĐBSH) và nhóm còn lại.</p>
    <p>→ Kịch bản <b>Entropy</b> phân bổ trọng số theo độ phân tán dữ liệu, thường
       nhấn mạnh FDI và GRDP/người — tiêu chí có biến thiên lớn giữa các vùng.</p>
</div>
""", unsafe_allow_html=True)
