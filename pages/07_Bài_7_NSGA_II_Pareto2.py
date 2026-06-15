# -*- coding: utf-8 -*-
"""
pages/07_Bài_7_NSGA_II_Pareto.py
BÀI 7 — Tối ưu đa mục tiêu Pareto với NSGA-II (pymoo)
Phân bổ ngân sách số 6 vùng kinh tế Việt Nam 2024
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st

from modules.utils import page_config, inject_css, page_header, sidebar_info, CHART_COLORS
from modules import bai7_logic as logic

page_config("Bài 7 — NSGA-II Pareto", "⭐")
inject_css()
sidebar_info()

page_header(
    "BÀI 7",
    "NSGA-II — Tối ưu đa mục tiêu Pareto",
    "Phân bổ 50.000 tỷ VND ngân sách số cho 6 vùng × 4 hạng mục (I, D, AI, H) — "
    "4 mục tiêu: GDP ↑, Bất bình đẳng ↓, Phát thải CO₂ ↓, Rủi ro an ninh ↓"
)


@st.cache_data(show_spinner=False)
def cached_run_nsga2(pop_size: int, n_gen: int, seed: int):
    return logic.run_nsga2(pop_size=pop_size, n_gen=n_gen, seed=seed)


tab1, tab2, tab3, tab4 = st.tabs([
    "🧬 7.4.1 — Chạy NSGA-II",
    "📐 7.4.2 — Pareto Front",
    "🎯 7.4.3 — Nghiệm thỏa hiệp (TOPSIS)",
    "📊 7.4.4 — Chi phí cơ hội",
])

# ================================================================
# CÂU 7.4.1 — CHẠY NSGA-II
# ================================================================
with tab1:
    st.markdown("#### 📋 Dữ liệu đầu vào")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("**Ma trận β — Hệ số tác động biên (nghìn VND GDP / triệu VND đầu tư)**")
        st.dataframe(logic.get_beta_dataframe().style.format("{:.2f}"), use_container_width=True)
    with c2:
        st.markdown("**Tham số môi trường & an ninh**")
        st.dataframe(logic.get_env_security_dataframe().style.format("{:.2f}"), use_container_width=True)

    constraints_html = "".join(f"<p>• {c}</p>" for c in logic.get_constraints_summary())
    st.markdown(f"""
<div class="result-box">
    <h4>📐 Bài toán tối ưu — 24 biến · 4 mục tiêu · 14 ràng buộc</h4>
    <p><b>Biến quyết định:</b> x ∈ ℝ²⁴, x.reshape(6,4) — 6 vùng × [I, D, AI, H], mỗi biến ∈ [0, 12.000] tỷ VND</p>
    <p><b>Mục tiêu (đều minimize):</b></p>
    <p>　f1 = −Σβ·x &nbsp;&nbsp;(= tối đa GDP gain)</p>
    <p>　f2 = MAD(ngân sách vùng) &nbsp;&nbsp;(tối thiểu bất bình đẳng)</p>
    <p>　f3 = Σe·(x_I + x_AI) &nbsp;&nbsp;(tối thiểu phát thải CO₂)</p>
    <p>　f4 = Σρ·x_AI − Σσ·x_H &nbsp;&nbsp;(tối thiểu rủi ro an ninh ròng)</p>
    <p><b>Ràng buộc:</b></p>
    {constraints_html}
</div>
""", unsafe_allow_html=True)

    st.divider()
    st.markdown("#### 🧬 Cấu hình & chạy NSGA-II")
    st.warning("⚠️ NSGA-II với pop=100, gen=200 có thể mất 30–90 giây ở lần chạy đầu. "
               "Kết quả được lưu cache — đổi tham số mới chạy lại.")

    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1:
        pop_size = st.number_input("Kích thước quần thể (pop_size)", value=100, step=10, min_value=20)
    with cc2:
        n_gen = st.number_input("Số thế hệ (n_gen)", value=200, step=50, min_value=10)
    with cc3:
        seed = st.number_input("Random seed", value=42, step=1)
    with cc4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_clicked = st.button("🚀 Chạy NSGA-II", type="primary", use_container_width=True)

    if run_clicked:
        with st.spinner("Đang tối ưu... NSGA-II đang tìm tập Pareto"):
            st.session_state["bai7_result"] = cached_run_nsga2(int(pop_size), int(n_gen), int(seed))

    if "bai7_result" not in st.session_state:
        st.info("👆 Nhấn **Chạy NSGA-II** để tìm tập nghiệm Pareto. "
                "Các tab 7.4.2 – 7.4.4 sẽ hiển thị kết quả sau khi chạy xong.")
    else:
        out = st.session_state["bai7_result"]
        F, idx = out["F"], out["idx"]

        st.markdown(f"""
<div class="result-box">
    <h4>✅ Hoàn tất NSGA-II</h4>
    <p>Tìm được <b>{out['n_pareto']}</b> nghiệm trên Pareto front
       (pop_size={out['pop_size']}, n_gen={out['n_gen']}, seed={out['seed']}).</p>
</div>
""", unsafe_allow_html=True)

        st.markdown("##### 📊 Thống kê tập Pareto (Min / Max / Trung bình)")
        st.dataframe(out["df_stats"].style.format("{:.1f}"), use_container_width=True)

        st.markdown("##### 🌟 Các nghiệm đơn mục tiêu nổi bật")
        df_single = pd.DataFrame({
            "Nghiệm": ["GDP cao nhất", "Bình đẳng nhất", "Xanh nhất (CO₂ thấp nhất)", "An toàn nhất (rủi ro thấp nhất)"],
            "Chỉ số (idx)": [idx["best_gdp"], idx["best_eq"], idx["best_env"], idx["best_sec"]],
            "f1 GDP": [F[idx["best_gdp"], 0], F[idx["best_eq"], 0], F[idx["best_env"], 0], F[idx["best_sec"], 0]],
            "f2 BĐ": [F[idx["best_gdp"], 1], F[idx["best_eq"], 1], F[idx["best_env"], 1], F[idx["best_sec"], 1]],
            "f3 CO₂": [F[idx["best_gdp"], 2], F[idx["best_eq"], 2], F[idx["best_env"], 2], F[idx["best_sec"], 2]],
            "f4 AT": [F[idx["best_gdp"], 3], F[idx["best_eq"], 3], F[idx["best_env"], 3], F[idx["best_sec"], 3]],
        }).set_index("Nghiệm")
        st.dataframe(df_single.style.format({
            "Chỉ số (idx)": "{:.0f}", "f1 GDP": "{:.1f}", "f2 BĐ": "{:.1f}", "f3 CO₂": "{:.1f}", "f4 AT": "{:.2f}",
        }), use_container_width=True)

# ================================================================
# CÂU 7.4.2 — TRỰC QUAN HÓA PARETO FRONT
# ================================================================
with tab2:
    if "bai7_result" not in st.session_state:
        st.info("⚠️ Hãy chạy NSGA-II ở tab **7.4.1** trước để xem trực quan hóa Pareto Front.")
    else:
        out = st.session_state["bai7_result"]
        F, idx = out["F"], out["idx"]

        st.markdown("#### 🌐 Scatter 3D — Pareto Front")
        st.markdown(
            "<small style='color:#94a3b8'>Mỗi điểm = 1 nghiệm Pareto. Trục X = f1 GDP gain (↑ tốt), "
            "Trục Y = f2 Bất bình đẳng (↓ tốt), Trục Z = f3 Phát thải CO₂ (↓ tốt). "
            "Màu điểm = f4 Rủi ro an ninh (xanh = thấp = tốt, đỏ = cao).</small>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(logic.fig_pareto_3d(F, idx, CHART_COLORS), use_container_width=True)

        st.divider()
        st.markdown("#### 📈 Parallel Coordinates — 4 mục tiêu")
        st.markdown(
            "<small style='color:#94a3b8'>Tất cả giá trị đã chuẩn hóa về [0,1], với <b>1 = tốt nhất</b> "
            "cho cả 4 mục tiêu. Đường nằm ngang ⇒ nghiệm cân bằng; đường zic-zac ⇒ đánh đổi mạnh giữa "
            "các mục tiêu. Màu đường = giá trị f1 GDP gain (kéo các thanh trượt trên mỗi trục để lọc).</small>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(logic.fig_parallel_coords(F, CHART_COLORS), use_container_width=True)

        st.markdown("""
<div class="result-box">
    <h4>💬 Đọc biểu đồ</h4>
    <p>→ <b>Scatter 3D:</b> đường biên ngoài cùng (mặt lồi hướng về phía GDP cao, BĐ thấp, CO₂ thấp)
       chính là Pareto front — không có nghiệm nào tốt hơn ở cả 3 chiều cùng lúc.</p>
    <p>→ Quan sát xu hướng: GDP càng cao thì phát thải CO₂ và bất bình đẳng vùng có xu hướng
       tăng theo — đây là bản chất đánh đổi (trade-off) của bài toán đa mục tiêu.</p>
    <p>→ <b>Parallel Coordinates:</b> nghiệm "GDP cao nhất" thường có f2, f3 thấp (gần 0 = xấu)
       — tức hy sinh bình đẳng & môi trường để đổi lấy tăng trưởng.</p>
    <p>→ Nghiệm "Xanh nhất" có f3 cao (gần 1 = tốt) nhưng f1 (GDP) thường thấp hơn đáng kể.</p>
</div>
""", unsafe_allow_html=True)

# ================================================================
# CÂU 7.4.3 — TOPSIS CHỌN NGHIỆM THỎA HIỆP
# ================================================================
with tab3:
    if "bai7_result" not in st.session_state:
        st.info("⚠️ Hãy chạy NSGA-II ở tab **7.4.1** trước để chọn nghiệm thỏa hiệp.")
    else:
        out = st.session_state["bai7_result"]
        F, X_pareto, idx = out["F"], out["X_pareto"], out["idx"]

        st.markdown("#### ⚙️ Trọng số ưu tiên chính sách")
        st.markdown(
            "<small style='color:#94a3b8'>Điều chỉnh trọng số cho 4 mục tiêu (sẽ tự động chuẩn hóa "
            "về tổng = 1). Mặc định theo đề bài: GDP=0.40, Bao trùm=0.25, Môi trường=0.20, An ninh=0.15.</small>",
            unsafe_allow_html=True,
        )

        wc1, wc2, wc3, wc4 = st.columns(4)
        with wc1:
            w_gdp = st.slider("Tăng trưởng GDP", 0.0, 1.0, 0.40, 0.05)
        with wc2:
            w_eq = st.slider("Bao trùm xã hội", 0.0, 1.0, 0.25, 0.05)
        with wc3:
            w_env = st.slider("Môi trường", 0.0, 1.0, 0.20, 0.05)
        with wc4:
            w_sec = st.slider("An ninh dữ liệu", 0.0, 1.0, 0.15, 0.05)

        w_raw = np.array([w_gdp, w_eq, w_env, w_sec])
        w_sum = w_raw.sum()
        w_policy = w_raw / w_sum if w_sum > 0 else np.array([0.25, 0.25, 0.25, 0.25])
        policy_names = ["Tăng trưởng GDP", "Bao trùm xã hội", "Môi trường", "An ninh dữ liệu"]

        c1, c2 = st.columns([1, 1.4])
        with c1:
            df_w = pd.DataFrame({"Trọng số (chuẩn hóa)": w_policy}, index=policy_names)
            st.dataframe(df_w.style.format("{:.3f}"), use_container_width=True)
            st.caption(f"Tổng trọng số nhập = {w_sum:.2f} → đã chuẩn hóa về 1.00")
        with c2:
            st.plotly_chart(
                logic.fig_weight_bar(w_policy, policy_names, CHART_COLORS, "Trọng số chính sách (đã chuẩn hóa)"),
                use_container_width=True,
            )

        is_benefit = [True, False, False, False]
        C_scores = logic.topsis_pareto(F, w_policy, is_benefit)
        idx_compromise = int(C_scores.argmax())

        st.divider()
        st.markdown("#### 🏆 So sánh các nghiệm tiêu biểu")
        df_special = logic.special_solutions_table(F, idx, C_scores, idx_compromise)
        st.dataframe(df_special.style.format({
            "f1 GDP": "{:.1f}", "f2 BĐ": "{:.1f}", "f3 CO₂": "{:.1f}", "f4 AT": "{:.2f}", "C*": "{:.4f}",
        }), use_container_width=True)

        st.markdown(f"""
<div class="result-box">
    <h4>🎯 Nghiệm thỏa hiệp được chọn (TOPSIS)</h4>
    <p>★ Nghiệm idx = <b>{idx_compromise}</b>, C* = <b>{C_scores[idx_compromise]:.4f}</b></p>
    <p>→ GDP gain = {F[idx_compromise,0]:,.1f} tỷ VND &nbsp;|&nbsp;
       Bất bình đẳng = {F[idx_compromise,1]:.1f} &nbsp;|&nbsp;
       CO₂ = {F[idx_compromise,2]:.1f} &nbsp;|&nbsp;
       Rủi ro an ninh = {F[idx_compromise,3]:.2f}</p>
</div>
""", unsafe_allow_html=True)

        st.session_state["bai7_idx_compromise"] = idx_compromise
        st.session_state["bai7_w_policy"] = w_policy

        st.divider()
        st.markdown("#### 💰 Phân bổ ngân sách — Nghiệm thỏa hiệp (tỷ VND)")
        df_alloc = logic.allocation_dataframe(X_pareto, idx_compromise)
        st.dataframe(df_alloc.style.format("{:.1f}"), use_container_width=True)

        totals = df_alloc.sum()
        st.caption(
            f"Tổng theo hạng mục — I: {totals['I (Hạ tầng)']:.1f} · "
            f"D: {totals['D (CĐS DN)']:.1f} · AI: {totals['AI']:.1f} · "
            f"H: {totals['H (Nhân lực)']:.1f} tỷ VND &nbsp;|&nbsp; "
            f"Tổng ngân sách sử dụng: {totals['Tổng vùng']:.1f} / {logic.BUDGET_TOTAL:,} tỷ VND"
        )

        st.plotly_chart(logic.fig_allocation_bar(df_alloc, CHART_COLORS), use_container_width=True)

# ================================================================
# CÂU 7.4.4 — PHÂN TÍCH CHI PHÍ CƠ HỘI
# ================================================================
with tab4:
    if "bai7_result" not in st.session_state:
        st.info("⚠️ Hãy chạy NSGA-II ở tab **7.4.1** trước.")
    elif "bai7_idx_compromise" not in st.session_state:
        st.info("⚠️ Hãy mở tab **7.4.3** trước để xác định nghiệm thỏa hiệp (TOPSIS).")
    else:
        out = st.session_state["bai7_result"]
        F, idx = out["F"], out["idx"]
        idx_compromise = st.session_state["bai7_idx_compromise"]

        st.markdown("#### 📊 So sánh: GDP cao nhất vs. Nghiệm thỏa hiệp")
        st.markdown(
            "<small style='color:#94a3b8'>Nếu chọn nghiệm <b>GDP cao nhất</b> thay vì nghiệm "
            "<b>thỏa hiệp</b>, được thêm bao nhiêu GDP và phải hy sinh bao nhiêu % về bao trùm, "
            "môi trường, an ninh?</small>", unsafe_allow_html=True,
        )

        df_opp = logic.opportunity_cost_table(F, idx["best_gdp"], idx_compromise,
                                               label_a="GDP cao nhất", label_b="Thỏa hiệp")
        st.dataframe(df_opp.style.format({
            "GDP cao nhất": "{:.2f}", "Thỏa hiệp": "{:.2f}", "Δ tuyệt đối": "{:+.2f}", "Δ %": "{:+.1f}%",
        }), use_container_width=True)

        gdp_gain = df_opp.loc["f1: GDP gain (tỷ VND)", "Δ %"]
        eq_cost = df_opp.loc["f2: Bất bình đẳng", "Δ %"]
        env_cost = df_opp.loc["f3: Phát thải CO₂", "Δ %"]
        sec_cost = df_opp.loc["f4: Rủi ro an ninh", "Δ %"]

        st.markdown(f"""
<div class="result-box">
    <h4>📐 Kết luận chi phí cơ hội</h4>
    <p>Khi chọn nghiệm <b>GDP cao nhất</b> thay vì nghiệm <b>thỏa hiệp</b>:</p>
    <p>✅ <b>ĐƯỢC:</b> GDP tăng thêm <b>{gdp_gain:+.1f}%</b></p>
    <p>❌ <b>MẤT:</b></p>
    <p>　• Bất bình đẳng tăng <b>{eq_cost:+.1f}%</b></p>
    <p>　• Phát thải CO₂ tăng <b>{env_cost:+.1f}%</b></p>
    <p>　• Rủi ro an ninh thay đổi <b>{sec_cost:+.1f}%</b></p>
</div>
""", unsafe_allow_html=True)

        st.divider()
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("##### 🕸️ Radar — So sánh 4 nghiệm tiêu biểu")
            idx_dict = {
                "comp": idx_compromise, "gdp": idx["best_gdp"],
                "env": idx["best_env"], "eq": idx["best_eq"],
            }
            labels_dict = {
                "comp": "Thỏa hiệp", "gdp": "GDP cao nhất",
                "env": "Xanh nhất", "eq": "Bình đẳng nhất",
            }
            st.plotly_chart(
                logic.fig_radar_solutions(F, idx_dict, labels_dict, CHART_COLORS),
                use_container_width=True,
            )
        with c2:
            st.markdown("##### 📊 Chi phí cơ hội (%)")
            st.plotly_chart(logic.fig_opportunity_bar(df_opp, CHART_COLORS), use_container_width=True)

        st.markdown("""
<div class="result-box">
    <h4>💬 Nhận xét tổng hợp</h4>
    <p>→ Nghiệm <b>GDP cao nhất</b> tối đa hóa f1 nhưng đẩy bất bình đẳng vùng và phát thải CO₂
       lên gần mức cao nhất trong tập Pareto — phản ánh đánh đổi rõ rệt giữa tăng trưởng và
       bền vững/bao trùm.</p>
    <p>→ Nghiệm <b>thỏa hiệp (TOPSIS)</b> chỉ hy sinh một phần GDP nhưng cải thiện đáng kể
       các mục tiêu còn lại — phù hợp với cách tiếp cận "phát triển hài hòa" theo chính sách
       trọng số đã chọn.</p>
    <p>→ <b>Khuyến nghị:</b> nếu mục tiêu chính sách ưu tiên tăng trưởng ngắn hạn, chọn nghiệm
       GDP cao nhất; nếu ưu tiên phát triển bền vững & công bằng vùng dài hạn, nghiệm thỏa hiệp
       là lựa chọn hợp lý hơn.</p>
</div>
""", unsafe_allow_html=True)
