# -*- coding: utf-8 -*-
"""
AIDEOM-VN — Mô hình Ra Quyết Định Phát Triển Kinh Tế Việt Nam
Trang chủ (Home)
"""

import streamlit as st

st.set_page_config(
    page_title="AIDEOM-VN",
    page_icon="🇻🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS tùy chỉnh sidebar & tổng thể ──────────────────────────────────────────
st.markdown("""
<style>
/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f172a;
    min-width: 240px;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebarNav"] a {
    border-radius: 6px;
    padding: 4px 10px;
    transition: background 0.15s;
}
[data-testid="stSidebarNav"] a:hover {
    background: #1e293b !important;
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: #1d4ed8 !important;
    font-weight: 600;
}
/* Main area */
.main .block-container { padding-top: 2rem; }
/* Metric cards */
[data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px !important;
}
/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    border-radius: 16px;
    padding: 48px 40px;
    margin-bottom: 32px;
    color: #fff;
}
.hero-banner h1 { font-size: 2.6rem; font-weight: 800; margin: 0 0 8px; }
.hero-banner p  { font-size: 1.1rem; opacity: 0.85; margin: 0; }
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.82rem;
    margin: 12px 6px 0 0;
}
/* Card grid */
.card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 16px;
    margin-top: 8px;
}
.bai-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px 22px;
    transition: border-color 0.2s, transform 0.15s;
    cursor: default;
}
.bai-card:hover {
    border-color: #3b82f6;
    transform: translateY(-2px);
}
.bai-card .num  { font-size: 0.75rem; color: #94a3b8; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; }
.bai-card .title{ font-size: 1.05rem; font-weight: 700; color: #f1f5f9; margin: 4px 0 6px; }
.bai-card .desc { font-size: 0.88rem; color: #94a3b8; line-height: 1.5; }
.bai-card .tag  { display: inline-block; background: #1d4ed820; border: 1px solid #3b82f640;
                  color: #60a5fa; border-radius: 4px; font-size: 0.75rem; padding: 2px 8px; margin-top: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar branding ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🇻🇳 AIDEOM-VN")
    st.markdown(
        "<small style='color:#94a3b8'>Mô hình ra quyết định<br>phát triển kinh tế VN<br>trong kỷ nguyên AI</small>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("<small style='color:#64748b'>📁 Dữ liệu: NSO, MoST, MIC,<br>MPI, WB, GII 2025</small>",
                unsafe_allow_html=True)

# ── Hero banner ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div style="font-size:0.9rem;color:#93c5fd;font-weight:600;letter-spacing:2px;
                text-transform:uppercase;margin-bottom:8px">AIDEOM-VN Dashboard</div>
    <h1>🇻🇳 Mô hình AIDEOM-VN</h1>
    <p>AI-driven Decision-making for Economic Optimization Model — Việt Nam</p>
    <p style="margin-top:8px;font-size:0.95rem;opacity:0.75">
        Hệ thống tích hợp 12 module tối ưu hóa kinh tế, từ dự báo GDP đến học tăng cường,
        phục vụ hoạch định chính sách phát triển Việt Nam 2026–2035.
    </p>
    <span class="badge">Python</span>
    <span class="badge">Streamlit</span>
    <span class="badge">Pyomo</span>
    <span class="badge">pymoo</span>
    <span class="badge">stable-baselines3</span>
</div>
""", unsafe_allow_html=True)

# ── Card grid các bài ─────────────────────────────────────────────────────────
BAI_LIST = [
    ("BÀI 1", "Cobb-Douglas + AI",
     "Hàm sản xuất mở rộng 5 yếu tố: K, L, D, AI, H. Tính TFP, dự báo GDP 2030 với MAPE.",
     "Dự báo kinh tế"),
    ("BÀI 2", "LP Ngân sách số",
     "Quy hoạch tuyến tính phân bổ 100 nghìn tỷ vào 4 hạng mục đầu tư số tối đa GDP.",
     "Tối ưu LP"),
    ("BÀI 3", "Priority 10 ngành",
     "Chỉ số ưu tiên ngành Priority_i cho 10 ngành kinh tế Việt Nam 2024.",
     "Phân tích ngành"),
    ("BÀI 4", "LP Ngành-vùng",
     "Tối ưu hóa phân bổ ngân sách theo ngành và vùng kinh tế với ràng buộc C5.",
     "Tối ưu LP"),
    ("BÀI 5", "MIP 15 dự án",
     "Quy hoạch nguyên hỗn hợp lựa chọn tối ưu 15 dự án đầu tư số quốc gia.",
     "Tối ưu MIP"),
    ("BÀI 6", "TOPSIS 6 vùng",
     "Xếp hạng sẵn sàng chuyển đổi số của 6 vùng kinh tế Việt Nam bằng TOPSIS.",
     "Đa tiêu chí"),
    ("BÀI 7", "NSGA-II Pareto",
     "Tối ưu đa mục tiêu Pareto với NSGA-II: cân bằng GDP vs công bằng vùng.",
     "Đa mục tiêu"),
    ("BÀI 8", "Động 2026-2035",
     "Tối ưu động liên thời gian 10 năm với SLSQP, ràng buộc tăng trưởng TFP.",
     "Tối ưu động"),
    ("BÀI 9", "Lao động & AI",
     "Phân bổ ngân sách AI và đào tạo lại 8 ngành, tối thiểu hóa thất nghiệp công nghệ.",
     "Lao động"),
    ("BÀI 10", "Stochastic SP",
     "Quy hoạch ngẫu nhiên 2 giai đoạn (Pyomo + GLPK), tính VSS, EVPI, EEV.",
     "Stochastic"),
    ("BÀI 11", "Q-learning RL",
     "Học tăng cường Q-Learning + DQN cho chính sách kinh tế thích nghi VN 2026.",
     "RL"),
    ("BÀI 12", "AIDEOM Tích hợp",
     "Dashboard tích hợp M1–M6, 5 kịch bản chính sách S1–S5, cảnh báo rủi ro 2030.",
     "Tích hợp"),
]

cols_per_row = 3
cards_html = '<div class="card-grid">'
for num, title, desc, tag in BAI_LIST:
    cards_html += f"""
    <div class="bai-card">
        <div class="num">{num}</div>
        <div class="title">{title}</div>
        <div class="desc">{desc}</div>
        <span class="tag">{tag}</span>
    </div>"""
cards_html += "</div>"
st.markdown(cards_html, unsafe_allow_html=True)

# ── Footer stats ───────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Số module", "12", "M1 → M12")
c2.metric("Giai đoạn", "2026–2035", "10 năm")
c3.metric("Kịch bản", "5", "S1–S5")
c4.metric("Thuật toán", "8+", "LP/MIP/RL/SP...")
