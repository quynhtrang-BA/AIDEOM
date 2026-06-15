# -*- coding: utf-8 -*-
"""
modules/utils.py
Shared utilities: CSS injection, common page config, color palette
"""

import streamlit as st


# ── Màu sắc chung ─────────────────────────────────────────────────────────────
COLORS = {
    "blue":    "#3b82f6",
    "indigo":  "#6366f1",
    "violet":  "#8b5cf6",
    "pink":    "#ec4899",
    "red":     "#ef4444",
    "orange":  "#f97316",
    "yellow":  "#eab308",
    "green":   "#22c55e",
    "teal":    "#14b8a6",
    "cyan":    "#06b6d4",
    "bg":      "#0f172a",
    "card":    "#1e293b",
    "border":  "#334155",
    "text":    "#f1f5f9",
    "muted":   "#94a3b8",
}

CHART_COLORS = [
    "#3b82f6", "#22c55e", "#f97316", "#a855f7",
    "#ec4899", "#14b8a6", "#eab308", "#ef4444",
]


def page_config(title: str, icon: str = "🇻🇳"):
    """Thiết lập cấu hình trang chuẩn."""
    st.set_page_config(
        page_title=f"{title} | AIDEOM-VN",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def inject_css():
    """Inject CSS dùng chung cho tất cả các trang."""
    st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0f172a; min-width: 240px; }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebarNav"] a { border-radius: 6px; padding: 4px 10px; transition: background 0.15s; }
[data-testid="stSidebarNav"] a:hover { background: #1e293b !important; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #1d4ed8 !important; font-weight: 600; }
.main .block-container { padding-top: 1.5rem; }
[data-testid="metric-container"] {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 10px; padding: 16px !important;
}
.page-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    border-left: 4px solid #3b82f6;
    border-radius: 0 12px 12px 0;
    padding: 20px 24px; margin-bottom: 24px;
}
.page-header .bai-num { font-size: 0.75rem; color: #60a5fa; font-weight: 700;
                         letter-spacing: 2px; text-transform: uppercase; }
.page-header h2 { font-size: 1.7rem; font-weight: 800; color: #f1f5f9; margin: 4px 0 6px; }
.page-header .subtitle { font-size: 0.9rem; color: #94a3b8; }
.result-box {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 10px; padding: 18px 20px; margin: 8px 0;
}
.result-box h4 { color: #60a5fa; margin: 0 0 8px; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; }
.result-box p  { color: #f1f5f9; margin: 0; font-size: 1.05rem; }
.status-ok  { color: #22c55e; font-weight: 700; }
.status-err { color: #ef4444; font-weight: 700; }
.coming-soon {
    background: #1e293b; border: 2px dashed #334155;
    border-radius: 12px; padding: 60px 40px; text-align: center;
    color: #64748b;
}
.coming-soon .icon { font-size: 3rem; margin-bottom: 12px; }
.coming-soon h3 { color: #94a3b8; margin: 0 0 8px; }
stTabs [data-baseweb="tab-list"] { gap: 8px; }
stTabs [data-baseweb="tab"] {
    background: #1e293b; border-radius: 8px 8px 0 0;
    border: 1px solid #334155; padding: 8px 20px;
}
</style>
""", unsafe_allow_html=True)


def page_header(bai_num: str, title: str, subtitle: str = ""):
    """Render header chuẩn cho mỗi trang bài."""
    st.markdown(f"""
<div class="page-header">
    <div class="bai-num">{bai_num}</div>
    <h2>{title}</h2>
    {"<div class='subtitle'>" + subtitle + "</div>" if subtitle else ""}
</div>
""", unsafe_allow_html=True)


def sidebar_info(data_sources: str = "NSO, MoST, MIC, MPI, WB, GII 2025"):
    """Sidebar branding chung."""
    with st.sidebar:
        st.markdown("### 🇻🇳 AIDEOM-VN")
        st.markdown(
            "<small style='color:#94a3b8'>Mô hình ra quyết định<br>phát triển kinh tế VN</small>",
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(f"<small style='color:#64748b'>📁 Dữ liệu: {data_sources}</small>",
                    unsafe_allow_html=True)


def coming_soon_block(module_name: str, description: str):
    """Placeholder cho module chưa implement."""
    st.markdown(f"""
<div class="coming-soon">
    <div class="icon">⚙️</div>
    <h3>{module_name} — Đang phát triển</h3>
    <p>{description}</p>
</div>
""", unsafe_allow_html=True)
