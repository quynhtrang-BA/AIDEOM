# -*- coding: utf-8 -*-
"""
modules/bai6_logic.py
BÀI 6 — TOPSIS: Xếp hạng 6 vùng kinh tế Việt Nam theo mức độ ưu tiên đầu tư AI

Module này chứa toàn bộ logic tính toán (không phụ thuộc Streamlit):
  - Dữ liệu đầu vào (ma trận quyết định, trọng số chuyên gia)
  - Hàm TOPSIS chuẩn 5 bước
  - Trọng số Entropy
  - Trọng số AHP (Eigenvector method)
  - Phân tích độ nhạy theo w_AI Readiness
  - Các hàm dựng biểu đồ Plotly (đồng bộ màu với CHART_COLORS của utils.py)
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ================================================================
# 1. DỮ LIỆU ĐẦU VÀO
# ================================================================
VUNG_LIST = ['TDMNPB', 'ĐBSH', 'BTB & ĐHTB', 'Tây Nguyên', 'ĐNB', 'ĐBSCL']

TEN_VUNG_DAY = {
    'TDMNPB':     'Trung du & Miền núi phía Bắc',
    'ĐBSH':       'Đồng bằng sông Hồng',
    'BTB & ĐHTB': 'Bắc Trung Bộ & Duyên hải Trung Bộ',
    'Tây Nguyên': 'Tây Nguyên',
    'ĐNB':        'Đông Nam Bộ',
    'ĐBSCL':      'Đồng bằng sông Cửu Long',
}

TIEU_CHI = ['GRDP/người', 'FDI', 'Digital Index', 'AI Readiness',
            'LĐ ĐT', 'R&D/GRDP', 'Internet', 'Gini']

LOAI_TIEU_CHI = ['max', 'max', 'max', 'max', 'max', 'max', 'max', 'min']

X = np.array([
    [57.0,  3.5, 38, 22, 21.5, 0.18, 72, 0.405],
    [152.3, 20.0, 78, 68, 36.8, 0.85, 92, 0.358],
    [87.5,   8.2, 55, 40, 27.5, 0.32, 84, 0.372],
    [68.9,   0.8, 32, 18, 18.2, 0.15, 68, 0.412],
    [158.9, 18.5, 82, 75, 42.5, 0.78, 94, 0.385],
    [80.5,   2.1, 48, 30, 16.8, 0.22, 78, 0.392]
])

W_EXPERT = np.array([0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10])

N_VUNG, N_TC = X.shape

# Index của tiêu chí "AI Readiness" trong TIEU_CHI
IDX_AI = 3


# ================================================================
# HÀM TIỆN ÍCH DỮ LIỆU
# ================================================================
def get_input_dataframe() -> pd.DataFrame:
    """Trả về DataFrame ma trận quyết định gốc (6 vùng × 8 tiêu chí)."""
    return pd.DataFrame(X, index=VUNG_LIST, columns=TIEU_CHI)


def get_weight_dataframe(w: np.ndarray = None) -> pd.DataFrame:
    """Trả về DataFrame trọng số (1 dòng)."""
    if w is None:
        w = W_EXPERT
    return pd.DataFrame([w], columns=TIEU_CHI, index=["Trọng số"])


def get_criteria_type_dataframe() -> pd.DataFrame:
    """Trả về DataFrame loại tiêu chí (max/min)."""
    return pd.DataFrame([LOAI_TIEU_CHI], columns=TIEU_CHI, index=["Loại"])


# ================================================================
# HÀM TOPSIS CHUẨN (5 BƯỚC)
# ================================================================
def topsis(X: np.ndarray, w: np.ndarray, loai: list = None) -> dict:
    """
    TOPSIS 5 bước:
      1. Chuẩn hóa vector
      2. Nhân trọng số
      3. Xác định A* và A-
      4. Tính S* và S-
      5. Tính C* = S- / (S* + S-)

    Trả về dict gồm:
      R, V          : ma trận chuẩn hóa & ma trận trọng số (np.ndarray)
      A_star, A_neg : nghiệm lý tưởng tốt nhất / tệ nhất (np.ndarray)
      S_star, S_neg : khoảng cách Euclid (np.ndarray)
      C_star        : hệ số tương đồng (np.ndarray)
      df_result     : DataFrame kết quả (S*, S-, C*, Xếp hạng) theo vùng
      df_R, df_V    : DataFrame của R, V (vùng × tiêu chí)
      df_ideal      : DataFrame A*/A- theo tiêu chí
    """
    n_tc = X.shape[1]

    # Bước 1 – Chuẩn hóa vector
    norm_col = np.sqrt((X ** 2).sum(axis=0))
    R = X / norm_col

    # Bước 2 – Ma trận trọng số
    V = R * w

    # Bước 3 – A* (lý tưởng tốt nhất) và A- (lý tưởng tệ nhất)
    A_star = np.zeros(n_tc)
    A_neg = np.zeros(n_tc)
    for j, lt in enumerate(loai):
        if lt == 'max':
            A_star[j] = V[:, j].max()
            A_neg[j] = V[:, j].min()
        else:  # 'min' – nhỏ hơn là tốt hơn
            A_star[j] = V[:, j].min()
            A_neg[j] = V[:, j].max()

    # Bước 4 – Khoảng cách Euclid
    S_star = np.sqrt(((V - A_star) ** 2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))

    # Bước 5 – Hệ số tương đồng
    C_star = S_neg / (S_star + S_neg)

    ranks = C_star.argsort()[::-1].argsort() + 1

    df_result = pd.DataFrame({
        "S*": S_star,
        "S-": S_neg,
        "C*": C_star,
        "Xếp hạng": ranks,
    }, index=VUNG_LIST)

    df_R = pd.DataFrame(R, index=VUNG_LIST, columns=TIEU_CHI)
    df_V = pd.DataFrame(V, index=VUNG_LIST, columns=TIEU_CHI)
    df_ideal = pd.DataFrame(
        [A_star, A_neg],
        index=["A* (Tốt nhất)", "A- (Tệ nhất)"],
        columns=TIEU_CHI,
    )

    return {
        "R": R, "V": V,
        "A_star": A_star, "A_neg": A_neg,
        "S_star": S_star, "S_neg": S_neg,
        "C_star": C_star,
        "df_result": df_result,
        "df_R": df_R, "df_V": df_V,
        "df_ideal": df_ideal,
    }


# ================================================================
# TRỌNG SỐ ENTROPY
# ================================================================
def entropy_weight(X: np.ndarray) -> dict:
    """
    Tính trọng số Entropy:
      p_ij = x_ij / Σ x_ij  (chuẩn hóa tỷ lệ theo cột)
      E_j  = -k × Σ p_ij × ln(p_ij),   k = 1/ln(m)
      w_j  = (1 - E_j) / Σ(1 - E_j)

    Trả về dict: w, E, P, df_detail
    """
    m = X.shape[0]
    k = 1.0 / np.log(m)

    col_sum = X.sum(axis=0)
    P = X / col_sum

    P_safe = np.where(P > 0, P, 1e-12)
    E = -k * (P_safe * np.log(P_safe)).sum(axis=0)

    d = 1 - E
    w = d / d.sum()

    df_detail = pd.DataFrame({
        "Tiêu chí": TIEU_CHI,
        "E_j (Entropy)": E,
        "1 - E_j": d,
        "w_Entropy": w,
    })

    return {"w": w, "E": E, "P": P, "df_detail": df_detail}


# ================================================================
# AHP — EIGENVECTOR METHOD
# ================================================================
def get_ahp_pcm() -> np.ndarray:
    """
    Ma trận so sánh cặp AHP (8×8) – Thang đo Saaty.
    Giả định chuyên gia ưu tiên:
      AI Readiness > Digital Index > R&D/GRDP > LĐ ĐT
        > FDI = GRDP/người > Internet > Gini
    """
    AHP_PCM = np.array([
        # GR    FDI   DI    AIR   LĐ    R&D   NET   GNI
        [1,   1,   1/3, 1/5, 1/3, 1/3, 3,   1],    # GRDP/người
        [1,   1,   1/3, 1/5, 1/3, 1/3, 3,   1],    # FDI
        [3,   3,   1,   1/3, 1,   1,   5,   3],    # Digital Index
        [5,   5,   3,   1,   3,   3,   7,   5],    # AI Readiness
        [3,   3,   1,   1/3, 1,   1,   5,   3],    # LĐ ĐT
        [3,   3,   1,   1/3, 1,   1,   5,   3],    # R&D/GRDP
        [1/3, 1/3, 1/5, 1/7, 1/5, 1/5, 1,   1/3],  # Internet
        [1,   1,   1/3, 1/5, 1/3, 1/3, 3,   1],    # Gini
    ], dtype=float)
    return AHP_PCM


def ahp_eigenvector(PCM: np.ndarray) -> dict:
    """
    Tính trọng số AHP bằng phương pháp vector riêng (Eigenvector method).
    Trả về dict: w, lambda_max, CI, CR, df_pcm, df_weight
    """
    n = PCM.shape[0]

    col_sums = PCM.sum(axis=0)
    PCM_norm = PCM / col_sums
    w = PCM_norm.mean(axis=1)

    Aw = PCM @ w
    lambda_max = (Aw / w).mean()

    RI_table = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12,
                6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    CI = (lambda_max - n) / (n - 1)
    CR = CI / RI_table.get(n, 1.49)

    df_pcm = pd.DataFrame(PCM, index=TIEU_CHI, columns=TIEU_CHI)
    df_weight = pd.DataFrame({
        "Tiêu chí": TIEU_CHI,
        "w_AHP": w,
    })

    return {
        "w": w, "lambda_max": lambda_max, "CI": CI, "CR": CR,
        "df_pcm": df_pcm, "df_weight": df_weight,
    }


# ================================================================
# PHÂN TÍCH ĐỘ NHẠY THEO w_AI
# ================================================================
def sensitivity_analysis(X: np.ndarray, w_expert: np.ndarray, loai: list,
                          idx_AI: int = IDX_AI,
                          w_AI_range: np.ndarray = None) -> pd.DataFrame:
    """
    Tính lại C* cho từng vùng khi w_AI Readiness thay đổi (0.10 -> 0.40),
    phần trọng số còn lại được co dãn tỷ lệ trên 7 tiêu chí khác.

    Trả về DataFrame: index = w_AI, columns = vùng, values = C*.
    """
    if w_AI_range is None:
        w_AI_range = np.arange(0.10, 0.41, 0.05)

    n_tc = X.shape[1]
    results = {v: [] for v in VUNG_LIST}
    w_AI_used = []

    for w_AI_val in w_AI_range:
        w_others_orig = w_expert.copy()
        w_others_orig[idx_AI] = 0.0
        sum_others = w_others_orig.sum()
        scale = (1.0 - w_AI_val) / sum_others

        w_new = w_expert.copy()
        for j in range(n_tc):
            if j != idx_AI:
                w_new[j] = w_expert[j] * scale
        w_new[idx_AI] = w_AI_val

        res = topsis(X, w_new, loai)
        w_AI_used.append(round(float(w_AI_val), 2))
        for i, v in enumerate(VUNG_LIST):
            results[v].append(res["C_star"][i])

    df_sens = pd.DataFrame(results, index=w_AI_used)
    df_sens.index.name = "w_AI"
    return df_sens


def gap_analysis(df_sens: pd.DataFrame, top1: str = "ĐNB", top2: str = "ĐBSH") -> dict:
    """
    Phân tích khoảng cách C* giữa hạng 1 và hạng 2 theo w_AI.
    Trả về dict: df_gap, gap_start, gap_end, ratio
    """
    gap_series = df_sens[top1] - df_sens[top2]
    df_gap = pd.DataFrame({
        f"C*({top1})": df_sens[top1],
        f"C*({top2})": df_sens[top2],
        "Khoảng cách": gap_series,
    })
    gap_start = gap_series.iloc[0]
    gap_end = gap_series.iloc[-1]
    ratio = gap_end / gap_start if gap_start != 0 else np.nan
    return {"df_gap": df_gap, "gap_start": gap_start, "gap_end": gap_end, "ratio": ratio}


# ================================================================
# CÁC HÀM DỰNG BIỂU ĐỒ PLOTLY (đồng bộ CHART_COLORS)
# ================================================================
def _apply_dark_layout(fig: go.Figure, title: str, xaxis_title: str = "", yaxis_title: str = "",
                        legend_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"),
        xaxis=dict(title=xaxis_title, gridcolor="#334155", zerolinecolor="#334155"),
        yaxis=dict(title=yaxis_title, gridcolor="#334155", zerolinecolor="#334155"),
        legend=dict(title=legend_title, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        height=440,
    )
    return fig


def fig_bar_c_star(df_result: pd.DataFrame, colors: list, title: str = "Hệ số tương đồng C* theo vùng") -> go.Figure:
    """Biểu đồ cột C* của 6 vùng — sắp theo thứ tự xếp hạng."""
    df_sorted = df_result.sort_values("Xếp hạng")
    bar_colors = [colors[i % len(colors)] for i in range(len(df_sorted))]

    fig = go.Figure(go.Bar(
        x=df_sorted.index,
        y=df_sorted["C*"],
        marker_color=bar_colors,
        text=[f"{v:.4f}" for v in df_sorted["C*"]],
        textposition="outside",
    ))
    _apply_dark_layout(fig, title, "Vùng kinh tế", "Hệ số tương đồng C*")
    return fig


def fig_grouped_bar_compare(df_compare: pd.DataFrame, value_cols: list, names: list,
                             colors: list, title: str) -> go.Figure:
    """Biểu đồ cột nhóm so sánh nhiều bộ C* (Expert / Entropy / AHP...)."""
    fig = go.Figure()
    for i, (col, name) in enumerate(zip(value_cols, names)):
        fig.add_trace(go.Bar(
            x=df_compare.index,
            y=df_compare[col],
            name=name,
            marker_color=colors[i % len(colors)],
            text=[f"{v:.3f}" for v in df_compare[col]],
            textposition="outside",
        ))
    fig.update_layout(barmode="group")
    _apply_dark_layout(fig, title, "Vùng kinh tế", "Hệ số tương đồng C*", "Kịch bản")
    return fig


def fig_sensitivity_line(df_sens: pd.DataFrame, colors: list,
                          title: str = "Phân tích độ nhạy C* theo trọng số AI Readiness (w_AI)") -> go.Figure:
    """Biểu đồ đường C* của 6 vùng theo w_AI."""
    fig = go.Figure()
    markers = ['circle', 'square', 'triangle-up', 'diamond', 'cross', 'star']
    for i, v in enumerate(VUNG_LIST):
        fig.add_trace(go.Scatter(
            x=df_sens.index,
            y=df_sens[v],
            mode="lines+markers",
            name=v,
            line=dict(color=colors[i % len(colors)], width=2.5),
            marker=dict(symbol=markers[i % len(markers)], size=8),
        ))
    _apply_dark_layout(fig, title, "Trọng số AI Readiness (w_AI)", "Hệ số tương đồng C*", "Vùng kinh tế")
    fig.update_xaxes(tickformat=".2f", dtick=0.05)
    return fig


def fig_radar_compare(C_dict: dict, colors: list, title: str = "So sánh C* — 3 kịch bản trọng số") -> go.Figure:
    """Radar chart so sánh C* của 6 vùng theo các kịch bản trọng số khác nhau.
    C_dict: {tên_kịch_bản: np.ndarray C* theo VUNG_LIST}
    """
    fig = go.Figure()
    for i, (name, c_arr) in enumerate(C_dict.items()):
        values = list(c_arr) + [c_arr[0]]
        cats = VUNG_LIST + [VUNG_LIST[0]]
        fig.add_trace(go.Scatterpolar(
            r=values, theta=cats, fill="toself", name=name,
            line=dict(color=colors[i % len(colors)]),
            opacity=0.55,
        ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"),
        polar=dict(
            bgcolor="#1e293b",
            radialaxis=dict(visible=True, gridcolor="#334155", color="#94a3b8"),
            angularaxis=dict(gridcolor="#334155", color="#e2e8f0"),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=40, t=60, b=40),
        height=480,
    )
    return fig


# ================================================================
# TÓM TẮT XẾP HẠNG (dùng cho result-box)
# ================================================================
def medal(rank: int) -> str:
    return {1: "🥇", 2: "🥈", 3: "🥉"}.get(int(rank), f"{int(rank)}.")


def ranking_lines(df_result: pd.DataFrame) -> list:
    """Trả về list các dòng text 'huy chương + tên vùng + C*' theo thứ tự xếp hạng."""
    lines = []
    for vung, row in df_result.sort_values("Xếp hạng").iterrows():
        lines.append(f"{medal(row['Xếp hạng'])} <b>{vung}</b> — C* = {row['C*']:.4f}")
    return lines
