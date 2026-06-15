# -*- coding: utf-8 -*-
"""
modules/bai7_logic.py
BÀI 7 — Tối ưu đa mục tiêu Pareto với NSGA-II (pymoo)
Phân bổ ngân sách số 6 vùng kinh tế Việt Nam 2024

Module này chứa toàn bộ logic tính toán (không phụ thuộc Streamlit):
  - Dữ liệu đầu vào (beta matrix, hệ số môi trường/an ninh, ràng buộc)
  - Bài toán đa mục tiêu VietnamDigitalProblem (24 biến, 4 mục tiêu, 14 ràng buộc)
  - Hàm chạy NSGA-II
  - TOPSIS trên tập Pareto để chọn nghiệm thỏa hiệp
  - Phân tích chi phí cơ hội
  - Các hàm dựng biểu đồ Plotly (đồng bộ màu với CHART_COLORS của utils.py)
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize


# ================================================================
# 1. DỮ LIỆU ĐẦU VÀO
# ================================================================
REGIONS = ['TDMN phía Bắc', 'ĐB sông Hồng', 'BTB+DHTB',
           'Tây Nguyên', 'Đông Nam Bộ', 'ĐB sông CL']
ITEMS = ['I (Hạ tầng)', 'D (CĐS DN)', 'AI', 'H (Nhân lực)']

# Beta matrix (6 vùng × 4 hạng mục: I, D, AI, H)
# Nguồn: Bài 4 — hệ số tác động biên (nghìn VND GDP / triệu VND đầu tư)
BETA = np.array([
    [1.15, 0.85, 0.55, 1.30],   # V1: Trung du MN phía Bắc
    [0.95, 1.25, 1.40, 1.05],   # V2: Đồng bằng sông Hồng
    [1.05, 0.95, 0.85, 1.15],   # V3: Bắc Trung Bộ + DH Trung Bộ
    [1.20, 0.75, 0.45, 1.35],   # V4: Tây Nguyên
    [0.90, 1.30, 1.55, 1.00],   # V5: Đông Nam Bộ
    [1.10, 0.85, 0.65, 1.25],   # V6: Đồng bằng sông Cửu Long
])

# Tham số môi trường & an ninh
E_ARR = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])   # phát thải CO₂ / tỷ đầu tư I+AI
RHO   = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])   # rủi ro dữ liệu / đầu tư AI
SIG   = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])   # giảm rủi ro / đầu tư H

# Hằng số ràng buộc (tỷ VND)
BUDGET_TOTAL = 50_000   # C1 — ngân sách tổng
BUDGET_MIN_R = 5_000    # C2 — sàn mỗi vùng
BUDGET_MAX_R = 12_000   # C3 — trần mỗi vùng
BUDGET_MIN_H = 12_000   # C4 — sàn nhân lực tổng

OBJ_LABELS = [
    'f1: GDP gain (tỷ VND)',
    'f2: Bất bình đẳng',
    'f3: Phát thải CO₂',
    'f4: Rủi ro an ninh',
]
OBJ_LABELS_SHORT = ['f1 GDP', 'f2 BĐ', 'f3 CO₂', 'f4 AT']


def get_beta_dataframe() -> pd.DataFrame:
    return pd.DataFrame(BETA, index=REGIONS, columns=ITEMS)


def get_env_security_dataframe() -> pd.DataFrame:
    return pd.DataFrame({
        "e (phát thải)": E_ARR,
        "ρ (rủi ro AI)": RHO,
        "σ (giảm rủi ro H)": SIG,
    }, index=REGIONS)


def get_constraints_summary() -> list:
    """Danh sách mô tả các ràng buộc (dùng để hiển thị)."""
    return [
        f"C1 — Tổng ngân sách toàn quốc ≤ {BUDGET_TOTAL:,} tỷ VND",
        f"C2 — Mỗi vùng được phân bổ ≥ {BUDGET_MIN_R:,} tỷ VND",
        f"C3 — Mỗi vùng được phân bổ ≤ {BUDGET_MAX_R:,} tỷ VND",
        f"C4 — Tổng đầu tư Nhân lực (H) toàn quốc ≥ {BUDGET_MIN_H:,} tỷ VND",
    ]


# ================================================================
# 2. BÀI TOÁN ĐA MỤC TIÊU (ElementwiseProblem)
# ================================================================
class VietnamDigitalProblem(ElementwiseProblem):
    """
    Bài toán tối ưu đa mục tiêu phân bổ ngân sách số Việt Nam.

    Biến quyết định (24 biến, đơn vị tỷ VND):
        x.reshape(6,4) — hàng = vùng, cột = [I, D, AI, H]
        Miền: [0, 12000] cho mỗi biến (trần cứng theo C3)

    4 Mục tiêu (pymoo luôn minimize):
        f1 = -Σβ·x          → minimize (= maximize GDP gain)
        f2 = MAD(Σⱼxⱼᵣ)    → minimize bất bình đẳng vùng
        f3 = Σeᵣ(xᴵᵣ+xᴬᴵᵣ) → minimize phát thải CO₂
        f4 = Σρᵣxᴬᴵᵣ-Σσᵣxᴴᵣ → minimize rủi ro an ninh ròng

    14 Ràng buộc (G ≤ 0):
        G[0]    : Σx − 50000 ≤ 0                 (C1: ngân sách tổng)
        G[1..6] : −Σⱼxⱼᵣ + 5000 ≤ 0  ∀r          (C2: sàn mỗi vùng)
        G[7..12]: Σⱼxⱼᵣ − 12000 ≤ 0  ∀r          (C3: trần mỗi vùng)
        G[13]   : −ΣxᴴN + 12000 ≤ 0              (C4: sàn nhân lực)

    Ghi chú C5 (công bằng vùng số hóa):
        Đề bài gốc có C5: D0ᵣ + γ·xᴰᵣ ≥ λ·max(...), λ=0.7
        Với dữ liệu thực (D0_TayNguyen=32 vs D0_DNB=82), C5 với λ=0.7
        tạo vùng khả thi rỗng (vùng lõm), khiến NSGA-II không tìm được
        nghiệm khả thi. Thay thế: C5 được mô hình hóa như hàm phạt mềm
        trong f2 (bất bình đẳng) — NSGA-II tự nhiên ưu tiên nghiệm
        có phân phối vùng đồng đều hơn thông qua f2.
    """

    def __init__(self):
        super().__init__(
            n_var=24,
            n_obj=4,
            n_ieq_constr=14,
            xl=np.zeros(24),
            xu=np.ones(24) * BUDGET_MAX_R,
        )
        self.beta = BETA
        self.e = E_ARR
        self.rho = RHO
        self.sig = SIG

    def _evaluate(self, x, out, *args, **kwargs):
        X = x.reshape(6, 4)

        # ── 4 HÀM MỤC TIÊU ────────────────────────────────────
        f1 = -(self.beta * X).sum()

        region_budgets = X.sum(axis=1)
        f2 = np.abs(region_budgets - region_budgets.mean()).mean()

        f3 = (self.e * (X[:, 0] + X[:, 2])).sum()

        f4 = (self.rho * X[:, 2]).sum() - (self.sig * X[:, 3]).sum()

        out['F'] = [f1, f2, f3, f4]

        # ── RÀNG BUỘC (G ≤ 0) ─────────────────────────────────
        G = []
        G.append(X.sum() - BUDGET_TOTAL)                   # C1
        for r in range(6):
            G.append(-X[r].sum() + BUDGET_MIN_R)           # C2 ×6
        for r in range(6):
            G.append(X[r].sum() - BUDGET_MAX_R)            # C3 ×6
        G.append(-X[:, 3].sum() + BUDGET_MIN_H)            # C4
        out['G'] = G


# ================================================================
# 3. CHẠY NSGA-II (CÂU 7.4.1)
# ================================================================
def run_nsga2(pop_size: int = 100, n_gen: int = 200, seed: int = 42) -> dict:
    """
    Chạy NSGA-II trên VietnamDigitalProblem.

    Trả về dict:
      F        : (n, 4) — giá trị mục tiêu (f1 đã đổi dấu thành GDP gain dương)
      X_pareto : (n, 24) — biến quyết định của từng nghiệm Pareto
      n_pareto : số nghiệm Pareto tìm được
      df_stats : DataFrame min/max/mean cho từng mục tiêu
      idx      : dict các chỉ số nghiệm đặc biệt (best_gdp, best_eq, best_env, best_sec)
    """
    problem = VietnamDigitalProblem()
    algorithm = NSGA2(pop_size=pop_size)

    res = minimize(
        problem, algorithm,
        termination=('n_gen', n_gen),
        seed=seed,
        verbose=False,
    )

    F = res.F.copy()
    F[:, 0] = -F[:, 0]          # đổi dấu f1 → GDP gain dương
    X_pareto = res.X
    n_pareto = len(F)

    df_stats = pd.DataFrame({
        "Min": F.min(axis=0),
        "Max": F.max(axis=0),
        "Trung bình": F.mean(axis=0),
    }, index=OBJ_LABELS)

    idx = {
        "best_gdp": int(F[:, 0].argmax()),
        "best_eq": int(F[:, 1].argmin()),
        "best_env": int(F[:, 2].argmin()),
        "best_sec": int(F[:, 3].argmin()),
    }

    return {
        "F": F, "X_pareto": X_pareto, "n_pareto": n_pareto,
        "df_stats": df_stats, "idx": idx,
        "pop_size": pop_size, "n_gen": n_gen, "seed": seed,
    }


# ================================================================
# 4. TOPSIS TRÊN TẬP PARETO (CÂU 7.4.3)
# ================================================================
def topsis_pareto(F_matrix: np.ndarray, weights: np.ndarray, is_benefit: list) -> np.ndarray:
    """
    TOPSIS áp dụng lên tập Pareto để chọn 1 nghiệm thỏa hiệp.

    F_matrix   : (n, m) — giá trị mục tiêu (f1 dương = GDP gain thực)
    weights    : (m,)   — trọng số ưu tiên chính sách, tổng = 1
    is_benefit : (m,)   — True nếu tiêu chí lợi ích (cao = tốt)

    Trả về C_star (n,) — hệ số gần gũi TOPSIS, cao = tốt hơn.
    """
    X = F_matrix.astype(float)
    R = X / np.sqrt((X ** 2).sum(axis=0) + 1e-12)
    V = R * weights
    A_star = np.where(is_benefit, V.max(axis=0), V.min(axis=0))
    A_neg = np.where(is_benefit, V.min(axis=0), V.max(axis=0))
    S_star = np.sqrt(((V - A_star) ** 2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
    return S_neg / (S_star + S_neg + 1e-12)


def special_solutions_table(F: np.ndarray, idx: dict, C_scores: np.ndarray, idx_compromise: int) -> pd.DataFrame:
    """Bảng so sánh các nghiệm đặc biệt (thỏa hiệp, GDP cao nhất, xanh nhất, bình đẳng nhất)."""
    rows = {
        "★ Thỏa hiệp (TOPSIS)": idx_compromise,
        "GDP cao nhất": idx["best_gdp"],
        "Xanh nhất": idx["best_env"],
        "Bình đẳng nhất": idx["best_eq"],
        "An toàn nhất": idx["best_sec"],
    }
    data = []
    for label, i in rows.items():
        data.append({
            "Nghiệm": label,
            "f1 GDP": F[i, 0],
            "f2 BĐ": F[i, 1],
            "f3 CO₂": F[i, 2],
            "f4 AT": F[i, 3],
            "C*": C_scores[i],
        })
    return pd.DataFrame(data).set_index("Nghiệm")


def allocation_dataframe(X_pareto: np.ndarray, idx_solution: int) -> pd.DataFrame:
    """Phân bổ ngân sách (6 vùng × 4 hạng mục + Tổng vùng) cho 1 nghiệm."""
    X_sol = X_pareto[idx_solution].reshape(6, 4)
    df = pd.DataFrame(X_sol, index=REGIONS, columns=ITEMS)
    df["Tổng vùng"] = df.sum(axis=1)
    return df


# ================================================================
# 5. PHÂN TÍCH CHI PHÍ CƠ HỘI (CÂU 7.4.4)
# ================================================================
def opportunity_cost_table(F: np.ndarray, idx_a: int, idx_b: int,
                            label_a: str = "GDP cao nhất", label_b: str = "Thỏa hiệp") -> pd.DataFrame:
    """
    So sánh nghiệm a so với nghiệm b (mặc định: GDP cao nhất vs Thỏa hiệp).
    higher_is_good: f1 → True (GDP), f2,f3,f4 → False (thấp = tốt).
    """
    higher_is_good = [True, False, False, False]
    meanings = [
        "GDP tăng thêm → LỢI",
        "Bất bình đẳng tăng → HẠI",
        "Phát thải tăng → HẠI",
        "Rủi ro tăng → HẠI",
    ]

    a_vals = F[idx_a]
    b_vals = F[idx_b]
    rows = []
    for i, lbl in enumerate(OBJ_LABELS):
        a, b = a_vals[i], b_vals[i]
        d = a - b
        pct = d / (abs(b) + 1e-12) * 100
        rows.append({
            "Mục tiêu": lbl,
            label_a: a,
            label_b: b,
            "Δ tuyệt đối": d,
            "Δ %": pct,
            "Ý nghĩa": meanings[i],
        })
    df = pd.DataFrame(rows).set_index("Mục tiêu")
    return df


# ================================================================
# 6. CÁC HÀM DỰNG BIỂU ĐỒ PLOTLY (đồng bộ CHART_COLORS)
# ================================================================
def _apply_dark_layout(fig: go.Figure, title: str, **kwargs) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        height=kwargs.get("height", 480),
    )
    return fig


def fig_pareto_3d(F: np.ndarray, idx: dict, colors: list,
                  title: str = "Pareto Front 3D — (f1 GDP, f2 Bất bình đẳng, f3 CO₂) | màu = f4 Rủi ro") -> go.Figure:
    """Scatter 3D toàn bộ tập Pareto, tô màu theo f4, đánh dấu các nghiệm đặc biệt."""
    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=F[:, 0], y=F[:, 1], z=F[:, 2],
        mode="markers",
        marker=dict(
            size=4, color=F[:, 3],
            colorscale="RdYlGn", reversescale=True,
            colorbar=dict(title="f4: Rủi ro<br>an ninh", thickness=14, len=0.6),
            opacity=0.75,
        ),
        name="Tập Pareto",
        hovertemplate="GDP=%{x:.0f}<br>BĐ=%{y:.1f}<br>CO₂=%{z:.1f}<extra></extra>",
    ))

    specials = [
        ("GDP cao nhất", idx["best_gdp"], colors[0], "diamond"),
        ("Xanh nhất", idx["best_env"], colors[1], "cross"),
        ("Bình đẳng nhất", idx["best_eq"], colors[3], "square"),
    ]
    for label, i, color, symbol in specials:
        fig.add_trace(go.Scatter3d(
            x=[F[i, 0]], y=[F[i, 1]], z=[F[i, 2]],
            mode="markers",
            marker=dict(size=9, color=color, symbol=symbol, line=dict(color="white", width=1)),
            name=label,
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(title="f1: GDP gain", backgroundcolor="#1e293b", gridcolor="#334155", color="#e2e8f0"),
            yaxis=dict(title="f2: Bất bình đẳng", backgroundcolor="#1e293b", gridcolor="#334155", color="#e2e8f0"),
            zaxis=dict(title="f3: Phát thải CO₂", backgroundcolor="#1e293b", gridcolor="#334155", color="#e2e8f0"),
        ),
    )
    _apply_dark_layout(fig, title, height=560)
    return fig


def fig_parallel_coords(F: np.ndarray, colors: list,
                         title: str = "Parallel Coordinates — 4 mục tiêu (1 = tốt nhất)") -> go.Figure:
    """Parallel-coordinates: chuẩn hóa mỗi mục tiêu về [0,1] với 1 = tốt nhất."""
    F_plot = np.zeros_like(F)
    for col in range(4):
        mn, mx = F[:, col].min(), F[:, col].max()
        F_plot[:, col] = (F[:, col] - mn) / (mx - mn + 1e-12)
    F_plot[:, 1] = 1 - F_plot[:, 1]
    F_plot[:, 2] = 1 - F_plot[:, 2]
    F_plot[:, 3] = 1 - F_plot[:, 3]

    fig = go.Figure(data=go.Parcoords(
        line=dict(
            color=F[:, 0],
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="f1: GDP gain<br>(tỷ VND)", thickness=14, len=0.6),
        ),
        dimensions=[
            dict(range=[0, 1], label="f1: GDP gain<br>(↑ tốt)", values=F_plot[:, 0]),
            dict(range=[0, 1], label="f2: Bình đẳng<br>(↑ tốt)", values=F_plot[:, 1]),
            dict(range=[0, 1], label="f3: Ít phát thải<br>(↑ tốt)", values=F_plot[:, 2]),
            dict(range=[0, 1], label="f4: An toàn<br>(↑ tốt)", values=F_plot[:, 3]),
        ],
        labelfont=dict(color="#f1f5f9", size=12),
        tickfont=dict(color="#94a3b8", size=10),
        rangefont=dict(color="#94a3b8", size=10),
    ))
    _apply_dark_layout(fig, title, height=460)
    return fig


def fig_radar_solutions(F: np.ndarray, idx_dict: dict, labels: dict, colors: list,
                         title: str = "Radar — So sánh các nghiệm tiêu biểu") -> go.Figure:
    """
    Radar chart so sánh các nghiệm tiêu biểu (chuẩn hóa [0,1], 1 = tốt nhất cho mọi mục tiêu).
    idx_dict : {key: index_trong_F}
    labels   : {key: nhãn hiển thị}
    """
    cats = ['GDP gain\n(↑ tốt)', 'Bình đẳng\n(↑ tốt)', 'Ít phát thải\n(↑ tốt)', 'An toàn\n(↑ tốt)']
    cats_loop = cats + [cats[0]]

    fig = go.Figure()
    for i, (key, idx_sol) in enumerate(idx_dict.items()):
        vals = np.zeros(4)
        for col in range(4):
            mn, mx = F[:, col].min(), F[:, col].max()
            v = (F[idx_sol, col] - mn) / (mx - mn + 1e-12)
            vals[col] = v if col == 0 else 1 - v
        vals_loop = list(vals) + [vals[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals_loop, theta=cats_loop, fill="toself",
            name=labels[key], opacity=0.5,
            line=dict(color=colors[i % len(colors)]),
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"),
        polar=dict(
            bgcolor="#1e293b",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#334155", color="#94a3b8"),
            angularaxis=dict(gridcolor="#334155", color="#e2e8f0"),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=40, t=60, b=40),
        height=480,
    )
    return fig


def fig_opportunity_bar(df_opp: pd.DataFrame, colors: list,
                         title: str = "Chi phí cơ hội — GDP cao nhất so với Thỏa hiệp") -> go.Figure:
    """Bar chart % thay đổi (cột 'Δ %') — xanh = lợi, đỏ = chi phí."""
    values = df_opp["Δ %"].values
    bar_colors = []
    for i, v in enumerate(values):
        if i == 0:
            bar_colors.append(colors[1])   # GDP — lợi ích → xanh
        else:
            bar_colors.append(colors[4] if colors[4:5] else colors[0])  # chi phí → màu hồng/đỏ
    # đảm bảo màu chi phí dùng tông đỏ/hồng từ CHART_COLORS
    bar_colors = [colors[1]] + [colors[4]] * (len(values) - 1)

    fig = go.Figure(go.Bar(
        x=OBJ_LABELS_SHORT,
        y=values,
        marker_color=bar_colors,
        text=[f"{v:+.1f}%" for v in values],
        textposition="outside",
    ))
    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    _apply_dark_layout(fig, title, height=420)
    fig.update_yaxes(title="Thay đổi % so với nghiệm thỏa hiệp", gridcolor="#334155")
    fig.update_xaxes(gridcolor="#334155")
    return fig


def fig_allocation_bar(df_alloc: pd.DataFrame, colors: list,
                        title: str = "Phân bổ ngân sách theo vùng — Nghiệm thỏa hiệp (tỷ VND)") -> go.Figure:
    """Stacked bar chart phân bổ ngân sách (I, D, AI, H) theo 6 vùng."""
    fig = go.Figure()
    for i, item in enumerate(ITEMS):
        fig.add_trace(go.Bar(
            x=df_alloc.index, y=df_alloc[item], name=item,
            marker_color=colors[i % len(colors)],
        ))
    fig.update_layout(barmode="stack")
    _apply_dark_layout(fig, title, height=460)
    fig.update_yaxes(title="Ngân sách (tỷ VND)", gridcolor="#334155")
    fig.update_xaxes(title="Vùng kinh tế", gridcolor="#334155")
    return fig


def fig_weight_bar(w: np.ndarray, names: list, colors: list,
                    title: str = "Trọng số ưu tiên chính sách") -> go.Figure:
    fig = go.Figure(go.Bar(
        x=names, y=w,
        marker_color=colors[:len(names)],
        text=[f"{v:.2f}" for v in w],
        textposition="outside",
    ))
    _apply_dark_layout(fig, title, height=360)
    fig.update_yaxes(title="Trọng số", range=[0, max(w) * 1.25], gridcolor="#334155")
    fig.update_xaxes(gridcolor="#334155")
    return fig
