# -*- coding: utf-8 -*-
"""
modules/bai4_logic.py
Bài 4 — LP tối ưu phân bổ ngân sách ngành × vùng (PuLP + CVXPY)
Bao gồm: mô hình C5, so sánh PuLP vs CVXPY, heatmap, chi phí công bằng.
"""

import numpy as np
import pandas as pd
import pulp
import cvxpy as cp
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#f1f5f9",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "text.color": "#f1f5f9",
    "grid.color": "#334155",
})

# ── Màu chart đồng bộ CHART_COLORS ──────────────────────────────────────────
CHART_COLORS = [
    "#3b82f6", "#22c55e", "#f97316", "#a855f7",
    "#ec4899", "#14b8a6", "#eab308", "#ef4444",
]

# ── Dữ liệu đầu vào ──────────────────────────────────────────────────────────
VUNG_LIST     = ["TDMNPB", "DBSH", "BTB_DHTB", "Tay_Nguyen", "DNB", "DBSCL"]
HANG_MUC_LIST = ["HaTangSo", "CDS_DN", "NangLucAI", "NhanLucSo"]

TEN_VUNG  = ["TDMNPB", "ĐBSH", "BTB & ĐHTB", "Tây Nguyên", "ĐNB", "ĐBSCL"]
TEN_COT   = ["Hạ tầng số", "CĐS Doanh nghiệp", "Năng lực AI", "Nhân lực số"]

DIEM_SO_HOA = [38, 78, 55, 32, 82, 48]

HE_SO_BETA = np.array([
    [1.15, 0.85, 0.55, 1.30],
    [0.95, 1.25, 1.40, 1.05],
    [1.05, 0.95, 0.85, 1.15],
    [1.20, 0.75, 0.45, 1.35],
    [0.90, 1.30, 1.55, 1.00],
    [1.10, 0.85, 0.65, 1.25],
])

TONG_NGAN_SACH = 50_000  # tỷ đồng
SAN_VUNG       = 5_000
TRAN_VUNG      = 12_000
SAN_NHAN_LUC   = 12_000
GAMMA          = 0.002
LAMDA          = 0.65

NUM_VUNG    = len(VUNG_LIST)
NUM_HANG_MUC = len(HANG_MUC_LIST)


# ── Hàm xây dựng & giải mô hình PuLP ─────────────────────────────────────────
def _xay_mo_hinh_pulp(co_c5: bool):
    model = pulp.LpProblem("PhanBoNganSach", pulp.LpMaximize)
    x = {v: {h: pulp.LpVariable(f"x_{v}_{h}", lowBound=0)
             for h in HANG_MUC_LIST}
         for v in VUNG_LIST}

    # Hàm mục tiêu
    model += pulp.lpSum(
        HE_SO_BETA[r][c] * x[VUNG_LIST[r]][HANG_MUC_LIST[c]]
        for r in range(NUM_VUNG) for c in range(NUM_HANG_MUC)
    )
    # C1
    model += pulp.lpSum(x[v][h] for v in VUNG_LIST for h in HANG_MUC_LIST) <= TONG_NGAN_SACH
    # C2–C3
    for v in VUNG_LIST:
        tv = pulp.lpSum(x[v][h] for h in HANG_MUC_LIST)
        model += tv >= SAN_VUNG
        model += tv <= TRAN_VUNG
    # C4
    model += pulp.lpSum(x[v]["NhanLucSo"] for v in VUNG_LIST) >= SAN_NHAN_LUC
    # C5
    if co_c5:
        maxD = pulp.LpVariable("maxD", lowBound=0)
        for r, v in enumerate(VUNG_LIST):
            d = DIEM_SO_HOA[r] + GAMMA * x[v]["CDS_DN"]
            model += d <= maxD
            model += d >= LAMDA * maxD
    return model, x


def _giai_pulp(co_c5: bool):
    model, x = _xay_mo_hinh_pulp(co_c5)
    model.solve(pulp.PULP_CBC_CMD(msg=False))
    z = pulp.value(model.objective)
    mat = np.array([[pulp.value(x[VUNG_LIST[r]][HANG_MUC_LIST[c]])
                     for c in range(NUM_HANG_MUC)]
                    for r in range(NUM_VUNG)])
    status = pulp.LpStatus[model.status]
    return z, mat, status


# ── Hàm giải CVXPY ───────────────────────────────────────────────────────────
def _giai_cvxpy():
    X = cp.Variable((NUM_VUNG, NUM_HANG_MUC), nonneg=True)
    constraints = [
        cp.sum(X) <= TONG_NGAN_SACH,
        cp.sum(X[:, HANG_MUC_LIST.index("NhanLucSo")]) >= SAN_NHAN_LUC,
    ]
    for r in range(NUM_VUNG):
        sv = cp.sum(X[r, :])
        constraints += [sv >= SAN_VUNG, sv <= TRAN_VUNG]
    maxD = cp.Variable(pos=True)
    for r in range(NUM_VUNG):
        d = DIEM_SO_HOA[r] + GAMMA * X[r, HANG_MUC_LIST.index("CDS_DN")]
        constraints += [d <= maxD, d >= LAMDA * maxD]
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(HE_SO_BETA, X))), constraints)
    prob.solve(verbose=False)
    return prob.value, X.value, prob.status


# ── API công khai ─────────────────────────────────────────────────────────────
def get_results():
    """Trả về dict chứa toàn bộ kết quả cần render."""
    z_co, mat_co, status_pulp     = _giai_pulp(co_c5=True)
    z_ko, mat_ko, _               = _giai_pulp(co_c5=False)
    z_cvx, mat_cvx, status_cvx   = _giai_cvxpy()

    # DataFrames
    def make_df(mat):
        df = pd.DataFrame(mat, index=TEN_VUNG, columns=TEN_COT)
        df.index.name   = "Vùng"
        df["TỔNG VÙNG"] = df.sum(axis=1)
        return df

    df_pulp = make_df(mat_co)
    df_ko   = make_df(mat_ko)
    df_cvx  = make_df(mat_cvx)

    # Kiểm tra C5
    def kiem_tra_c5(mat):
        idx = HANG_MUC_LIST.index("CDS_DN")
        diem = [DIEM_SO_HOA[r] + GAMMA * mat[r, idx] for r in range(NUM_VUNG)]
        maxD = max(diem)
        rows = []
        for r, v in enumerate(TEN_VUNG):
            ty = diem[r] / maxD
            ok = ty >= LAMDA - 1e-6
            rows.append({"Vùng": v, "Điểm sau": round(diem[r], 2),
                         "Tỷ lệ": f"{ty:.1%}", "Trạng thái": "✅ OK" if ok else "❌ FAIL"})
        return pd.DataFrame(rows), round(maxD, 2)

    df_c5_pulp, maxD_pulp = kiem_tra_c5(mat_co)
    df_c5_cvx,  maxD_cvx  = kiem_tra_c5(mat_cvx)

    chi_phi = z_ko - z_co
    pct     = chi_phi / z_ko * 100 if z_ko else 0

    return dict(
        z_co=z_co, z_ko=z_ko, z_cvx=z_cvx,
        chi_phi=chi_phi, pct=pct,
        mat_co=mat_co, mat_ko=mat_ko, mat_cvx=mat_cvx,
        df_pulp=df_pulp, df_ko=df_ko, df_cvx=df_cvx,
        df_c5_pulp=df_c5_pulp, maxD_pulp=maxD_pulp,
        df_c5_cvx=df_c5_cvx, maxD_cvx=maxD_cvx,
        status_pulp=status_pulp, status_cvx=status_cvx,
    )


# ── Hàm vẽ biểu đồ ───────────────────────────────────────────────────────────
def fig_heatmap(mat, title="Phân bổ ngân sách tối ưu (nghìn tỷ VND)"):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        mat / 1_000, ax=ax,
        annot=True, fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.6, linecolor="#334155",
        xticklabels=TEN_COT,
        yticklabels=TEN_VUNG,
        cbar_kws={"label": "Nghìn tỷ VND", "shrink": 0.85},
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#f1f5f9")
    ax.set_xlabel("Hạng mục đầu tư", fontsize=10, labelpad=6)
    ax.set_ylabel("Vùng kinh tế – xã hội", fontsize=10, labelpad=6)
    ax.tick_params(axis="x", rotation=15, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)
    plt.tight_layout()
    return fig


def fig_cong_bang(z_ko, z_co, chi_phi, pct, mat_ko, mat_co):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart Z*
    nhan = ["Không C5\n(thuần hiệu quả)", f"Có C5 công bằng\n(λ = {LAMDA})"]
    vals = [z_ko, z_co]
    bars = ax1.bar(nhan, vals, color=[CHART_COLORS[0], CHART_COLORS[1]],
                   width=0.5, edgecolor="#334155", linewidth=1.2)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 300,
                 f"{val:,.0f}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold", color="#f1f5f9")
    ax1.annotate("",
        xy=(1, z_co + 150), xytext=(0, z_ko - 150),
        arrowprops=dict(arrowstyle="<->", color=CHART_COLORS[7], lw=2.0))
    ax1.text(0.5, (z_ko + z_co) / 2,
             f"Chi phí\ncông bằng\n= {chi_phi:,.0f}\n({pct:.1f}%)",
             ha="center", va="center", fontsize=9, color=CHART_COLORS[7],
             fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", fc="#1e293b", ec=CHART_COLORS[7], alpha=0.9))
    ax1.set_ylabel("Giá trị mục tiêu Z*", fontsize=10)
    ax1.set_title("So sánh Z*: có / không C5", fontsize=11, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.set_ylim(0, max(vals) * 1.15)
    ax1.spines[["top", "right"]].set_visible(False)

    # Heatmap chênh lệch
    diff = (mat_ko - mat_co) / 1_000
    diff_df = pd.DataFrame(diff, index=TEN_VUNG, columns=TEN_COT)
    sns.heatmap(diff_df, ax=ax2, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0,
                linewidths=0.5, linecolor="#334155",
                cbar_kws={"label": "Nghìn tỷ VND (dương = giảm khi có C5)"})
    ax2.set_title("Chênh lệch phân bổ:\n(Không C5) − (Có C5)",
                  fontsize=10, fontweight="bold")
    ax2.set_xlabel("Hạng mục đầu tư", fontsize=9)
    ax2.set_ylabel("Vùng kinh tế", fontsize=9)
    ax2.tick_params(axis="x", labelsize=8, rotation=15)
    ax2.tick_params(axis="y", labelsize=8.5, rotation=0)

    plt.suptitle("Chi phí kinh tế của sự công bằng trong phân bổ ngân sách số hóa",
                 fontsize=12, fontweight="bold", y=1.01, color="#f1f5f9")
    plt.tight_layout()
    return fig
