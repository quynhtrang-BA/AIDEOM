# -*- coding: utf-8 -*-
"""
M6 — Dashboard Streamlit AIDEOM-VN | Bài 12
File STANDALONE — không cần upload file nào khác.
Dùng ĐÚNG tham số, công thức, dữ liệu từ Bài 1, 4, 6, 7, 8, 9.

Cài thư viện trên Colab:
    !pip install streamlit pyngrok pulp scipy plotly -q
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
import pulp
import warnings
warnings.filterwarnings("ignore")

# ═════════════════════════════════════════════════════════════
# CẤU HÌNH TRANG
# ═════════════════════════════════════════════════════════════
st.set_page_config(page_title="AIDEOM-VN", page_icon="🇻🇳",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size:1.6rem !important; font-weight:600; }
[data-testid="stMetricLabel"] { font-size:0.82rem; color:#6b6b6b; }
[data-testid="stMetricDelta"] { font-size:0.78rem; }
.block-container { padding-top:1.2rem; }
.section-title {
    font-size:1.05rem; font-weight:600; color:#1a1a2e;
    border-left:4px solid #378ADD; padding-left:10px;
    margin:1rem 0 0.6rem;
}
.ok-box   { border-left:4px solid #1D9E75; background:#f0fbf6;
            padding:10px 14px; border-radius:0 6px 6px 0; margin-bottom:8px; }
.warn-box { border-left:4px solid #E24B4A; background:#fff5f5;
            padding:10px 14px; border-radius:0 6px 6px 0; margin-bottom:8px; }
.info-box { border-left:4px solid #378ADD; background:#f0f6ff;
            padding:10px 14px; border-radius:0 6px 6px 0; margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════
# ── BÀI 1: DỮ LIỆU & THAM SỐ COBB-DOUGLAS ──────────────────
# ═════════════════════════════════════════════════════════════
DF_MACRO = pd.DataFrame({
    "Year": [2020, 2021, 2022, 2023, 2024, 2025],
    "Y":    [8044.4, 8487.5, 9513.3, 10221.8, 11511.9, 12847.6],
    "K":    [16500,  17800,  19600,  21300,   23500,   25900],
    "L":    [53.6,   50.5,   51.7,   52.4,    52.9,    53.4],
    "D":    [12.0,   12.7,   14.3,   16.5,    18.3,    19.5],
    "AI":   [55.6,   60.2,   65.4,   67.0,    73.8,    80.1],
    "H":    [24.1,   26.1,   26.2,   27.0,    28.4,    29.2],
})
# Tham số Cobb-Douglas — Bài 1
ALPHA, BETA_CD, GAMMA_CD, DELTA_CD, THETA_CD = 0.33, 0.42, 0.10, 0.08, 0.07
# Giả định dự báo 2030 — Bài 1.4.4
R_K, R_L, R_A = 0.06, 0.06, 0.012
D_2030, AI_2030, H_2030 = 30.0, 100.0, 35.0

# ═════════════════════════════════════════════════════════════
# ── BÀI 6: DỮ LIỆU TOPSIS 6 VÙNG ───────────────────────────
# ═════════════════════════════════════════════════════════════
VUNG_LIST = ['TDMNPB', 'ĐBSH', 'BTB & ĐHTB', 'Tây Nguyên', 'ĐNB', 'ĐBSCL']
TIEU_CHI  = ['GRDP/người', 'FDI', 'Digital Index', 'AI Readiness',
             'LĐ ĐT', 'R&D/GRDP', 'Internet', 'Gini']
LOAI_TC   = ['max','max','max','max','max','max','max','min']
X_TOPSIS  = np.array([
    [57.0,  3.5, 38, 22, 21.5, 0.18, 72, 0.405],
    [152.3, 20.0, 78, 68, 36.8, 0.85, 92, 0.358],
    [87.5,  8.2, 55, 40, 27.5, 0.32, 84, 0.372],
    [68.9,  0.8, 32, 18, 18.2, 0.15, 68, 0.412],
    [158.9, 18.5, 82, 75, 42.5, 0.78, 94, 0.385],
    [80.5,  2.1, 48, 30, 16.8, 0.22, 78, 0.392],
])
W_EXPERT = np.array([0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10])

# ═════════════════════════════════════════════════════════════
# ── BÀI 4: DỮ LIỆU LP PHÂN BỔ NGÂN SÁCH ───────────────────
# ═════════════════════════════════════════════════════════════
VUNG_B4    = ['TDMNPB', 'DBSH', 'BTB_DHTB', 'Tay_Nguyen', 'DNB', 'DBSCL']
VUNG_B4_VI = ['TDMNPB', 'ĐBSH', 'BTB & ĐHTB', 'Tây Nguyên', 'ĐNB', 'ĐBSCL']
HANGMUC    = ['HaTangSo', 'CDS_DN', 'NangLucAI', 'NhanLucSo']
HANGMUC_VI = ['Hạ tầng số', 'CĐS DN', 'Năng lực AI', 'Nhân lực số']
DIEM_SO_HOA = [38, 78, 55, 32, 82, 48]
HE_SO_BETA = np.array([
    [1.15, 0.85, 0.55, 1.30],  # TDMNPB
    [0.95, 1.25, 1.40, 1.05],  # ĐBSH
    [1.05, 0.95, 0.85, 1.15],  # BTB & ĐHTB
    [1.20, 0.75, 0.45, 1.35],  # Tây Nguyên
    [0.90, 1.30, 1.55, 1.00],  # ĐNB
    [1.10, 0.85, 0.65, 1.25],  # ĐBSCL
])
GAMMA_B4 = 0.002
LAMDA_B4 = 0.65
SAN_VUNG  = 5_000
TRAN_VUNG = 12_000

# ═════════════════════════════════════════════════════════════
# ── BÀI 8: THAM SỐ MÔ HÌNH ĐỘNG ────────────────────────────
# ═════════════════════════════════════════════════════════════
T_B8   = 10       # 2026–2035
RHO_B8 = 0.97
# Cobb-Douglas (giống Bài 1)
dK, dD, dAI = 0.05, 0.12, 0.15
tH, mu       = 0.80, 0.02
ph1, ph2, ph3 = 0.003, 0.002, 0.004
K0_B8, D0_B8, AI0_B8, H0_B8, A0_B8 = 27500.0, 20.3, 86.0, 30.0, 30.94
L0_B8 = 53.9
YEARS_B8 = list(range(2026, 2036))

# ═════════════════════════════════════════════════════════════
# ── BÀI 9: DỮ LIỆU NETJOB 8 NGÀNH ──────────────────────────
# ═════════════════════════════════════════════════════════════
DF_B9 = pd.DataFrame({
    "Ngành": ["1. Nông-Lâm-Thủy sản", "2. CN chế biến chế tạo", "3. Xây dựng",
               "4. Bán buôn-bán lẻ",   "5. Tài chính-Ngân hàng", "6. Logistics-Vận tải",
               "7. CNTT-Truyền thông", "8. Giáo dục-Đào tạo"],
    "L":    [13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15],
    "risk": [18, 42, 25, 38, 52, 35, 28, 22],
    "a1":   [8.5,  32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5],
    "a2":   [12.0, 18.5,  8.5, 15.2, 12.5, 16.8, 15.0, 22.0],
    "b1":   [45.0, 28.0, 35.0, 32.0, 22.0, 30.0, 20.0, 55.0],
    "c1":   [5.2,  62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5],
    "d1":   [50.0, 32.0, 42.0, 38.0, 26.0, 36.0, 24.0, 62.0],
})
DF_B9["risk_dec"] = DF_B9["risk"] / 100.0
DF_B9["coef_AI"]  = DF_B9["a1"] - DF_B9["c1"] * DF_B9["risk_dec"]
DF_B9["coef_H"]   = DF_B9["a2"] + DF_B9["b1"]

# ═════════════════════════════════════════════════════════════
# ── M6: 5 KỊCH BẢN ──────────────────────────────────────────
# ═════════════════════════════════════════════════════════════
SCENARIOS = {
    "S1. Truyền thống":  {"I": 0.70, "D": 0.10, "AI": 0.10, "H": 0.10},
    "S2. Số hóa nhanh":  {"I": 0.25, "D": 0.45, "AI": 0.15, "H": 0.15},
    "S3. AI dẫn dắt":    {"I": 0.20, "D": 0.20, "AI": 0.45, "H": 0.15},
    "S4. Bao trùm số":   {"I": 0.30, "D": 0.20, "AI": 0.10, "H": 0.40},
}
SC_COLORS = {
    "S1. Truyền thống":                 "#888780",
    "S2. Số hóa nhanh":                 "#378ADD",
    "S3. AI dẫn dắt":                   "#7F77DD",
    "S4. Bao trùm số":                  "#1D9E75",
    "S5. Tối ưu cân bằng (AIDEOM-VN)":  "#E8593C",
}

# ═════════════════════════════════════════════════════════════
# HÀM TÍNH TOÁN — GIỮ NGUYÊN LOGIC TỪNG BÀI
# ═════════════════════════════════════════════════════════════

# ── Bài 1 ───────────────────────────────────────────────────
def compute_m1(df=DF_MACRO):
    Y  = df["Y"].values;  K  = df["K"].values
    L  = df["L"].values;  D  = df["D"].values
    AI = df["AI"].values; H  = df["H"].values
    composite = K**ALPHA * L**BETA_CD * D**GAMMA_CD * AI**DELTA_CD * H**THETA_CD
    A_t    = Y / composite
    A_mean = A_t.mean()

    # MAPE
    Y_hat = A_mean * composite
    MAPE  = float(np.abs((Y - Y_hat) / Y).mean() * 100)

    # Growth accounting (Bài 1.4.3)
    df2 = df.copy(); df2["A_t"] = A_t
    for col in ["Y","K","L","D","AI","H","A_t"]:
        df2[f"dln_{col}"] = np.log(df2[col]).diff()
    ga = df2.dropna(subset=["dln_Y"]).copy()
    ga["cK"]   = ALPHA    * ga["dln_K"]
    ga["cL"]   = BETA_CD  * ga["dln_L"]
    ga["cD"]   = GAMMA_CD * ga["dln_D"]
    ga["cAI"]  = DELTA_CD * ga["dln_AI"]
    ga["cH"]   = THETA_CD * ga["dln_H"]
    ga["cTFP"] = ga["dln_A_t"]
    FACTORS = ["K","L","D","AI","H","TFP"]
    COLS    = ["cK","cL","cD","cAI","cH","cTFP"]
    mean_pct = {f: float((ga[c]/ga["dln_Y"]*100).mean())
                for f,c in zip(FACTORS, COLS)}

    # CAGR
    CAGR_hist = ((Y[-1]/Y[0])**(1/5) - 1) * 100

    # Dự báo 2030 (Bài 1.4.4)
    base   = df.iloc[-1]
    K_2030 = base["K"]    * (1 + R_K)**5
    L_2030 = base["L"]    * (1 + R_L)**5
    A_2030 = A_t[-1]      * (1 + R_A)**5
    Y_2030 = (A_2030 * K_2030**ALPHA * L_2030**BETA_CD *
              D_2030**GAMMA_CD * AI_2030**DELTA_CD * H_2030**THETA_CD)
    cagr_2030 = ((Y_2030 / base["Y"])**(1/5) - 1) * 100

    return {
        "A_t": A_t.tolist(), "A_mean": A_mean, "MAPE": MAPE,
        "CAGR_hist": CAGR_hist, "mean_pct": mean_pct, "FACTORS": FACTORS,
        "Y_2030": Y_2030, "cagr_2030": cagr_2030,
        "K_2030": K_2030, "L_2030": L_2030, "A_2030": A_2030,
        "ga": ga,
    }


# ── Bài 6 ───────────────────────────────────────────────────
def entropy_weights(X):
    P = X / X.sum(axis=0)
    k = 1.0 / np.log(len(X))
    E = -k * np.nansum(P * np.log(P + 1e-12), axis=0)
    d = 1 - E
    return d / d.sum()

def topsis(X, w, loai):
    norm_col = np.sqrt((X**2).sum(axis=0))
    R = X / norm_col
    V = R * w
    n_tc = X.shape[1]
    A_star = np.array([V[:,j].max() if loai[j]=="max" else V[:,j].min() for j in range(n_tc)])
    A_neg  = np.array([V[:,j].min() if loai[j]=="max" else V[:,j].max() for j in range(n_tc)])
    S_star = np.sqrt(((V - A_star)**2).sum(axis=1))
    S_neg  = np.sqrt(((V - A_neg)**2).sum(axis=1))
    C_star = S_neg / (S_star + S_neg)
    return C_star, S_star, S_neg, V, A_star, A_neg

def compute_m6_topsis():
    w_en = entropy_weights(X_TOPSIS)
    c_ex, s_star_ex, s_neg_ex, V_ex, Ast_ex, An_ex = topsis(X_TOPSIS, W_EXPERT, LOAI_TC)
    c_en, s_star_en, s_neg_en, V_en, Ast_en, An_en = topsis(X_TOPSIS, w_en,     LOAI_TC)
    df_rank = pd.DataFrame({
        "Vùng":              VUNG_LIST,
        "S* (CG)":           np.round(s_star_ex, 4),
        "S- (CG)":           np.round(s_neg_ex, 4),
        "C* (Chuyên gia)":   np.round(c_ex, 4),
        "Hạng CG":           pd.Series(c_ex).rank(ascending=False).astype(int).values,
        "C* (Entropy)":      np.round(c_en, 4),
        "Hạng EN":           pd.Series(c_en).rank(ascending=False).astype(int).values,
    }).sort_values("C* (Chuyên gia)", ascending=False).reset_index(drop=True)
    return df_rank, w_en, c_ex, c_en


# ── Bài 4 ───────────────────────────────────────────────────
def solve_lp_b4(tong_ns, san_nl, co_rb_c5=True):
    scale = tong_ns / 50_000.0
    m = pulp.LpProblem("B4", pulp.LpMaximize)
    x = {(v,h): pulp.LpVariable(f"x_{v}_{h}", lowBound=0)
         for v in VUNG_B4 for h in HANGMUC}

    # Mục tiêu: max Σ β_rc * x_rc
    m += pulp.lpSum(
        HE_SO_BETA[r][c] * x[(VUNG_B4[r], HANGMUC[c])]
        for r in range(6) for c in range(4)
    )
    # C1: ngân sách tổng
    m += pulp.lpSum(x[(v,h)] for v in VUNG_B4 for h in HANGMUC) <= tong_ns
    # C2, C3: sàn/trần mỗi vùng (scale theo ngân sách)
    for v in VUNG_B4:
        tong_v = pulp.lpSum(x[(v,h)] for h in HANGMUC)
        m += tong_v >= SAN_VUNG  * scale
        m += tong_v <= TRAN_VUNG * scale
    # C4: sàn nhân lực số tổng
    m += pulp.lpSum(x[(v,"NhanLucSo")] for v in VUNG_B4) >= san_nl
    # C5: công bằng số hóa vùng (λ=0.65, γ=0.002)
    if co_rb_c5:
        maxD = pulp.LpVariable("maxD", lowBound=0)
        for r, v in enumerate(VUNG_B4):
            diem_dat = DIEM_SO_HOA[r] + GAMMA_B4 * x[(v,"CDS_DN")]
            m += diem_dat <= maxD
            m += diem_dat >= LAMDA_B4 * maxD

    m.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[m.status]
    z_star = pulp.value(m.objective) if status == "Optimal" else 0.0

    phan_bo = np.array([[pulp.value(x[(v,h)]) or 0.0 for h in HANGMUC] for v in VUNG_B4])
    df_alloc = pd.DataFrame(phan_bo, index=VUNG_B4_VI, columns=HANGMUC_VI)
    df_alloc["TỔNG VÙNG"] = df_alloc.sum(axis=1)
    return z_star, df_alloc, status


# ── Bài 4: Z* kịch bản cố định S1-S4 ───────────────────────
def prescribed_z(mix, tong_ns):
    """Tính Z* cho kịch bản cố định dùng hệ số β trung bình"""
    hangmuc_map = {"I":"HaTangSo","D":"CDS_DN","AI":"NangLucAI","H":"NhanLucSo"}
    Z = 0.0
    for j_key, h in hangmuc_map.items():
        budget_j = mix[j_key] * tong_ns
        c = HANGMUC.index(h)
        betas = HE_SO_BETA[:, c]
        # Phân bổ đều theo tỷ trọng beta (đơn giản hóa cho kịch bản cố định)
        weights = betas / betas.sum()
        for r in range(6):
            Z += betas[r] * weights[r] * budget_j
    return Z


# ── Bài 8: Mô hình động ─────────────────────────────────────
def simulate_b8(shares, shock_t=None, shock_f=1.0):
    sK=shares[0]; sD=shares[1]; sAI=shares[2]; sH=shares[3]; sC=shares[4]
    K=np.zeros(T_B8+1); D=np.zeros(T_B8+1)
    AI=np.zeros(T_B8+1); H=np.zeros(T_B8+1); A=np.zeros(T_B8+1)
    K[0],D[0],AI[0],H[0],A[0] = K0_B8,D0_B8,AI0_B8,H0_B8,A0_B8
    Y=np.zeros(T_B8); C=np.zeros(T_B8)
    for t in range(T_B8):
        Yt = A[t]*(K[t]**ALPHA)*(L0_B8**BETA_CD)*(D[t]**GAMMA_CD)*(AI[t]**DELTA_CD)*(H[t]**THETA_CD)
        if shock_t is not None and t==shock_t: Yt *= shock_f
        Y[t]=Yt; C[t]=sC[t]*Yt
        K[t+1]  = (1-dK)  *K[t]  + sK[t]*Yt
        D[t+1]  = (1-dD)  *D[t]  + sD[t]*Yt
        AI[t+1] = (1-dAI) *AI[t] + sAI[t]*Yt
        H[t+1]  = H[t] + tH*sH[t]*Yt - mu*H[t]
        g = min(ph1*D[t]+ph2*AI[t]+ph3*H[t], 0.12)
        A[t+1]  = A[t]*(1+g)
    return Y, C, K, D, AI, H, A

def solve_b8():
    def neg_welfare(x):
        shares = x.reshape(5, T_B8)
        Y, C, *_ = simulate_b8(shares)
        if np.any(C<=0): return 1e10
        return -sum(RHO_B8**t * np.log(max(C[t],1.0)) for t in range(T_B8))
    cons = [{"type":"ineq","fun":lambda x,t=t: 1.0-x.reshape(5,T_B8)[:,t].sum()} for t in range(T_B8)]
    bounds = [(0.0,0.80)]*40 + [(0.05,0.95)]*10
    x0 = np.concatenate([np.full(T_B8,0.12)]*4 + [np.full(T_B8,0.52)])
    res = minimize(neg_welfare, x0, method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter":2000,"ftol":1e-8})
    return res, neg_welfare


# ── Bài 9 ───────────────────────────────────────────────────
def solve_netjob(budget_b9, sector_floor=150.0):
    n = len(DF_B9)
    SECTOR_CAP = 0.30 * budget_b9
    prob = pulp.LpProblem("NetJob", pulp.LpMaximize)
    x_AI = [pulp.LpVariable(f"xAI_{i}", lowBound=0) for i in range(n)]
    x_H  = [pulp.LpVariable(f"xH_{i}",  lowBound=0) for i in range(n)]

    # Mục tiêu: max Σ NetJob_i
    prob += pulp.lpSum(
        DF_B9.loc[i,"coef_AI"]*x_AI[i] + DF_B9.loc[i,"coef_H"]*x_H[i]
        for i in range(n)
    )
    # C1: ngân sách
    prob += pulp.lpSum(x_AI[i]+x_H[i] for i in range(n)) <= budget_b9
    for i in range(n):
        # NetJob_i >= 0
        prob += DF_B9.loc[i,"coef_AI"]*x_AI[i] + DF_B9.loc[i,"coef_H"]*x_H[i] >= 0
        # RetrainingCapacity: c1*risk*xAI <= d1*xH
        prob += (DF_B9.loc[i,"c1"]*DF_B9.loc[i,"risk_dec"]*x_AI[i]
                 - DF_B9.loc[i,"d1"]*x_H[i] <= 0)
        # Đa dạng hóa: sàn/trần ngành
        prob += x_AI[i]+x_H[i] <= SECTOR_CAP
        prob += x_AI[i]+x_H[i] >= sector_floor

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    total_nj = pulp.value(prob.objective) or 0.0

    rows = []
    for i in range(n):
        xai = x_AI[i].value() or 0.0
        xh  = x_H[i].value()  or 0.0
        newjob    = DF_B9.loc[i,"a1"]*xai + DF_B9.loc[i,"a2"]*xh
        upgrade   = DF_B9.loc[i,"b1"]*xh
        displaced = DF_B9.loc[i,"c1"]*DF_B9.loc[i,"risk_dec"]*xai
        netjob    = newjob + upgrade - displaced
        rows.append({
            "Ngành":          DF_B9.loc[i,"Ngành"],
            "x_AI (tỷ)":      round(xai, 1),
            "x_H (tỷ)":       round(xh, 1),
            "NewJob":         round(newjob, 0),
            "UpgradeJob":     round(upgrade, 0),
            "DisplacedJob":   round(displaced, 0),
            "NetJob":         round(netjob, 0),
        })
    return total_nj, pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🇻🇳 AIDEOM-VN")
    st.caption("Bài 12 — Tích hợp 6 Module, 5 Kịch bản")
    st.divider()

    tong_ngan_sach = st.slider(
        "Ngân sách Bài 4 — LP (tỷ VND)",
        min_value=30_000, max_value=80_000, value=50_000, step=5_000, format="%,d")
    san_nhan_luc = st.slider(
        "Sàn nhân lực số Bài 4 (tỷ VND)",
        min_value=8_000, max_value=20_000, value=12_000, step=1_000, format="%,d")
    budget_b9 = st.slider(
        "Ngân sách Bài 9 — NetJob (tỷ VND)",
        min_value=10_000, max_value=50_000, value=30_000, step=5_000, format="%,d")
    run_b8 = st.checkbox("Chạy Bài 8 — Dynamic SLSQP (~20 giây)", value=False)

    st.divider()
    st.caption("Màu kịch bản:")
    for sc, color in SC_COLORS.items():
        st.markdown(
            f'<span style="display:inline-block;width:12px;height:12px;'
            f'background:{color};border-radius:2px;margin-right:6px"></span>'
            f'<span style="font-size:0.80rem">{sc}</span>',
            unsafe_allow_html=True)
    st.divider()
    if st.button("🔄 Chạy lại mô hình", use_container_width=True):
        st.cache_data.clear(); st.rerun()
    st.caption("Phiên bản 1.0 | Bài 12 AIDEOM-VN")


# ═════════════════════════════════════════════════════════════
# CACHE & LOAD
# ═════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def run_all(tong_ns, san_nl, bgt_b9):
    r1 = compute_m1()
    df_rank, w_en, c_ex, c_en = compute_m6_topsis()
    z5, alloc5, status5 = solve_lp_b4(tong_ns, san_nl, co_rb_c5=True)
    nj_total, df_nj = solve_netjob(bgt_b9)

    # M6: 5 kịch bản Z*
    sc_rows = []
    for name, mix in SCENARIOS.items():
        Z = prescribed_z(mix, tong_ns)
        sc_rows.append({"Kịch bản": name, "Z* (tỷ VND)": round(Z,2),
                         "%I": mix["I"]*100, "%D": mix["D"]*100,
                         "%AI": mix["AI"]*100, "%H": mix["H"]*100})
    # S5 = kết quả LP Bài 4
    total_alloc = alloc5[HANGMUC_VI].sum()
    sc_rows.append({
        "Kịch bản": "S5. Tối ưu cân bằng (AIDEOM-VN)",
        "Z* (tỷ VND)": round(z5, 2),
        "%I":  total_alloc["Hạ tầng số"]  / tong_ns * 100,
        "%D":  total_alloc["CĐS DN"]       / tong_ns * 100,
        "%AI": total_alloc["Năng lực AI"]  / tong_ns * 100,
        "%H":  total_alloc["Nhân lực số"]  / tong_ns * 100,
    })
    df_sc = pd.DataFrame(sc_rows)
    return r1, df_rank, w_en, c_ex, c_en, z5, alloc5, status5, nj_total, df_nj, df_sc


with st.spinner("Đang chạy AIDEOM-VN..."):
    r1, df_rank, w_en, c_ex, c_en, z5, alloc5, status5, nj_total, df_nj, df_sc = run_all(
        tong_ngan_sach, san_nhan_luc, budget_b9)

st.markdown("## 🔷 Bài 12 — AIDEOM-VN: Tích hợp 6 Module, 5 Kịch bản")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 M1 — Cobb-Douglas (Bài 1)",
    "🗺️ M2 — TOPSIS (Bài 6)",
    "💰 M3 — LP Phân bổ (Bài 4)",
    "📈 M4 — Dynamic (Bài 8)",
    "👷 M5 — NetJob (Bài 9)",
    "🔄 M6 — 5 Kịch bản",
])


# ═════════════════════════════════════════════════════════════
# TAB 1 — M1: BÀI 1 COBB-DOUGLAS
# ═════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<p class="section-title">Bài 1 — Hàm sản xuất Cobb-Douglas mở rộng (Việt Nam 2020–2025)</p>',
                unsafe_allow_html=True)
    st.caption("Y = Aₜ · K^0.33 · L^0.42 · D^0.10 · AI^0.08 · H^0.07")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TFP trung bình (Ā)", f"{r1['A_mean']:.6f}")
    c2.metric("MAPE nội mẫu", f"{r1['MAPE']:.4f}%")
    c3.metric("GDP dự báo 2030", f"{r1['Y_2030']:,.2f} ng.tỷ VND")
    c4.metric("CAGR 2025–2030", f"{r1['cagr_2030']:.2f}%/năm")

    # ── Biểu đồ TFP ────────────────────────────────────────
    fig_tfp = go.Figure()
    fig_tfp.add_trace(go.Scatter(
        x=DF_MACRO["Year"].tolist(), y=r1["A_t"],
        mode="lines+markers+text",
        line=dict(color="#2563EB", width=2.5), marker=dict(size=8),
        text=[f"{v:.4f}" for v in r1["A_t"]], textposition="top center",
        name="TFP (Aₜ)",
    ))
    fig_tfp.update_layout(
        title="Câu 1.4.1 — Xu hướng TFP (Aₜ) 2020–2025",
        xaxis_title="Năm", yaxis_title="Aₜ",
        height=360, margin=dict(l=50,r=20,t=50,b=40))
    st.plotly_chart(fig_tfp, use_container_width=True)

    # ── Growth accounting ───────────────────────────────────
    st.markdown('<p class="section-title">Câu 1.4.3 — Phân rã tăng trưởng GDP 2020–2025</p>',
                unsafe_allow_html=True)
    LABELS_GA = ["Vốn (K)","Lao động (L)","Kinh tế số (D)","AI","Vốn nhân lực (H)","TFP (A)"]
    COLORS_GA = ["#2563EB","#DC2626","#16A34A","#D97706","#7C3AED","#0891B2"]
    vals_ga   = [r1["mean_pct"][f] for f in r1["FACTORS"]]
    fig_ga = go.Figure(go.Bar(
        x=LABELS_GA, y=vals_ga, marker_color=COLORS_GA,
        text=[f"{v:.1f}%" for v in vals_ga], textposition="outside",
    ))
    fig_ga.add_hline(y=0, line_width=1, line_dash="dash", line_color="black")
    fig_ga.update_layout(
        title="% Đóng góp TB vào tăng trưởng GDP 2020–2025",
        yaxis_title="%", height=360,
        margin=dict(l=40,r=20,t=50,b=60))
    st.plotly_chart(fig_ga, use_container_width=True)
    st.caption(f"CAGR GDP lịch sử 2020–2025 = {r1['CAGR_hist']:.4f}%/năm")

    # ── Dự báo 2030 info ───────────────────────────────────
    st.markdown('<p class="section-title">Câu 1.4.4 — Dự báo GDP 2030</p>',
                unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("K₂₀₃₀", f"{r1['K_2030']:,.2f} ng.tỷ", f"+6%/năm × 5")
    col_b.metric("A₂₀₃₀ (TFP)", f"{r1['A_2030']:.6f}", "+1.2%/năm × 5")
    col_c.metric("L₂₀₃₀", f"{r1['L_2030']:.4f} tr.người", "+6%/năm × 5")
    st.markdown(
        f'<div class="ok-box">'
        f'D₂₀₃₀=30% | AI₂₀₃₀=100 ng.DN | H₂₀₃₀=35% (giả định cố định Bài 1.4.4)<br>'
        f'<b>▶ GDP₂₀₃₀ = {r1["Y_2030"]:,.2f} nghìn tỷ VND</b> | '
        f'CAGR 2025–2030 = {r1["cagr_2030"]:.2f}%/năm'
        f'</div>', unsafe_allow_html=True)

    st.caption("Dữ liệu đầu vào 2020–2025")
    st.dataframe(DF_MACRO, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
# TAB 2 — M2: BÀI 6 TOPSIS
# ═════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-title">Bài 6 — TOPSIS: Xếp hạng 6 vùng kinh tế Việt Nam theo mức độ ưu tiên đầu tư AI</p>',
                unsafe_allow_html=True)
    st.caption("8 tiêu chí | Trọng số Chuyên gia (w_expert) vs Entropy | Gini là tiêu chí 'min'")

    col_l, col_r = st.columns(2)
    with col_l:
        idx_sorted_ex = np.argsort(c_ex)
        fig_ex = go.Figure(go.Bar(
            x=c_ex[idx_sorted_ex],
            y=np.array(VUNG_LIST)[idx_sorted_ex],
            orientation="h",
            marker_color=["#E8593C" if v==c_ex.max() else "#378ADD" for v in c_ex[idx_sorted_ex]],
            text=[f"{v:.4f}" for v in c_ex[idx_sorted_ex]], textposition="outside",
        ))
        fig_ex.update_layout(title="Câu 6.4.1 — C* (Trọng số Chuyên gia)",
                              xaxis_title="C* TOPSIS", height=320,
                              margin=dict(l=20,r=70,t=50,b=30))
        st.plotly_chart(fig_ex, use_container_width=True)

    with col_r:
        idx_sorted_en = np.argsort(c_en)
        fig_en = go.Figure(go.Bar(
            x=c_en[idx_sorted_en],
            y=np.array(VUNG_LIST)[idx_sorted_en],
            orientation="h",
            marker_color=["#E8593C" if v==c_en.max() else "#7F77DD" for v in c_en[idx_sorted_en]],
            text=[f"{v:.4f}" for v in c_en[idx_sorted_en]], textposition="outside",
        ))
        fig_en.update_layout(title="Câu 6.4.2 — C* (Trọng số Entropy)",
                              xaxis_title="C* TOPSIS", height=320,
                              margin=dict(l=20,r=70,t=50,b=30))
        st.plotly_chart(fig_en, use_container_width=True)

    # Radar trọng số
    w_en_loop = w_en.tolist() + [w_en[0]]
    w_ex_loop = W_EXPERT.tolist() + [W_EXPERT[0]]
    tc_loop   = TIEU_CHI + [TIEU_CHI[0]]
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=w_ex_loop, theta=tc_loop, fill="toself",
        line_color="#378ADD", fillcolor="rgba(55,138,221,0.15)", name="Chuyên gia"))
    fig_radar.add_trace(go.Scatterpolar(
        r=w_en_loop, theta=tc_loop, fill="toself",
        line_color="#7F77DD", fillcolor="rgba(127,119,221,0.15)", name="Entropy"))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 0.30])),
        title="Trọng số chuyên gia vs Entropy theo tiêu chí",
        height=380, margin=dict(l=20,r=20,t=50,b=20))
    st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown('<p class="section-title">Bảng xếp hạng đầy đủ</p>', unsafe_allow_html=True)
    st.dataframe(df_rank, use_container_width=True, hide_index=True)

    st.markdown('<p class="section-title">Ma trận quyết định đầu vào X</p>', unsafe_allow_html=True)
    df_X_show = pd.DataFrame(X_TOPSIS, index=VUNG_LIST, columns=TIEU_CHI)
    st.dataframe(df_X_show, use_container_width=True)

    w_show = pd.DataFrame({
        "Tiêu chí": TIEU_CHI,
        "w_expert": np.round(W_EXPERT, 4),
        "w_entropy": np.round(w_en, 4),
        "Loại": LOAI_TC,
    })
    st.markdown('<p class="section-title">Bảng trọng số</p>', unsafe_allow_html=True)
    st.dataframe(w_show, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
# TAB 3 — M3: BÀI 4 LP PHÂN BỔ
# ═════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-title">Bài 4 — Quy hoạch tuyến tính phân bổ ngân sách số ngành-vùng</p>',
                unsafe_allow_html=True)
    st.caption(f"Mục tiêu: max Σβ·x | C1: tổng≤{tong_ngan_sach:,}tỷ | C2-C3: sàn/trần vùng | C4: sàn nhân lực | C5: công bằng số hóa (λ={LAMDA_B4}, γ={GAMMA_B4})")

    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.metric("Trạng thái LP", status5)
    col_s2.metric("Z* tối ưu", f"{z5:,.2f} tỷ VND")
    col_s3.metric("Tổng phân bổ thực", f"{alloc5['TỔNG VÙNG'].sum():,.1f} tỷ VND")

    # Stacked bar theo vùng
    fig_alloc = go.Figure()
    colors_hm = {"Hạ tầng số":"#4C72B0","CĐS DN":"#DD8452","Năng lực AI":"#55A868","Nhân lực số":"#C44E52"}
    for hm, color in colors_hm.items():
        fig_alloc.add_trace(go.Bar(
            name=hm, x=VUNG_B4_VI, y=alloc5[hm].values,
            marker_color=color,
            text=[f"{v:,.0f}" for v in alloc5[hm].values],
            textposition="inside",
        ))
    fig_alloc.update_layout(
        barmode="stack",
        title=f"Câu 4.4.1 — Phân bổ tối ưu S5 (ngân sách {tong_ngan_sach:,.0f} tỷ, có ràng buộc C5)",
        yaxis_title="Tỷ VND", yaxis_tickformat=",.0f",
        height=420, margin=dict(l=40,r=20,t=50,b=60),
        legend=dict(x=0.01,y=0.99))
    st.plotly_chart(fig_alloc, use_container_width=True)

    # Heatmap beta
    fig_beta = go.Figure(go.Heatmap(
        z=HE_SO_BETA, x=HANGMUC_VI, y=VUNG_B4_VI,
        colorscale="Blues", zmin=0.4, zmax=1.6,
        text=[[f"{v:.2f}" for v in row] for row in HE_SO_BETA],
        texttemplate="%{text}", colorbar=dict(title="β"),
    ))
    fig_beta.update_layout(
        title="Ma trận hệ số β (tác động biên GDP / tỷ đầu tư)",
        height=280, margin=dict(l=110,r=40,t=50,b=60))
    st.plotly_chart(fig_beta, use_container_width=True)

    st.markdown('<p class="section-title">Bảng phân bổ chi tiết (tỷ VND)</p>', unsafe_allow_html=True)
    st.dataframe(
        alloc5.style.background_gradient(cmap="Blues", subset=HANGMUC_VI),
        use_container_width=True)

    st.markdown('<p class="section-title">Điểm số hóa vùng (Bài 4 — C5)</p>', unsafe_allow_html=True)
    diem_df = pd.DataFrame({"Vùng": VUNG_B4_VI, "Điểm số hóa D₀": DIEM_SO_HOA})
    fig_diem = go.Figure(go.Bar(
        x=VUNG_B4_VI, y=DIEM_SO_HOA,
        marker_color=["#E8593C" if d>=70 else "#378ADD" for d in DIEM_SO_HOA],
        text=DIEM_SO_HOA, textposition="outside",
    ))
    fig_diem.update_layout(title="Điểm số hóa ban đầu D₀ theo vùng",
                           yaxis_title="Điểm", height=300,
                           margin=dict(l=40,r=20,t=50,b=60))
    st.plotly_chart(fig_diem, use_container_width=True)


# ═════════════════════════════════════════════════════════════
# TAB 4 — M4: BÀI 8 DYNAMIC
# ═════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-title">Bài 8 — Tối ưu động phân bổ liên thời gian 2026–2035 (SLSQP)</p>',
                unsafe_allow_html=True)
    st.caption(f"max Σ ρᵗ·ln(Cₜ) | ρ={RHO_B8} | T={T_B8} năm | Điều kiện đầu: K₀={K0_B8:,}, D₀={D0_B8}, AI₀={AI0_B8}, H₀={H0_B8}, A₀={A0_B8}")

    if run_b8:
        with st.spinner("Đang giải SLSQP (~20 giây)..."):
            res_b8, _ = solve_b8()

        if res_b8.success:
            shares_opt = res_b8.x.reshape(5, T_B8)
            Y_opt, C_opt, K_opt, D_opt, AI_opt, H_opt, A_opt = simulate_b8(shares_opt)

            c1, c2, c3 = st.columns(3)
            c1.metric("Phúc lợi W*", f"{-res_b8.fun:.4f}")
            c2.metric("GDP 2035 (tối ưu)", f"{Y_opt[-1]:,.2f} ng.tỷ")
            c3.metric("Tiêu dùng 2035", f"{C_opt[-1]:,.2f} ng.tỷ")

            # GDP trajectory
            fig_y = go.Figure()
            fig_y.add_trace(go.Scatter(x=YEARS_B8, y=Y_opt.tolist(),
                mode="lines+markers", name="GDP tối ưu",
                line=dict(color="#E8593C", width=2.5), marker=dict(size=7)))
            fig_y.add_trace(go.Scatter(x=YEARS_B8, y=C_opt.tolist(),
                mode="lines+markers", name="Tiêu dùng C",
                line=dict(color="#378ADD", width=2, dash="dash"), marker=dict(size=6)))
            fig_y.update_layout(
                title="Câu 8.3.1 — Quỹ đạo GDP & Tiêu dùng tối ưu 2026–2035",
                xaxis_title="Năm", yaxis_title="Nghìn tỷ VND",
                yaxis_tickformat=",.0f", height=380,
                margin=dict(l=50,r=20,t=50,b=40))
            st.plotly_chart(fig_y, use_container_width=True)

            # Tỷ lệ phân bổ theo năm
            labels_shares = ["sK (Vốn VL)","sD (Số hóa)","sAI (AI)","sH (Nhân lực)","sC (Tiêu dùng)"]
            colors_shares = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2"]
            fig_sh = go.Figure()
            for idx, (lbl, color) in enumerate(zip(labels_shares, colors_shares)):
                fig_sh.add_trace(go.Scatter(
                    x=YEARS_B8, y=shares_opt[idx].tolist(),
                    name=lbl, mode="lines+markers",
                    line=dict(color=color, width=2), marker=dict(size=6)))
            fig_sh.update_layout(
                title="Tỷ lệ phân bổ GDP tối ưu theo năm",
                xaxis_title="Năm", yaxis_title="Tỷ lệ",
                height=360, margin=dict(l=50,r=20,t=50,b=40),
                legend=dict(x=0.01,y=0.99))
            st.plotly_chart(fig_sh, use_container_width=True)

            # Trạng thái vốn
            col_l, col_r = st.columns(2)
            with col_l:
                fig_k = go.Figure()
                fig_k.add_trace(go.Scatter(x=YEARS_B8, y=K_opt[:-1].tolist(),
                    name="K", line=dict(color="#4C72B0",width=2)))
                fig_k.add_trace(go.Scatter(x=YEARS_B8, y=D_opt[:-1].tolist(),
                    name="D", line=dict(color="#DD8452",width=2)))
                fig_k.update_layout(title="K và D (2026–2035)",
                    yaxis_tickformat=",.0f", height=300,
                    margin=dict(l=50,r=20,t=50,b=40))
                st.plotly_chart(fig_k, use_container_width=True)
            with col_r:
                fig_h = go.Figure()
                fig_h.add_trace(go.Scatter(x=YEARS_B8, y=AI_opt[:-1].tolist(),
                    name="AI", line=dict(color="#55A868",width=2)))
                fig_h.add_trace(go.Scatter(x=YEARS_B8, y=H_opt[:-1].tolist(),
                    name="H", line=dict(color="#C44E52",width=2)))
                fig_h.add_trace(go.Scatter(x=YEARS_B8, y=A_opt[:-1].tolist(),
                    name="TFP (A)", line=dict(color="#7C3AED",width=2,dash="dash")))
                fig_h.update_layout(title="AI, H, TFP (2026–2035)",
                    yaxis_tickformat=",.0f", height=300,
                    margin=dict(l=50,r=20,t=50,b=40))
                st.plotly_chart(fig_h, use_container_width=True)

            # Bảng chi tiết
            df_b8 = pd.DataFrame({
                "Năm": YEARS_B8, "GDP (ng.tỷ)": np.round(Y_opt,2),
                "C (ng.tỷ)": np.round(C_opt,2),
                "sK": np.round(shares_opt[0],4), "sD": np.round(shares_opt[1],4),
                "sAI": np.round(shares_opt[2],4), "sH": np.round(shares_opt[3],4),
            })
            st.dataframe(df_b8, use_container_width=True, hide_index=True)
        else:
            st.warning(f"SLSQP chưa hội tụ: {res_b8.message}. Thử tăng maxiter hoặc nới lỏng điều kiện.")
    else:
        st.info("☑️ Tick **'Chạy Bài 8 — Dynamic SLSQP'** ở sidebar để xem kết quả tối ưu động 2026–2035.")
        st.markdown(
            '<div class="info-box">'
            '<b>Mô hình Bài 8:</b><br>'
            'max Σ<sub>t=0</sub><sup>9</sup> ρᵗ · ln(Cₜ) | ρ=0.97<br>'
            'Y<sub>t</sub> = A<sub>t</sub> · K<sub>t</sub><sup>0.33</sup> · L<sub>0</sub><sup>0.42</sup> · D<sub>t</sub><sup>0.10</sup> · AI<sub>t</sub><sup>0.08</sup> · H<sub>t</sub><sup>0.07</sup><br>'
            'Động lực vốn: K<sub>t+1</sub>=(1-δ<sub>K</sub>)K<sub>t</sub>+s<sub>K</sub>Y<sub>t</sub> | Khấu hao δ<sub>K</sub>=5%, δ<sub>D</sub>=12%, δ<sub>AI</sub>=15%<br>'
            'Lan tỏa TFP: g<sub>A</sub> = φ₁D + φ₂AI + φ₃H (giới hạn 12%/năm)'
            '</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# TAB 5 — M5: BÀI 9 NETJOB
# ═════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<p class="section-title">Bài 9 — Phân bổ ngân sách AI & Đào tạo lại — 8 ngành Việt Nam</p>',
                unsafe_allow_html=True)
    st.caption(f"NetJob_i = (a1-c1·risk)·xAI + (a2+b1)·xH | Ngân sách = {budget_b9:,.0f} tỷ | Trần 30%/ngành | Sàn 150 tỷ/ngành")

    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng NetJob tối đa", f"{nj_total:,.0f} việc làm")
    total_spend = df_nj["x_AI (tỷ)"].sum() + df_nj["x_H (tỷ)"].sum()
    c2.metric("Tổng phân bổ", f"{total_spend:,.0f} / {budget_b9:,.0f} tỷ")
    c3.metric("Ngành dương NetJob", f"{(df_nj['NetJob']>0).sum()}/8 ngành")

    # NetJob theo ngành
    colors_nj = ["#E24B4A" if v<0 else "#1D9E75" for v in df_nj["NetJob"]]
    fig_nj = go.Figure(go.Bar(
        y=df_nj["Ngành"], x=df_nj["NetJob"], orientation="h",
        marker_color=colors_nj,
        text=[f"{int(v):,}" for v in df_nj["NetJob"]], textposition="outside",
    ))
    fig_nj.add_vline(x=0, line_width=1.5, line_color="black")
    fig_nj.update_layout(
        title="Câu 9.4.1 — NetJob ròng theo ngành (việc làm)",
        xaxis_title="Việc làm ròng", xaxis_tickformat=",.0f",
        height=380, margin=dict(l=190,r=100,t=50,b=40))
    st.plotly_chart(fig_nj, use_container_width=True)

    # Stacked: NewJob / UpgradeJob / DisplacedJob
    fig_stack = go.Figure()
    fig_stack.add_trace(go.Bar(name="NewJob", x=df_nj["Ngành"],
        y=df_nj["NewJob"], marker_color="#1D9E75"))
    fig_stack.add_trace(go.Bar(name="UpgradeJob", x=df_nj["Ngành"],
        y=df_nj["UpgradeJob"], marker_color="#378ADD"))
    fig_stack.add_trace(go.Bar(name="DisplacedJob", x=df_nj["Ngành"],
        y=[-v for v in df_nj["DisplacedJob"]], marker_color="#E8593C"))
    fig_stack.update_layout(
        barmode="relative",
        title="Phân tách: NewJob + UpgradeJob − DisplacedJob theo ngành",
        yaxis_title="Việc làm", yaxis_tickformat=",.0f",
        height=380, margin=dict(l=40,r=20,t=50,b=100),
        legend=dict(x=0.01,y=0.99))
    fig_stack.update_xaxes(tickangle=-30)
    st.plotly_chart(fig_stack, use_container_width=True)

    # x_AI vs x_H
    col_l, col_r = st.columns(2)
    with col_l:
        fig_xai = go.Figure(go.Bar(
            x=df_nj["Ngành"], y=df_nj["x_AI (tỷ)"], marker_color="#7F77DD",
            text=[f"{v:,.0f}" for v in df_nj["x_AI (tỷ)"]], textposition="outside",
        ))
        fig_xai.update_layout(title="Phân bổ x_AI (tỷ VND)", height=320,
                               yaxis_tickformat=",.0f", margin=dict(l=40,r=20,t=50,b=100))
        fig_xai.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_xai, use_container_width=True)
    with col_r:
        fig_xh = go.Figure(go.Bar(
            x=df_nj["Ngành"], y=df_nj["x_H (tỷ)"], marker_color="#1D9E75",
            text=[f"{v:,.0f}" for v in df_nj["x_H (tỷ)"]], textposition="outside",
        ))
        fig_xh.update_layout(title="Phân bổ x_H — Đào tạo lại (tỷ VND)", height=320,
                              yaxis_tickformat=",.0f", margin=dict(l=40,r=20,t=50,b=100))
        fig_xh.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_xh, use_container_width=True)

    st.markdown('<p class="section-title">Bảng chi tiết NetJob</p>', unsafe_allow_html=True)
    st.dataframe(
        df_nj.style.background_gradient(subset=["NetJob"], cmap="RdYlGn"),
        use_container_width=True, hide_index=True)

    st.markdown('<p class="section-title">Hệ số coef_AI và coef_H (kiểm tra)</p>', unsafe_allow_html=True)
    coef_df = DF_B9[["Ngành","risk","a1","c1","coef_AI","a2","b1","coef_H"]].copy()
    coef_df.columns = ["Ngành","risk(%)","a1","c1","coef_AI=a1-c1·r","a2","b1","coef_H=a2+b1"]
    st.dataframe(coef_df.round(3), use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
# TAB 6 — M6: 5 KỊCH BẢN SO SÁNH
# ═════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<p class="section-title">Bài 12 — M6: Tổng hợp & So sánh 5 kịch bản chính sách 2030</p>',
                unsafe_allow_html=True)

    # Metric cards 5 kịch bản
    cols5 = st.columns(5)
    for i, (_, row) in enumerate(df_sc.iterrows()):
        color = SC_COLORS.get(row["Kịch bản"], "#888")
        with cols5[i]:
            st.markdown(
                f'<div style="border-top:3px solid {color};padding:8px 4px;border-radius:4px;">'
                f'<b style="font-size:0.77rem">{row["Kịch bản"]}</b><br>'
                f'<span style="font-size:1.2rem;font-weight:700">{row["Z* (tỷ VND)"]:,.0f}</span>'
                f'<span style="font-size:0.72rem;color:#666"> tỷ VND</span>'
                f'</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)

    with col_l:
        fig_z = go.Figure(go.Bar(
            x=df_sc["Kịch bản"], y=df_sc["Z* (tỷ VND)"],
            marker_color=[SC_COLORS.get(n,"#888") for n in df_sc["Kịch bản"]],
            text=[f"{v:,.0f}" for v in df_sc["Z* (tỷ VND)"]],
            textposition="outside",
        ))
        fig_z.update_layout(
            title="GDP gain Z* (tỷ VND) theo kịch bản",
            yaxis_tickformat=",.0f", height=400,
            margin=dict(l=40,r=20,t=50,b=100))
        fig_z.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_z, use_container_width=True)

    with col_r:
        fig_mix = go.Figure()
        for item, color in [("%I","#4C72B0"),("%D","#DD8452"),("%AI","#55A868"),("%H","#C44E52")]:
            fig_mix.add_trace(go.Bar(
                name=item, x=df_sc["Kịch bản"], y=df_sc[item],
                marker_color=color))
        fig_mix.update_layout(
            barmode="stack",
            title="Cơ cấu phân bổ (%) theo kịch bản",
            yaxis_title="%", height=400,
            margin=dict(l=40,r=20,t=50,b=100),
            legend=dict(x=0.01,y=0.99))
        fig_mix.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_mix, use_container_width=True)

    # So sánh kết quả tổng hợp từ tất cả module
    st.markdown('<p class="section-title">Kết quả tổng hợp từ 5 Module</p>', unsafe_allow_html=True)
    summary_meta = pd.DataFrame({
        "Module": ["M1 — Bài 1","M1 — Bài 1","M2 — Bài 6","M3 — Bài 4 (S5)","M5 — Bài 9"],
        "Chỉ số": ["GDP dự báo 2030","CAGR 2025–2030","Vùng ưu tiên AI","Z* LP (Bài 4)","Tổng NetJob"],
        "Giá trị": [
            f"{r1['Y_2030']:,.2f} ng.tỷ VND",
            f"{r1['cagr_2030']:.2f}%/năm",
            f"{VUNG_LIST[int(np.argmax(c_ex))]} (C*={c_ex.max():.4f})",
            f"{z5:,.2f} tỷ VND",
            f"{nj_total:,.0f} việc làm",
        ],
        "Nguồn": ["Bài 1.4.4","Bài 1.4.4","Bài 6.4.1","Bài 4.4.1","Bài 9.4.1"],
    })
    st.dataframe(summary_meta, use_container_width=True, hide_index=True)

    # Bảng so sánh 5 kịch bản
    st.markdown('<p class="section-title">Bảng tổng hợp 5 kịch bản</p>', unsafe_allow_html=True)
    st.dataframe(
        df_sc.style.background_gradient(subset=["Z* (tỷ VND)"], cmap="Blues"),
        use_container_width=True, hide_index=True)

    # Khuyến nghị chính sách
    st.divider()
    best_row  = df_sc.loc[df_sc["Z* (tỷ VND)"].idxmax()]
    top_vung  = VUNG_LIST[int(np.argmax(c_ex))]
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="ok-box"><b>🚀 Kịch bản GDP gain cao nhất</b><br>'
            f'{best_row["Kịch bản"]}<br>'
            f'Z* = {best_row["Z* (tỷ VND)"]:,.0f} tỷ VND</div>',
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            f'<div class="ok-box"><b>🗺️ Vùng ưu tiên đầu tư AI (Bài 6)</b><br>'
            f'{top_vung}<br>'
            f'C* = {c_ex.max():.4f} (Chuyên gia)</div>',
            unsafe_allow_html=True)
    with col3:
        st.markdown(
            f'<div class="ok-box"><b>👷 NetJob tối đa (Bài 9)</b><br>'
            f'{nj_total:,.0f} việc làm<br>'
            f'Ngân sách = {budget_b9:,.0f} tỷ VND</div>',
            unsafe_allow_html=True)

    st.markdown("""
    > **📌 Gợi ý chính sách cân bằng (Bài 12 — AIDEOM-VN):**
    > Dùng **S5 (Tối ưu LP Bài 4)** làm nền tảng phân bổ vùng,
    > ưu tiên đầu tư tại **ĐNB và ĐBSH** (dẫn đầu TOPSIS Bài 6),
    > kết hợp đào tạo nhân lực (≥H 40% như S4, Bài 9) để giữ NetJob dương,
    > và theo dõi quỹ đạo động TFP (Bài 8) để điều chỉnh hàng năm.
    """)
