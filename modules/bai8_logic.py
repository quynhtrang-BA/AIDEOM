# -*- coding: utf-8 -*-
"""
modules/bai8_logic.py
BÀI 8 — Tối ưu động phân bổ liên thời gian 2026-2035 (AIDEOM-VN)
Logic tính toán thuần túy, không phụ thuộc Streamlit/matplotlib.
"""

import numpy as np
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# THAM SỐ MÔ HÌNH (hardcode theo đề bài)
# =============================================================================
T = 10            # số năm (2026-2035)
RHO = 0.97        # hệ số chiết khấu

# Hàm sản xuất Cobb-Douglas
ALPHA  = 0.33     # co giãn vốn vật chất
BETA_L = 0.42     # co giãn lao động
GAM    = 0.10     # co giãn số hóa
DAI    = 0.08     # co giãn AI
THI    = 0.07     # co giãn nhân lực số
L0     = 53.9     # lao động (triệu người, cố định)

# Tỷ lệ khấu hao
DK  = 0.05        # vốn vật chất
DD  = 0.12        # hạ tầng số
DAI_DEP = 0.15    # AI (khấu hao)
TH  = 0.80        # hiệu quả đào tạo nhân lực
MU  = 0.02        # tỷ lệ chảy máu chất xám

# Lan tỏa TFP
PH1, PH2, PH3 = 0.003, 0.002, 0.004

# Điều kiện ban đầu năm 2026
K0, D0, AI0, H0, A0 = 27500.0, 20.3, 86.0, 30.0, 30.94

YEARS = list(range(2026, 2026 + T))

# Cú sốc 2028 (mặc định)
SHOCK_YEAR_DEFAULT = 2028
SHOCK_F_DEFAULT = 0.92


# =============================================================================
# HÀM MÔ PHỎNG NỀN KINH TẾ
# =============================================================================
def simulate(shares, shock_t=None, shock_f=1.0) -> dict:
    """
    Mô phỏng nền kinh tế T năm.
    shares: array (5, T) — tỷ lệ phân bổ GDP mỗi năm
      [0]: sK  — đầu tư vốn vật chất
      [1]: sD  — đầu tư hạ tầng số
      [2]: sAI — đầu tư AI
      [3]: sH  — đầu tư nhân lực
      [4]: sC  — tiêu dùng
    shock_t: index năm xảy ra cú sốc (0-based, 2028 → index 2)
    shock_f: hệ số nhân Y khi cú sốc (0.92 = giảm 8%)
    """
    sK, sD, sAI, sH, sC = shares[0], shares[1], shares[2], shares[3], shares[4]

    K = np.zeros(T + 1); D = np.zeros(T + 1)
    AI = np.zeros(T + 1); H = np.zeros(T + 1); A = np.zeros(T + 1)
    K[0], D[0], AI[0], H[0], A[0] = K0, D0, AI0, H0, A0

    Y = np.zeros(T); C = np.zeros(T)
    I_K = np.zeros(T); I_D = np.zeros(T)
    I_AI = np.zeros(T); I_H = np.zeros(T)

    for t in range(T):
        Yt = A[t] * (K[t] ** ALPHA) * (L0 ** BETA_L) * \
             (D[t] ** GAM) * (AI[t] ** DAI) * (H[t] ** THI)
        if shock_t is not None and t == shock_t:
            Yt *= shock_f
        Y[t] = Yt
        I_K[t] = sK[t] * Yt
        I_D[t] = sD[t] * Yt
        I_AI[t] = sAI[t] * Yt
        I_H[t] = sH[t] * Yt
        C[t] = sC[t] * Yt

        K[t + 1] = (1 - DK) * K[t] + I_K[t]
        D[t + 1] = (1 - DD) * D[t] + I_D[t]
        AI[t + 1] = (1 - DAI_DEP) * AI[t] + I_AI[t]
        H[t + 1] = H[t] + TH * I_H[t] - MU * H[t]
        g = min(PH1 * D[t] + PH2 * AI[t] + PH3 * H[t], 0.12)
        A[t + 1] = A[t] * (1 + g)

    return dict(K=K, D=D, AI=AI, H=H, A=A,
                 Y=Y, C=C, I_K=I_K, I_D=I_D, I_AI=I_AI, I_H=I_H)


def neg_welfare(x, shock_t=None, shock_f=1.0) -> float:
    shares = x.reshape(5, T)
    res = simulate(shares, shock_t, shock_f)
    C = res["C"]
    if np.any(C <= 0):
        return 1e10
    return -sum(RHO ** t * np.log(max(C[t], 1.0)) for t in range(T))


def solve_model(x0=None, shock_t=None, shock_f=1.0):
    """Giải bài toán tối ưu phân bổ bằng SLSQP."""
    cons = [{"type": "ineq",
             "fun": lambda x, t=t: 1.0 - x.reshape(5, T)[:, t].sum()}
            for t in range(T)]
    bounds = [(0.0, 0.80)] * 40 + [(0.05, 0.95)] * 10

    if x0 is None:
        x0 = np.concatenate([np.full(T, 0.12)] * 4 + [np.full(T, 0.52)])

    result = minimize(
        neg_welfare, x0,
        args=(shock_t, shock_f),
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 5000, "ftol": 1e-10},
    )
    return result


# =============================================================================
# CÂU 8.3.1 / 8.3.2 — GIẢI TỐI ƯU & QUỸ ĐẠO
# =============================================================================
def run_base() -> dict:
    """Giải bài toán tối ưu gốc (không cú sốc). Dùng cho Câu 8.3.1 & 8.3.2."""
    res = solve_model()
    sh_opt = res.x.reshape(5, T)
    sim = simulate(sh_opt)
    W_opt = -res.fun

    return {
        "res": res, "shares": sh_opt, "sim": sim, "W": W_opt,
        "message": res.message,
    }


# =============================================================================
# CÂU 8.3.3 — PHÂN TÍCH CÚ SỐC
# =============================================================================
def run_shock(base: dict, shock_year=SHOCK_YEAR_DEFAULT, shock_f=SHOCK_F_DEFAULT) -> dict:
    """
    Giải lại bài toán với cú sốc GDP tại shock_year (hệ số nhân shock_f).
    Cú sốc ảnh hưởng Y tại năm sốc, sau đó lan truyền qua kênh tích lũy vốn
    (K, D, AI, H) cho mọi năm tiếp theo.
    """
    shock_t = shock_year - YEARS[0]  # index 0-based
    res_shock = solve_model(x0=base["res"].x, shock_t=shock_t, shock_f=shock_f)
    sh_shock = res_shock.x.reshape(5, T)
    sim_shock = simulate(sh_shock, shock_t=shock_t, shock_f=shock_f)
    W_shock = -res_shock.fun

    return {
        "res": res_shock, "shares": sh_shock, "sim": sim_shock, "W": W_shock,
        "shock_t": shock_t, "shock_year": shock_year, "shock_f": shock_f,
        "loss": base["W"] - W_shock,
        "loss_pct": (base["W"] - W_shock) / base["W"] * 100,
    }


# =============================================================================
# CÂU 8.3.4 — SO SÁNH 2 CHIẾN LƯỢC ĐẦU TƯ CỐ ĐỊNH
# =============================================================================
def welfare_fixed(inv_shares_matrix: np.ndarray):
    """inv_shares_matrix: (4,T) — tỷ lệ đầu tư K,D,AI,H mỗi năm; C = phần còn lại."""
    s_inv = inv_shares_matrix.sum(axis=0)
    s_c = 1.0 - s_inv
    shares = np.vstack([inv_shares_matrix, s_c.reshape(1, -1)])
    sim_r = simulate(shares)
    C_r = sim_r["C"]
    if np.any(C_r <= 0):
        return -np.inf, sim_r
    W = sum(RHO ** t * np.log(max(C_r[t], 1.0)) for t in range(T))
    return W, sim_r


def run_strategies(base: dict) -> dict:
    """
    So sánh 3 chiến lược:
      A — Đầu tư trải đều (10% mỗi hạng mục/năm, tổng 40% GDP)
      B — Front-load (50% GDP 3 năm đầu → 35% → 25%, ưu tiên K & H)
      C — Tối ưu (từ run_base)
    """
    # Chiến lược A
    inv_even = np.full((4, T), 0.10)
    W_even, sim_even = welfare_fixed(inv_even)

    # Chiến lược B
    inv_fl = np.zeros((4, T))
    for t in range(T):
        if t < 3:
            total_inv = 0.50
        elif t < 6:
            total_inv = 0.35
        else:
            total_inv = 0.25
        inv_fl[0, t] = total_inv * 0.35  # K
        inv_fl[1, t] = total_inv * 0.20  # D
        inv_fl[2, t] = total_inv * 0.20  # AI
        inv_fl[3, t] = total_inv * 0.25  # H
    W_fl, sim_fl = welfare_fixed(inv_fl)

    W_C, sim_C = base["W"], base["sim"]

    winner = "B (Front-load)" if W_fl > W_even else "A (Đều)"

    return {
        "A": {"W": W_even, "sim": sim_even, "name": "A — Đầu tư đều (40%/năm)"},
        "B": {"W": W_fl, "sim": sim_fl, "name": "B — Front-load (50%→25%)"},
        "C": {"W": W_C, "sim": sim_C, "name": "C — Tối ưu (SLSQP)"},
        "winner": winner,
    }


# =============================================================================
# HÀM TIỆN ÍCH: chạy toàn bộ bài 8 một lần
# =============================================================================
def run_all(shock_year=SHOCK_YEAR_DEFAULT, shock_f=SHOCK_F_DEFAULT) -> dict:
    base = run_base()
    shock = run_shock(base, shock_year, shock_f)
    strategies = run_strategies(base)

    return {
        "years": YEARS,
        "base": base,
        "shock": shock,
        "strategies": strategies,
        "params": {
            "T": T, "rho": RHO,
            "alpha": ALPHA, "beta_L": BETA_L, "gam": GAM, "dai": DAI, "thi": THI,
            "L0": L0, "dK": DK, "dD": DD, "dAI": DAI_DEP, "tH": TH, "mu": MU,
            "ph1": PH1, "ph2": PH2, "ph3": PH3,
            "K0": K0, "D0": D0, "AI0": AI0, "H0": H0, "A0": A0,
        },
    }