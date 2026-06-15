# -*- coding: utf-8 -*-
"""
modules/bai2_logic.py
BÀI 2 — Phân bổ ngân sách đơn giản theo 4 hạng mục đầu tư số (LP)
Logic tính toán thuần túy, không phụ thuộc Streamlit/matplotlib.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import pulp

# =============================================================================
# THAM SỐ BÀI TOÁN (hardcode theo đề bài)
# =============================================================================
LABELS = ["Hạ tầng số (x1)", "AI & dữ liệu (x2)",
          "Nhân lực số (x3)", "R&D công nghệ (x4)"]

# Hệ số hàm mục tiêu: max Z = 0.85x1 + 1.20x2 + 0.95x3 + 1.35x4
OBJ = [0.85, 1.20, 0.95, 1.35]

# Sàn tối thiểu từng hạng mục
MIN_X1, MIN_X2, MIN_X3, MIN_X4 = 25, 15, 20, 10
B_DEFAULT = 100          # ngân sách tổng mặc định (nghìn tỷ VND)
TECH_SHARE = 0.35        # x2 + x4 >= TECH_SHARE * tổng


# =============================================================================
# XÂY DỰNG MA TRẬN RÀNG BUỘC A_ub @ x <= b_ub  (cho scipy.linprog)
#   C1: x1+x2+x3+x4 <= B
#   C2: -x1 <= -min_x1   (x1 >= min_x1)
#   C3: -x2 <= -min_x2
#   C4: -x3 <= -min_x3
#   C5: -x4 <= -min_x4
#   C6: TECH_SHARE*(x1+x3) - (1-TECH_SHARE)*(x2+x4) <= 0   ↔ x2+x4 >= TECH_SHARE*tổng
# =============================================================================
def _build_problem(B=B_DEFAULT, min_x1=MIN_X1, min_x2=MIN_X2,
                    min_x3=MIN_X3, min_x4=MIN_X4, tech_share=TECH_SHARE):
    A_ub = [
        [1, 1, 1, 1],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, -1],
        [tech_share, -(1 - tech_share), tech_share, -(1 - tech_share)],
    ]
    b_ub = [B, -min_x1, -min_x2, -min_x3, -min_x4, 0]
    return A_ub, b_ub


# =============================================================================
# CÂU 2.4.1 — GIẢI BẰNG SCIPY.OPTIMIZE.LINPROG
# =============================================================================
def solve_lp(B=B_DEFAULT, min_x1=MIN_X1, min_x2=MIN_X2,
             min_x3=MIN_X3, min_x4=MIN_X4, tech_share=TECH_SHARE) -> dict:
    """
    Giải bài toán LP bằng scipy.optimize.linprog (HiGHS).
    Trả về dict: x (list 4 giá trị), Z, status, message, tech_ratio (%).
    """
    c = [-v for v in OBJ]  # minimize(-Z) = maximize(Z)
    A_ub, b_ub = _build_problem(B, min_x1, min_x2, min_x3, min_x4, tech_share)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * 4, method="highs")

    if res.status != 0:
        return {"status": res.status, "message": res.message,
                "x": None, "Z": None, "tech_ratio": None}

    x = res.x
    Z = -res.fun
    total = sum(x)
    tech_ratio = (x[1] + x[3]) / total * 100 if total > 0 else 0

    return {
        "status": res.status,
        "message": res.message,
        "x": x,
        "Z": Z,
        "total": total,
        "tech_ratio": tech_ratio,
    }


# =============================================================================
# CÂU 2.4.2 — GIẢI BẰNG PULP + SHADOW PRICE
# =============================================================================
CONSTRAINT_NAMES = {
    "C1_tong_ngan_sach": "Ngân sách tổng (≤B)",
    "C2_san_ha_tang": "Sàn hạ tầng (x1≥min)",
    "C3_san_AI": "Sàn AI (x2≥min)",
    "C4_san_nhan_luc": "Sàn nhân lực (x3≥min)",
    "C5_san_RD": "Sàn R&D (x4≥min)",
    "C6_cong_nghe_chien_luoc": "Công nghệ chiến lược (≥tỷ lệ)",
}


def solve_lp_pulp(B=B_DEFAULT, min_x1=MIN_X1, min_x2=MIN_X2,
                  min_x3=MIN_X3, min_x4=MIN_X4, tech_share=TECH_SHARE) -> dict:
    """
    Giải bài toán bằng PuLP (CBC) và trích xuất giá đối ngẫu (shadow price)
    cho từng ràng buộc.
    Trả về dict: x (list 4 giá trị), Z, shadow_prices (DataFrame).
    """
    m = pulp.LpProblem("VN_Budget_Allocation", pulp.LpMaximize)

    x1 = pulp.LpVariable("x1", lowBound=0)
    x2 = pulp.LpVariable("x2", lowBound=0)
    x3 = pulp.LpVariable("x3", lowBound=0)
    x4 = pulp.LpVariable("x4", lowBound=0)

    m += OBJ[0] * x1 + OBJ[1] * x2 + OBJ[2] * x3 + OBJ[3] * x4, "Z"

    m += (x1 + x2 + x3 + x4 <= B, "C1_tong_ngan_sach")
    m += (x1 >= min_x1, "C2_san_ha_tang")
    m += (x2 >= min_x2, "C3_san_AI")
    m += (x3 >= min_x3, "C4_san_nhan_luc")
    m += (x4 >= min_x4, "C5_san_RD")
    m += (x2 + x4 >= tech_share * (x1 + x2 + x3 + x4), "C6_cong_nghe_chien_luoc")

    m.solve(pulp.PULP_CBC_CMD(msg=False))

    x = [x1.value(), x2.value(), x3.value(), x4.value()]
    Z = pulp.value(m.objective)

    rows = []
    for name, constraint in m.constraints.items():
        sp = constraint.pi
        label = CONSTRAINT_NAMES.get(name, name)
        if sp is not None and abs(sp) > 1e-6:
            meaning = f"Nới thêm 1 đơn vị → Z thay đổi {sp:+.4f}"
        elif sp is not None:
            meaning = "Không ràng buộc (dư thừa, không ảnh hưởng)"
        else:
            meaning = "N/A"
        rows.append({
            "Ràng buộc": label,
            "Shadow price": round(sp, 4) if sp is not None else None,
            "Ý nghĩa": meaning,
        })

    return {
        "status": pulp.LpStatus[m.status],
        "x": x,
        "Z": Z,
        "shadow_prices": pd.DataFrame(rows),
    }


# =============================================================================
# CÂU 2.4.3 — PHÂN TÍCH ĐỘ NHẠY NGÂN SÁCH TỔNG (B)
# =============================================================================
def sensitivity_budget(B_min=70, B_max=200, step=5,
                        min_x1=MIN_X1, min_x2=MIN_X2,
                        min_x3=MIN_X3, min_x4=MIN_X4,
                        tech_share=TECH_SHARE) -> pd.DataFrame:
    """
    Quét ngân sách tổng B từ B_min đến B_max, giải LP cho mỗi B.
    Trả về DataFrame: B, Z, x1, x2, x3, x4, delta_Z (so với B trước đó).
    """
    rows = []
    prev_Z = None
    for B in range(B_min, B_max + 1, step):
        sol = solve_lp(B, min_x1, min_x2, min_x3, min_x4, tech_share)
        if sol["x"] is None:
            continue
        Z = sol["Z"]
        delta = Z - prev_Z if prev_Z is not None else 0.0
        rows.append({
            "B": B, "Z": Z,
            "x1": sol["x"][0], "x2": sol["x"][1],
            "x3": sol["x"][2], "x4": sol["x"][3],
            "delta_Z": delta,
        })
        prev_Z = Z
    return pd.DataFrame(rows)


# =============================================================================
# CÂU 2.4.4 — THÊM RÀNG BUỘC ƯU TIÊN NHÂN LỰC SỐ (x3 >= 30)
# =============================================================================
def constraint_change_analysis(B=B_DEFAULT, new_min_x3=30,
                                min_x1=MIN_X1, min_x2=MIN_X2,
                                min_x3=MIN_X3, min_x4=MIN_X4,
                                tech_share=TECH_SHARE) -> dict:
    """
    So sánh nghiệm tối ưu giữa ràng buộc gốc (x3 >= min_x3)
    và ràng buộc mới (x3 >= new_min_x3).
    Trả về dict: df so sánh, Z_old, Z_new, loss, loss_pct, feasible.
    """
    sol_old = solve_lp(B, min_x1, min_x2, min_x3, min_x4, tech_share)
    sol_new = solve_lp(B, min_x1, min_x2, new_min_x3, min_x4, tech_share)

    if sol_new["x"] is None:
        return {"feasible": False, "df": None, "Z_old": sol_old["Z"],
                "Z_new": None, "loss": None, "loss_pct": None}

    Z_old, Z_new = sol_old["Z"], sol_new["Z"]
    loss = Z_old - Z_new
    loss_pct = loss / Z_old * 100 if Z_old else 0

    rows = []
    for lbl, xo, xn in zip(LABELS, sol_old["x"], sol_new["x"]):
        change = "↑" if xn > xo + 0.01 else ("↓" if xn < xo - 0.01 else "—")
        rows.append({"Hạng mục": lbl, f"Gốc (x3≥{min_x3})": round(xo, 2),
                      f"Mới (x3≥{new_min_x3})": round(xn, 2), "Thay đổi": change})
    rows.append({"Hạng mục": "Z* (GDP gain)",
                  f"Gốc (x3≥{min_x3})": round(Z_old, 4),
                  f"Mới (x3≥{new_min_x3})": round(Z_new, 4), "Thay đổi": "↓" if Z_new < Z_old else "—"})

    return {
        "feasible": True,
        "df": pd.DataFrame(rows),
        "Z_old": Z_old, "Z_new": Z_new,
        "loss": loss, "loss_pct": loss_pct,
    }


# =============================================================================
# HÀM TIỆN ÍCH: chạy toàn bộ bài 2 một lần (tham số mặc định)
# =============================================================================
def run_all(B=B_DEFAULT) -> dict:
    sol_scipy = solve_lp(B)
    sol_pulp = solve_lp_pulp(B)
    df_sens = sensitivity_budget()
    change = constraint_change_analysis(B)

    return {
        "labels": LABELS,
        "B": B,
        "scipy": sol_scipy,
        "pulp": sol_pulp,
        "df_sens": df_sens,
        "change": change,
    }
