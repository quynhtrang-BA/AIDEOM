# -*- coding: utf-8 -*-
"""
modules/bai3_logic.py
BÀI 3 — Tính chỉ số ưu tiên ngành Priority_i
10 ngành kinh tế Việt Nam 2024
"""

import numpy as np
import pandas as pd


# ── Dữ liệu mặc định (camelCase) ─────────────────────────────────────────────
DEFAULT_DATA = {
    "sector_id": list(range(1, 11)),
    "growth_rate_2024_pct":   [3.8, 8.4, 7.5, 6.2, 7.2, 6.0, 9.6, 8.0, 5.5, 7.0],
    "spillover_coef_0_1":     [0.35, 0.78, 0.55, 0.40, 0.60, 0.70, 0.68, 0.82, 0.45, 0.58],
    "export_billion_USD":     [32.5, 220.0, 0.5, 6.0, 12.0, 1.5, 18.0, 25.0, 0.8, 2.0],
    "labor_million":          [13.8, 11.2, 7.5, 0.25, 6.5, 0.55, 1.8, 1.2, 1.7, 1.1],
    "ai_readiness_0_100":     [22, 58, 35, 30, 48, 65, 52, 80, 55, 50],
    "automation_risk_pct":    [55, 60, 45, 35, 48, 38, 50, 25, 20, 18],
}

PRODUCTIVITY = {
    1:  103.4,    # Nông-Lâm-Thủy sản
    2:  241.2,    # CN chế biến chế tạo
    3:  168.8,    # Xây dựng
    4: 1290.5,    # Khai khoáng
    5:  145.3,    # Bán buôn-bán lẻ
    6: 1072.4,    # Tài chính-Ngân hàng
    7:  321.4,    # Logistics-Vận tải
    8:  713.8,    # CNTT-Truyền thông
    9:  205.7,    # Giáo dục-Đào tạo
    10: 437.1,    # Y tế
}

SECTOR_NAMES_VI = {
    1:  "Nông-Lâm-Thủy sản",
    2:  "CN chế biến chế tạo",
    3:  "Xây dựng",
    4:  "Khai khoáng",
    5:  "Bán buôn-bán lẻ",
    6:  "Tài chính-Ngân hàng",
    7:  "Logistics-Vận tải",
    8:  "CNTT-Truyền thông",
    9:  "Giáo dục-Đào tạo",
    10: "Y tế",
}

# 6 tiêu chí "tốt" (càng cao càng tốt) + 1 tiêu chí "xấu" (rủi ro, đảo dấu)
COLS_GOOD = [
    "growth_rate_2024_pct",   # a1: tăng trưởng
    "labor_productivity",     # a2: năng suất
    "spillover_coef_0_1",     # a3: lan tỏa
    "export_billion_USD",     # a4: xuất khẩu
    "labor_million",          # a5: việc làm
    "ai_readiness_0_100",     # a6: AI readiness
]
COL_BAD = "automation_risk_pct"  # a7: rủi ro (đảo dấu)

COL_LABELS = [
    "Tăng trưởng", "Năng suất", "Lan tỏa",
    "Xuất khẩu", "Việc làm", "AI Ready", "Rủi ro (đảo)",
]

# Trọng số mặc định
W_DEFAULT = np.array([0.15, 0.15, 0.20, 0.15, 0.10, 0.20])
W_RISK_DEFAULT = 0.15

# Bộ trọng số chính sách
W_A = np.array([0.25, 0.25, 0.10, 0.25, 0.05, 0.05])  # Tăng trưởng
W_RISK_A = 0.05
W_B = np.array([0.05, 0.05, 0.25, 0.05, 0.25, 0.10])  # Bao trùm
W_RISK_B = 0.25


# ── Tiện ích ─────────────────────────────────────────────────────────────────
def norm_good(x: pd.Series) -> pd.Series:
    return (x - x.min()) / (x.max() - x.min())


def norm_bad(x: pd.Series) -> pd.Series:
    return (x.max() - x) / (x.max() - x.min())


def load_data(uploaded_file=None) -> pd.DataFrame:
    """Đọc dữ liệu từ file Excel upload, hoặc dùng dữ liệu mặc định."""
    if uploaded_file is not None:
        df = pd.read_excel(uploaded_file)
    else:
        df = pd.DataFrame(DEFAULT_DATA)

    if "sector_id" not in df.columns:
        df.insert(0, "sector_id", range(1, len(df) + 1))

    df["labor_productivity"] = df["sector_id"].map(PRODUCTIVITY)
    df["sector_name_vi"] = df["sector_id"].map(SECTOR_NAMES_VI)
    return df


def get_normalized_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Câu 3.4.1 — Ma trận chuẩn hóa Min-Max (0→1), 7 tiêu chí."""
    Xg = df[COLS_GOOD].apply(norm_good)
    Xb = norm_bad(df[COL_BAD])

    X_norm = Xg.copy()
    X_norm["Rủi ro (đảo)"] = Xb.values
    X_norm.index = df["sector_name_vi"].values
    X_norm.columns = COL_LABELS
    return X_norm


def compute_priority(df: pd.DataFrame, w=None, w_risk=None):
    """Câu 3.4.2 — Tính Priority_i và xếp hạng theo bộ trọng số cho trước."""
    if w is None:
        w = W_DEFAULT
    if w_risk is None:
        w_risk = W_RISK_DEFAULT

    Xg = df[COLS_GOOD].apply(norm_good)
    Xb = norm_bad(df[COL_BAD])

    priority = Xg.values @ w - w_risk * Xb.values

    df_out = df.copy()
    df_out["Priority"] = priority
    df_ranked = df_out.sort_values("Priority", ascending=False).reset_index(drop=True)
    df_ranked.index += 1
    df_ranked.index.name = "Hạng"
    return df_ranked, Xg, Xb


def sensitivity_a6(df: pd.DataFrame, a6_values=None):
    """
    Câu 3.4.3 — Phân tích độ nhạy trọng số a6 (AI Readiness).
    Trả về (rank_table, top3_per_a6, top3_sets, all_same).
    rank_table: DataFrame [10 ngành x len(a6_values)], giá trị = xếp hạng (1=tốt nhất)
    """
    if a6_values is None:
        a6_values = np.arange(0.05, 0.45, 0.05)

    Xg = df[COLS_GOOD].apply(norm_good)
    Xb = norm_bad(df[COL_BAD])
    w_base = np.array([0.15, 0.15, 0.20, 0.15, 0.10])  # 5 tiêu chí khác (không gồm a6)
    w_risk = W_RISK_DEFAULT

    n = len(df)
    rank_table = np.zeros((n, len(a6_values)), dtype=int)
    top3_per_a6 = []
    top3_sets = []

    for j, a6 in enumerate(a6_values):
        remaining = 1.0 - a6 - w_risk
        scale = remaining / w_base.sum()
        w_new = np.append(w_base * scale, a6)
        p = Xg.values @ w_new - w_risk * Xb.values
        ranked_idx = np.argsort(-p)
        for rank, sec_i in enumerate(ranked_idx):
            rank_table[sec_i, j] = rank + 1
        top3_per_a6.append([df["sector_name_vi"].iloc[ranked_idx[k]] for k in range(3)])
        top3_sets.append(set(df["sector_name_vi"].iloc[ranked_idx[:3]].tolist()))

    all_same = all(s == top3_sets[0] for s in top3_sets)

    rank_df = pd.DataFrame(
        rank_table,
        index=df["sector_name_vi"].values,
        columns=[f"{v:.2f}" for v in a6_values],
    )

    return rank_df, top3_per_a6, top3_sets, all_same, a6_values


def compare_policy_weights(df: pd.DataFrame):
    """Câu 3.4.4 — So sánh Bộ A (Tăng trưởng) vs Bộ B (Bao trùm)."""
    Xg = df[COLS_GOOD].apply(norm_good)
    Xb = norm_bad(df[COL_BAD])

    p_A = Xg.values @ W_A - W_RISK_A * Xb.values
    p_B = Xg.values @ W_B - W_RISK_B * Xb.values

    df_out = df.copy()
    df_out["Priority_A"] = p_A
    df_out["Priority_B"] = p_B

    rank_A = df_out.sort_values("Priority_A", ascending=False).reset_index(drop=True)
    rank_B = df_out.sort_values("Priority_B", ascending=False).reset_index(drop=True)
    rank_A.index += 1
    rank_B.index += 1

    top3_A = set(rank_A["sector_name_vi"].iloc[:3])
    top3_B = set(rank_B["sector_name_vi"].iloc[:3])
    common = top3_A & top3_B
    diff = (top3_A | top3_B) - common

    weight_table = pd.DataFrame({
        "Tiêu chí": COL_LABELS[:6] + ["Rủi ro (trừ)", "Tổng"],
        "Bộ A — Tăng trưởng": list(W_A) + [W_RISK_A, W_A.sum() + W_RISK_A],
        "Bộ B — Bao trùm": list(W_B) + [W_RISK_B, W_B.sum() + W_RISK_B],
    })

    return df_out, rank_A, rank_B, common, diff, weight_table
