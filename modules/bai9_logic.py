# -*- coding: utf-8 -*-
"""
modules/bai9_logic.py
BÀI 9 — Logic phân bổ ngân sách AI & Đào tạo lại 8 ngành
Sử dụng scipy.optimize.linprog (thay thế PuLP để không cần cài thêm)
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog

# ── Dữ liệu 8 ngành (Mục 9.3) ─────────────────────────────────────────────────
SECTOR_DATA = {
    "Ngành": [
        "Nông-Lâm-Thủy sản",
        "CN chế biến chế tạo",
        "Xây dựng",
        "Bán buôn-bán lẻ",
        "Tài chính-Ngân hàng",
        "Logistics-Vận tải",
        "CNTT-Truyền thông",
        "Giáo dục-Đào tạo",
    ],
    "Icon": ["🌾", "🏭", "🏗️", "🛒", "🏦", "🚚", "💻", "🎓"],
    "L":    [13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15],   # Lao động (triệu)
    "risk": [18,    42,    25,   38,   52,   35,   28,   22],       # Risk (%)
    "a1":   [8.5,   32.5,  12.8, 22.4, 45.8, 28.5, 62.5, 18.5],
    "a2":   [12.0,  18.5,  8.5,  15.2, 12.5, 16.8, 15.0, 22.0],
    "b1":   [45.0,  28.0,  35.0, 32.0, 22.0, 30.0, 20.0, 55.0],
    "c1":   [5.2,   62.4,  18.5, 48.2, 72.5, 42.8, 32.5, 12.5],
    "d1":   [50.0,  32.0,  42.0, 38.0, 26.0, 36.0, 24.0, 62.0],
}

BUDGET      = 30_000.0   # tỷ đồng
CAP_PCT     = 0.30
SECTOR_CAP  = CAP_PCT * BUDGET   # 9,000 tỷ
SECTOR_FLOOR = 150.0              # tỷ đồng


def get_dataframe() -> pd.DataFrame:
    """Trả về DataFrame gốc với các hệ số đã tính."""
    df = pd.DataFrame(SECTOR_DATA)
    df["risk_dec"] = df["risk"] / 100.0
    # NetJob_i = coef_AI*xAI + coef_H*xH
    # (giả định x_D_i = x_H_i)
    df["coef_AI"] = df["a1"] - df["c1"] * df["risk_dec"]   # a1 - c1*risk
    df["coef_H"]  = df["a2"] + df["b1"]                     # a2 + b1
    return df


def solve_lp(df: pd.DataFrame, add_5pct_cap: bool = False) -> dict:
    """
    Giải bài toán LP phân bổ ngân sách tối ưu.

    Biến quyết định: [xAI_0..7, xH_0..7] (16 biến)
    Mục tiêu: max Σ (coef_AI_i * xAI_i + coef_H_i * xH_i)
            ⟺ min Σ (-coef_AI_i * xAI_i - coef_H_i * xH_i)

    Ràng buộc (dạng Ax <= b):
      1. Σ(xAI_i + xH_i) <= BUDGET
      2. NetJob_i >= 0  →  -coef_AI*xAI - coef_H*xH <= 0  (mỗi ngành)
      3. RetrainingCap:  c1*risk*xAI - d1*xH <= 0         (mỗi ngành)
      4. Sector cap:     xAI_i + xH_i <= SECTOR_CAP        (mỗi ngành)
      5. [optional] 5% cap: c1*risk*xAI_i <= 0.05*L_i*1e6  (mỗi ngành)

    Ràng buộc bounds:
      xAI_i >= 0,  xH_i >= 0
      xAI_i + xH_i >= SECTOR_FLOOR  → (tích hợp qua bounds & slack)
    """
    n = len(df)
    N = 2 * n  # tổng số biến: [xAI_0..n-1, xH_0..n-1]

    # Hàm mục tiêu (minimize -NetJob)
    c_obj = np.zeros(N)
    for i in range(n):
        c_obj[i]     = -df.loc[i, "coef_AI"]   # -coef_AI_i  (xAI_i)
        c_obj[n + i] = -df.loc[i, "coef_H"]    # -coef_H_i   (xH_i)

    rows_A, rows_b = [], []

    # 1. Ngân sách tổng
    row = np.zeros(N)
    row[:n]  = 1.0
    row[n:]  = 1.0
    rows_A.append(row); rows_b.append(BUDGET)

    # 2. NetJob_i >= 0  →  -coef*x <= 0
    for i in range(n):
        row = np.zeros(N)
        row[i]     = -df.loc[i, "coef_AI"]
        row[n + i] = -df.loc[i, "coef_H"]
        rows_A.append(row); rows_b.append(0.0)

    # 3. RetrainingCap: c1*risk*xAI - d1*xH <= 0
    for i in range(n):
        row = np.zeros(N)
        row[i]     =  df.loc[i, "c1"] * df.loc[i, "risk_dec"]
        row[n + i] = -df.loc[i, "d1"]
        rows_A.append(row); rows_b.append(0.0)

    # 4. Sector cap: xAI_i + xH_i <= SECTOR_CAP
    for i in range(n):
        row = np.zeros(N)
        row[i]     = 1.0
        row[n + i] = 1.0
        rows_A.append(row); rows_b.append(SECTOR_CAP)

    # 5. [optional] 5% displaced cap
    if add_5pct_cap:
        for i in range(n):
            row = np.zeros(N)
            row[i] = df.loc[i, "c1"] * df.loc[i, "risk_dec"]
            cap5   = 0.05 * df.loc[i, "L"] * 1_000_000
            rows_A.append(row); rows_b.append(cap5)

    A_ub = np.array(rows_A)
    b_ub = np.array(rows_b)

    # Bounds: x >= 0; sector floor qua ràng buộc tổng >= FLOOR
    #   xAI_i + xH_i >= FLOOR  ⟺  -(xAI_i + xH_i) <= -FLOOR
    for i in range(n):
        row = np.zeros(N)
        row[i]     = -1.0
        row[n + i] = -1.0
        rows_A_floor = np.vstack([A_ub, row])
        rows_b_floor = np.append(b_ub, -SECTOR_FLOOR)

    # Rebuild với floor rows
    A_final = rows_A_floor
    b_final = rows_b_floor

    bounds = [(0, None)] * N

    res = linprog(
        c_obj,
        A_ub=A_final,
        b_ub=b_final,
        bounds=bounds,
        method="highs",
    )

    if res.status != 0:
        return {"success": False, "message": res.message}

    x = res.x
    xAI = x[:n]
    xH  = x[n:]

    records = []
    for i in range(n):
        newjob    = df.loc[i, "a1"] * xAI[i] + df.loc[i, "a2"] * xH[i]
        upgrade   = df.loc[i, "b1"] * xH[i]
        displaced = df.loc[i, "c1"] * df.loc[i, "risk_dec"] * xAI[i]
        netjob    = newjob + upgrade - displaced
        cap5_val  = 0.05 * df.loc[i, "L"] * 1_000_000
        records.append({
            "Ngành":       df.loc[i, "Ngành"],
            "Icon":        df.loc[i, "Icon"],
            "x_AI (tỷ)":  round(xAI[i], 1),
            "x_H (tỷ)":   round(xH[i],  1),
            "Tổng (tỷ)":  round(xAI[i] + xH[i], 1),
            "NewJob":      round(newjob,    0),
            "UpgradeJob":  round(upgrade,   0),
            "DisplacedJob":round(displaced, 0),
            "NetJob":      round(netjob,    0),
            "Trần 5%L":   round(cap5_val,  0),
            "Vượt 5%?":   displaced > cap5_val,
            "%AI":         round(100 * xAI[i] / max(xAI[i] + xH[i], 1), 1),
        })

    res_df = pd.DataFrame(records)
    total_netjob = -res.fun  # linprog minimizes, so negate
    total_budget = (xAI + xH).sum()

    return {
        "success":      True,
        "res_df":       res_df,
        "total_netjob": total_netjob,
        "total_budget": total_budget,
        "xAI":          xAI,
        "xH":           xH,
    }


def analyze_sector2_threshold(df: pd.DataFrame) -> dict:
    """
    Câu 9.4.2: Phân tích ngưỡng x_H tối thiểu cho Ngành 2 (CN chế biến chế tạo).
    """
    i2 = 1
    a1, a2, b1, c1, d1 = (
        df.loc[i2, "a1"], df.loc[i2, "a2"],
        df.loc[i2, "b1"], df.loc[i2, "c1"], df.loc[i2, "d1"],
    )
    risk = df.loc[i2, "risk_dec"]

    coef_AI = a1 - c1 * risk
    coef_H  = a2 + b1

    # Ngưỡng từ RetrainingCapacity với x_AI_2 = BUDGET (worst case)
    x_H_retrain = (c1 * risk * BUDGET) / d1

    # Ngưỡng từ NetJob >= 0 (nếu coef_AI < 0)
    if coef_AI < 0:
        x_H_netjob = -coef_AI * BUDGET / coef_H
        netjob_binding = True
    else:
        x_H_netjob = 0.0
        netjob_binding = False

    # Sensitivity: range x_AI_2 from 0 to SECTOR_CAP
    xai_range = np.linspace(0, SECTOR_CAP, 200)
    xh_min_retrain = (c1 * risk * xai_range) / d1
    xh_min_netjob  = np.maximum(0, -coef_AI * xai_range / coef_H) if coef_AI < 0 else np.zeros(200)

    return {
        "a1": a1, "a2": a2, "b1": b1, "c1": c1, "d1": d1,
        "risk": df.loc[i2, "risk"],
        "risk_dec": risk,
        "coef_AI": coef_AI,
        "coef_H":  coef_H,
        "x_H_netjob": x_H_netjob,
        "netjob_binding": netjob_binding,
        "x_H_retrain_worstcase": x_H_retrain,
        "xai_range": xai_range,
        "xh_min_retrain": xh_min_retrain,
        "xh_min_netjob": xh_min_netjob,
    }


def get_sankey_data(res_df: pd.DataFrame) -> dict:
    """
    Câu 9.4.3: Dữ liệu Sankey dịch chuyển lao động Ngành 1, 3, 4 (index 0, 2, 3).
    Trả về dict labels, source, target, value, colors cho plotly.
    """
    vulnerable_idx = [0, 2, 3]

    labels = []
    source, target, value, link_colors = [], [], [], []

    label_map: dict = {}

    def get_idx(label):
        if label not in label_map:
            label_map[label] = len(labels)
            labels.append(label)
        return label_map[label]

    # Node color mapping
    node_color_map: dict = {}

    PALETTE = {
        "src":     "rgba(59,130,246,0.85)",    # blue
        "keep":    "rgba(34,197,94,0.85)",     # green
        "new":     "rgba(20,184,166,0.85)",    # teal
        "retrain": "rgba(168,85,247,0.85)",    # violet
        "unemp":   "rgba(239,68,68,0.85)",     # red
    }

    for i in vulnerable_idx:
        row   = res_df.iloc[i]
        name  = row["Ngành"]
        disp  = max(row["DisplacedJob"], 0)
        up    = max(row["UpgradeJob"],   0)
        nj    = max(row["NewJob"],        0)

        src_label = f"🏭 {name}"
        s = get_idx(src_label)
        node_color_map[s] = PALETTE["src"]

        if up > 0:
            t_keep = get_idx(f"✅ Giữ việc (nâng cấp)\n{name}")
            node_color_map[t_keep] = PALETTE["keep"]
            source.append(s); target.append(t_keep); value.append(round(up, 0))
            link_colors.append("rgba(34,197,94,0.35)")

        if nj > 0:
            t_new = get_idx(f"🆕 Việc làm mới\n{name}")
            node_color_map[t_new] = PALETTE["new"]
            source.append(s); target.append(t_new); value.append(round(nj, 0))
            link_colors.append("rgba(20,184,166,0.35)")

        if disp > 0:
            t_retrain = get_idx("🎓 Đào tạo lại → CNTT/Logistics")
            t_unemp   = get_idx("⏳ Tạm thất nghiệp / chờ đào tạo")
            node_color_map[t_retrain] = PALETTE["retrain"]
            node_color_map[t_unemp]   = PALETTE["unemp"]
            source.append(s); target.append(t_retrain); value.append(round(disp * 0.6, 0))
            link_colors.append("rgba(168,85,247,0.35)")
            source.append(s); target.append(t_unemp);   value.append(round(disp * 0.4, 0))
            link_colors.append("rgba(239,68,68,0.35)")
        else:
            t_retrain = get_idx("🎓 Đào tạo lại → CNTT/Logistics")
            node_color_map[t_retrain] = PALETTE["retrain"]
            source.append(s); target.append(t_retrain); value.append(10)
            link_colors.append("rgba(168,85,247,0.35)")

    node_colors = [node_color_map.get(i, "rgba(100,116,139,0.8)") for i in range(len(labels))]

    return {
        "labels":      labels,
        "source":      source,
        "target":      target,
        "value":       value,
        "link_colors": link_colors,
        "node_colors": node_colors,
    }


def compare_solutions(res_base: dict, res_5pct: dict) -> pd.DataFrame:
    """Tạo bảng so sánh 2 nghiệm (baseline vs 5% cap)."""
    df_b = res_base["res_df"][["Ngành", "Icon", "x_AI (tỷ)", "x_H (tỷ)", "DisplacedJob", "NetJob"]].copy()
    df_c = res_5pct["res_df"][["x_AI (tỷ)", "x_H (tỷ)", "DisplacedJob", "NetJob"]].copy()
    df_b = df_b.rename(columns={
        "x_AI (tỷ)": "xAI_base", "x_H (tỷ)": "xH_base",
        "DisplacedJob": "Disp_base", "NetJob": "NJ_base",
    })
    df_c = df_c.rename(columns={
        "x_AI (tỷ)": "xAI_5pct", "x_H (tỷ)": "xH_5pct",
        "DisplacedJob": "Disp_5pct", "NetJob": "NJ_5pct",
    })
    merged = pd.concat([df_b, df_c], axis=1)
    merged["ΔNetJob"] = merged["NJ_5pct"] - merged["NJ_base"]
    return merged