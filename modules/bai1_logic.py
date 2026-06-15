# -*- coding: utf-8 -*-
"""
modules/bai1_logic.py
BÀI 1 — Hàm sản xuất Cobb-Douglas mở rộng (5 yếu tố)
Logic tính toán thuần túy, không phụ thuộc Streamlit.
"""

import numpy as np
import pandas as pd
import io

# =============================================================================
# THAM SỐ HÀM SẢN XUẤT (hardcode theo đề bài)
# =============================================================================
ALPHA = 0.33   # Vốn vật chất K
BETA  = 0.42   # Lao động L
GAMMA = 0.10   # Kinh tế số D
DELTA = 0.08   # Năng lực AI
THETA = 0.07   # Vốn nhân lực H

# =============================================================================
# DỮ LIỆU DỰ PHÒNG (fallback khi không upload CSV)
# =============================================================================
FALLBACK = {
    "Year": [2020, 2021, 2022, 2023, 2024, 2025],
    "Y":    [8044.4,  8487.5,  9513.3,  10221.8, 11511.9, 12847.6],
    "K":    [16500.0, 17800.0, 19600.0, 21300.0, 23500.0, 25900.0],
    "L":    [53.6,    50.5,    51.7,    52.4,    52.9,    53.4   ],
    "D":    [12.0,    12.7,    14.3,    16.5,    18.3,    19.5   ],
    "AI":   [55.6,    60.2,    65.4,    67.0,    73.8,    80.1   ],
    "H":    [24.1,    26.1,    26.2,    27.0,    28.4,    29.2   ],
}

# Ánh xạ tên cột CSV → tên biến nội bộ
CSV_COL_MAP = {
    "year": "Year", "nam": "Year",
    "GDP_trillion_VND": "Y", "gdp": "Y", "GDP": "Y",
    "capital": "K", "von_tich_luy": "K",
    "labor": "L", "lao_dong": "L",
    "digital_economy_share_GDP_pct": "D", "digital": "D", "kinh_te_so": "D",
    "ai_capacity": "AI", "nang_luc_ai": "AI",
    "human_capital": "H", "von_nhan_luc": "H", "training_rate_pct": "H",
}


# =============================================================================
# HÀM ĐỌC DỮ LIỆU
# =============================================================================
def load_data(uploaded_file=None) -> tuple[pd.DataFrame, list[str]]:
    """
    Đọc dữ liệu từ file CSV upload (Streamlit UploadedFile) hoặc dùng fallback.
    Trả về: (DataFrame, danh sách log messages)
    """
    logs = []
    df = pd.DataFrame()

    if uploaded_file is not None:
        try:
            content = uploaded_file.read()
            raw = pd.read_csv(io.BytesIO(content))
            logs.append(f"✅ Đọc file '{uploaded_file.name}' thành công — {len(raw)} dòng")
            logs.append(f"📋 Cột gốc: {list(raw.columns)}")

            # Đổi tên cột theo bảng ánh xạ
            raw.rename(columns={c: CSV_COL_MAP[c]
                                 for c in raw.columns if c in CSV_COL_MAP},
                       inplace=True)

            # Year
            if "Year" in raw.columns:
                df["Year"] = raw["Year"].astype(int)
            else:
                df["Year"] = FALLBACK["Year"]
                logs.append("⚠️ Không tìm thấy cột Year → dùng fallback")

            # Từng biến
            for var in ["Y", "K", "L", "D", "AI", "H"]:
                if var in raw.columns:
                    df[var] = pd.to_numeric(raw[var], errors="coerce").values
                    logs.append(f"📥 {var}: lấy từ file CSV")
                else:
                    df[var] = FALLBACK[var]
                    logs.append(f"🔄 {var}: không có trong file → dùng fallback")

        except Exception as e:
            logs.append(f"❌ Lỗi đọc file: {e} → dùng toàn bộ fallback")
            df = pd.DataFrame(FALLBACK)
    else:
        logs.append("ℹ️ Không có file upload → dùng dữ liệu fallback mặc định")
        df = pd.DataFrame(FALLBACK)

    df = df.sort_values("Year").reset_index(drop=True)
    return df, logs


# =============================================================================
# CÂU 1.4.1 — TÍNH TFP (Aₜ)
# =============================================================================
def calc_tfp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính Năng suất Nhân tố Tổng hợp:
    Aₜ = Yₜ / (Kₜ^α · Lₜ^β · Dₜ^γ · AIₜ^δ · Hₜ^θ)
    """
    df = df.copy()
    df["input_composite"] = (
        df["K"]  ** ALPHA *
        df["L"]  ** BETA  *
        df["D"]  ** GAMMA *
        df["AI"] ** DELTA *
        df["H"]  ** THETA
    )
    df["A_t"] = df["Y"] / df["input_composite"]
    return df


# =============================================================================
# CÂU 1.4.2 — DỰ BÁO GDP & MAPE
# =============================================================================
def calc_forecast(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """
    Dự báo GDP với A_mean cố định, tính MAPE.
    Trả về: (df có thêm cột Y_forecast & APE, A_mean, MAPE)
    """
    df = df.copy()
    A_mean = df["A_t"].mean()
    df["Y_forecast"] = A_mean * df["input_composite"]
    df["APE"] = np.abs((df["Y"] - df["Y_forecast"]) / df["Y"]) * 100
    MAPE = df["APE"].mean()
    return df, A_mean, MAPE


# =============================================================================
# CÂU 1.4.3 — PHÂN RÃ TĂNG TRƯỞNG (Growth Accounting)
# =============================================================================
def calc_growth_decomp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phân rã đóng góp tăng trưởng GDP theo phương trình sai phân log:
    Δln Y = α·ΔlnK + β·ΔlnL + γ·ΔlnD + δ·ΔlnAI + θ·ΔlnH + ΔlnA
    Trả về DataFrame đóng góp (%) từng yếu tố từng năm.
    """
    df = df.copy()
    df_log = pd.DataFrame({"Year": df["Year"]})

    # Log-difference
    for var in ["Y", "K", "L", "D", "AI", "H", "A_t"]:
        df_log[f"dln_{var}"] = np.log(df[var]).diff() * 100  # đơn vị %

    # Đóng góp từng yếu tố
    df_log["contrib_K"]  = ALPHA * df_log["dln_K"]
    df_log["contrib_L"]  = BETA  * df_log["dln_L"]
    df_log["contrib_D"]  = GAMMA * df_log["dln_D"]
    df_log["contrib_AI"] = DELTA * df_log["dln_AI"]
    df_log["contrib_H"]  = THETA * df_log["dln_H"]
    df_log["contrib_TFP"]= df_log["dln_A_t"]

    # Kiểm tra: tổng đóng góp ≈ Δln Y
    df_log["total_contrib"] = (
        df_log["contrib_K"] + df_log["contrib_L"] + df_log["contrib_D"] +
        df_log["contrib_AI"] + df_log["contrib_H"] + df_log["contrib_TFP"]
    )

    return df_log.dropna()


def get_avg_growth_decomp(df_decomp: pd.DataFrame) -> dict:
    """Tính đóng góp trung bình giai đoạn."""
    cols = ["contrib_TFP", "contrib_K", "contrib_L",
            "contrib_D", "contrib_AI", "contrib_H"]
    labels = ["TFP (A)", "Vốn (K)", "Lao động (L)",
              "Số hóa (D)", "AI", "Nhân lực số (H)"]
    values = [df_decomp[c].mean() for c in cols]
    total = sum(values)
    return {
        "labels": labels,
        "values": values,
        "pct": [v / total * 100 if total != 0 else 0 for v in values],
        "total": total,
    }


# =============================================================================
# CÂU 1.4.4 — DỰ BÁO 3 KỊCH BẢN 2030
# =============================================================================
SCENARIOS_2030 = {
    "Cơ sở":    {"g_K": 0.10, "g_L": 0.01, "g_D": 0.12, "g_AI": 0.10, "g_H": 0.05, "g_A": 0.02},
    "Tích cực": {"g_K": 0.13, "g_L": 0.015,"g_D": 0.18, "g_AI": 0.15, "g_H": 0.07, "g_A": 0.03},
    "Tiêu cực": {"g_K": 0.07, "g_L": 0.005,"g_D": 0.08, "g_AI": 0.06, "g_H": 0.03, "g_A": 0.01},
}

def forecast_2030(df: pd.DataFrame, A_mean: float) -> pd.DataFrame:
    """
    Chiếu GDP đến 2030 theo 3 kịch bản tăng trưởng.
    Xuất phát từ giá trị năm 2025 (dòng cuối của df).
    """
    base = df.iloc[-1].copy()  # 2025
    results = []

    for scenario, rates in SCENARIOS_2030.items():
        row = {"Kịch bản": scenario}
        K  = base["K"]
        L  = base["L"]
        D  = base["D"]
        AI = base["AI"]
        H  = base["H"]

        for yr in range(2026, 2031):
            K  *= (1 + rates["g_K"])
            L  *= (1 + rates["g_L"])
            D  *= (1 + rates["g_D"])
            AI *= (1 + rates["g_AI"])
            H  *= (1 + rates["g_H"])
            A  = A_mean * (1 + rates["g_A"]) ** (yr - 2025)
            Y  = A * (K**ALPHA) * (L**BETA) * (D**GAMMA) * (AI**DELTA) * (H**THETA)
            row[str(yr)] = round(Y, 1)

        # Tăng trưởng bình quân 2025-2030
        Y_2025 = base["Y"]
        Y_2030 = row["2030"]
        row["CAGR (%)"] = round(((Y_2030 / Y_2025) ** (1/5) - 1) * 100, 2)
        results.append(row)

    return pd.DataFrame(results)


# =============================================================================
# HÀM TIỆN ÍCH: chạy toàn bộ bài 1 một lần
# =============================================================================
def run_all(uploaded_file=None) -> dict:
    """
    Chạy toàn bộ bài 1, trả về dict chứa mọi kết quả.
    uploaded_file: Streamlit UploadedFile hoặc None (dùng fallback)
    """
    df_raw, logs = load_data(uploaded_file)
    df = calc_tfp(df_raw)
    df, A_mean, MAPE = calc_forecast(df)
    df_decomp = calc_growth_decomp(df)
    avg_decomp = get_avg_growth_decomp(df_decomp)
    df_2030 = forecast_2030(df, A_mean)

    # GDP 2030 kịch bản cơ sở
    Y_2030_base = df_2030.loc[df_2030["Kịch bản"] == "Cơ sở", "2030"].values[0]

    return {
        "df": df,                    # DataFrame chính (2020-2025) kèm A_t, Y_forecast, APE
        "df_decomp": df_decomp,      # Phân rã tăng trưởng
        "avg_decomp": avg_decomp,    # Đóng góp trung bình
        "df_2030": df_2030,          # Dự báo 3 kịch bản đến 2030
        "A_mean": A_mean,
        "MAPE": MAPE,
        "Y_2030_base": Y_2030_base,
        "logs": logs,
        "params": {
            "alpha": ALPHA, "beta": BETA, "gamma": GAMMA,
            "delta": DELTA, "theta": THETA,
        }
    }
