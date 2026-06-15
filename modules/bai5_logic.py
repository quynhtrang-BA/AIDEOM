# -*- coding: utf-8 -*-
"""
modules/bai5_logic.py
Bài 5 — Quy hoạch nguyên hỗn hợp (MIP) lựa chọn 15 dự án chuyển đổi số
Solver: CBC (PuLP)
"""

import pulp
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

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
    "grid.linestyle": "--",
    "grid.alpha": 0.4,
})

CHART_COLORS = [
    "#3b82f6", "#22c55e", "#f97316", "#a855f7",
    "#ec4899", "#14b8a6", "#eab308", "#ef4444",
]

# ── Dữ liệu đầu vào ──────────────────────────────────────────────────────────
MA_DA = ["P1","P2","P3","P4","P5","P6","P7","P8",
         "P9","P10","P11","P12","P13","P14","P15"]

TEN_DA = [
    "TTDL QG Hòa Lạc", "TTDL QG phía Nam", "5G toàn quốc",
    "VNeID 2.0", "Cổng DVC QG v3", "Y tế số QG",
    "Giáo dục số K-12", "TT AI QG", "Sandbox fintech",
    "Logistics thông minh", "Nông nghiệp số ĐBSCL",
    "Đào tạo 50k kỹ sư AI/bán dẫn", "Khu CN bán dẫn",
    "An ninh mạng QG", "Open Data",
]

CHI_PHI    = [12000,11500,18000,4500,3200,5800,6500,15000,
              2500,7200,4800,8500,20000,3800,1500]
NPV        = [21500,20800,32500,9200,6800,11400,12200,28500,
              5800,13800,8500,16200,35000,7500,3800]
CHI_PHI_12 = [8500,7500,12000,3500,2500,4000,4500,9000,
              1800,5000,3500,5500,13000,2800,1200]
XAC_SUAT_P = [0.85,0.85,0.85,0.75,0.75,0.80,0.80,0.65,
              0.80,0.80,0.80,0.80,0.65,0.80,0.80]

NHOM_DA = [
    "Hạ tầng","Hạ tầng","Hạ tầng",
    "Chính phủ số","Chính phủ số",
    "Y tế & GD","Y tế & GD",
    "AI & Bán dẫn","Kinh tế số","Kinh tế số","Kinh tế số",
    "AI & Bán dẫn","AI & Bán dẫn",
    "An ninh","Dữ liệu mở",
]

N    = len(MA_DA)
ENPV = [XAC_SUAT_P[i] * NPV[i] for i in range(N)]


# ── Hàm xây dựng mô hình MIP ─────────────────────────────────────────────────
def _tao_mo_hinh(ngan_sach: int, ten: str = "MIP",
                 force_p1p2: bool = False, dung_enpv: bool = False):
    mdl = pulp.LpProblem(name=ten, sense=pulp.LpMaximize)
    y   = {i: pulp.LpVariable(name=f"y_{i}", cat="Binary") for i in range(N)}

    obj = ENPV if dung_enpv else NPV
    mdl += pulp.lpSum(obj[i] * y[i] for i in range(N))

    mdl += pulp.lpSum(CHI_PHI[i]    * y[i] for i in range(N)) <= ngan_sach,  "C1"
    mdl += pulp.lpSum(CHI_PHI_12[i] * y[i] for i in range(N)) <= 40000,      "C2"

    if force_p1p2:
        mdl += y[0] == 1, "C3a_P1"
        mdl += y[1] == 1, "C3b_P2"
    else:
        mdl += y[0] + y[1] <= 1, "C3_TTDL"

    mdl += y[7]  <= y[11], "C4_P8_P12"
    mdl += y[12] <= y[11], "C5_P13_P12"
    mdl += y[3]  + y[4] >= 1, "C6a"
    mdl += y[13] == 1,        "C6b_P14"
    mdl += pulp.lpSum(y[i] for i in range(N)) >= 7,  "C7_min"
    mdl += pulp.lpSum(y[i] for i in range(N)) <= 11, "C7_max"

    return mdl, y


def _giai(mdl, y):
    mdl.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[mdl.status]
    if mdl.status != 1:
        return status, [], 0, 0, 0
    chon     = [i for i in range(N) if pulp.value(y[i]) > 0.5]
    tong_cp  = sum(CHI_PHI[i]    for i in chon)
    tong_npv = sum(NPV[i]        for i in chon)
    tong_enpv = sum(ENPV[i]      for i in chon)
    return status, chon, tong_cp, tong_npv, tong_enpv


def _make_df(chon: list, include_enpv: bool = False) -> pd.DataFrame:
    rows = []
    for i in chon:
        r = {
            "Mã DA": MA_DA[i],
            "Tên dự án": TEN_DA[i],
            "Nhóm": NHOM_DA[i],
            "Chi phí (tỷ)": CHI_PHI[i],
            "NPV (tỷ)": NPV[i],
            "CP 1-2 (tỷ)": CHI_PHI_12[i],
        }
        if include_enpv:
            r["Xác suất p"] = XAC_SUAT_P[i]
            r["E[NPV] (tỷ)"] = round(ENPV[i], 1)
        rows.append(r)
    return pd.DataFrame(rows)


# ── API công khai ─────────────────────────────────────────────────────────────
def get_results() -> dict:
    # 5.4.1 — Mô hình gốc 80k
    mdl1, y1 = _tao_mo_hinh(80000, "MIP_80k")
    st1, chon1, cp1, npv1, enpv1 = _giai(mdl1, y1)

    # 5.4.2 — Nới ngân sách 100k
    mdl2, y2 = _tao_mo_hinh(100000, "MIP_100k")
    st2, chon2, cp2, npv2, enpv2 = _giai(mdl2, y2)

    # 5.4.3 — Redundancy: bắt buộc P1 & P2
    mdl3, y3 = _tao_mo_hinh(80000, "MIP_Redundancy", force_p1p2=True)
    st3, chon3, cp3, npv3, enpv3 = _giai(mdl3, y3)

    # 5.4.4 — Tối đa E[Z]
    mdl4, y4 = _tao_mo_hinh(80000, "MIP_ENPV", dung_enpv=True)
    st4, chon4, cp4, npv4, enpv4 = _giai(mdl4, y4)

    tong_cp12_1 = sum(CHI_PHI_12[i] for i in chon1)
    tong_cp12_2 = sum(CHI_PHI_12[i] for i in chon2)

    return dict(
        # kết quả mô hình
        st1=st1, chon1=chon1, cp1=cp1, npv1=npv1, enpv1=enpv1, tong_cp12_1=tong_cp12_1,
        st2=st2, chon2=chon2, cp2=cp2, npv2=npv2, enpv2=enpv2,
        tong_cp12_2=sum(CHI_PHI_12[i] for i in chon2),
        st3=st3, chon3=chon3, cp3=cp3, npv3=npv3,
        st4=st4, chon4=chon4, cp4=cp4, npv4=npv4, enpv4=enpv4,
        # DataFrames
        df1=_make_df(chon1),
        df2=_make_df(chon2),
        df3=_make_df(chon3) if chon3 else pd.DataFrame(),
        df4=_make_df(chon4, include_enpv=True),
        # Data tổng quan
        df_data=pd.DataFrame({
            "Mã DA": MA_DA, "Tên dự án": TEN_DA, "Nhóm": NHOM_DA,
            "Chi phí (tỷ)": CHI_PHI, "NPV (tỷ)": NPV,
            "CP 1-2 (tỷ)": CHI_PHI_12, "Xác suất p": XAC_SUAT_P,
            "E[NPV] (tỷ)": [round(e, 1) for e in ENPV],
        }),
    )


# ── Biểu đồ ──────────────────────────────────────────────────────────────────
def fig_so_sanh_scenarios(res: dict):
    """Bar chart so sánh Z* 4 kịch bản."""
    labels = ["5.4.1\n80k – NPV", "5.4.2\n100k – NPV",
              "5.4.3\nRedundancy", "5.4.4\n80k – E[Z]"]
    npvs   = [res["npv1"], res["npv2"],
              res["npv3"] if res["chon3"] else 0,
              res["npv4"]]
    enpvs  = [res["enpv1"], res["enpv2"],
              sum(ENPV[i] for i in res["chon3"]) if res["chon3"] else 0,
              res["enpv4"]]
    colors = [CHART_COLORS[0], CHART_COLORS[1], CHART_COLORS[7], CHART_COLORS[2]]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w/2, npvs,  w, label="NPV danh nghĩa", color=colors, alpha=0.85)
    b2 = ax.bar(x + w/2, enpvs, w, label="E[NPV] (điều chỉnh rủi ro)",
                color=colors, alpha=0.45, hatch="//")

    for bar in list(b1) + list(b2):
        v = bar.get_height()
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, v + 200,
                    f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5, color="#f1f5f9")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Tỷ VND", fontsize=10)
    ax.set_title("So sánh Z* & E[Z*] qua 4 kịch bản", fontsize=12, fontweight="bold", pad=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(max(npvs), max(enpvs)) * 1.18)
    plt.tight_layout()
    return fig


def fig_danh_muc(chon: list, tieu_de: str = "Danh mục dự án được chọn"):
    """Bubble chart NPV vs Chi phí, kích thước = xác suất."""
    fig, ax = plt.subplots(figsize=(9, 5))
    nhom_colors = {
        "Hạ tầng": CHART_COLORS[0], "Chính phủ số": CHART_COLORS[1],
        "Y tế & GD": CHART_COLORS[2], "AI & Bán dẫn": CHART_COLORS[3],
        "Kinh tế số": CHART_COLORS[4], "An ninh": CHART_COLORS[7],
        "Dữ liệu mở": CHART_COLORS[6],
    }
    plotted_nhom = set()
    for i in chon:
        nhom = NHOM_DA[i]
        c    = nhom_colors.get(nhom, CHART_COLORS[5])
        size = XAC_SUAT_P[i] * 600
        lbl  = nhom if nhom not in plotted_nhom else "_nolegend_"
        ax.scatter(CHI_PHI[i], NPV[i], s=size, color=c, alpha=0.82,
                   edgecolors="white", linewidth=0.8, label=lbl)
        ax.annotate(MA_DA[i], (CHI_PHI[i], NPV[i]),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color="#f1f5f9")
        plotted_nhom.add(nhom)

    ax.set_xlabel("Chi phí (tỷ VND)", fontsize=10)
    ax.set_ylabel("NPV (tỷ VND)", fontsize=10)
    ax.set_title(tieu_de, fontsize=11, fontweight="bold", pad=10)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.3)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_npv_waterfall(chon: list, tieu_de: str = "Cấu trúc NPV danh mục"):
    """Horizontal bar sắp xếp theo NPV giảm dần."""
    idx_sort = sorted(chon, key=lambda i: NPV[i], reverse=True)
    labels   = [MA_DA[i] for i in idx_sort]
    vals     = [NPV[i]   for i in idx_sort]
    colors   = [CHART_COLORS[j % len(CHART_COLORS)] for j in range(len(idx_sort))]

    fig, ax = plt.subplots(figsize=(8, max(4, len(chon) * 0.45)))
    bars = ax.barh(labels, vals, color=colors, edgecolor="#334155", linewidth=0.6)
    for bar, v in zip(bars, vals):
        ax.text(v + 200, bar.get_y() + bar.get_height()/2,
                f"{v:,.0f}", va="center", fontsize=8, color="#f1f5f9")
    ax.set_xlabel("NPV (tỷ VND)", fontsize=10)
    ax.set_title(tieu_de, fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_nhom_pie(chon: list, tieu_de: str = "Phân bổ chi phí theo nhóm"):
    """Pie chart tỷ trọng chi phí theo nhóm dự án."""
    from collections import defaultdict
    nhom_cp = defaultdict(float)
    for i in chon:
        nhom_cp[NHOM_DA[i]] += CHI_PHI[i]
    labels = list(nhom_cp.keys())
    vals   = list(nhom_cp.values())
    colors = CHART_COLORS[:len(labels)]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        vals, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=140,
        pctdistance=0.82,
        wedgeprops=dict(edgecolor="#0f172a", linewidth=1.2),
    )
    for t in texts:      t.set_color("#94a3b8"); t.set_fontsize(8)
    for t in autotexts:  t.set_color("#f1f5f9"); t.set_fontsize(8)
    ax.set_title(tieu_de, fontsize=11, fontweight="bold", pad=12)
    plt.tight_layout()
    return fig
