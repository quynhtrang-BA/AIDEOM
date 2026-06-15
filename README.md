# 🇻🇳 AIDEOM-VN Dashboard

**AI-driven Decision-making for Economic Optimization Model — Việt Nam**

Hệ thống dashboard tích hợp 12 module tối ưu hóa kinh tế, phục vụ hoạch định chính sách phát triển Việt Nam 2026–2035.

---

## Cài đặt & Chạy

### 1. Cài thư viện Python

```bash
pip install -r requirements.txt
```

### 2. Cài GLPK (cho Bài 10 — Stochastic SP)

```bash
# Ubuntu/Debian
sudo apt-get install glpk-utils

# macOS
brew install glpk

# Windows
# Tải từ: http://winglpk.sourceforge.net/
```

### 3. Chạy dashboard

```bash
streamlit run app.py
```

Truy cập: **http://localhost:8501**

---

## Cấu trúc dự án

```
aideom_vn/
├── app.py                        # Trang chủ
├── requirements.txt
├── README.md
├── pages/                        # 12 trang bài
│   ├── 01_Bài_1_Cobb_Douglas.py
│   ├── 02_Bài_2_LP_Ngân_Sách.py
│   ├── 03_Bài_3_Priority_10_Ngành.py
│   ├── 04_Bài_4_LP_Ngành_Vùng.py
│   ├── 05_Bài_5_MIP_15_Dự_Án.py
│   ├── 06_Bài_6_TOPSIS_6_Vùng.py
│   ├── 07_Bài_7_NSGA_II_Pareto.py
│   ├── 08_Bài_8_Động_2026_2035.py
│   ├── 09_Bài_9_Lao_Động_AI.py
│   ├── 10_Bài_10_Stochastic_SP.py
│   ├── 11_Bài_11_Q_Learning_RL.py
│   └── 12_Bài_12_AIDEOM_Tích_Hợp.py
├── modules/                      # Logic tính toán
│   ├── __init__.py
│   ├── utils.py                  # CSS, header, sidebar dùng chung
│   ├── bai1_logic.py             # TODO: Cobb-Douglas
│   ├── bai2_logic.py             # TODO: LP Ngân sách
│   ├── bai3_logic.py             # TODO: Priority Index
│   ├── bai4_logic.py             # TODO: LP Ngành-Vùng
│   ├── bai5_logic.py             # TODO: MIP
│   ├── bai6_logic.py             # TODO: TOPSIS
│   ├── bai7_logic.py             # TODO: NSGA-II
│   ├── bai8_logic.py             # TODO: Dynamic SLSQP
│   ├── bai9_logic.py             # TODO: Labor-AI
│   ├── bai10_logic.py            # TODO: Stochastic SP
│   ├── bai11_logic.py            # TODO: Q-Learning RL
│   └── bai12_logic.py            # TODO: 5 Kịch bản tích hợp
└── data/
    └── vietnam_macro_2020_2025.csv
```

---

## Trạng thái phát triển

| Bài | Module | Skeleton | Logic | UI hoàn chỉnh |
|-----|--------|----------|-------|---------------|
| 1 | Cobb-Douglas | ✅ | ⏳ | ⏳ |
| 2 | LP Ngân sách | ✅ | ⏳ | ⏳ |
| 3 | Priority Index | ✅ | ⏳ | ⏳ |
| 4 | LP Ngành-Vùng | ✅ | ⏳ | ⏳ |
| 5 | MIP 15 dự án | ✅ | ⏳ | ⏳ |
| 6 | TOPSIS | ✅ | ⏳ | ⏳ |
| 7 | NSGA-II | ✅ | ⏳ | ⏳ |
| 8 | Dynamic SLSQP | ✅ | ⏳ | ⏳ |
| 9 | Labor-AI | ✅ | ⏳ | ⏳ |
| 10 | Stochastic SP | ✅ | ⏳ | ⏳ |
| 11 | Q-Learning RL | ✅ | ⏳ | ⏳ |
| 12 | AIDEOM tích hợp | ✅ | ⏳ | ⏳ |
