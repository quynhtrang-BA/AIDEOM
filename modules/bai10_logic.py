# -*- coding: utf-8 -*-
"""
modules/bai10_logic.py
Bài 10 — Quy hoạch Ngẫu nhiên Hai Giai đoạn (Two-Stage Stochastic Programming)
Pyomo + GLPK: SP, EV, VSS, EVPI, Minimax Regret
"""

import pyomo.environ as pyo
from dataclasses import dataclass, field
from typing import Dict, List

# ── Hằng số bài toán ──────────────────────────────────────────────────────────
ITEMS      = ['I', 'D', 'AI', 'H']
SCENARIOS  = ['s1', 's2', 's3', 's4']

ITEM_NAMES = {
    'I':  'Hạ tầng số',
    'D':  'Chuyển đổi số',
    'AI': 'Năng lực AI',
    'H':  'Nhân lực số',
}
SCEN_NAMES = {
    's1': 'Lạc quan',
    's2': 'Cơ sở',
    's3': 'Bi quan',
    's4': 'Khủng hoảng',
}

PROB = {'s1': 0.30, 's2': 0.45, 's3': 0.20, 's4': 0.05}

BETA = {'I': 1.00, 'D': 1.10, 'AI': 1.25, 'H': 0.95}

BETA_S = {
    ('s1', 'I'): 1.25, ('s1', 'D'): 1.35, ('s1', 'AI'): 1.55, ('s1', 'H'): 1.05,
    ('s2', 'I'): 1.00, ('s2', 'D'): 1.10, ('s2', 'AI'): 1.25, ('s2', 'H'): 0.95,
    ('s3', 'I'): 0.75, ('s3', 'D'): 0.85, ('s3', 'AI'): 0.90, ('s3', 'H'): 1.00,
    ('s4', 'I'): 0.40, ('s4', 'D'): 0.50, ('s4', 'AI'): 0.55, ('s4', 'H'): 1.10,
}

BUDGET1   = 65_000   # tỷ VND — giai đoạn 1
BUDGET2   = 15_000   # tỷ VND — giai đoạn 2 (recourse)
AI_H_LINK = 0.5      # ràng buộc liên kết AI ≤ 50% × x_H

# Sàn tối thiểu mỗi hạng mục (QĐ 749, 411)
LB = {
    'I':  0.15 * BUDGET1,   # 9.750 tỷ
    'D':  0.12 * BUDGET1,   # 7.800 tỷ
    'AI': 0.12 * BUDGET1,   # 7.800 tỷ
    'H':  0.24 * BUDGET1,   # 15.600 tỷ
}


# ── Kết quả trả về ────────────────────────────────────────────────────────────
@dataclass
class SPResult:
    """Kết quả mô hình SP đầy đủ."""
    x: Dict[str, float] = field(default_factory=dict)   # first-stage
    y: Dict[tuple, float] = field(default_factory=dict) # second-stage [s, j]
    z: float = 0.0

@dataclass
class ComparisonResult:
    """So sánh EV vs SP vs PI."""
    x_ev:     Dict[str, float] = field(default_factory=dict)
    x_sp:     Dict[str, float] = field(default_factory=dict)
    x_rob:    Dict[str, float] = field(default_factory=dict)
    z_ev:     float = 0.0
    z_sp:     float = 0.0
    z_pi:     float = 0.0
    vss:      float = 0.0
    evpi:     float = 0.0
    r_star:   float = 0.0
    z_rob:    float = 0.0
    z_pi_per: Dict[str, float] = field(default_factory=dict)
    regrets:  Dict[str, Dict[str, float]] = field(default_factory=dict)


# ── Solver helper ─────────────────────────────────────────────────────────────
def _solve(model: pyo.ConcreteModel) -> float:
    solver = pyo.SolverFactory(
    'glpk',
    executable='/usr/bin/glpsol'
)
    result = solver.solve(model, tee=False)
    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"Solver không tìm được nghiệm tối ưu: "
                           f"{result.solver.termination_condition}")
    return pyo.value(model.obj)


# ── Mô hình SP đầy đủ ─────────────────────────────────────────────────────────
def run_sp() -> SPResult:
    """Giải mô hình Two-Stage Stochastic Program đầy đủ."""
    m = pyo.ConcreteModel()
    m.J = pyo.Set(initialize=ITEMS)
    m.S = pyo.Set(initialize=SCENARIOS)

    m.x = pyo.Var(m.J, within=pyo.NonNegativeReals)
    m.y = pyo.Var(m.S, m.J, within=pyo.NonNegativeReals)

    # GĐ1
    m.budget1    = pyo.Constraint(expr=sum(m.x[j] for j in ITEMS) <= BUDGET1)
    m.lower_bound= pyo.Constraint(ITEMS, rule=lambda m, j: m.x[j] >= LB[j])
    m.tech_floor = pyo.Constraint(expr=m.x['AI'] + m.x['D'] >= 0.35 * BUDGET1)

    # GĐ2
    m.budget2  = pyo.Constraint(SCENARIOS, rule=lambda m, s: sum(m.y[s, j] for j in ITEMS) <= BUDGET2)
    m.h_floor2 = pyo.Constraint(SCENARIOS, rule=lambda m, s: m.y[s, 'H'] >= 0.10 * BUDGET2)
    m.ai_link  = pyo.Constraint(SCENARIOS, rule=lambda m, s: m.y[s, 'AI'] <= AI_H_LINK * m.x['H'])

    m.obj = pyo.Objective(
        rule=lambda m: (
            sum(BETA[j] * m.x[j] for j in ITEMS) +
            sum(PROB[s] * sum(BETA_S[s, j] * m.y[s, j] for j in ITEMS) for s in SCENARIOS)
        ),
        sense=pyo.maximize,
    )

    z = _solve(m)
    x = {j: pyo.value(m.x[j]) for j in ITEMS}
    y = {(s, j): pyo.value(m.y[s, j]) for s in SCENARIOS for j in ITEMS}
    return SPResult(x=x, y=y, z=z)


# ── Mô hình EV (Expected Value) ───────────────────────────────────────────────
def _beta_ev() -> Dict[str, float]:
    """Hệ số β kỳ vọng (trung bình xác suất qua các kịch bản)."""
    return {j: sum(PROB[s] * BETA_S[s, j] for s in SCENARIOS) for j in ITEMS}


def run_ev() -> Dict[str, float]:
    """Giải mô hình EV (dùng β kỳ vọng thay cho kịch bản đầy đủ).
    Trả về x_EV (first-stage)."""
    bev = _beta_ev()
    m = pyo.ConcreteModel()
    m.J = pyo.Set(initialize=ITEMS)
    m.x = pyo.Var(m.J, within=pyo.NonNegativeReals)
    m.y = pyo.Var(m.J, within=pyo.NonNegativeReals)

    m.budget1    = pyo.Constraint(expr=sum(m.x[j] for j in ITEMS) <= BUDGET1)
    m.lb         = pyo.Constraint(ITEMS, rule=lambda m, j: m.x[j] >= LB[j])
    m.tech_floor = pyo.Constraint(expr=m.x['AI'] + m.x['D'] >= 0.35 * BUDGET1)
    m.budget2    = pyo.Constraint(expr=sum(m.y[j] for j in ITEMS) <= BUDGET2)
    m.h_floor2   = pyo.Constraint(expr=m.y['H'] >= 0.10 * BUDGET2)
    m.ai_link    = pyo.Constraint(expr=m.y['AI'] <= AI_H_LINK * m.x['H'])

    m.obj = pyo.Objective(
        expr=sum(BETA[j] * m.x[j] for j in ITEMS) + sum(bev[j] * m.y[j] for j in ITEMS),
        sense=pyo.maximize,
    )
    _solve(m)
    return {j: pyo.value(m.x[j]) for j in ITEMS}


def evaluate_x(x_fixed: Dict[str, float]) -> float:
    """Đánh giá giá trị kỳ vọng của một quyết định x_fixed qua recourse tối ưu."""
    stage1 = sum(BETA[j] * x_fixed[j] for j in ITEMS)
    stage2_exp = 0.0
    for s in SCENARIOS:
        m2 = pyo.ConcreteModel()
        m2.J      = pyo.Set(initialize=ITEMS)
        m2.y      = pyo.Var(m2.J, within=pyo.NonNegativeReals)
        m2.budget2  = pyo.Constraint(expr=sum(m2.y[j] for j in ITEMS) <= BUDGET2)
        m2.h_floor2 = pyo.Constraint(expr=m2.y['H'] >= 0.10 * BUDGET2)
        m2.ai_link  = pyo.Constraint(expr=m2.y['AI'] <= AI_H_LINK * x_fixed['H'])
        m2.obj = pyo.Objective(
            expr=sum(BETA_S[s, j] * m2.y[j] for j in ITEMS),
            sense=pyo.maximize,
        )
        _solve(m2)
        stage2_exp += PROB[s] * pyo.value(m2.obj)
    return stage1 + stage2_exp


# ── Perfect Information ────────────────────────────────────────────────────────
def solve_perfect_info(scenario: str):
    """Biết trước kịch bản → tối ưu hoá cả 2 giai đoạn.
    Trả về (z_pi, x_pi)."""
    m = pyo.ConcreteModel()
    m.J = pyo.Set(initialize=ITEMS)
    m.x = pyo.Var(m.J, within=pyo.NonNegativeReals)
    m.y = pyo.Var(m.J, within=pyo.NonNegativeReals)

    m.budget1    = pyo.Constraint(expr=sum(m.x[j] for j in ITEMS) <= BUDGET1)
    m.lb         = pyo.Constraint(ITEMS, rule=lambda m, j: m.x[j] >= LB[j])
    m.tech_floor = pyo.Constraint(expr=m.x['AI'] + m.x['D'] >= 0.35 * BUDGET1)
    m.budget2    = pyo.Constraint(expr=sum(m.y[j] for j in ITEMS) <= BUDGET2)
    m.h_floor2   = pyo.Constraint(expr=m.y['H'] >= 0.10 * BUDGET2)
    m.ai_link    = pyo.Constraint(expr=m.y['AI'] <= AI_H_LINK * m.x['H'])

    m.obj = pyo.Objective(
        expr=(sum(BETA[j] * m.x[j] for j in ITEMS) +
              sum(BETA_S[scenario, j] * m.y[j] for j in ITEMS)),
        sense=pyo.maximize,
    )
    z = _solve(m)
    return z, {j: pyo.value(m.x[j]) for j in ITEMS}


# ── Minimax Regret ─────────────────────────────────────────────────────────────
def compute_regret(x_fixed: Dict[str, float], scenario: str,
                   z_pi_per: Dict[str, float]) -> float:
    """Tính regret của x_fixed trong kịch bản scenario."""
    m2 = pyo.ConcreteModel()
    m2.J = pyo.Set(initialize=ITEMS)
    m2.y = pyo.Var(m2.J, within=pyo.NonNegativeReals)
    m2.budget2  = pyo.Constraint(expr=sum(m2.y[j] for j in ITEMS) <= BUDGET2)
    m2.h_floor2 = pyo.Constraint(expr=m2.y['H'] >= 0.10 * BUDGET2)
    m2.ai_link  = pyo.Constraint(expr=m2.y['AI'] <= AI_H_LINK * x_fixed['H'])
    m2.obj = pyo.Objective(
        expr=sum(BETA_S[scenario, j] * m2.y[j] for j in ITEMS),
        sense=pyo.maximize,
    )
    _solve(m2)
    z_actual = sum(BETA[j] * x_fixed[j] for j in ITEMS) + pyo.value(m2.obj)
    return z_pi_per[scenario] - z_actual


def run_minimax_regret(z_pi_per: Dict[str, float]) -> tuple:
    """Giải mô hình Minimax Regret.
    Trả về (R_star, x_rob)."""
    m = pyo.ConcreteModel()
    m.J = pyo.Set(initialize=ITEMS)
    m.S = pyo.Set(initialize=SCENARIOS)

    m.x = pyo.Var(m.J, within=pyo.NonNegativeReals)
    m.y = pyo.Var(m.S, m.J, within=pyo.NonNegativeReals)
    m.R = pyo.Var(within=pyo.NonNegativeReals)

    m.budget1    = pyo.Constraint(expr=sum(m.x[j] for j in ITEMS) <= BUDGET1)
    m.lb         = pyo.Constraint(ITEMS, rule=lambda m, j: m.x[j] >= LB[j])
    m.tech_floor = pyo.Constraint(expr=m.x['AI'] + m.x['D'] >= 0.35 * BUDGET1)
    m.budget2  = pyo.Constraint(SCENARIOS, rule=lambda m, s: sum(m.y[s, j] for j in ITEMS) <= BUDGET2)
    m.h_floor2 = pyo.Constraint(SCENARIOS, rule=lambda m, s: m.y[s, 'H'] >= 0.10 * BUDGET2)
    m.ai_link  = pyo.Constraint(SCENARIOS, rule=lambda m, s: m.y[s, 'AI'] <= AI_H_LINK * m.x['H'])

    def regret_rule(m, s):
        z_actual = (sum(BETA[j] * m.x[j] for j in ITEMS) +
                    sum(BETA_S[s, j] * m.y[s, j] for j in ITEMS))
        return m.R >= z_pi_per[s] - z_actual
    m.regret_con = pyo.Constraint(SCENARIOS, rule=regret_rule)
    m.obj = pyo.Objective(expr=m.R, sense=pyo.minimize)

    r_star = _solve(m)
    x_rob  = {j: pyo.value(m.x[j]) for j in ITEMS}
    return r_star, x_rob


# ── Entry point: chạy toàn bộ ─────────────────────────────────────────────────
def run_all() -> ComparisonResult:
    """Chạy toàn bộ: SP → EV → PI → Minimax Regret → trả về ComparisonResult."""
    res = ComparisonResult()

    # 1. SP
    sp = run_sp()
    res.x_sp = sp.x
    res.z_sp = sp.z

    # 2. EV
    x_ev = run_ev()
    res.x_ev = x_ev
    res.z_ev = evaluate_x(x_ev)

    # 3. Perfect Information
    z_pi_per: Dict[str, float] = {}
    for s in SCENARIOS:
        z_pi, _ = solve_perfect_info(s)
        z_pi_per[s] = z_pi
    res.z_pi_per = z_pi_per
    res.z_pi = sum(PROB[s] * z_pi_per[s] for s in SCENARIOS)

    # 4. VSS & EVPI
    res.vss  = res.z_sp - res.z_ev
    res.evpi = res.z_pi - res.z_sp

    # 5. Minimax Regret
    r_star, x_rob = run_minimax_regret(z_pi_per)
    res.r_star = r_star
    res.x_rob  = x_rob
    res.z_rob  = evaluate_x(x_rob)

    # 6. Regrets bảng so sánh
    regrets: Dict[str, Dict[str, float]] = {}
    for s in SCENARIOS:
        regrets[s] = {
            'EV':     compute_regret(x_ev,    s, z_pi_per),
            'SP':     compute_regret(sp.x,    s, z_pi_per),
            'Robust': compute_regret(x_rob,   s, z_pi_per),
        }
    res.regrets = regrets

    return res, sp
