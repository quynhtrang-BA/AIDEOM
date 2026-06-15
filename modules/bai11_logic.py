# -*- coding: utf-8 -*-
"""
modules/bai11_logic.py
Bài 11 — Q-Learning & DQN cho chính sách kinh tế thích nghi
MDP: VietnamEconomyEnv | 81 trạng thái | 5 hành động
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

import gymnasium as gym
from gymnasium import spaces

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
    "legend.facecolor": "#1e293b",
    "legend.edgecolor": "#334155",
    "legend.labelcolor": "#f1f5f9",
})

CHART_COLORS = [
    "#3b82f6", "#22c55e", "#f97316", "#a855f7",
    "#ec4899", "#14b8a6", "#eab308", "#ef4444",
]

# ── Hằng số môi trường ────────────────────────────────────────────────────────
ACTION_NAMES = {
    0: "a0: Truyền thống (K70%)",
    1: "a1: Cân bằng (K40%)",
    2: "a2: Số hóa nhanh (D45%)",
    3: "a3: AI dẫn dắt (AI45%)",
    4: "a4: Bao trùm (H40%)",
}
ACTION_SHORT = {
    0: "Truyền thống",
    1: "Cân bằng",
    2: "Số hóa nhanh",
    3: "AI dẫn dắt",
    4: "Bao trùm",
}
STATE_LABELS = ["GDP growth", "Digital index", "AI capacity", "Unemployment risk"]
LEVEL_LABELS = ["low", "medium", "high"]

ALLOCATION = {
    0: np.array([0.70, 0.10, 0.10, 0.10]),
    1: np.array([0.40, 0.25, 0.15, 0.20]),
    2: np.array([0.25, 0.45, 0.15, 0.15]),
    3: np.array([0.20, 0.20, 0.45, 0.15]),
    4: np.array([0.30, 0.20, 0.10, 0.40]),
}

SCENARIOS = {
    "🇻🇳 VN 2026 (thực tế)":       [1, 1, 0, 1],
    "📈 Tăng trưởng cao":           [2, 1, 1, 0],
    "⚠️ Khủng hoảng thất nghiệp":   [0, 0, 0, 2],
    "🤖 Chuyển đổi số mạnh":        [1, 2, 1, 1],
    "🌱 Bắt đầu từ đầu (low all)":  [0, 0, 0, 0],
}


# ══════════════════════════════════════════════════════════════════════════════
# MÔI TRƯỜNG MDP
# ══════════════════════════════════════════════════════════════════════════════
class VietnamEconomyEnv(gym.Env):
    """MDP mô phỏng nền kinh tế Việt Nam."""
    metadata = {"render_modes": []}

    def __init__(self, init_state=None):
        super().__init__()
        self.action_space      = spaces.Discrete(5)
        self.observation_space = spaces.MultiDiscrete([3, 3, 3, 3])
        self.allocation        = ALLOCATION
        self.w                 = np.array([0.40, 0.25, 0.20, 0.15])
        self.T                 = 10
        self.default_init_state = init_state if init_state else [1, 1, 0, 1]

    def reset(self, seed=None, options=None, init_state=None):
        super().reset(seed=seed)
        s0 = init_state if init_state is not None else self.default_init_state
        self.state   = np.array(s0, dtype=np.int32)
        self.t       = 0
        self.K       = 27500.0
        self.D       = 20.3
        self.AI      = 86.0
        self.H       = 30.0
        self.prev_Y  = self._cobb_douglas()
        return self.state.copy(), {}

    def _cobb_douglas(self):
        L = 54.0
        return (self.K**0.33 * L**0.42 * self.D**0.10 *
                self.AI**0.08 * self.H**0.07)

    def step(self, action):
        a      = self.allocation[int(action)]
        budget = 1000.0
        self.K  += a[0] * budget
        self.D  += a[1] * budget / 100.0
        self.AI += a[2] * budget / 20.0
        self.H  += a[3] * budget / 200.0

        Y          = self._cobb_douglas()
        delta_GDP  = (Y - self.prev_Y) / (self.prev_Y + 1e-9)
        self.prev_Y = Y

        delta_unemploy = max(0.0, 0.05 - a[3] * 0.30)
        cyber_risk     = a[1] * 0.40 + a[2] * 0.30
        emission       = a[0] * 0.50 + a[1] * 0.10

        reward = (self.w[0] * delta_GDP * 10.0
                  - self.w[1] * delta_unemploy
                  - self.w[2] * cyber_risk
                  - self.w[3] * emission)

        new_state = self.state.copy()
        if delta_GDP > 0.015:
            new_state[0] = min(2, self.state[0] + 1)
        elif delta_GDP < 0.005:
            new_state[0] = max(0, self.state[0] - 1)

        if a[1] >= 0.35:
            new_state[1] = min(2, self.state[1] + 1)
        elif a[1] < 0.15:
            new_state[1] = max(0, self.state[1] - 1)

        if a[2] >= 0.35:
            new_state[2] = min(2, self.state[2] + 1)
        elif a[2] < 0.15:
            new_state[2] = max(0, self.state[2] - 1)

        if a[3] >= 0.25:
            new_state[3] = max(0, self.state[3] - 1)
        elif a[3] < 0.15:
            new_state[3] = min(2, self.state[3] + 1)

        self.state  = new_state
        self.t     += 1
        return self.state.copy(), reward, self.t >= self.T, False, {}


# ── Wrapper MultiDiscrete → Box (cho DQN) ─────────────────────────────────
class FlatObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(
            low=0.0, high=2.0, shape=(4,), dtype=np.float32
        )
    def observation(self, obs):
        return obs.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Q-LEARNING
# ══════════════════════════════════════════════════════════════════════════════
def train_qlearning(n_episodes=10_000, alpha=0.1, gamma=0.95,
                    eps_start=1.0, eps_end=0.05, eps_decay_steps=5000,
                    seed=42, progress_cb=None):
    """
    Huấn luyện Q-learning tabular.
    progress_cb(pct, msg) để Streamlit cập nhật thanh tiến trình.
    Trả về (Q, rewards_per_episode, smoothed_rewards).
    """
    np.random.seed(seed)
    env = VietnamEconomyEnv()
    Q   = np.zeros((3, 3, 3, 3, 5))
    rewards_per_episode = []
    smoothed_rewards    = []
    window = 200

    for ep in range(n_episodes):
        s, _ = env.reset()
        ep_reward = 0.0
        epsilon   = max(eps_end,
                        eps_start - (eps_start - eps_end) * ep / eps_decay_steps)

        while True:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(Q[tuple(s)]))

            s2, r, done, _, _ = env.step(action)
            best_next = Q[tuple(s2)].max()
            Q[tuple(s) + (action,)] += alpha * (
                r + gamma * best_next - Q[tuple(s) + (action,)]
            )
            ep_reward += r
            s = s2
            if done:
                break

        rewards_per_episode.append(ep_reward)
        if ep >= window - 1:
            smoothed_rewards.append(
                np.mean(rewards_per_episode[ep - window + 1: ep + 1])
            )

        if progress_cb and (ep + 1) % 500 == 0:
            pct = (ep + 1) / n_episodes
            avg = np.mean(rewards_per_episode[max(0, ep-199): ep+1])
            progress_cb(pct, f"Episode {ep+1:,}/{n_episodes:,} | ε={epsilon:.3f} | Avg reward: {avg:.4f}")

    return Q, rewards_per_episode, smoothed_rewards


# ══════════════════════════════════════════════════════════════════════════════
# TRÍCH XUẤT CHÍNH SÁCH TỐI ƯU
# ══════════════════════════════════════════════════════════════════════════════
def extract_policy(Q):
    """Trích xuất π*(s) và trả về DataFrames + phân phối."""
    import pandas as pd
    from collections import Counter

    # Bảng các kịch bản quan tâm
    rows = []
    for name, state in SCENARIOS.items():
        s          = tuple(state)
        best_a     = int(np.argmax(Q[s]))
        best_q     = Q[s][best_a]
        q_all      = Q[s].tolist()
        state_str  = f"[{', '.join(LEVEL_LABELS[v] for v in state)}]"
        rows.append({
            "Kịch bản":        name,
            "Trạng thái":      state_str,
            "Hành động tối ưu": ACTION_NAMES[best_a],
            "Q-value":         round(best_q, 4),
            "Q a0": round(q_all[0], 3), "Q a1": round(q_all[1], 3),
            "Q a2": round(q_all[2], 3), "Q a3": round(q_all[3], 3),
            "Q a4": round(q_all[4], 3),
        })
    df_policy = pd.DataFrame(rows)

    # Phân phối trên 81 trạng thái
    all_best = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    all_best.append(int(np.argmax(Q[i, j, k, l])))
    dist   = Counter(all_best)
    df_dist = pd.DataFrame([
        {"Hành động": ACTION_NAMES[a], "Số trạng thái": dist.get(a, 0),
         "Tỷ lệ": f"{dist.get(a,0)/81:.1%}"}
        for a in range(5)
    ])

    return df_policy, df_dist


# ══════════════════════════════════════════════════════════════════════════════
# ĐÁNH GIÁ CHÍNH SÁCH
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_all_policies(Q, n_eval=500, seed=0):
    """Đánh giá Q-Learning π*, 3 rule-based, random. Trả về dict."""
    import pandas as pd
    np.random.seed(seed)
    env = VietnamEconomyEnv()

    def _run(policy_fn):
        rewards = []
        for ep in range(n_eval):
            s, _ = env.reset()
            ep_r  = 0.0
            while True:
                a = policy_fn(s)
                s, r, done, _, _ = env.step(a)
                ep_r += r
                if done:
                    break
            rewards.append(ep_r)
        return rewards

    policy_fns = {
        "Q-Learning π*":              lambda s: int(np.argmax(Q[tuple(s)])),
        "Rule-based a1 (Cân bằng)":   lambda s: 1,
        "Rule-based a3 (AI dẫn dắt)": lambda s: 3,
        "Random":                      lambda s: env.action_space.sample(),
    }
    results = {name: _run(fn) for name, fn in policy_fns.items()}

    # Summary DataFrame
    q_mean = np.mean(results["Q-Learning π*"])
    rows = []
    for name, r in results.items():
        m = np.mean(r)
        rows.append({
            "Chính sách": name,
            "Mean":  round(m, 4),
            "Std":   round(np.std(r), 4),
            "Min":   round(np.min(r), 4),
            "Max":   round(np.max(r), 4),
            "vs Random (%)": f"{(m - np.mean(results['Random']))/abs(np.mean(results['Random']))*100:+.1f}%",
        })
    df_summary = pd.DataFrame(rows)

    # Cumulative trace (1 episode)
    traces = {}
    for name, fn in policy_fns.items():
        cumulative = []
        total = 0.0
        s, _ = env.reset(seed=42)
        np.random.seed(42)
        for _ in range(env.T):
            action = fn(s)
            s, r, done, _, _ = env.step(action)
            total += r
            cumulative.append(total)
            if done:
                break
        traces[name] = cumulative

    return results, df_summary, traces


# ══════════════════════════════════════════════════════════════════════════════
# DQN
# ══════════════════════════════════════════════════════════════════════════════
def train_dqn(total_timesteps=80_000, progress_cb=None):
    """
    Huấn luyện DQN với stable-baselines3.
    Trả về (dqn_eval_rewards, dqn_ep_rewards, error_msg).
    error_msg = None nếu thành công.
    """
    try:
        from stable_baselines3 import DQN
        from stable_baselines3.common.callbacks import BaseCallback

        class _ProgressCallback(BaseCallback):
            def __init__(self, total, cb):
                super().__init__()
                self.total = total
                self.cb    = cb
                self.ep_rewards  = []
                self._cur        = 0.0

            def _on_step(self):
                self._cur += self.locals["rewards"][0]
                if self.locals["dones"][0]:
                    self.ep_rewards.append(self._cur)
                    self._cur = 0.0
                if self.cb and self.num_timesteps % 5000 == 0:
                    pct = self.num_timesteps / self.total
                    self.cb(pct, f"DQN step {self.num_timesteps:,}/{self.total:,}")
                return True

        wrapped = FlatObsWrapper(VietnamEconomyEnv())
        callback = _ProgressCallback(total_timesteps, progress_cb)

        model = DQN(
            "MlpPolicy", wrapped,
            learning_rate=1e-3, batch_size=32, buffer_size=10_000,
            target_update_interval=500, exploration_fraction=0.5,
            exploration_final_eps=0.05,
            policy_kwargs=dict(net_arch=[64, 64]),
            verbose=0,
        )
        model.learn(total_timesteps=total_timesteps, callback=callback,
                    progress_bar=False)

        # Đánh giá
        dqn_eval = []
        for _ in range(500):
            obs, _ = wrapped.reset()
            ep_r, done = 0.0, False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, done, _, _ = wrapped.step(int(action))
                ep_r += r
            dqn_eval.append(ep_r)

        return dqn_eval, callback.ep_rewards, None

    except ImportError as e:
        return None, None, f"ImportError: {e}. Chạy: pip install stable-baselines3 torch"
    except Exception as e:
        return None, None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
# HÀM VẼ BIỂU ĐỒ
# ══════════════════════════════════════════════════════════════════════════════
POLICY_COLORS = {
    "Q-Learning π*":              CHART_COLORS[0],
    "Rule-based a1 (Cân bằng)":   CHART_COLORS[2],
    "Rule-based a3 (AI dẫn dắt)": CHART_COLORS[3],
    "Random":                      CHART_COLORS[7],
    "DQN":                         CHART_COLORS[1],
}


def fig_learning_curve(rewards_per_episode, smoothed_rewards):
    """Learning curve Q-Learning."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(rewards_per_episode, alpha=0.12, color="#90CAF9",
            linewidth=0.5, label="Raw reward")
    sm_start = 199
    ax.plot(range(sm_start, sm_start + len(smoothed_rewards)),
            smoothed_rewards, color=CHART_COLORS[0], linewidth=2,
            label="Moving avg (200 ep)")
    final_avg = np.mean(rewards_per_episode[-1000:])
    ax.axhline(y=final_avg, color=CHART_COLORS[7], linestyle="--", linewidth=1.5,
               label=f"Final avg (1000 ep): {final_avg:.4f}")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Tổng phần thưởng / episode", fontsize=11)
    ax.set_title("Learning Curve — Q-Learning", fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=9)
    ax.set_xlim(0, len(rewards_per_episode))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_q_heatmap(Q):
    """Heatmap Q-value trung bình theo (hành động × 81 trạng thái)."""
    import matplotlib.colors as mcolors
    import seaborn as sns

    # Q-value trung bình mỗi action trên 81 trạng thái
    q_flat = Q.reshape(-1, 5)  # (81, 5)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    data = q_flat.T  # (5, 81)
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn",
                   vmin=data.min(), vmax=data.max())
    ax.set_yticks(range(5))
    ax.set_yticklabels([ACTION_SHORT[i] for i in range(5)], fontsize=9)
    ax.set_xlabel("Trạng thái (0–80, đã flatten)", fontsize=10)
    ax.set_title("Q-value map: Hành động × 81 Trạng thái", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Q-value", shrink=0.85)
    plt.tight_layout()
    return fig


def fig_action_dist(df_dist):
    """Bar chart phân phối hành động tối ưu trên 81 trạng thái."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    counts = df_dist["Số trạng thái"].tolist()
    labels = [ACTION_SHORT[i] for i in range(5)]
    bars = ax.bar(labels, counts, color=CHART_COLORS[:5],
                  edgecolor="#334155", linewidth=0.8)
    for bar, v in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(v), ha="center", va="bottom", fontsize=10,
                fontweight="bold", color="#f1f5f9")
    ax.set_ylabel("Số trạng thái", fontsize=10)
    ax.set_title("Phân phối π*(s) trên 81 trạng thái", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_compare_boxplot(eval_results):
    """Boxplot phân phối phần thưởng 4 chính sách."""
    labels = list(eval_results.keys())
    data   = [eval_results[k] for k in labels]
    colors = [POLICY_COLORS.get(k, CHART_COLORS[5]) for k in labels]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color="#f1f5f9", linewidth=2))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(labels)+1))
    ax.set_xticklabels([k.replace(" ", "\n") for k in labels], fontsize=8)
    ax.set_ylabel("Phần thưởng tích lũy / episode", fontsize=10)
    ax.set_title("Phân phối phần thưởng — 500 episodes đánh giá", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_compare_bar(df_summary):
    """Bar chart Mean ± Std."""
    labels = df_summary["Chính sách"].tolist()
    means  = df_summary["Mean"].tolist()
    stds   = df_summary["Std"].tolist()
    colors = [POLICY_COLORS.get(k, CHART_COLORS[5]) for k in labels]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(range(len(labels)), means, yerr=stds,
                  color=colors, alpha=0.85, capsize=6,
                  edgecolor="#334155", linewidth=0.8)
    offset = max(stds) * 0.08 if stds else 0
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, m + s + offset,
                f"{m:.4f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#f1f5f9")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([k.replace(" ", "\n") for k in labels], fontsize=8)
    ax.set_ylabel("Phần thưởng trung bình ± Std", fontsize=10)
    ax.set_title("Hiệu quả chính sách (Mean ± Std, 500 episodes)", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_cumulative_trace(traces):
    """Line chart tích lũy phần thưởng 10 năm."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, vals in traces.items():
        c = POLICY_COLORS.get(name, CHART_COLORS[5])
        ax.plot(range(1, len(vals)+1), vals, marker="o",
                label=name, color=c, linewidth=2, markersize=6)
    ax.set_xlabel("Năm (t)", fontsize=10)
    ax.set_ylabel("Phần thưởng tích lũy", fontsize=10)
    ax.set_title("Tích lũy phần thưởng 10 năm\n(Khởi đầu: VN 2026)", fontsize=11, fontweight="bold")
    ax.set_xticks(range(1, 11))
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def fig_dqn_vs_qlearning(dqn_ep_rewards, ql_rewards_per_episode,
                          dqn_eval, ql_eval):
    """2-panel: learning curves + boxplot DQN vs Q-Learning."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    window = 100

    def smooth(arr, w):
        return np.convolve(arr, np.ones(w)/w, mode="valid")

    # Learning curves
    ql_s = smooth(ql_rewards_per_episode, window)
    ax1.plot(range(len(ql_s)), ql_s, color=CHART_COLORS[0],
             linewidth=2, label="Tabular Q-Learning (smoothed)")
    if dqn_ep_rewards and len(dqn_ep_rewards) > window:
        dqn_s = smooth(dqn_ep_rewards, window)
        ax1.plot(range(len(dqn_s)), dqn_s, color=CHART_COLORS[1],
                 linewidth=2, label="DQN (smoothed)")
    ax1.set_xlabel("Episode", fontsize=10)
    ax1.set_ylabel("Phần thưởng (moving avg)", fontsize=10)
    ax1.set_title("Learning Curves: DQN vs Q-Learning", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)

    # Boxplot
    data_cmp   = [ql_eval, dqn_eval]
    labels_cmp = ["Tabular Q-Learning\n(π*, 500 ep)", "DQN\n(500 ep)"]
    colors_cmp = [CHART_COLORS[0], CHART_COLORS[1]]
    bp = ax2.boxplot(data_cmp, patch_artist=True,
                     medianprops=dict(color="#f1f5f9", linewidth=2))
    for patch, c in zip(bp["boxes"], colors_cmp):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    for i, d in enumerate(data_cmp):
        m = np.mean(d)
        ax2.text(i+1.35, m, f"μ={m:.4f}", va="center",
                 fontsize=9, fontweight="bold", color="#f1f5f9")
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(labels_cmp, fontsize=9)
    ax2.set_ylabel("Phần thưởng tích lũy / episode", fontsize=10)
    q_m, d_m = np.mean(ql_eval), np.mean(dqn_eval)
    pct = (d_m - q_m) / abs(q_m) * 100 if q_m != 0 else 0
    verdict = "CÓ cải thiện ✅" if pct > 0 else "Không cải thiện đáng kể"
    ax2.set_title(f"DQN vs Q-Learning: {pct:+.1f}%  →  {verdict}", fontsize=10, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Câu 11.3.5 — So sánh DQN vs Tabular Q-Learning",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig, pct
