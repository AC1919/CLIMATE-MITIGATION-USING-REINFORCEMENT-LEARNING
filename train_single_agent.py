import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'PyRICE_2022'))
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import matplotlib.pyplot as plt
import json
import time
from model.pyrice import PyRICE
from model.enumerations import ModelSpec

strategies = [
    {"miu_period": 10, "sr": 0.30},   # OECD-Europe being cooperative
    {"miu_period": 10, "sr": 0.30},   # Japan being cooperative
    {"miu_period": 20, "sr": 0.248},  # Russia being passive
    {"miu_period": 20, "sr": 0.248},  # Non-Russia Eurasia being passive
    {"miu_period": 20, "sr": 0.248},  # China being passive
    {"miu_period": 20, "sr": 0.248},  # India being passive
    {"miu_period": 28, "sr": 0.15},   # Middle East being defector
    {"miu_period": 28, "sr": 0.15},   # Africa being defector
    {"miu_period": 20, "sr": 0.248},  # Latin America being passive
    {"miu_period": 10, "sr": 0.30},   # OHI being cooperative
    {"miu_period": 20, "sr": 0.248},  # Other non-OECD Asia being passive
]

def pyrice(learner_mitigation, learner_sr):
    all_miu_periods = [learner_mitigation] + [s["miu_period"] for s in strategies]
    all_sr          = [learner_sr]         + [s["sr"]         for s in strategies]
    avg_sr          = float(np.mean(all_sr))
    m = PyRICE(model_specification=ModelSpec.STANDARD)
    return m(sr=avg_sr, miu_period_override=all_miu_periods)
print("Timing Test")
start = time.time()
for i in range(10):
    m = PyRICE(model_specification=ModelSpec.STANDARD)
    m(sr=0.248, miu_period=13)
end = time.time()

per_sim = (end - start) / 10
print(f"Time per sim:      {per_sim:.2f}s")
print(f"1,000  sims:       {1000*per_sim/60:.1f} mins")
print(f"10,000 sims:       {10000*per_sim/3600:.1f} hours")
print(f"100,000 sims:      {100000*per_sim/3600:.1f} hours")
print()
print("Optimal Mitigation Sweep")
miu_values = list(range(5, 31))
sr_values  = [0.1, 0.2, 0.248, 0.3, 0.4, 0.5]
sweep_results = []

for miu in miu_values:
    for sr in sr_values:
        m = PyRICE(model_specification=ModelSpec.STANDARD)
        r = m(sr=sr, miu_period_override=[miu]*12)
        cpc    = float(r['Regional CPC US 2105'])
        temp   = float(r['Atmospheric Temperature 2105'])
        dmg    = float(r['Damages 2105'])
        #reward = cpc - 0.5 * temp - 0.1 * dmg
        reward=cpc
        sweep_results.append({
            "miu_period": miu, "sr": sr,
            "cpc": cpc, "temp": temp,
            "damages": dmg, "reward": reward
        })
        print(f"miu={miu:2d} sr={sr:.3f} | CPC={cpc:.2f} temp={temp:.3f} reward={reward:.3f}")

best = max(sweep_results, key=lambda x: x['reward'])
print(f"\nBest: miu_period={best['miu_period']} sr={best['sr']} reward={best['reward']:.3f}")

with open("sweep_results.json", "w") as f:
    json.dump(sweep_results, f, indent=2)
print("Saved sweep_results.json")

sr_arr  = sorted(set(r['sr']         for r in sweep_results))
miu_arr = sorted(set(r['miu_period'] for r in sweep_results))

grid = np.zeros((len(sr_arr), len(miu_arr)))
for res in sweep_results:
    i = sr_arr.index(res['sr'])
    j = miu_arr.index(res['miu_period'])
    grid[i, j] = res['reward']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
im = axes[0].imshow(grid, aspect='auto', origin='lower',
                    extent=[miu_arr[0], miu_arr[-1], 0, len(sr_arr)-1])
axes[0].set_xlabel("miu_period (lower = faster mitigation)")
axes[0].set_ylabel("Savings Rate")
axes[0].set_yticks(range(len(sr_arr)))
axes[0].set_yticklabels([str(s) for s in sr_arr])
axes[0].set_title("Reward Heatmap (all regions same strategy)")
plt.colorbar(im, ax=axes[0])

for sr in sr_values:
    subset = sorted([r for r in sweep_results if r['sr'] == sr], key=lambda x: x['miu_period'])
    axes[1].plot(
        [r['miu_period'] for r in subset],
        [r['reward']     for r in subset],
        marker='o', label=f"sr={sr}"
    )

axes[1].axvline(best['miu_period'], color='red', linestyle='--',
                label=f"Best miu={best['miu_period']}")
axes[1].set_xlabel("miu_period (lower = faster mitigation)")
axes[1].set_ylabel("Reward")
axes[1].set_title("Reward vs Mitigation Speed (all regions cooperating)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("optimal_mitigation.png", dpi=150, bbox_inches="tight")
print("Saved optimal_mitigation.png")
print()
class USAgentEnv(gym.Env):

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0,  0.0, 0.0]),
            high=np.array([1e5, 20.0, 1e4]),
            dtype=np.float32
        )
        self.last_obs = np.zeros(3, dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.last_obs = np.zeros(3, dtype=np.float32)
        return self.last_obs, {}

    def decode(self, action):
        learner_mitigation = int(np.clip(5 + float(action[0]) * 25, 5, 30))
        learner_sr         = float(np.clip(0.1 + float(action[1]) * 0.4, 0.1, 0.5))
        return learner_mitigation, learner_sr

    def step(self, action):
        learner_mitigation, learner_sr = self.decode(action)

        try:
            results = pyrice(learner_mitigation, learner_sr)
            cpc  = float(results['Regional CPC US 2105'])
            temp = float(results['Atmospheric Temperature 2105'])
            dmg  = float(results['Damages 2105'])
        except Exception as e:
            print(f"PyRICE error: {e}")
            cpc, temp, dmg = 0.0, 4.0, 0.0

        obs    = np.array([cpc, temp, dmg], dtype=np.float32)
        #reward = cpc - 0.5 * temp - 0.1 * dmg
        reward=cpc
        self.last_obs = obs
        return obs, float(reward), True, False, {}


class LearningCurveCallback(BaseCallback):

    def __init__(self):
        super().__init__()
        self.sim_count   = 0
        self.sim_rewards = []
        self.sim_numbers = []

    def _on_step(self):
        done   = self.locals['dones'][0]
        reward = self.locals['rewards'][0]

        if done:
            self.sim_count += 1
            self.sim_rewards.append(float(reward))
            self.sim_numbers.append(self.sim_count)
            if self.sim_count % 10 == 0:
                print(f"  Sim {self.sim_count} | reward: {reward:.3f}")
        return True


NUM_SEEDS = 5
NUM_SIMS  = 10000

all_curves = []

for seed in range(NUM_SEEDS):
    print(f"\n Seed {seed+1}/{NUM_SEEDS}")
    np.random.seed(seed)

    env      = USAgentEnv()
    callback = LearningCurveCallback()

    agent = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed,
        learning_rate=3e-4,
        n_steps=16,
        batch_size=16,
        n_epochs=10
    )

    agent.learn(total_timesteps=NUM_SIMS, callback=callback)

    all_curves.append({
        "seed":    seed,
        "sims":    callback.sim_numbers,
        "rewards": callback.sim_rewards
    })
    print(f"  Final reward: {callback.sim_rewards[-1]:.3f}")

with open("learning_curves.json", "w") as f:
    json.dump(all_curves, f, indent=2)
print("\nSaved learning_curves.json")

def smooth(y, w=10):
    if len(y) < w:
        return np.array(y), list(range(len(y)))
    smoothed = np.convolve(y, np.ones(w)/w, mode='valid')
    return smoothed, list(range(len(smoothed)))

fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.cm.tab10(np.linspace(0, 0.6, NUM_SEEDS))

smoothed_all = []
for i, curve in enumerate(all_curves):
    sm, idx = smooth(curve["rewards"])
    smoothed_all.append(sm)
    ax.plot(idx, sm, color=colors[i], alpha=0.6, linewidth=1.2, label=f"Seed {i}")

min_len = min(len(s) for s in smoothed_all)
arr     = np.array([s[:min_len] for s in smoothed_all])
mean_r  = arr.mean(axis=0)
std_r   = arr.std(axis=0)
xs      = list(range(min_len))

ax.plot(xs, mean_r, color='black', linewidth=2.5, label='Mean')
ax.fill_between(xs, mean_r - std_r, mean_r + std_r, alpha=0.15, color='black')

ax.set_xlabel("PyRICE Simulations Experienced by Learning Agent")
ax.set_ylabel("Reward")
ax.set_title("PPO Learning Curve - US Agent in PyRICE (Regions 1-11: hardcoded strategies)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=150, bbox_inches="tight")
print("Saved learning_curve.png")
