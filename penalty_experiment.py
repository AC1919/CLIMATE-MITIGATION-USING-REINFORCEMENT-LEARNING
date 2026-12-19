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
from model.pyrice import PyRICE
from model.enumerations import ModelSpec

strategies = [
    {"miu_period": 10, "sr": 0.30},
    {"miu_period": 10, "sr": 0.30},
    {"miu_period": 20, "sr": 0.248},
    {"miu_period": 20, "sr": 0.248},
    {"miu_period": 20, "sr": 0.248},
    {"miu_period": 20, "sr": 0.248},
    {"miu_period": 28, "sr": 0.15},
    {"miu_period": 28, "sr": 0.15},
    {"miu_period": 20, "sr": 0.248},
    {"miu_period": 10, "sr": 0.30},
    {"miu_period": 20, "sr": 0.248},
]

def pyrice(learner_mitigation, learner_sr):
    all_miu_periods = [learner_mitigation] + [s["miu_period"] for s in strategies]
    all_sr          = [learner_sr]         + [s["sr"]         for s in strategies]
    avg_sr          = float(np.mean(all_sr))
    m = PyRICE(model_specification=ModelSpec.STANDARD)
    return m(sr=avg_sr, miu_period_override=all_miu_periods)



class USAgentEnvWithPenalty(gym.Env):

    def __init__(self, penalty_strength=0.0, mitigation_target=10):
        super().__init__()
        self.penalty_strength  = penalty_strength
        self.mitigation_target = mitigation_target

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

       
        if learner_mitigation > self.mitigation_target:
            penalty = self.penalty_strength * (learner_mitigation - self.mitigation_target)
        else:
            penalty = 0.0

        obs    = np.array([cpc, temp, dmg], dtype=np.float32)
        #reward = cpc - 0.5 * temp - 0.1 * dmg - penalty
        reward=cpc-penalty
        self.last_obs = obs
        return obs, float(reward), True, False, {}


class LearningCurveCallback(BaseCallback):

    def __init__(self):
        super().__init__()
        self.sim_count        = 0
        self.sim_rewards      = []
        self.sim_mitigations  = []

    def _on_step(self):
        done   = self.locals['dones'][0]
        reward = self.locals['rewards'][0]
        if done:
            self.sim_count += 1
            self.sim_rewards.append(float(reward))
        return True




#PENALTY_STRENGTHS  = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]

PENALTY_STRENGTHS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
MITIGATION_TARGET  = 10   
NUM_SEEDS          = 3
NUM_SIMS           = 500

all_results = {}

for penalty in PENALTY_STRENGTHS:
    print(f"\n Penalty strength: {penalty}")
    seed_final_mitigations = []
    seed_curves            = []

    for seed in range(NUM_SEEDS):
        np.random.seed(seed)

        env      = USAgentEnvWithPenalty(
            penalty_strength=penalty,
            mitigation_target=MITIGATION_TARGET
        )
        callback = LearningCurveCallback()

        agent = PPO(
            "MlpPolicy", env,
            verbose=0, seed=seed,
            learning_rate=3e-4,
            n_steps=16, batch_size=16, n_epochs=10
        )
        agent.learn(total_timesteps=NUM_SIMS, callback=callback)

        
        obs, _ = env.reset()
        final_actions = []
        for _ in range(20):
            action, _ = agent.predict(obs, deterministic=True)
            final_actions.append(env.decode(action))

        final_miu = np.mean([a[0] for a in final_actions])
        seed_final_mitigations.append(final_miu)
        seed_curves.append(callback.sim_rewards)
        print(f"  Seed {seed} | final avg miu_period: {final_miu:.1f}")

    all_results[penalty] = {
        "mean_final_miu": float(np.mean(seed_final_mitigations)),
        "std_final_miu":  float(np.std(seed_final_mitigations)),
        "curves":         seed_curves
    }
    print(f"  Mean final miu_period: {np.mean(seed_final_mitigations):.1f} +/- {np.std(seed_final_mitigations):.1f}")

with open("penalty_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
print("\nSaved penalty_results.json")



penalties  = PENALTY_STRENGTHS
mean_mius  = [all_results[p]["mean_final_miu"] for p in penalties]
std_mius   = [all_results[p]["std_final_miu"]  for p in penalties]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.errorbar(penalties, mean_mius, yerr=std_mius,
            marker='o', color='steelblue', capsize=5, linewidth=2)
ax.axhline(MITIGATION_TARGET, color='red', linestyle='--',
           label=f'Target miu={MITIGATION_TARGET}')
ax.set_xlabel("Penalty Strength")
ax.set_ylabel("Final miu_period chosen by US agent")
ax.set_title("Effect of Penalty on US Mitigation Behaviour")
ax.legend()
ax.grid(True, alpha=0.3)


ax2 = axes[1]
colors = plt.cm.viridis(np.linspace(0, 1, len(PENALTY_STRENGTHS)))

for i, penalty in enumerate(PENALTY_STRENGTHS):
    curves = all_results[penalty]["curves"]
    mean_curve = np.mean(curves, axis=0)
    w = 10
    if len(mean_curve) >= w:
        smoothed = np.convolve(mean_curve, np.ones(w)/w, mode='valid')
        ax2.plot(smoothed, color=colors[i], label=f"penalty={penalty}")

ax2.set_xlabel("PyRICE Simulations")
ax2.set_ylabel("Reward")
ax2.set_title("Learning Curves by Penalty Strength")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("penalty_experiment.png", dpi=150, bbox_inches="tight")
print("Saved penalty_experiment.png")