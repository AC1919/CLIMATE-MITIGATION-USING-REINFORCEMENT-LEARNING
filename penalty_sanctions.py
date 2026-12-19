import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'PyRICE_2022'))
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import json
from model.pyrice import PyRICE
from model.enumerations import ModelSpec
 
strategies = [
    {"miu_period": 10, "sr": 0.30,  "type": "cooperative"},
    {"miu_period": 10, "sr": 0.30,  "type": "cooperative"},
    {"miu_period": 20, "sr": 0.248, "type": "passive"},
    {"miu_period": 20, "sr": 0.248, "type": "passive"},
    {"miu_period": 20, "sr": 0.248, "type": "passive"},
    {"miu_period": 20, "sr": 0.248, "type": "passive"},
    {"miu_period": 28, "sr": 0.15,  "type": "defector"},
    {"miu_period": 28, "sr": 0.15,  "type": "defector"},
    {"miu_period": 20, "sr": 0.248, "type": "passive"},
    {"miu_period": 10, "sr": 0.30,  "type": "cooperative"},
    {"miu_period": 20, "sr": 0.248, "type": "passive"},
]
 
COOPERATIVE_MIU = 10
 
def compute_sanctions(us_miu):
    num_cooperative = sum(1 for s in strategies if s["type"] == "cooperative")
    if us_miu > COOPERATIVE_MIU:
        sanction_per_nation = 2.0 * (us_miu - COOPERATIVE_MIU)
        total_sanction = num_cooperative * sanction_per_nation
    else:
        total_sanction = 0.0
    return total_sanction
 
def pyrice(learner_mitigation, learner_sr):
    all_miu = [learner_mitigation] + [s["miu_period"] for s in strategies]
    all_sr  = [learner_sr]         + [s["sr"]         for s in strategies]
    avg_sr  = float(np.mean(all_sr))
    m = PyRICE(model_specification=ModelSpec.STANDARD)
    return m(sr=avg_sr, miu_period_override=all_miu)
 
 
class USAgentWithSanctions(gym.Env):
 
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0]),
            high=np.array([1e5, 30.0, 1e5]),
            dtype=np.float32
        )
        self.last_obs         = np.zeros(3, dtype=np.float32)
        self.episode_miu      = 13
        self.episode_sanction = 0.0
        self.episode_cpc      = 0.0
        self.step_count       = 0
 
    def reset(self, seed=None, options=None):
        self.last_obs = np.zeros(3, dtype=np.float32)
        return self.last_obs, {}
 
    def decode(self, action):
        miu = int(np.clip(5 + float(action[0]) * 25, 5, 30))
        sr  = float(np.clip(0.1 + float(action[1]) * 0.4, 0.1, 0.5))
        return miu, sr
 
    def step(self, action):
        miu, sr = self.decode(action)
 
        try:
            results = pyrice(miu, sr)
            cpc     = float(results['Regional CPC US 2105'])
            temp    = float(results['Atmospheric Temperature 2105'])
        except Exception as e:
            print(f"PyRICE error: {e}")
            cpc, temp = 0.0, 4.0
 
        sanction = compute_sanctions(miu)
        reward   = cpc - sanction
 
        self.episode_miu      = miu
        self.episode_sanction = sanction
        self.episode_cpc      = cpc
        self.step_count      += 1
        self.last_obs         = np.array([cpc, temp, sanction], dtype=np.float32)
 
        if self.step_count % 500 == 0:
            print(f"  [step {self.step_count}] miu={miu} cpc={cpc:.3f} sanction={sanction:.3f} reward={reward:.3f}")
 
        return self.last_obs, float(reward), True, False, {}
 
 
NUM_SEEDS = 3
NUM_SIMS  = 10000
 
all_rewards     = []
all_mitigations = []
all_sanctions   = []
 
for seed in range(NUM_SEEDS):
    print(f"\n Seed {seed+1}/{NUM_SEEDS}")
    np.random.seed(seed)
 
    env = USAgentWithSanctions()
 
    agent = PPO(
        "MlpPolicy", env,
        verbose=0, seed=seed,
        learning_rate=3e-4,
        n_steps=16, batch_size=16, n_epochs=10
    )
    agent.learn(total_timesteps=NUM_SIMS)
 
    
    print(f"\n   Final policy evaluation (seed {seed})")
    rewards_eval     = []
    mitigations_eval = []
    sanctions_eval   = []
 
    for ep in range(50):
        obs, _ = env.reset()
        action, _ = agent.predict(obs, deterministic=True)
        miu, sr   = env.decode(action)
        sanction  = compute_sanctions(miu)
 
        results = pyrice(miu, sr)
        cpc     = float(results['Regional CPC US 2105'])
        reward  = cpc - sanction
 
        rewards_eval.append(reward)
        mitigations_eval.append(miu)
        sanctions_eval.append(sanction)
 
    print(f"  Mean miu:      {np.mean(mitigations_eval):.1f}")
    print(f"  Mean sanction: {np.mean(sanctions_eval):.3f}")
    print(f"  Mean reward:   {np.mean(rewards_eval):.3f}")
    print(f"  Mean cpc:      {np.mean(rewards_eval) + np.mean(sanctions_eval):.3f}")
 
    all_rewards.append(rewards_eval)
    all_mitigations.append(mitigations_eval)
    all_sanctions.append(sanctions_eval)
 
results_out = {
    "rewards":     all_rewards,
    "mitigations": all_mitigations,
    "sanctions":   all_sanctions
}
with open("stage1_results.json", "w") as f:
    json.dump(results_out, f, indent=2)
print("\nSaved stage1_results.json")
 

print("Summary across seeds")
all_miu_flat = [m for seed_list in all_mitigations for m in seed_list]
all_san_flat = [s for seed_list in all_sanctions   for s in seed_list]
print(f"Overall mean miu:      {np.mean(all_miu_flat):.1f}")
print(f"Overall mean sanction: {np.mean(all_san_flat):.3f}")
 

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = ['steelblue', 'darkorange', 'green']
 
ax = axes[0]
for i in range(NUM_SEEDS):
    ax.bar(i, np.mean(all_mitigations[i]), color=colors[i],
           yerr=np.std(all_mitigations[i]), capsize=5, label=f"Seed {i}")
ax.axhline(COOPERATIVE_MIU, color='red', linestyle='--',
           label=f'Target miu={COOPERATIVE_MIU}')
ax.set_xlabel("Seed")
ax.set_ylabel("Final miu_period")
ax.set_title("Final US Mitigation Under Sanctions")
ax.legend()
ax.grid(True, alpha=0.3)
 
ax2 = axes[1]
for i in range(NUM_SEEDS):
    ax2.bar(i, np.mean(all_sanctions[i]), color=colors[i],
            yerr=np.std(all_sanctions[i]), capsize=5, label=f"Seed {i}")
ax2.set_xlabel("Seed")
ax2.set_ylabel("Mean Sanction Applied")
ax2.set_title("Mean Sanction Per Seed")
ax2.legend()
ax2.grid(True, alpha=0.3)
 
plt.tight_layout()
plt.savefig("stage1_sanctions.png", dpi=150, bbox_inches="tight")
print("Saved stage1_sanctions.png")