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
    {"miu_period": 28, "sr": 0.15,  "type": "defector"},      
    {"miu_period": 28, "sr": 0.15,  "type": "defector"},      
    {"miu_period": 20, "sr": 0.248, "type": "passive"},       
    {"miu_period": 10, "sr": 0.30,  "type": "cooperative"},   
    {"miu_period": 20, "sr": 0.248, "type": "passive"},       
]


CONTRACT_TARGET    = 10   
COOPERATION_BONUS  = 5.0   
SANCTION_STRENGTH  = 2.0   


shared = {
    "us_miu":    19,
    "china_miu": 19,
    "us_cpc":    0.0,
    "china_cpc": 0.0,
}

def pyrice(us_miu, us_sr, china_miu, china_sr):
    
    all_miu = [
        us_miu,                      
        strategies[0]["miu_period"], 
        strategies[1]["miu_period"], 
        strategies[2]["miu_period"], 
        strategies[3]["miu_period"], 
        china_miu,                   
        strategies[4]["miu_period"], 
        strategies[5]["miu_period"], 
        strategies[6]["miu_period"], 
        strategies[7]["miu_period"], 
        strategies[8]["miu_period"], 
        strategies[9]["miu_period"], 
    ]
    all_sr = [
        us_sr,
        strategies[0]["sr"],
        strategies[1]["sr"],
        strategies[2]["sr"],
        strategies[3]["sr"],
        china_sr,
        strategies[4]["sr"],
        strategies[5]["sr"],
        strategies[6]["sr"],
        strategies[7]["sr"],
        strategies[8]["sr"],
        strategies[9]["sr"],
    ]
    avg_sr = float(np.mean(all_sr))
    m = PyRICE(model_specification=ModelSpec.STANDARD)
    return m(sr=avg_sr, miu_period_override=all_miu)

def compute_contract_rewards(us_miu, china_miu, us_cpc, china_cpc):
    us_complies    = us_miu    <= CONTRACT_TARGET
    china_complies = china_miu <= CONTRACT_TARGET

    if us_complies and china_complies:
        us_reward    = us_cpc    + COOPERATION_BONUS
        china_reward = china_cpc + COOPERATION_BONUS
        status = "both_comply"

    elif not us_complies and china_complies:
        us_penalty   = SANCTION_STRENGTH * (us_miu - CONTRACT_TARGET)
        us_reward    = us_cpc    - us_penalty
        china_reward = china_cpc + us_penalty * 0.3
        status = "us_defects"

    elif us_complies and not china_complies:
        china_penalty = SANCTION_STRENGTH * (china_miu - CONTRACT_TARGET)
        china_reward  = china_cpc - china_penalty
        us_reward     = us_cpc    + china_penalty * 0.3
        status = "china_defects"

    else:
        us_reward    = us_cpc
        china_reward = china_cpc
        status = "both_defect"

    return us_reward, china_reward, status




class USContractEnv(gym.Env):

    def __init__(self, shared_state):
        super().__init__()
        self.shared = shared_state
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 5.0, 5.0, 0.0]),
            high=np.array([1e5, 30.0, 30.0, 3.0]),
            dtype=np.float32
        )
        self.episode_miu    = 19
        self.episode_reward = 0.0
        self.episode_status = "both_defect"

    def reset(self, seed=None, options=None):
        obs = np.array([0.0, 19.0, self.shared["china_miu"], 0.0], dtype=np.float32)
        return obs, {}

    def decode(self, action):
        miu = int(np.clip(5 + float(action[0]) * 25, 5, 30))
        sr  = float(np.clip(0.1 + float(action[1]) * 0.4, 0.1, 0.5))
        return miu, sr

    def step(self, action):
        us_miu, us_sr = self.decode(action)
        self.shared["us_miu"] = us_miu

        china_miu = self.shared["china_miu"]
        china_sr  = 0.248

        try:
            results  = pyrice(us_miu, us_sr, china_miu, china_sr)
            us_cpc   = float(results['Regional CPC US 2105'])
            china_cpc = float(results['Regional CPC China 2105'])
            temp     = float(results['Atmospheric Temperature 2105'])
        except Exception as e:
            print(f"PyRICE error: {e}")
            us_cpc, china_cpc, temp = 0.0, 0.0, 4.0

        self.shared["us_cpc"]    = us_cpc
        self.shared["china_cpc"] = china_cpc

        us_reward, china_reward, status = compute_contract_rewards(
            us_miu, china_miu, us_cpc, china_cpc
        )

        status_code = {"both_comply": 0, "us_defects": 1,
                       "china_defects": 2, "both_defect": 3}[status]

        self.episode_miu    = us_miu
        self.episode_reward = us_reward
        self.episode_status = status

        obs = np.array([us_cpc, us_miu, china_miu, status_code], dtype=np.float32)
        return obs, float(us_reward), True, False, {}



class ChinaContractEnv(gym.Env):

    def __init__(self, shared_state):
        super().__init__()
        self.shared = shared_state
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 5.0, 5.0, 0.0]),
            high=np.array([1e5, 30.0, 30.0, 3.0]),
            dtype=np.float32
        )
        self.episode_miu    = 19
        self.episode_reward = 0.0
        self.episode_status = "both_defect"

    def reset(self, seed=None, options=None):
        obs = np.array([0.0, 19.0, self.shared["us_miu"], 0.0], dtype=np.float32)
        return obs, {}

    def decode(self, action):
        miu = int(np.clip(5 + float(action[0]) * 25, 5, 30))
        sr  = float(np.clip(0.1 + float(action[1]) * 0.4, 0.1, 0.5))
        return miu, sr

    def step(self, action):
        china_miu, china_sr = self.decode(action)
        self.shared["china_miu"] = china_miu

        us_miu = self.shared["us_miu"]
        us_sr  = 0.248

        try:
            results   = pyrice(us_miu, us_sr, china_miu, china_sr)
            us_cpc    = float(results['Regional CPC US 2105'])
            china_cpc = float(results['Damages 2105'])
            temp      = float(results['Atmospheric Temperature 2105'])
        except Exception as e:
            print(f"PyRICE error: {e}")
            us_cpc, china_cpc, temp = 0.0, 0.0, 4.0

        self.shared["us_cpc"]    = us_cpc
        self.shared["china_cpc"] = china_cpc

        us_reward, china_reward, status = compute_contract_rewards(
            us_miu, china_miu, us_cpc, china_cpc
        )

        status_code = {"both_comply": 0, "us_defects": 1,
                       "china_defects": 2, "both_defect": 3}[status]

        self.episode_miu    = china_miu
        self.episode_reward = china_reward
        self.episode_status = status

        obs = np.array([china_cpc, china_miu, us_miu, status_code], dtype=np.float32)
        return obs, float(china_reward), True, False, {}




NUM_SEEDS = 3
NUM_SIMS  = 10000

all_us_mius     = []
all_china_mius  = []
all_us_rewards  = []
all_china_rewards = []
all_statuses    = []

for seed in range(NUM_SEEDS):
    print(f"\n Seed {seed+1}/{NUM_SEEDS}")
    np.random.seed(seed)

    shared_state = {
        "us_miu": 19, "china_miu": 19,
        "us_cpc": 0.0, "china_cpc": 0.0,
    }

    us_env    = USContractEnv(shared_state)
    china_env = ChinaContractEnv(shared_state)

    us_agent = PPO(
        "MlpPolicy", us_env,
        verbose=0, seed=seed,
        learning_rate=3e-4,
        n_steps=16, batch_size=16, n_epochs=10
    )
    china_agent = PPO(
        "MlpPolicy", china_env,
        verbose=0, seed=seed+100,
        learning_rate=3e-4,
        n_steps=16, batch_size=16, n_epochs=10
    )

    
    ROUNDS     = 10
    SIMS_ROUND = NUM_SIMS // ROUNDS

    for rnd in range(ROUNDS):
        us_agent.learn(total_timesteps=SIMS_ROUND, reset_num_timesteps=False)
        china_agent.learn(total_timesteps=SIMS_ROUND, reset_num_timesteps=False)

        if (rnd + 1) % 2 == 0:
            obs_us, _    = us_env.reset()
            obs_china, _ = china_env.reset()
            act_us, _    = us_agent.predict(obs_us, deterministic=True)
            act_china, _ = china_agent.predict(obs_china, deterministic=True)
            miu_us,    _ = us_env.decode(act_us)
            miu_china, _ = china_env.decode(act_china)
            print(f"  Round {rnd+1}/{ROUNDS} | US miu={miu_us} | China miu={miu_china}")

    print(f"\n   Final Evaluation (seed {seed}) ")
    us_mius_eval    = []
    china_mius_eval = []
    us_rew_eval     = []
    china_rew_eval  = []
    statuses_eval   = []

    for ep in range(50):
        obs_us, _    = us_env.reset()
        obs_china, _ = china_env.reset()

        act_us, _    = us_agent.predict(obs_us, deterministic=True)
        act_china, _ = china_agent.predict(obs_china, deterministic=True)

        miu_us,    sr_us    = us_env.decode(act_us)
        miu_china, sr_china = china_env.decode(act_china)

        results   = pyrice(miu_us, sr_us, miu_china, sr_china)
        us_cpc    = float(results['Regional CPC US 2105'])
        china_cpc = float(results['Damages 2105'])

        us_rew, china_rew, status = compute_contract_rewards(
            miu_us, miu_china, us_cpc, china_cpc
        )

        us_mius_eval.append(miu_us)
        china_mius_eval.append(miu_china)
        us_rew_eval.append(us_rew)
        china_rew_eval.append(china_rew)
        statuses_eval.append(status)

    from collections import Counter
    status_counts = Counter(statuses_eval)
    print(f"  US    mean miu:    {np.mean(us_mius_eval):.1f}")
    print(f"  China mean miu:    {np.mean(china_mius_eval):.1f}")
    print(f"  US    mean reward: {np.mean(us_rew_eval):.3f}")
    print(f"  China mean reward: {np.mean(china_rew_eval):.3f}")
    print(f"  Contract outcomes: {dict(status_counts)}")

    all_us_mius.append(np.mean(us_mius_eval))
    all_china_mius.append(np.mean(china_mius_eval))
    all_us_rewards.append(np.mean(us_rew_eval))
    all_china_rewards.append(np.mean(china_rew_eval))
    all_statuses.append(dict(status_counts))

print(f"\n Summary across {NUM_SEEDS} seeds")
print(f"US    mean miu:    {np.mean(all_us_mius):.1f} +/- {np.std(all_us_mius):.1f}")
print(f"China mean miu:    {np.mean(all_china_mius):.1f} +/- {np.std(all_china_mius):.1f}")
print(f"US    mean reward: {np.mean(all_us_rewards):.3f}")
print(f"China mean reward: {np.mean(all_china_rewards):.3f}")

results_out = {
    "us_mius":       all_us_mius,
    "china_mius":    all_china_mius,
    "us_rewards":    all_us_rewards,
    "china_rewards": all_china_rewards,
    "statuses":      all_statuses,
    "contract": {
        "target":           CONTRACT_TARGET,
        "cooperation_bonus": COOPERATION_BONUS,
        "sanction_strength": SANCTION_STRENGTH,
    }
}
with open("stage2_results.json", "w") as f:
    json.dump(results_out, f, indent=2)
print("Saved stage2_results.json")



fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = ['steelblue', 'darkorange', 'green']
x = np.arange(NUM_SEEDS)
width = 0.35

ax = axes[0]
ax.bar(x - width/2, all_us_mius,    width, label='US',    color='steelblue', alpha=0.8)
ax.bar(x + width/2, all_china_mius, width, label='China', color='darkorange', alpha=0.8)
ax.axhline(CONTRACT_TARGET, color='red', linestyle='--', label=f'Contract target miu={CONTRACT_TARGET}')
ax.set_xlabel("Seed")
ax.set_ylabel("Final miu_period")
ax.set_title("Final Mitigation Under Contract")
ax.set_xticks(x)
ax.set_xticklabels([f"Seed {i}" for i in range(NUM_SEEDS)])
ax.legend()
ax.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.bar(x - width/2, all_us_rewards,    width, label='US',    color='steelblue', alpha=0.8)
ax2.bar(x + width/2, all_china_rewards, width, label='China', color='darkorange', alpha=0.8)
ax2.set_xlabel("Seed")
ax2.set_ylabel("Mean Reward")
ax2.set_title("Agent Rewards Under Contract")
ax2.set_xticks(x)
ax2.set_xticklabels([f"Seed {i}" for i in range(NUM_SEEDS)])
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = axes[2]
status_labels = ["both_comply", "us_defects", "china_defects", "both_defect"]
status_colors = ["green", "red", "orange", "grey"]
bottom = np.zeros(NUM_SEEDS)
for label, color in zip(status_labels, status_colors):
    counts = [all_statuses[i].get(label, 0) for i in range(NUM_SEEDS)]
    ax3.bar(x, counts, width=0.5, bottom=bottom, label=label, color=color, alpha=0.7)
    bottom += np.array(counts)
ax3.set_xlabel("Seed")
ax3.set_ylabel("Number of Episodes")
ax3.set_title("Contract Outcome Distribution")
ax3.set_xticks(x)
ax3.set_xticklabels([f"Seed {i}" for i in range(NUM_SEEDS)])
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("stage2_contract.png", dpi=150, bbox_inches="tight")
print("Saved stage2_contract.png")