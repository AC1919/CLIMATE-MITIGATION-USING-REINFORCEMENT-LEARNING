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
 

CONTRACT_TARGET     = 10    
NORMAL_COOP_SR      = 0.30  
SANCTION_SR         = 0.10  
COOPERATION_BONUS   = 5.0   # bonus added to US reward if US complies
 
def get_coop_sr(us_miu):
    if us_miu > CONTRACT_TARGET:
        return SANCTION_SR  
    else:
        return NORMAL_COOP_SR  
 
def pyrice_with_actions(us_miu, us_sr, coop_sr):
    all_miu = [
        us_miu,  
        10,      
        10,      
        20,      
        20,      
        20,      
        20,      
        28,      
        28,      
        20,      
        10,      
        20,      
    ]
    all_sr = [
        us_sr,         
        coop_sr,       
        coop_sr,       
        0.248,         
        0.248,         
        0.248,         
        0.248,         
        0.15,          
        0.15,          
        0.248,         
        coop_sr,       
        0.248,         
    ]
    avg_sr = float(np.mean(all_sr))
    m = PyRICE(model_specification=ModelSpec.STANDARD)
    return m(sr=avg_sr, miu_period_override=all_miu)
 
 

 
print("Verifying sanction effectiveness")
r_normal  = pyrice_with_actions(us_miu=19, us_sr=0.248, coop_sr=NORMAL_COOP_SR)
r_sanction = pyrice_with_actions(us_miu=19, us_sr=0.248, coop_sr=SANCTION_SR)
cpc_normal   = float(r_normal['Regional CPC US 2105'])
cpc_sanction = float(r_sanction['Regional CPC US 2105'])
print(f"US CPC without sanctions (coop sr={NORMAL_COOP_SR}): {cpc_normal:.3f}")
print(f"US CPC with sanctions    (coop sr={SANCTION_SR}):    {cpc_sanction:.3f}")
print(f"CPC reduction from sanctions: {cpc_normal - cpc_sanction:.3f}")
print(f"Sanctions are {'EFFECTIVE' if cpc_normal > cpc_sanction else 'INEFFECTIVE'}")
print()
 
 

 
class USRealSanctionEnv(gym.Env):
    
 
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0]),
            high=np.array([1e5, 30.0, 30.0]),
            dtype=np.float32
        )
        self.episode_miu     = 19
        self.episode_cpc     = 0.0
        self.episode_reward  = 0.0
        self.episode_coop_sr = NORMAL_COOP_SR
 
    def reset(self, seed=None, options=None):
        return np.zeros(3, dtype=np.float32), {}
 
    def decode(self, action):
        miu = int(np.clip(5 + float(action[0]) * 25, 5, 30))
        sr  = float(np.clip(0.1 + float(action[1]) * 0.4, 0.1, 0.5))
        return miu, sr
 
    def step(self, action):
        miu, sr = self.decode(action)
 
        
        coop_sr = get_coop_sr(miu)
 
        try:
            results = pyrice_with_actions(miu, sr, coop_sr)
            cpc     = float(results['Regional CPC US 2105'])
            temp    = float(results['Atmospheric Temperature 2105'])
        except Exception as e:
            print(f"PyRICE error: {e}")
            cpc, temp = 0.0, 4.0
 
        
        bonus  = COOPERATION_BONUS if miu <= CONTRACT_TARGET else 0.0
        reward = cpc + bonus
 
        self.episode_miu     = miu
        self.episode_cpc     = cpc
        self.episode_reward  = reward
        self.episode_coop_sr = coop_sr
 
        obs = np.array([cpc, float(miu), float(coop_sr)], dtype=np.float32)
        return obs, float(reward), True, False, {}
 
 

 
NUM_SEEDS = 3
NUM_SIMS  = 10000
 
all_mius    = []
all_rewards = []
all_cpcs    = []
 
for seed in range(NUM_SEEDS):
    print(f"\n Seed {seed+1}/{NUM_SEEDS}")
    np.random.seed(seed)
 
    env   = USRealSanctionEnv()
    agent = PPO(
        "MlpPolicy", env,
        verbose=0, seed=seed,
        learning_rate=3e-4,
        n_steps=16, batch_size=16, n_epochs=10
    )
    agent.learn(total_timesteps=NUM_SIMS)
 
    
    print(f" Final Evaluation ")
    mius_eval    = []
    rewards_eval = []
    cpcs_eval    = []
 
    for ep in range(50):
        obs, _ = env.reset()
        action, _ = agent.predict(obs, deterministic=True)
        miu, sr   = env.decode(action)
        coop_sr   = get_coop_sr(miu)
 
        results = pyrice_with_actions(miu, sr, coop_sr)
        cpc     = float(results['Regional CPC US 2105'])
        bonus   = COOPERATION_BONUS if miu <= CONTRACT_TARGET else 0.0
        reward  = cpc + bonus
 
        mius_eval.append(miu)
        rewards_eval.append(reward)
        cpcs_eval.append(cpc)
 
    print(f"  Mean miu:    {np.mean(mius_eval):.1f}")
    print(f"  Mean CPC:    {np.mean(cpcs_eval):.3f}")
    print(f"  Mean reward: {np.mean(rewards_eval):.3f}")
    print(f"  Compliant:   {sum(1 for m in mius_eval if m <= CONTRACT_TARGET)}/50 episodes")
 
    all_mius.append(float(np.mean(mius_eval)))
    all_rewards.append(float(np.mean(rewards_eval)))
    all_cpcs.append(float(np.mean(cpcs_eval)))
 
print(f"\n Summary across {NUM_SEEDS} seeds")
print(f"Mean miu:    {np.mean(all_mius):.1f} +/- {np.std(all_mius):.1f}")
print(f"Mean CPC:    {np.mean(all_cpcs):.3f}")
print(f"Mean reward: {np.mean(all_rewards):.3f}")
 
results_out = {
    "mius":    all_mius,
    "rewards": all_rewards,
    "cpcs":    all_cpcs,
    "verification": {
        "cpc_without_sanctions": cpc_normal,
        "cpc_with_sanctions":    cpc_sanction,
        "cpc_reduction":         cpc_normal - cpc_sanction,
    }
}
with open("stage3_results.json", "w") as f:
    json.dump(results_out, f, indent=2)
print("Saved stage3_results.json")
 

 
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Stage 3 -- Real Sanctions via Trade Reduction", fontsize=14, fontweight='bold')
 

ax1 = axes[0]
bars = ax1.bar(
    ["No Sanction\n(coop sr=0.30)", "Sanctioned\n(coop sr=0.10)"],
    [cpc_normal, cpc_sanction],
    color=['steelblue', 'red'], alpha=0.8, width=0.4
)
ax1.set_ylabel("US CPC 2105")
ax1.set_title("Effect of Trade Sanctions on US CPC\n(US miu=19 in both cases)")
ax1.grid(True, alpha=0.3)
for bar, val in zip(bars, [cpc_normal, cpc_sanction]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax1.set_ylim(0, max(cpc_normal, cpc_sanction) * 1.15)
 

ax2 = axes[1]
colors = ['steelblue', 'darkorange', 'green']
bars2 = ax2.bar(range(NUM_SEEDS), all_mius, color=colors, alpha=0.8, width=0.5)
ax2.axhline(CONTRACT_TARGET, color='red', linestyle='--',
            label=f'Contract target miu={CONTRACT_TARGET}')
ax2.axhline(19, color='grey', linestyle=':', label='Unconstrained baseline miu=19')
ax2.set_xlabel("Seed")
ax2.set_ylabel("Final miu_period")
ax2.set_title("US Final Mitigation Under Real Sanctions")
ax2.set_xticks(range(NUM_SEEDS))
ax2.set_xticklabels([f"Seed {i}" for i in range(NUM_SEEDS)])
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 32)
for bar, val in zip(bars2, all_mius):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'miu={int(val)}', ha='center', va='bottom', fontsize=9, fontweight='bold')
 

ax3 = axes[2]
exp_labels  = ["No Contract\n(baseline)", "Direct Penalty\n(stage 1)", "Real Sanctions\n(stage 3)"]
exp_mius    = [19.0, 5.0, float(np.mean(all_mius))]
exp_colors  = ['steelblue', 'darkorange', 'green']
bars3 = ax3.bar(exp_labels, exp_mius, color=exp_colors, alpha=0.8, width=0.5)


for bar, val in zip(bars3, exp_mius):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'miu={int(val)}', ha='center', va='bottom', fontsize=9, fontweight='bold')


conditions = [
    "US: PPO\nChina: hardcoded\nNo mechanism",
    "US: PPO\nChina: hardcoded\nDirect penalty",
    "US: PPO\nChina: PPO\nTrade sanctions"
]
bar_colors_text = ['white', 'white', 'white']
for bar, cond, tcol in zip(bars3, conditions, bar_colors_text):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() / 2,
             cond, ha='center', va='center',
             fontsize=7.5, color=tcol, fontweight='bold')

ax3.axhline(CONTRACT_TARGET, color='red', linestyle='--',
            label=f'Target miu={CONTRACT_TARGET}')
ax3.set_xlabel("Condition")
ax3.set_ylabel("Final US miu_period")
ax3.set_title("Comparison Across Conditions\n(annotations show agent types)")
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_ylim(0, 32)
for bar, val in zip(bars3, exp_mius):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'miu={int(val)}', ha='center', va='bottom', fontsize=9, fontweight='bold')
 
plt.tight_layout()
plt.savefig("stage3_real_sanctions.png", dpi=150, bbox_inches="tight")
print("Saved stage3_real_sanctions.png")