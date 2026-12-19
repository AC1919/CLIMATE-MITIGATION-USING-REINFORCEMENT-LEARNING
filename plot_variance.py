import numpy as np
import matplotlib.pyplot as plt
import json

with open("stage2_results.json", "r") as f:
    data = json.load(f)

us_miu_mean    = np.mean(data["us_mius"])
china_miu_mean = np.mean(data["china_mius"])
us_rew_mean    = np.mean(data["us_rewards"])
china_rew_mean = np.mean(data["china_rewards"])

agents = ['US', 'China']
colors = ['steelblue', 'darkorange']

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
fig.suptitle("Bilateral Contract Results (n=3 seeds)", fontsize=13, fontweight='bold')

ax = axes[0]
bars = ax.bar(agents, [us_miu_mean, china_miu_mean], color=colors, alpha=0.8, width=0.4)
for bar, val in zip(bars, [us_miu_mean, china_miu_mean]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2,
            f'miu={int(val)}', ha='center', va='center',
            fontsize=12, color='white', fontweight='bold')
ax.axhline(10, color='red', linestyle='--', linewidth=1.5, label='Contract target miu=10')
ax.set_ylabel("Final miu_period")
ax.set_title("Final Mitigation (mean across seeds)")
ax.set_ylim(0, 14)
ax.legend()
ax.grid(True, alpha=0.3)

ax2 = axes[1]
bars2 = ax2.bar(agents, [us_rew_mean, china_rew_mean], color=colors, alpha=0.8, width=0.4)
for bar, val in zip(bars2, [us_rew_mean, china_rew_mean]):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2,
             f'{val:.2f}', ha='center', va='center',
             fontsize=12, color='white', fontweight='bold')
ax2.set_ylabel("Mean Reward (CPC + bonus)")
ax2.set_title("Agent Rewards (mean across seeds)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("contract_variance.png", dpi=150, bbox_inches="tight")
print("Saved contract_variance.png")