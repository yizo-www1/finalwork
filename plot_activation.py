import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# 数据
data = [
    {"scheme": "A", "desc": "ReLU+ReLU",      "prove": 6.17,  "mae": 0.009910, "logrows": 15, "constraints": 32768},
    {"scheme": "B", "desc": "ReLU+Square",    "prove": 7.16,  "mae": 0.032012, "logrows": 16, "constraints": 65536},
    {"scheme": "C", "desc": "PolySoftmax+ReLU","prove": 10.78, "mae": 0.000499, "logrows": 16, "constraints": 65536},
    {"scheme": "D", "desc": "Entmax+ReLU",    "prove": 10.43, "mae": 0.007557, "logrows": 16, "constraints": 65536},
]

colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]
markers = ["o", "x", "^", "s"]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("ZK-Friendly Activation Function Comparison", fontsize=14, fontweight="bold")

# ---- 图1: Pareto 图（MAE vs Prove Time）----
ax1 = axes[0]
for i, d in enumerate(data):
    ax1.scatter(d["prove"], d["mae"], c=colors[i], marker=markers[i],
                s=180, zorder=5, label=f"{d['scheme']}: {d['desc']}")
    ax1.annotate(f"  {d['scheme']}", (d["prove"], d["mae"]), fontsize=11, fontweight="bold")

# 标出 Pareto 前沿
ax1.annotate("Pareto\nFrontier", xy=(6.17, 0.009910), xytext=(7.5, 0.018),
             arrowprops=dict(arrowstyle="->", color="gray"), color="gray", fontsize=9)
ax1.annotate("", xy=(10.78, 0.000499), xytext=(9.2, 0.018),
             arrowprops=dict(arrowstyle="->", color="gray"))

ax1.set_xlabel("Proof Generation Time (s)", fontsize=11)
ax1.set_ylabel("MAE vs Standard Softmax", fontsize=11)
ax1.set_title("Efficiency-Accuracy Pareto Analysis")
ax1.legend(fontsize=8, loc="upper right")
ax1.grid(True, alpha=0.3)

# ---- 图2: 证明时间对比柱状图 ----
ax2 = axes[1]
schemes = [d["scheme"] for d in data]
prove_times = [d["prove"] for d in data]
bars = ax2.bar(schemes, prove_times, color=colors, edgecolor="black", linewidth=0.8)
ax2.set_xlabel("Activation Scheme")
ax2.set_ylabel("Proof Generation Time (s)")
ax2.set_title("Proof Time by Activation Scheme")
for bar, t, d in zip(bars, prove_times, data):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f"{t:.2f}s\nlr={d['logrows']}", ha="center", va="bottom", fontsize=9)
ax2.set_ylim(0, 14)
ax2.grid(True, alpha=0.3, axis="y")

# ---- 图3: MAE 对比（log scale）----
ax3 = axes[2]
maes = [d["mae"] for d in data]
bars3 = ax3.bar(schemes, maes, color=colors, edgecolor="black", linewidth=0.8)
ax3.set_xlabel("Activation Scheme")
ax3.set_ylabel("MAE vs Standard Softmax (log scale)")
ax3.set_title("Accuracy Loss vs Standard Softmax")
ax3.set_yscale("log")
for bar, m in zip(bars3, maes):
    ax3.text(bar.get_x() + bar.get_width()/2, m * 1.3,
             f"{m:.5f}", ha="center", va="bottom", fontsize=8, rotation=15)
ax3.grid(True, alpha=0.3, axis="y")

# 图例
legend_patches = [
    mpatches.Patch(color=colors[i], label=f"{d['scheme']}: {d['desc']}")
    for i, d in enumerate(data)
]
fig.legend(handles=legend_patches, loc="lower center", ncol=4, fontsize=9, 
           bbox_to_anchor=(0.5, -0.05))

plt.tight_layout()
plt.savefig("activation_comparison.png", dpi=150, bbox_inches="tight")
print("✅ 图表已保存为 activation_comparison.png")

# 打印 Pareto 结论
print("\n📊 Pareto 最优分析结论：")
print("  ZKP 效率优先 → 方案A (ReLU+ReLU):       prove=6.17s, MAE=0.009910")
print("  精度优先     → 方案C (PolySoftmax+ReLU): prove=10.78s, MAE=0.000499")
print("  均衡选择     → 方案D (Entmax+ReLU):      prove=10.43s, MAE=0.007557")
print("  最差方案     → 方案B (ReLU+Square):      prove=7.16s,  MAE=0.032012  ❌")
