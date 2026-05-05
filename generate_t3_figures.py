"""Generate T3 figures in black-and-white for the final report."""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/Users/aditya/t2-ai-final-proj-3"

# ── Data ──────────────────────────────────────────────────────────────────────
with open(f"{BASE}/maximum_test_results.json") as f:
    d1 = json.load(f)

dgpt_strats = {
    "Sliding Window":  d1["strategy_comparison"]["results"]["sliding_window"],
    "Summarization":   d1["strategy_comparison"]["results"]["summarization"],
    "Full History":    d1["strategy_comparison"]["results"]["full_history"],
    "Entity Memory":   d1["strategy_comparison"]["results"]["entity_memory"],
    "Keyword Memory":  d1["strategy_comparison"]["results"]["keyword_memory"],
}

with open(f"{BASE}/all_results.json") as f:
    d2 = json.load(f)[0]

tbt = d2["turn_by_turn"]

def stats(lst):
    ssas = [t["ssa"] for t in lst]
    n    = len(ssas)
    mean = sum(ssas) / n
    std  = math.sqrt(sum((x - mean) ** 2 for x in ssas) / n)
    ssas_s = sorted(ssas)
    return mean, std, n, ssas_s[int(0.9*n)] - ssas_s[int(0.1*n)]

qwen_raw = {}
for s in ["sliding_window", "summarization", "full_history",
          "entity_extraction", "keyword_extraction", "adaptive_router"]:
    m, sd, n, unrel = stats(tbt[s])
    qwen_raw[s] = {"ssa": m, "std_ssa": sd, "samples": n, "unreliability": unrel}

qwen_labels = {
    "Sliding Window":  qwen_raw["sliding_window"],
    "Summarization":   qwen_raw["summarization"],
    "Full History":    qwen_raw["full_history"],
    "Entity Memory":   qwen_raw["entity_extraction"],
    "Keyword Memory":  qwen_raw["keyword_extraction"],
    "Adaptive Router": qwen_raw["adaptive_router"],
}

by_pos = d2["performance_by_turn_position"]

HATCHES = ["", "///", "\\\\\\", "xxx", "...", "+++"]
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

# ── Figure 1: Cross-model strategy comparison ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("Cross-Model Strategy Comparison: DialoGPT-small vs Qwen2.5-0.5B-Instruct",
             fontsize=11, fontweight="bold", y=1.02)

for ax, (title, data) in zip(axes, [
    ("DialoGPT-small (1,629 evaluations)", dgpt_strats),
    ("Qwen2.5-0.5B-Instruct (69 evaluations)", qwen_labels),
]):
    sorted_items = sorted(data.items(), key=lambda x: x[1]["ssa"], reverse=True)
    labels = [k for k, _ in sorted_items]
    vals   = [v for _, v in sorted_items]
    means  = [v["ssa"] for v in vals]
    stds   = [v["std_ssa"] for v in vals]
    ns     = [v["samples"] for v in vals]
    cis    = [1.96 * s / math.sqrt(n) for s, n in zip(stds, ns)]

    y = range(len(labels))
    bars = ax.barh(y, means, xerr=cis, color="white", edgecolor="black",
                   linewidth=0.8, capsize=3, height=0.55,
                   hatch=[HATCHES[i % len(HATCHES)] for i in range(len(labels))])
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("SSA (mean +/- 95% CI)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")

    baseline = data.get("Sliding Window", list(data.values())[0])["ssa"]
    ax.axvline(baseline, color="black", linestyle=":", linewidth=1.0, alpha=0.6)

    max_val = max(means)
    ax.set_xlim(0, max_val * 1.4)
    for bar, val, ci in zip(bars, means, cis):
        ax.text(val + ci + max_val * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{BASE}/FIG_cross_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved FIG_cross_model_comparison.png")

# ── Figure 2: Adaptive Router position breakdown and ranking shift ─────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Adaptive Router: Performance by Turn Position and Strategy Ranking Shift",
             fontsize=11, fontweight="bold")

strat_order  = ["sliding_window", "summarization", "full_history",
                "entity_extraction", "keyword_extraction", "adaptive_router"]
strat_labels = ["Sliding\nWindow", "Summarization", "Full\nHistory",
                "Entity\nMemory", "Keyword\nMemory", "Adaptive\nRouter"]

early_vals  = [by_pos[s]["early"]["ssa"]  for s in strat_order]
middle_vals = [by_pos[s]["middle"]["ssa"] for s in strat_order]

ax = axes[0]
x  = np.arange(len(strat_order))
w  = 0.35
b1 = ax.bar(x - w/2, early_vals,  w, label="Early turns (1-5)",
            color="white", edgecolor="black", linewidth=0.8,
            hatch=[HATCHES[i] for i in range(len(strat_order))])
b2 = ax.bar(x + w/2, middle_vals, w, label="Middle turns (6-12)",
            color="#bbbbbb", edgecolor="black", linewidth=0.8,
            hatch=[HATCHES[i] for i in range(len(strat_order))])
ax.set_xticks(x)
ax.set_xticklabels(strat_labels, fontsize=8)
ax.set_ylabel("SSA (mean)", fontsize=9)
ax.set_title("SSA by Conversation Position\n(Qwen2.5-0.5B-Instruct)", fontsize=10)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar in list(b1) + list(b2):
    h = bar.get_height()
    if h > 0.01:
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                f"{h:.3f}", ha="center", fontsize=7, rotation=0)

# Ranking shift
ax2  = axes[1]
linestyles = ["-", "--", ":", "-.", (0,(3,1,1,1)), (0,(5,2))]
ranks_dgpt = {"Summarization": 1, "Entity Memory": 2, "Full History": 3,
              "Keyword Memory": 4, "Sliding Window": 5}
ranks_qwen = {"Adaptive Router": 1, "Keyword Memory": 2, "Entity Memory": 3,
              "Sliding Window": 4, "Summarization": 5, "Full History": 6}

shared = ["Summarization", "Entity Memory", "Full History", "Keyword Memory", "Sliding Window"]
for i, s in enumerate(shared):
    rd, rq = ranks_dgpt[s], ranks_qwen[s]
    ax2.plot([0, 1], [rd, rq], linestyle=linestyles[i], color="black",
             linewidth=1.6, marker=MARKERS[i], markersize=7, label=s)
    ax2.text(-0.06, rd, s, ha="right", va="center", fontsize=8)
