"""Generate T3 figures in black-and-white for the final report."""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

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
    ax2.text(1.06,  rq, s, ha="left",  va="center", fontsize=8)

ax2.plot([1], [1], "D", color="black", markersize=9, zorder=5)
ax2.text(1.06, 1, "Adaptive Router\n(new)", ha="left", va="center",
         fontsize=8, fontweight="bold")

ax2.set_xlim(-0.65, 2.0)
ax2.set_ylim(0.3, 6.7)
ax2.invert_yaxis()
ax2.set_xticks([0, 1])
ax2.set_xticklabels(["DialoGPT-small", "Qwen2.5-0.5B-Instruct"], fontsize=9)
ax2.set_ylabel("Rank (1 = best)", fontsize=9)
ax2.set_title("Strategy Ranking Shift\nAcross Model Families", fontsize=10)
ax2.grid(axis="y", alpha=0.2, linestyle="--")
ax2.spines[["top", "right", "left"]].set_visible(False)
ax2.yaxis.set_visible(False)

plt.tight_layout()
plt.savefig(f"{BASE}/FIG_adaptive_router_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved FIG_adaptive_router_analysis.png")

# ── Figure 3: Reliability analysis ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Reliability Analysis: Unreliability Scores (P90 - P10 SSA Gap)",
             fontsize=11, fontweight="bold")

strat_names_d = ["Sliding\nWindow", "Summarization", "Full\nHistory",
                 "Entity\nMemory", "Keyword\nMemory"]
stds_d = [0.07376, 0.07890, 0.07503, 0.05935, 0.06575]
unrel_d = [s * 2.56 for s in stds_d]

ax = axes[0]
bars = ax.bar(strat_names_d, unrel_d, color="white", edgecolor="black",
              linewidth=0.8,
              hatch=[HATCHES[i] for i in range(len(strat_names_d))])
ax.set_ylabel("Unreliability (P90 - P10, est. as 2.56 x std)", fontsize=8.5)
ax.set_title("DialoGPT-small: Estimated Unreliability\n(lower = more consistent)", fontsize=10)
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", fontsize=8)

ax2 = axes[1]
strat_names_q = ["Sliding Window", "Summarization", "Full History",
                 "Entity Memory", "Keyword Memory", "Adaptive Router"]
p90_p10_q = [0.3661, 0.3661, 0.3278, 0.3726, 0.4252, 0.3682]
means_q   = [0.1776, 0.1723, 0.1549, 0.1786, 0.1971, 0.2106]

for i, (lbl, m, u) in enumerate(zip(strat_names_q, means_q, p90_p10_q)):
    ax2.scatter(u, m, s=80, marker=MARKERS[i], color="black", zorder=5)
    off_y = 0.004 if lbl not in ("Full History", "Summarization") else -0.008
    ax2.text(u + 0.005, m + off_y, lbl, fontsize=8, va="center")

ax2.annotate("Best: high SSA,\nlow unreliability",
             xy=(0.3682, 0.2106), xytext=(0.336, 0.205),
             arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
             fontsize=8, fontweight="bold", ha="center")

ax2.set_xlabel("Unreliability (P90 - P10)", fontsize=9)
ax2.set_ylabel("SSA (mean)", fontsize=9)
ax2.set_title("Qwen2.5: Mean SSA vs Unreliability\n(upper-left is best)", fontsize=10)
ax2.grid(alpha=0.3, linestyle="--")
ax2.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{BASE}/FIG_reliability_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved FIG_reliability_analysis.png")

# ── Also regenerate B&W DialoGPT figures cleanly ─────────────────────────────
import json as _json

with open(f"{BASE}/maximum_test_results.json") as f:
    _r = _json.load(f)

# Window size
_ws = _r["window_size_test"]["results"]
_sizes = sorted(int(k.split("_")[1]) for k in _ws)
_means = [_ws[f"window_{s}"]["ssa"]     for s in _sizes]
_stds  = [_ws[f"window_{s}"]["std_ssa"] for s in _sizes]

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(_sizes, _means, yerr=_stds, fmt="-o", color="black",
            ecolor="black", capsize=4, linewidth=1.6, markersize=5)
ax.set_xlabel("Context Window Size (turns)", fontsize=10)
ax.set_ylabel("SSA (mean)", fontsize=10)
ax.set_title("SSA by Context Window Size (DialoGPT-small)", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.4)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{BASE}/FIG_window_size_bw.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved FIG_window_size_bw.png")

# Strategy comparison
_sc = _r["strategy_comparison"]["results"]
_order = sorted(_sc, key=lambda s: _sc[s]["ssa"], reverse=True)
_s_labels = [s.replace("_", " ").title() for s in _order]
_s_means  = [_sc[s]["ssa"]     for s in _order]
_s_stds   = [_sc[s]["std_ssa"] for s in _order]

fig, ax = plt.subplots(figsize=(7, 4))
y = np.arange(len(_s_labels))
ax.barh(y, _s_means, xerr=_s_stds, color="white", edgecolor="black",
        linewidth=0.8, capsize=3, height=0.55,
        hatch=[HATCHES[i % len(HATCHES)] for i in range(len(_s_labels))])
ax.set_yticks(list(y))
ax.set_yticklabels(_s_labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("SSA (mean +/- 1 std)", fontsize=9)
ax.set_title("Strategy Ranking by SSA (DialoGPT-small)", fontsize=11)
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"{BASE}/FIG_strategy_bw.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved FIG_strategy_bw.png")

# Degradation
_da = _r["degradation_analysis"]["results"]
_strats = list(_da.keys())
_d_labels = [s.replace("_", " ").title() for s in _strats]
_early_m = [_da[s]["early"]["mean"]    for s in _strats]
_early_n = [_da[s]["early"]["samples"] for s in _strats]

fig, ax1 = plt.subplots(figsize=(7, 4))
xd = np.arange(len(_d_labels))
ax1.bar(xd, _early_m, color="white", edgecolor="black", linewidth=0.8,
        width=0.6, hatch=[HATCHES[i % len(HATCHES)] for i in range(len(_d_labels))])
ax1.set_ylabel("Early-Turn SSA (mean)", fontsize=9)
ax1.set_title("Early-Turn SSA by Strategy (DialoGPT-small, Turns 3-10)", fontsize=11)
ax1.set_xticks(list(xd))
ax1.set_xticklabels(_d_labels, rotation=20, ha="right", fontsize=9)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.spines[["top", "right"]].set_visible(False)
ax2d = ax1.twinx()
ax2d.plot(xd, _early_n, "k--o", linewidth=1.2, markersize=4, label="Sample count")
ax2d.set_ylabel("Sample Count", fontsize=9)
ax2d.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(f"{BASE}/FIG_degradation_bw.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved FIG_degradation_bw.png")

print("All figures generated.")
