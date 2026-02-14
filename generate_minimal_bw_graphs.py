"""
Generate minimal black-and-white figures for the final report.
Designed for clean academic readability (no overlapping labels).
"""

import json
import matplotlib.pyplot as plt
import numpy as np


def load_results():
    with open("maximum_test_results.json", "r") as f:
        return json.load(f)


def fig_window_size(results):
    data = results["window_size_test"]["results"]
    sizes = sorted(int(k.split("_")[1]) for k in data.keys())
    means = [data[f"window_{s}"]["ssa"] for s in sizes]
    stds = [data[f"window_{s}"]["std_ssa"] for s in sizes]

    plt.figure(figsize=(7.2, 4.4))
    plt.errorbar(
        sizes,
        means,
        yerr=stds,
        fmt="-o",
        color="black",
        ecolor="black",
        capsize=4,
        linewidth=1.8,
        markersize=5,
    )
    plt.xlabel("Window Size (turns)")
    plt.ylabel("SSA Score")
    plt.title("Window Size vs Semantic Similarity")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig("FIG_window_size_bw.png", dpi=300, bbox_inches="tight")
    plt.close()


def fig_strategy(results):
    data = results["strategy_comparison"]["results"]
    strategies = list(data.keys())
    labels = [s.replace("_", " ").title() for s in strategies]
    means = [data[s]["ssa"] for s in strategies]
    stds = [data[s]["std_ssa"] for s in strategies]

    order = np.argsort(means)[::-1]
    labels = [labels[i] for i in order]
    means = [means[i] for i in order]
    stds = [stds[i] for i in order]

    y = np.arange(len(labels))
    plt.figure(figsize=(8.0, 4.8))
    plt.barh(y, means, xerr=stds, color="#d9d9d9", edgecolor="black", linewidth=1.0, capsize=4)
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.xlabel("SSA Score")
    plt.title("Strategy Ranking by Semantic Similarity")
    plt.grid(True, axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig("FIG_strategy_bw.png", dpi=300, bbox_inches="tight")
    plt.close()


def fig_degradation(results):
    data = results["degradation_analysis"]["results"]
    strategies = list(data.keys())
    labels = [s.replace("_", " ").title() for s in strategies]
    early_mean = [data[s]["early"]["mean"] for s in strategies]
    early_samples = [data[s]["early"]["samples"] for s in strategies]

    x = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(8.6, 4.8))
    ax1.bar(x, early_mean, color="#bfbfbf", edgecolor="black", linewidth=1.0, width=0.65)
    ax1.set_ylabel("Early-turn SSA")
    ax1.set_title("Early-Turn Retention Performance (Turns 3-10)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(x, early_samples, color="black", marker="o", linewidth=1.4, markersize=4)
    ax2.set_ylabel("Sample Count")

    plt.tight_layout()
    plt.savefig("FIG_degradation_bw.png", dpi=300, bbox_inches="tight")
    plt.close()


def fig_evaluation_breakdown(results):
    totals = [
        results["window_size_test"]["total_evaluations"],
        results["strategy_comparison"]["total_evaluations"],
        results["degradation_analysis"]["total_evaluations"],
    ]
    labels = ["Window Size", "Strategy", "Degradation"]
    x = np.arange(len(labels))

    plt.figure(figsize=(6.8, 4.2))
    plt.bar(x, totals, color="#cfcfcf", edgecolor="black", linewidth=1.0, width=0.65)
    plt.xticks(x, labels)
    plt.ylabel("Number of Evaluations")
    plt.title("Evaluation Coverage by Experimental Track")
    plt.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig("FIG_eval_breakdown_bw.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    results = load_results()
    fig_window_size(results)
    fig_strategy(results)
    fig_degradation(results)
    fig_evaluation_breakdown(results)
    print("Generated: FIG_window_size_bw.png, FIG_strategy_bw.png, FIG_degradation_bw.png, FIG_eval_breakdown_bw.png")


if __name__ == "__main__":
    main()

