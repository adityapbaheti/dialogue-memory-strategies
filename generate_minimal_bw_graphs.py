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
