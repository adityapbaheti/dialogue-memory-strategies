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

