import json
from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "all_results.json"
OUT_JSON = ROOT / "experiments" / "early_march_runtime_baseline.json"
OUT_MD = ROOT / "experiments" / "early_march_runtime_baseline.md"


def hours(seconds):
    return round(seconds / 3600.0, 3)


def main():
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing results file: {RESULTS_PATH}")

    runs = json.loads(RESULTS_PATH.read_text())
    if not runs:
        raise ValueError("all_results.json has no runs")

    latest = runs[-1]
    timings = latest.get("timings", {})
    sample_count = int(latest.get("sample_count", 0))
    conversations = int(latest.get("conversations_processed", 0))
    model_label = latest.get("model_label", "unknown-model")
    exp_name = latest.get("experiment_name", "unknown-experiment")

    total_seconds = float(sum(timings.values()))
    if sample_count <= 0 or total_seconds <= 0:
        raise ValueError("Invalid sample_count/timing in latest run")

    sec_per_turn = total_seconds / sample_count
    turns_per_hour = 3600.0 / sec_per_turn

    projections = {
        "100_turns_seconds": round(sec_per_turn * 100, 2),
        "500_turns_seconds": round(sec_per_turn * 500, 2),
        "1000_turns_seconds": round(sec_per_turn * 1000, 2),
        "2_models_3_seeds_1000_turns_seconds": round(sec_per_turn * 1000 * 2 * 3, 2),
    }

    go_no_go = {
        "go_if": "sec_per_turn <= 3.5 and turns_per_hour >= 1000",
        "current_status": "GO" if sec_per_turn <= 3.5 and turns_per_hour >= 1000 else "NO-GO",
        "fallback_if_no_go": "reduce max_new_tokens or run fewer strategies during sweeps",
    }

    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "source_results_file": str(RESULTS_PATH.name),
        "run_used": {
            "experiment_name": exp_name,
            "model_label": model_label,
            "sample_count": sample_count,
            "conversations_processed": conversations,
            "total_seconds": round(total_seconds, 2),
        },
        "throughput": {
            "seconds_per_turn": round(sec_per_turn, 3),
            "turns_per_hour": round(turns_per_hour, 2),
        },
        "projections_seconds": projections,
        "go_no_go": go_no_go,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2))

    md = f"""# Early March Runtime Baseline

Generated: `{payload["generated_at"]}`

## Run Used
- Experiment: `{exp_name}`
- Model: `{model_label}`
- Conversations: `{conversations}`
- Turns evaluated: `{sample_count}`
- Total measured time: `{round(total_seconds, 2)}s`

## Throughput Baseline
- Seconds per turn: `{round(sec_per_turn, 3)}s`
- Turns per hour: `{round(turns_per_hour, 2)}`

## Runtime Projections
- 100 turns: `{projections["100_turns_seconds"]}s` (`{hours(projections["100_turns_seconds"])}h`)
- 500 turns: `{projections["500_turns_seconds"]}s` (`{hours(projections["500_turns_seconds"])}h`)
- 1000 turns: `{projections["1000_turns_seconds"]}s` (`{hours(projections["1000_turns_seconds"])}h`)
- 2 models x 3 seeds x 1000 turns: `{projections["2_models_3_seeds_1000_turns_seconds"]}s` (`{hours(projections["2_models_3_seeds_1000_turns_seconds"])}h`)

## Go / No-Go
- Rule: `{go_no_go["go_if"]}`
- Status: `{go_no_go["current_status"]}`
- Fallback: `{go_no_go["fallback_if_no_go"]}`
"""
    OUT_MD.write_text(md)
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
