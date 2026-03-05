# Late Feb to Early March: Execution Plan (Phase 1)

## Goal
Create a fair and repeatable testing foundation before scaling experiments.

## What is now fixed
- Global random seed is fixed through `experiments/repro_manifest.json`.
- Default run configuration is centrally selected through the same manifest.
- Model count per run is controlled by manifest (`max_models_per_run`).
- Each run now stores `seed` and `protocol_id` in config metadata.

## Phase-1 checklist
1. Freeze protocol: model list, strategy list, and window-size list.
2. Keep one dataset split policy for apples-to-apples comparisons.
3. Run baseline once and store output in `all_results.json`.
4. Verify logs contain model, seed, sample count, and runtime.
5. Only then scale to extended runs and multi-seed experiments.

## Matrix for initial controlled testing
- Models: Qwen2.5-0.5B-Instruct, TinyLlama-1.1B-Chat
- Strategies: sliding, summarization, full-history, entity, keyword
- Windows: 3, 5, 7

## Rule of fairness
Do not change decoding or dataset split while comparing memory strategies within one experiment report.
