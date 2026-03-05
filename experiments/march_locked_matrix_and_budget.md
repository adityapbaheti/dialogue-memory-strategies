# March Locked Matrix and Compute Budget

## Locked run matrix (next step)
- Models: `Qwen2.5-0.5B-Instruct`, `TinyLlama-1.1B-Chat`
- Seeds: `3` per condition
- Strategies: `sliding_window`, `summarization`, `full_history`, `entity_extraction`, `keyword_extraction`
- Window sizes: `3`, `5`, `7`
- Metrics: `SSA` primary, `BLEU` + `ROUGE` secondary

## Ranking stability check
- Expanded top-1: `sliding_window`
- Fast top-1: `sliding_window`
- Top-1 consistent: `True`

## Compute budget (estimated)
- Baseline throughput used: `2.258` sec/turn
- Includes raw estimate and 40% safety buffer for spikes/hot turns.

| Target total turns per model-seed aggregate | Raw hours (2 models x 3 seeds) | Buffered hours (x1.4) |
|---:|---:|---:|
| 1000 | 3.763 | 5.269 |
| 3000 | 11.290 | 15.806 |
| 5000 | 18.817 | 26.343 |
