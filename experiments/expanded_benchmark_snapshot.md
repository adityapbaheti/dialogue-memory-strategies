# Expanded Benchmark Snapshot

- Experiment: `custom_test`
- Model: `Qwen2.5-0.5B-Instruct`
- Conversations: `30`
- Turns: `172`

## SSA Ranking (high to low)
1. `sliding_window`: `0.1737`
2. `full_history`: `0.1717`
3. `summarization`: `0.1666`
4. `entity_extraction`: `0.1641`
5. `keyword_extraction`: `0.1641`

## Metric table
| method | SSA | BLEU | ROUGE |
|---|---:|---:|---:|
| sliding_window | 0.1737 | 0.0157 | 0.0913 |
| summarization | 0.1666 | 0.0162 | 0.0890 |
| full_history | 0.1717 | 0.0160 | 0.0907 |
| entity_extraction | 0.1641 | 0.0146 | 0.0866 |
| keyword_extraction | 0.1641 | 0.0165 | 0.1085 |
