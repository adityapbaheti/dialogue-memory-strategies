# Early March Runtime Baseline

Generated: `2026-03-05T20:47:46.882304Z`

## Run Used
- Experiment: `custom_test`
- Model: `Qwen2.5-0.5B-Instruct`
- Conversations: `60`
- Turns evaluated: `348`
- Total measured time: `473.75s`

## Throughput Baseline
- Seconds per turn: `1.361s`
- Turns per hour: `2644.42`

## Runtime Projections
- 100 turns: `136.14s` (`0.038h`)
- 500 turns: `680.68s` (`0.189h`)
- 1000 turns: `1361.36s` (`0.378h`)
- 2 models x 3 seeds x 1000 turns: `8168.14s` (`2.269h`)

## Go / No-Go
- Rule: `sec_per_turn <= 3.5 and turns_per_hour >= 1000`
- Status: `GO`
- Fallback: `reduce max_new_tokens or run fewer strategies during sweeps`
