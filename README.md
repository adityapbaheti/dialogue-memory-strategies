# Multi-Turn Dialogue Memory Management Study

## What This Project Does

This project tests how well AI chatbots remember context in conversations by comparing 3 simple memory strategies:

1. **Small Window (3 turns)** - Only remembers last 3 messages
2. **Medium Window (5 turns)** - Only remembers last 5 messages  
3. **Large Window (7 turns)** - Only remembers last 7 messages

## Current Results

Based on 172 conversation turns across 30 conversations:

| Strategy | Mean SSA Score | Unreliability (P90-P10) |
|----------|----------------|-------------------------|
| 3-Turn Window | 0.1021 ± 0.0887 | 0.1610 |
| 5-Turn Window | 0.0987 ± 0.0869 | 0.1646 |
| 7-Turn Window | 0.0993 ± 0.0864 | 0.1598 |

**Key Finding**: Smaller windows (3 turns) performed slightly better with lower unreliability.

## How to Run

```bash
./venv/bin/python simple_experiment.py
```

Results saved to `simple_results.json`

## Model Used

- **DialoGPT-small** (117M parameters)
- Trained on Reddit conversations
- Standard baseline for dialogue research
