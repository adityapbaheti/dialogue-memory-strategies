# Context Retention and Coherence in Multi-Turn Dialogue Systems

A comparative study of memory management strategies for multi-turn dialogue, i.e. which parts of a conversation's history to feed a language model when it generates the next response.

Final report: [`t3final_ai.pdf`](t3final_ai.pdf) (Advanced AI: Models and Applications, Research Track, May 2026). [`Aditya_Baheti_Final_Paper.pdf`](Aditya_Baheti_Final_Paper.pdf) is the earlier ReportLab build of the same paper, produced by `generate_final_paper.py`.

## Strategies

1. **Sliding window**: last *N* turns only
2. **Summarization**: older turns compressed with DistilBART
3. **Full history**: entire conversation, truncated to a token budget
4. **Entity memory**: named entities extracted with spaCy, plus recent turns
5. **Keyword memory**: top keywords from the history, plus recent turns
6. **Adaptive router**: picks one of the above at each turn based on properties of the conversation

## Key results

- **DialoGPT-small (1,629 evaluations, BlendedSkillTalk):** summarization scored highest (SSA 0.1096, +6.15% over baseline). A 5-turn window was optimal (SSA 0.1115, 13.0% above the worst window size).
- **Qwen2.5-0.5B-Instruct:** the adaptive router reached SSA 0.2106, +18.6% over the baseline (0.1776), at no extra runtime cost.
- **Strategy rankings reversed between models.** Summarization dropped from rank 1 on DialoGPT-small to rank 5 on Qwen2.5, so the best memory strategy depends on the model.

SSA = semantic similarity between the generated response and the reference response (all-MiniLM-L6-v2). BLEU and ROUGE are also reported.

## Layout

| File | Purpose |
|---|---|
| `main.py` | Main experiment runner (all strategies + adaptive router) → `all_results.json` |
| `config.py` | Experiment configurations and model suite |
| `dataset_loader.py` | Loads and cleans BlendedSkillTalk / MultiWOZ / DailyDialog / ConvAI |
| `run_t3_experiments.py` | Cross-model strategy comparison and window sweep (Qwen2.5, TinyLlama) → `t3_results.json` |
| `generate_t3_figures.py`, `generate_minimal_bw_graphs.py` | Report figures (`FIG_*.png`) |
| `generate_final_paper.py` | Builds the final PDF with ReportLab |
| `experiments/` | Execution plans, runtime baseline, reproducibility manifest, interim graphs |

## Running

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python main.py                 # main experiments
python run_t3_experiments.py   # cross-model experiments
python generate_t3_figures.py  # figures
python generate_final_paper.py # PDF
```

Runs use MPS on Apple Silicon or CUDA when available, otherwise CPU. Seeds are fixed at 42.

> **Note:** `generate_t3_figures.py` and `generate_minimal_bw_graphs.py` read the DialoGPT results from `maximum_test_results.json`, which is not included in this repository. The figures generated from it are committed as `FIG_*.png`.
