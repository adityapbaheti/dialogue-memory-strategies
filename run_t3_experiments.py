"""
T3 Experiments — new results for the final paper.
Runs:
  1. Strategy comparison (6 strategies incl. adaptive router) on Qwen2.5-0.5B-Instruct
  2. Strategy comparison on TinyLlama-1.1B-Chat
  3. Window-size sweep (3,5,7) on Qwen2.5-0.5B-Instruct
All using MPS (Apple Silicon) if available, batched generation, fixed seed=42.
"""

import torch, json, random, time, logging, warnings, os
from datetime import datetime
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk, spacy
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer, util
from rouge_score import rouge_scorer as rs_module
import sacrebleu

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); torch.manual_seed(SEED)

# ── Device ────────────────────────────────────────────────────────────────────
def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

DEVICE = get_device()
log.info(f"Device: {DEVICE}")

# ── NLTK ──────────────────────────────────────────────────────────────────────
for pkg in ["punkt", "stopwords", "punkt_tab"]:
    try: nltk.data.find(f"tokenizers/{pkg}")
    except LookupError: nltk.download(pkg, quiet=True)
STOP_WORDS = set(stopwords.words("english"))

# ── Shared models (loaded once) ───────────────────────────────────────────────
log.info("Loading shared tools …")
SUMMARIZER = pipeline("summarization", model="sshleifer/distilbart-cnn-6-6",
                      device=0 if DEVICE == "cuda" else -1)
SSA_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
NLP = spacy.load("en_core_web_sm")
ROUGE = rs_module.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
log.info("Shared tools ready.")

# ── Context builders ──────────────────────────────────────────────────────────

def ctx_sliding(history, window):
    return " ".join(history[-window:])

_summary_cache = {}
def ctx_summary(history, window, conv_id):
    sliding = ctx_sliding(history, window)
    if len(history) <= window:
        return sliding
    key = (conv_id, len(history))
    if key not in _summary_cache:
        text = " ".join(history)[-400:]
        try:
            out = SUMMARIZER(text, max_length=30, min_length=8, do_sample=False, truncation=True)
            _summary_cache[key] = out[0]["summary_text"]
        except Exception:
            _summary_cache[key] = sliding
    return _summary_cache[key] + " " + sliding

def ctx_full(history, tokenizer, max_tok=400):
    text = " ".join(history)
    ids = tokenizer.encode(text, truncation=True, max_length=max_tok)
    return tokenizer.decode(ids, skip_special_tokens=True)

def ctx_entity(history, window):
    sliding = ctx_sliding(history, window)
    text = " ".join(history)[-800:]
    try:
        doc = NLP(text)
        ents = list(dict.fromkeys(
            e.text for e in doc.ents
            if e.label_ in {"PERSON","ORG","GPE","LOC","NORP","PRODUCT","EVENT"}
        ))[:12]
        if ents:
            return "Entities: " + ", ".join(ents) + ". Context: " + sliding
    except Exception:
        pass
    return sliding

def ctx_keyword(history, window, top_k=20):
    sliding = ctx_sliding(history, window)
    text = " ".join(history)[-800:]
    try:
        tokens = [w for w in word_tokenize(text.lower())
                  if w.isalpha() and w not in STOP_WORDS and len(w) > 2]
        kws = [w for w, _ in Counter(tokens).most_common(top_k)]
        if kws:
            return "Keywords: " + ", ".join(kws) + ". Context: " + sliding
    except Exception:
        pass
    return sliding

def ctx_adaptive(history, window, conv_id, tokenizer, turn_idx,
                  all_ctxs):
    """Deterministic router: pick or blend strategies based on dialogue state."""
    n = len(history)
    text = " ".join(history)
    tokens_list = text.split()
    unique_ratio = len(set(tokens_list)) / max(1, len(tokens_list))
    cap_density = sum(1 for t in tokens_list if t[:1].isupper()) / max(1, len(tokens_list))

    scores = {k: 0.0 for k in all_ctxs}
    # Short dialog → recency
    if n <= window + 1:
        scores["sliding"] += 3.0
    # Mid dialog → compression helps
    if n > window:
        scores["summary"] += 2.0
        scores["entity"] += 1.0
    # Long dialog → full history or summary
    if n >= 10 or len(text) > 700:
        scores["full"] += 2.5
        scores["summary"] += 1.5
    # Low lexical diversity → keywords
    if unique_ratio < 0.45:
        scores["keyword"] += 2.0
    else:
        scores["full"] += 0.8
    # High entity density → entity memory
    if cap_density > 0.12:
        scores["entity"] += 2.2
    # Late turns → compression
    if turn_idx >= 10:
        scores["summary"] += 1.5

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top, second = ranked[0][0], ranked[1][0]
    # Blend top-2
    ctx = (f"[Primary:{top}]\n{all_ctxs[top]}\n"
           f"[Secondary:{second}]\n{all_ctxs[second]}")
    return ctx

# ── Generation ────────────────────────────────────────────────────────────────

def build_input(tokenizer, ctx, is_instruct):
    if is_instruct and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        msgs = [
            {"role": "system", "content": "You are a helpful dialogue assistant."},
            {"role": "user", "content": f"Continue this conversation:\n{ctx}"}
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    eos = tokenizer.eos_token or ""
    return ctx + eos

def generate_batch(model, tokenizer, ctx_dict, max_new=20, is_instruct=False):
    """Generate responses for all contexts in one batched forward pass."""
    keys = list(ctx_dict.keys())
    texts = [build_input(tokenizer, ctx_dict[k], is_instruct) for k in keys]
    try:
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=512)
        input_ids = enc["input_ids"].to(DEVICE)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(DEVICE)
        with torch.no_grad():
            out = model.generate(
                input_ids, attention_mask=attn,
                max_new_tokens=max(1, min(max_new, 40)),
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=False, num_beams=1, no_repeat_ngram_size=2
            )
        responses = {}
        for i, k in enumerate(keys):
            prompt_len = int(attn[i].sum()) if attn is not None else input_ids.shape[-1]
            new_toks = out[i, prompt_len:]
            resp = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
            responses[k] = resp[:120] if resp else ""
        return responses
    except Exception as e:
        log.warning(f"Batch gen failed: {e}, returning empty")
        return {k: "" for k in keys}

# ── Scoring ───────────────────────────────────────────────────────────────────

def score_response(response, reference):
    if not response:
        return 0.0, 0.0, 0.0
    try:
        ref_emb = SSA_MODEL.encode(reference, convert_to_tensor=True, show_progress_bar=False)
        rsp_emb = SSA_MODEL.encode(response,  convert_to_tensor=True, show_progress_bar=False)
        ssa = float(util.pytorch_cos_sim(ref_emb, rsp_emb))
    except Exception:
        ssa = 0.0
    try:
        bleu = sacrebleu.sentence_bleu(response, [reference]).score / 100.0
    except Exception:
        bleu = 0.0
    try:
        rouge = ROUGE.score(reference, response)["rougeL"].fmeasure
    except Exception:
        rouge = 0.0
    return ssa, bleu, rouge

# ── Core experiment runner ────────────────────────────────────────────────────

def run_strategy_comparison(model_name, model_label, is_instruct,
                             n_convs=40, window=5, max_turns=12,
                             max_new_tokens=20):
    """Compare all 6 strategies on n_convs conversations."""
    log.info(f"\n{'='*60}")
    log.info(f"STRATEGY COMPARISON | {model_label} | {n_convs} convs | window={window}")
    log.info(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    if DEVICE in ("cuda", "mps"):
        model = model.to(DEVICE)

    dataset = load_dataset("blended_skill_talk", split="train[:120]")

    STRATEGIES = ["sliding", "summary", "full", "entity", "keyword", "adaptive"]
    scores = {s: [] for s in STRATEGIES}
    conv_count = 0
    t0 = time.time()

    for sample in dataset:
        if conv_count >= n_convs:
            break
        turns = []
        for u in (sample.get("previous_utterance") or []):
            turns.append(u)
        for m in (sample.get("free_messages") or []):
            turns.append(m)
        if len(turns) < 3:
            continue

        history = []
        conv_id = conv_count

        for t_idx in range(1, min(len(turns), max_turns)):
            history.append(turns[t_idx - 1])
            reference = turns[t_idx]
            hist = history[:]

            # Build all contexts
            ctxs = {
                "sliding":  ctx_sliding(hist, window),
                "summary":  ctx_summary(hist, window, conv_id),
                "full":     ctx_full(hist, tokenizer),
                "entity":   ctx_entity(hist, window),
                "keyword":  ctx_keyword(hist, window),
            }
            ctxs["adaptive"] = ctx_adaptive(hist, window, conv_id, tokenizer, t_idx, ctxs)

            responses = generate_batch(model, tokenizer, ctxs,
                                        max_new=max_new_tokens,
                                        is_instruct=is_instruct)

            for strat, resp in responses.items():
                ssa, bleu, rouge = score_response(resp, reference)
                pos = "early" if t_idx < 5 else ("middle" if t_idx < 12 else "late")
                scores[strat].append({
                    "ssa": ssa, "bleu": bleu, "rouge": rouge,
                    "turn": t_idx, "position": pos
                })

        conv_count += 1
        if conv_count % 10 == 0:
            elapsed = time.time() - t0
            log.info(f"  {conv_count}/{n_convs} convs done in {elapsed:.0f}s")

    elapsed = time.time() - t0
    log.info(f"Done: {conv_count} convs, {elapsed:.0f}s")

    # Aggregate
    def agg(lst):
        if not lst: return {}
        n = len(lst)
        ssas = [x["ssa"] for x in lst]
        mean_ssa = sum(ssas) / n
        std_ssa = (sum((x - mean_ssa)**2 for x in ssas) / n) ** 0.5
        sorted_s = sorted(ssas)
        p10 = sorted_s[max(0, int(n * 0.1))]
        p90 = sorted_s[min(n-1, int(n * 0.9))]
        return {
            "ssa_mean": round(mean_ssa, 5),
            "ssa_std":  round(std_ssa, 5),
            "ssa_p10":  round(p10, 5),
            "ssa_p90":  round(p90, 5),
            "unreliability": round(p90 - p10, 5),
            "bleu_mean": round(sum(x["bleu"] for x in lst) / n, 5),
            "rouge_mean": round(sum(x["rouge"] for x in lst) / n, 5),
            "n": n,
            "by_position": {
                pos: {
                    "ssa_mean": round(sum(x["ssa"] for x in lst if x["position"]==pos) /
                                     max(1, sum(1 for x in lst if x["position"]==pos)), 5),
                    "n": sum(1 for x in lst if x["position"]==pos)
                }
                for pos in ["early", "middle", "late"]
            }
        }

    return {
        "experiment": "strategy_comparison",
        "model": model_label,
        "n_convs": conv_count,
        "window": window,
        "seed": SEED,
        "elapsed_s": round(elapsed, 1),
        "strategies": {s: agg(scores[s]) for s in STRATEGIES}
    }


def run_window_sweep(model_name, model_label, is_instruct,
                      n_convs=30, windows=(3, 5, 7, 10),
                      max_turns=12, max_new_tokens=20):
    """Window-size sweep using sliding-window strategy."""
    log.info(f"\n{'='*60}")
    log.info(f"WINDOW SWEEP | {model_label} | {n_convs} convs")
    log.info(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    if DEVICE in ("cuda", "mps"):
        model = model.to(DEVICE)

    dataset = load_dataset("blended_skill_talk", split="train[120:250]")

    scores = {w: [] for w in windows}
    conv_count = 0
    t0 = time.time()

    for sample in dataset:
        if conv_count >= n_convs:
            break
        turns = []
        for u in (sample.get("previous_utterance") or []):
            turns.append(u)
        for m in (sample.get("free_messages") or []):
            turns.append(m)
        if len(turns) < 3:
            continue

        history = []
        for t_idx in range(1, min(len(turns), max_turns)):
            history.append(turns[t_idx - 1])
            reference = turns[t_idx]
            hist = history[:]

            ctxs = {w: ctx_sliding(hist, w) for w in windows}
            responses = generate_batch(model, tokenizer, ctxs,
                                        max_new=max_new_tokens,
                                        is_instruct=is_instruct)

            for w, resp in responses.items():
                ssa, bleu, rouge = score_response(resp, reference)
                scores[w].append({"ssa": ssa, "bleu": bleu, "rouge": rouge})

        conv_count += 1
        if conv_count % 10 == 0:
            log.info(f"  {conv_count}/{n_convs} convs")

    elapsed = time.time() - t0
    log.info(f"Window sweep done: {conv_count} convs, {elapsed:.0f}s")

    def agg(lst):
        if not lst: return {}
        n = len(lst)
        ssas = [x["ssa"] for x in lst]
        mean = sum(ssas) / n
        std = (sum((x - mean)**2 for x in ssas) / n) ** 0.5
        return {
            "ssa_mean": round(mean, 5),
            "ssa_std":  round(std, 5),
            "bleu_mean": round(sum(x["bleu"] for x in lst) / n, 5),
            "rouge_mean": round(sum(x["rouge"] for x in lst) / n, 5),
            "n": n
        }

    return {
        "experiment": "window_sweep",
        "model": model_label,
        "n_convs": conv_count,
        "seed": SEED,
        "elapsed_s": round(elapsed, 1),
        "windows": {str(w): agg(scores[w]) for w in windows}
    }


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = []

    # 1. Strategy comparison — Qwen2.5-0.5B-Instruct
    r1 = run_strategy_comparison(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        model_label="Qwen2.5-0.5B-Instruct",
        is_instruct=True,
        n_convs=40, window=5, max_turns=12, max_new_tokens=20
    )
    results.append(r1)

    # 2. Strategy comparison — TinyLlama-1.1B-Chat
    r2 = run_strategy_comparison(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        model_label="TinyLlama-1.1B-Chat",
        is_instruct=True,
        n_convs=40, window=5, max_turns=12, max_new_tokens=20
    )
    results.append(r2)

    # 3. Window sweep — Qwen2.5-0.5B-Instruct
    r3 = run_window_sweep(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        model_label="Qwen2.5-0.5B-Instruct",
        is_instruct=True,
        n_convs=30, windows=(3, 5, 7, 10), max_turns=12, max_new_tokens=20
    )
    results.append(r3)

    # Save
    out_path = "t3_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"\nAll done. Results → {out_path}")

    # Quick summary
    print("\n" + "="*60)
    print("STRATEGY COMPARISON RESULTS")
    print("="*60)
    for r in results:
        if r["experiment"] != "strategy_comparison":
            continue
        print(f"\n{r['model']} ({r['n_convs']} convs)")
        strats = sorted(r["strategies"].items(),
                        key=lambda x: x[1].get("ssa_mean", 0), reverse=True)
        for s, v in strats:
            print(f"  {s:12s}  SSA={v.get('ssa_mean','?'):.4f}  "
                  f"std={v.get('ssa_std','?'):.4f}  n={v.get('n','?')}")

    print("\n" + "="*60)
    print("WINDOW SWEEP RESULTS")
    print("="*60)
    for r in results:
        if r["experiment"] != "window_sweep":
            continue
        print(f"\n{r['model']} ({r['n_convs']} convs)")
        wins = sorted(r["windows"].items(),
                      key=lambda x: x[1].get("ssa_mean", 0), reverse=True)
        for w, v in wins:
            print(f"  window={w:2s}  SSA={v.get('ssa_mean','?'):.4f}  "
                  f"std={v.get('ssa_std','?'):.4f}  n={v.get('n','?')}")
