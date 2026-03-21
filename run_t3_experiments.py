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

