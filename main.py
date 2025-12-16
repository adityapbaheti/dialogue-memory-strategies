import torch
import spacy
import nltk
import json
import logging
import random
import os
from datetime import datetime
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer, util
from rouge_score import rouge_scorer
import sacrebleu
import warnings
import time
import config

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiment_log.txt'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def select_device():
    """Prefer CUDA, then Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'

def set_global_seed(seed):
    """Set deterministic seeds for reproducible runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Keep deterministic behavior where supported.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def build_model_input_text(tokenizer, context):
    """Build input text for both chat and non-chat causal models."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": "You are a helpful assistant in a dialogue experiment."},
            {
                "role": "user",
                "content": (
                    "Given this conversation context, generate the next assistant reply.\n\n"
                    f"{context}"
                )
            }
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    eos_token = tokenizer.eos_token if tokenizer.eos_token is not None else ""
    return context + eos_token

def build_conversation_turns(dialogue_sample):
    """Extract conversation turns from a dialogue sample."""
    turns = []
    
    # Start with previous utterances if available
    if dialogue_sample.get("previous_utterance"):
        for utterance in dialogue_sample["previous_utterance"]:
            turns.append(utterance)
    
    # Add free messages as turns
    if dialogue_sample.get("free_messages"):
        for message in dialogue_sample["free_messages"]:
            turns.append(message)
    
    return turns

