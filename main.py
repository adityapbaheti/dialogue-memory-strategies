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

def load_repro_manifest(path="experiments/repro_manifest.json"):
    """Load optional reproducibility manifest for fixed protocol runs."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            manifest = json.load(f)
        logger.info(f"Loaded reproducibility manifest: {path}")
        return manifest
    except Exception as e:
        logger.warning(f"Failed to load manifest {path}: {e}")
        return None

def resolve_configurations(manifest):
    """Resolve which experiment configurations to run."""
    if os.path.exists('test_config_override.json'):
        with open('test_config_override.json', 'r') as f:
            override_config = json.load(f)
        custom_config = config.LIGHT_CONFIG.copy()
        custom_config.update(override_config)
        custom_config['experiment_name'] = 'custom_test'
        return [custom_config]

    if manifest and manifest.get("default_configuration"):
        conf_name = manifest["default_configuration"]
        manifest_conf = getattr(config, conf_name, None)
        if isinstance(manifest_conf, dict):
            return [manifest_conf.copy()]
        logger.warning(f"Manifest references unknown configuration: {conf_name}. Falling back to FAST_CONFIG.")

    return [config.FAST_CONFIG.copy()]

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

def build_adaptive_router_context(history_for_context, contexts_by_method, turn_idx, exp_config):
    """
    Choose (or blend) memory contexts based on conversation state.
    The router is deterministic and uses lightweight signals:
    - dialogue depth
    - lexical diversity
    - named entity density
    """
    if not history_for_context:
        return contexts_by_method.get('sliding_window', ''), {'selected_methods': ['sliding_window']}

    history_text = " ".join(history_for_context)
    history_len = len(history_for_context)
    tokens = [t.strip(".,!?;:\"'()[]{}").lower() for t in history_text.split()]
    tokens = [t for t in tokens if t]
    unique_ratio = (len(set(tokens)) / len(tokens)) if tokens else 0.0
    capitalized_token_count = sum(1 for tok in history_text.split() if tok[:1].isupper())
    entity_density = (capitalized_token_count / max(1, len(history_text.split())))

    method_scores = {
        'sliding_window': 0.0,
        'summarization': 0.0,
        'full_history': 0.0,
        'entity_extraction': 0.0,
        'keyword_extraction': 0.0
    }

    # Short dialogs: recency usually matters most.
    if history_len <= exp_config.get('window_size', 4) + 1:
        method_scores['sliding_window'] += 3.0

    # Mid-length dialogs: summary and entity cues become useful.
    if history_len > exp_config.get('context_window_size', 5):
        method_scores['summarization'] += 2.0
        method_scores['entity_extraction'] += 1.0

    # Longer dialogs: full-history and summarization become more relevant.
    if history_len >= 10 or len(history_text) > 900:
        method_scores['full_history'] += 2.5
        method_scores['summarization'] += 1.5

    # If language is repetitive (low lexical diversity), emphasize keywords.
    if unique_ratio < 0.45:
        method_scores['keyword_extraction'] += 2.0
    else:
        method_scores['full_history'] += 0.8

    # If many named-like tokens show up, entities likely matter.
    if entity_density > 0.12:
        method_scores['entity_extraction'] += 2.2

    # Late turns often benefit from compressed memory.
    if turn_idx >= 12:
        method_scores['summarization'] += 1.5

    ranked_methods = sorted(method_scores.items(), key=lambda item: item[1], reverse=True)
    top_method = ranked_methods[0][0]
    second_method = ranked_methods[1][0]

    router_mode = exp_config.get('adaptive_router_mode', 'blend_top2')
    if router_mode == 'pick_best':
        return contexts_by_method[top_method], {'selected_methods': [top_method]}

    # Default: blend top-2 methods to hedge against routing mistakes.
    blended_context = (
        f"[Primary memory from {top_method}]\n{contexts_by_method[top_method]}\n\n"
        f"[Secondary memory from {second_method}]\n{contexts_by_method[second_method]}"
    )
    return blended_context, {'selected_methods': [top_method, second_method]}

def generate_response(
    model,
    tokenizer,
    context,
    max_new_tokens,
    device='cpu',
    context_char_limit=1200,
    model_input_max_length=512
):
    """Generate a response given a context with safety limits."""
    try:
        # Limit context length to prevent issues
        if len(context) > context_char_limit:
            context = context[-context_char_limit:]
        
        input_text = build_model_input_text(tokenizer, context)
        model_inputs = tokenizer(
            input_text,
            return_tensors='pt',
            truncation=True,
            max_length=model_input_max_length
        )
        input_ids = model_inputs["input_ids"].to(device)
        attention_mask = model_inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        
        # Very aggressive limits to prevent hanging
        safe_max_tokens = max(1, min(max_new_tokens, 64))
        
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=safe_max_tokens,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=False,  # Greedy decoding
                num_beams=1,
                no_repeat_ngram_size=2  # Prevent repetition
            )
        
        # Extract only the new tokens
        new_tokens = generated_ids[:, input_ids.shape[-1]:]
        response = tokenizer.decode(new_tokens[0], skip_special_tokens=True)
        # Limit response length
        if len(response) > 100:
            response = response[:100]
        return response.strip()
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return ""

def generate_responses_batch(
    model,
    tokenizer,
    contexts_by_method,
    max_new_tokens,
    device='cpu',
    context_char_limit=1200,
    model_input_max_length=512
):
    """Generate responses for multiple contexts in a single batched forward pass."""
    methods = list(contexts_by_method.keys())
    trimmed_contexts = []
    for method in methods:
        context = contexts_by_method[method]
        if len(context) > context_char_limit:
            context = context[-context_char_limit:]
        trimmed_contexts.append(context)

    safe_max_tokens = max(1, min(max_new_tokens, 64))

    try:
        input_texts = [build_model_input_text(tokenizer, ctx) for ctx in trimmed_contexts]
        model_inputs = tokenizer(
            input_texts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=model_input_max_length
        )
        input_ids = model_inputs["input_ids"].to(device)
        attention_mask = model_inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=safe_max_tokens,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=False,
                num_beams=1,
                no_repeat_ngram_size=2
            )

        responses = {}
        for idx, method in enumerate(methods):
            if attention_mask is not None:
                prompt_len = int(attention_mask[idx].sum().item())
            else:
                prompt_len = input_ids.shape[-1]
            new_tokens = generated_ids[idx, prompt_len:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)
            if len(response) > 100:
                response = response[:100]
            responses[method] = response.strip()
        return responses
    except Exception as e:
        logger.warning(f"Batch generation failed, falling back to single generation: {e}")
        fallback = {}
        for method, context in contexts_by_method.items():
            fallback[method] = generate_response(
                model,
                tokenizer,
                context,
                max_new_tokens,
                device,
                context_char_limit=context_char_limit,
                model_input_max_length=model_input_max_length
            )
        return fallback

def run_experiment(exp_config, models, dataset, device='cpu', model_metadata=None):
    """Run experiment comparing different memory management methods."""
    logger.info(f"Starting experiment: {exp_config.get('experiment_name', 'default_experiment')}")

    conv_tokenizer, conv_model, summarizer, ssa_model, nlp = models
    context_char_limit = int(exp_config.get('context_char_limit', 1200))
    model_input_max_length = int(exp_config.get('model_input_max_length', 512))

    # Initialize score tracking
    all_scores = {
        'sliding_window': [],
        'summarization': [],
        'full_history': [],
        'entity_extraction': [],
        'keyword_extraction': [],
        'adaptive_router': []
    }
    
    # Track turn-by-turn performance for analysis
    turn_by_turn_scores = {
        'sliding_window': [],
        'summarization': [],
        'full_history': [],
        'entity_extraction': [],
        'keyword_extraction': [],
        'adaptive_router': []
    }
    
    turn_timings = {
        'sliding_window': [],
        'summarization': [],
        'full_history': [],
        'entity_extraction': [],
        'keyword_extraction': [],
        'adaptive_router': []
    }

    # Initialize evaluation tools
    rouge_scorer_instance = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    stop_words = set(stopwords.words('english'))
    
    # Process conversations from dataset
    conversations_processed = 0
    total_turns_processed = 0
    
    for dialogue_idx, dialogue_sample in enumerate(dataset):
        if conversations_processed >= exp_config.get('max_conversations', 10):
            break

        # Build conversation turns from this dialogue
        conversation_turns = build_conversation_turns(dialogue_sample)
        
        if len(conversation_turns) < 2:
            continue

        logger.info(f"Processing conversation {conversations_processed + 1}, {len(conversation_turns)} turns")
        
        # Simulate multi-turn conversation
        conversation_history = []
        summary_cache = ""
        summary_last_updated_turn = -1
        
        for turn_idx in range(1, min(len(conversation_turns), exp_config.get('max_turns_per_conversation', 20))):
            # Add current turn to history
            current_turn = conversation_turns[turn_idx]
            conversation_history.append(current_turn)
            
            # Ground truth is the current turn
            ground_truth = current_turn
            gt_embedding = None
            
            # Context is everything before current turn
            history_for_context = conversation_history[:-1]
            
            if len(history_for_context) == 0:
                continue
            
            if turn_idx % 5 == 0 or turn_idx == 1:  # Log every 5th turn to reduce output
                logger.info(f"  Turn {turn_idx + 1}/{len(conversation_turns)}: Testing memory methods")
            
            # Method 1: Sliding Window (context build only)
            sw_start = time.time()
            window_size = exp_config['window_size']
            sliding_context = " ".join(history_for_context[-window_size:])
            sw_time = time.time() - sw_start
            
            # Method 2: Summarization (cached, periodic updates)
            sum_start = time.time()
            if len(history_for_context) > exp_config['context_window_size']:
                full_history_text = " ".join(history_for_context)
                # Aggressively limit text length to prevent hanging
                if len(full_history_text) > 300:
                    full_history_text = full_history_text[-300:]  # Take last 300 chars
                try:
                    update_every = max(1, exp_config.get('summary_update_every', 2))
                    should_update_summary = (
                        summary_cache == "" or
                        (turn_idx - summary_last_updated_turn) >= update_every
                    )
                    if should_update_summary:
                        summary_result = summarizer(
                            full_history_text,
                            max_length=20,  # Very short summary
                            min_length=5,
                            do_sample=False,
                            truncation=True
                        )
                        summary_cache = summary_result[0]['summary_text']
                        summary_last_updated_turn = turn_idx
                    summary_context = summary_cache
                except Exception as e:
                    logger.warning(f"Summarization failed: {e}, using sliding window")
                    summary_context = sliding_context
            else:
                summary_context = sliding_context
            sum_time = time.time() - sum_start
            
            # Method 3: Full History (with truncation, context build only)
            fh_start = time.time()
            full_history_text = " ".join(history_for_context)
            # Limit text length before encoding
            if len(full_history_text) > 1000:
                full_history_text = full_history_text[-1000:]
            full_history_limit = min(exp_config['max_history_tokens'], model_input_max_length)
            encoded = conv_tokenizer.encode(
                full_history_text,
                return_tensors='pt',
                truncation=True,
                max_length=full_history_limit
            )
            if encoded.shape[1] > full_history_limit:
                truncated = encoded[:, -full_history_limit:]
                full_context = conv_tokenizer.decode(truncated[0], skip_special_tokens=True)
            else:
                full_context = full_history_text
            fh_time = time.time() - fh_start
            
            # Method 4: Entity Extraction (context build only)
            ee_start = time.time()
            all_history_text = " ".join(history_for_context)
            # Limit text length for spaCy processing
            if len(all_history_text) > 1000:
                all_history_text = all_history_text[-1000:]
            try:
                doc = nlp(all_history_text)
                entities = [ent.text for ent in doc.ents if ent.label_ in ["PERSON", "ORG", "GPE", "NORP", "PRODUCT", "EVENT", "LOC"]]
                unique_entities = list(dict.fromkeys(entities))[:10]  # Limit entities
                if unique_entities:
                    entity_context = "Key entities: " + ", ".join(unique_entities) + ". Recent context: " + sliding_context
                else:
                    entity_context = sliding_context
            except Exception as e:
                logger.warning(f"Entity extraction failed: {e}, using sliding window")
                entity_context = sliding_context
            ee_time = time.time() - ee_start
            
            # Method 5: Keyword Extraction (context build only)
            kw_start = time.time()
            try:
                # Limit text length for keyword extraction
                kw_text = all_history_text
                if len(kw_text) > 1000:
                    kw_text = kw_text[-1000:]
                word_tokens = word_tokenize(kw_text.lower())
                keywords = [w for w in word_tokens if w not in stop_words and w.isalpha() and len(w) > 2]
                # Count frequency and get top keywords
                keyword_counts = Counter(keywords)
                top_keywords = [word for word, _ in keyword_counts.most_common(min(exp_config['top_keywords'], 10))]
                if top_keywords:
                    keyword_context = "Keywords: " + ", ".join(top_keywords) + ". Recent context: " + sliding_context
                else:
                    keyword_context = sliding_context
            except Exception as e:
                logger.warning(f"Keyword extraction failed: {e}, using sliding window")
                keyword_context = sliding_context
            kw_time = time.time() - kw_start
            
            # Single batched generation for all memory methods
            batched_contexts = {
                'sliding_window': sliding_context,
                'summarization': summary_context,
                'full_history': full_context,
                'entity_extraction': entity_context,
                'keyword_extraction': keyword_context
            }
            adaptive_context, _router_meta = build_adaptive_router_context(
                history_for_context,
                batched_contexts,
                turn_idx + 1,
                exp_config
            )
            batched_contexts['adaptive_router'] = adaptive_context
            gen_start = time.time()
            responses = generate_responses_batch(
                conv_model,
                conv_tokenizer,
                batched_contexts,
                exp_config['response_max_new_tokens'],
                device,
                context_char_limit=context_char_limit,
                model_input_max_length=model_input_max_length
            )
            shared_gen_time = time.time() - gen_start
            per_method_gen_time = shared_gen_time / max(1, len(batched_contexts))
            turn_timings['sliding_window'].append(sw_time + per_method_gen_time)
            turn_timings['summarization'].append(sum_time + per_method_gen_time)
            turn_timings['full_history'].append(fh_time + per_method_gen_time)
            turn_timings['entity_extraction'].append(ee_time + per_method_gen_time)
            turn_timings['keyword_extraction'].append(kw_time + per_method_gen_time)
            turn_timings['adaptive_router'].append(per_method_gen_time)
            if shared_gen_time > 5:
                logger.warning(f"Batched generation took {shared_gen_time:.2f}s on turn {turn_idx + 1}")
            
            # Evaluate all responses
            for method, response in responses.items():
                if not response or len(response.strip()) == 0:
                    # Empty response gets zero scores
                    all_scores[method].append({'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0})
                    continue
                
                # SSA Score (Semantic Similarity)
                try:
                    if gt_embedding is None:
                        gt_embedding = ssa_model.encode(ground_truth, convert_to_tensor=True, show_progress_bar=False)
                    resp_embedding = ssa_model.encode(response, convert_to_tensor=True, show_progress_bar=False)
                    ssa_score = util.pytorch_cos_sim(gt_embedding, resp_embedding).item()
                except Exception as e:
                    logger.warning(f"SSA calculation failed for {method}: {e}")
                    ssa_score = 0.0
                
                # BLEU Score
                try:
                    bleu_score = sacrebleu.sentence_bleu(response, [ground_truth]).score / 100.0
                except Exception as e:
                    logger.warning(f"BLEU calculation failed for {method}: {e}")
                    bleu_score = 0.0
                
                # ROUGE Score
                try:
                    rouge_scores = rouge_scorer_instance.score(ground_truth, response)
                    rouge_score = rouge_scores['rouge1'].fmeasure
                except Exception as e:
                    logger.warning(f"ROUGE calculation failed for {method}: {e}")
                    rouge_score = 0.0
                
                score_entry = {
                    'ssa': ssa_score,
                    'bleu': bleu_score,
                    'rouge': rouge_score,
                    'turn_number': turn_idx + 1,  # Track which turn this is
                    'turn_position': 'early' if turn_idx < 5 else ('middle' if turn_idx < 15 else 'late')
                }
                all_scores[method].append(score_entry)
                turn_by_turn_scores[method].append(score_entry)
            
            total_turns_processed += 1
        
        conversations_processed += 1
    
    # Calculate average scores
    def calculate_averages(scores_list):
        if not scores_list:
            return {'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0}
        return {
            'ssa': sum(s['ssa'] for s in scores_list) / len(scores_list),
            'bleu': sum(s['bleu'] for s in scores_list) / len(scores_list),
            'rouge': sum(s['rouge'] for s in scores_list) / len(scores_list)
        }
    
    # Calculate reliability metrics (variance, percentile gaps) as per Laban et al.
    def calculate_reliability_metrics(scores_list, metric='ssa'):
        if not scores_list or len(scores_list) < 2:
            return {'variance': 0.0, 'std_dev': 0.0, 'percentile_90': 0.0, 'percentile_10': 0.0, 'unreliability': 0.0}
        values = [s[metric] for s in scores_list]
        sorted_values = sorted(values)
        mean_val = sum(values) / len(values)
        variance = sum((x - mean_val) ** 2 for x in values) / len(values)
        std_dev = variance ** 0.5
        percentile_90 = sorted_values[int(len(sorted_values) * 0.9)] if len(sorted_values) > 0 else 0.0
        percentile_10 = sorted_values[int(len(sorted_values) * 0.1)] if len(sorted_values) > 0 else 0.0
        unreliability = percentile_90 - percentile_10  # Gap between 90th and 10th percentile
        return {
            'variance': variance,
            'std_dev': std_dev,
            'percentile_90': percentile_90,
            'percentile_10': percentile_10,
            'unreliability': unreliability
        }
    
    # Analyze performance by turn position (early/middle/late)
    def analyze_by_turn_position(scores_list):
        if not scores_list:
            return {'early': {}, 'middle': {}, 'late': {}}
        early_scores = [s for s in scores_list if s.get('turn_position') == 'early']
        middle_scores = [s for s in scores_list if s.get('turn_position') == 'middle']
        late_scores = [s for s in scores_list if s.get('turn_position') == 'late']
        return {
            'early': calculate_averages(early_scores) if early_scores else {'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0},
            'middle': calculate_averages(middle_scores) if middle_scores else {'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0},
            'late': calculate_averages(late_scores) if late_scores else {'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0}
        }
    
    # Calculate performance degradation (comparing early vs late turns)
    def calculate_degradation(scores_list):
        if not scores_list:
            return {'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0}
        early_scores = [s for s in scores_list if s.get('turn_position') == 'early']
        late_scores = [s for s in scores_list if s.get('turn_position') == 'late']
        if not early_scores or not late_scores:
            return {'ssa': 0.0, 'bleu': 0.0, 'rouge': 0.0}
        early_avg = calculate_averages(early_scores)
        late_avg = calculate_averages(late_scores)
        return {
            'ssa': early_avg['ssa'] - late_avg['ssa'],
            'bleu': early_avg['bleu'] - late_avg['bleu'],
            'rouge': early_avg['rouge'] - late_avg['rouge']
        }

    results = {
        'experiment_name': exp_config.get('experiment_name', 'default_experiment'),
        'timestamp': datetime.now().isoformat(),
        'config': exp_config,
        'model_name': (model_metadata or {}).get('model_name', exp_config.get('model_name')),
        'model_label': (model_metadata or {}).get('label', exp_config.get('model_name')),
        'is_instruction_tuned': (model_metadata or {}).get('is_instruction_tuned', False),
        'results': {method: calculate_averages(scores) for method, scores in all_scores.items()},
        'sample_count': total_turns_processed,
        'conversations_processed': conversations_processed,
        'timings': {method: sum(times) for method, times in turn_timings.items()},
        # New research-based metrics
        'turn_by_turn': {method: scores for method, scores in turn_by_turn_scores.items()},
        'reliability_metrics': {
            method: {
                'ssa': calculate_reliability_metrics(scores, 'ssa'),
                'bleu': calculate_reliability_metrics(scores, 'bleu'),
                'rouge': calculate_reliability_metrics(scores, 'rouge')
            }
            for method, scores in all_scores.items()
        },
        'performance_by_turn_position': {
            method: analyze_by_turn_position(scores)
            for method, scores in all_scores.items()
        },
        'performance_degradation': {
            method: calculate_degradation(scores)
            for method, scores in all_scores.items()
        }
    }
    
    logger.info(f"Experiment {results['experiment_name']} completed.")
    logger.info(f"  Processed {conversations_processed} conversations, {total_turns_processed} turns")
    logger.info(f"  Total time: {sum(results['timings'].values()):.2f}s")
    
    return results

def main():
    """Main function to run all experiments."""
    # Download NLTK data if needed
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    
    # Load optional reproducibility manifest and seed protocol.
    manifest = load_repro_manifest()
    run_seed = 42
    if manifest and isinstance(manifest.get("seed"), int):
        run_seed = manifest["seed"]
    set_global_seed(run_seed)
    logger.info(f"Run seed fixed to: {run_seed}")

    # Load shared evaluation tools
    logger.info("Loading shared tools...")
    device = select_device()
    logger.info(f"Using device: {device}")

    try:
        summarizer = pipeline("summarization", model=config.DEFAULT_CONFIG['summarizer_model'], device=0 if device == 'cuda' else -1)
        ssa_model = SentenceTransformer(config.DEFAULT_CONFIG['embedding_model'])

        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.error("spaCy English model not found. Please run: python -m spacy download en_core_web_sm")
            return []
        logger.info("Shared tools loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading shared tools: {e}")
        return []
    
    # Run experiments
    all_results = []
    configurations = resolve_configurations(manifest)

    model_suite = getattr(config, 'MODERN_MODEL_SUITE', [])
    if not model_suite:
        model_suite = [{
            'label': 'single_model_fallback',
            'model_name': config.DEFAULT_CONFIG['model_name'],
            'is_instruction_tuned': False
        }]
    max_models_per_run = getattr(config, 'RUN_SETTINGS', {}).get('max_models_per_run')
    if manifest and isinstance(manifest.get("max_models_per_run"), int):
        max_models_per_run = manifest["max_models_per_run"]
    if isinstance(max_models_per_run, int) and max_models_per_run > 0:
        model_suite = model_suite[:max_models_per_run]

    for model_spec in model_suite:
        model_name = model_spec['model_name']
        logger.info(f"\n{'#' * 60}")
        logger.info(f"Loading conversation model: {model_spec.get('label', model_name)}")
        logger.info(f"{'#' * 60}\n")

        try:
            conv_tokenizer = AutoTokenizer.from_pretrained(model_name)
            if conv_tokenizer.pad_token is None:
                conv_tokenizer.pad_token = conv_tokenizer.eos_token or conv_tokenizer.unk_token

            conv_model = AutoModelForCausalLM.from_pretrained(model_name)
            conv_model.eval()
            if device in ('cuda', 'mps'):
                conv_model = conv_model.to(device)
            # Avoid repetitive warnings for legacy sampling fields when using greedy decode.
            conv_model.generation_config.temperature = None
            conv_model.generation_config.top_p = None
            conv_model.generation_config.top_k = None
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            continue

        models = (conv_tokenizer, conv_model, summarizer, ssa_model, nlp)

        for conf in configurations:
            conf = conf.copy()
            conf['seed'] = run_seed
            if manifest:
                conf['protocol_id'] = manifest.get("protocol_id", "phase1")
            logger.info(f"\n{'='*60}")
            logger.info(f"Running experiment: {conf['experiment_name']} | model: {model_name}")
            logger.info(f"{'='*60}\n")

            try:
                dataset = load_dataset(conf['dataset_name'], split=conf['dataset_split'])
                results = run_experiment(conf, models, dataset, device, model_metadata=model_spec)
                all_results.append(results)
            except Exception as e:
                logger.error(f"Error running experiment {conf['experiment_name']} on {model_name}: {e}")
                continue

    # Save results
    with open('all_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info("\nAll experiments finished. Results saved to all_results.json")
    
    return all_results

if __name__ == "__main__":
    main()
