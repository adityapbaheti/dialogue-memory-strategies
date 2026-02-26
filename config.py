"""
Configuration file for the conversational AI experiment.
"""

# Model suite for external-validity experiments.
# These are modern, instruction-tuned checkpoints with manageable size.
MODERN_MODEL_SUITE = [
    {
        'label': 'Qwen2.5-0.5B-Instruct',
        'model_name': 'Qwen/Qwen2.5-0.5B-Instruct',
        'is_instruction_tuned': True
    },
    {
        'label': 'TinyLlama-1.1B-Chat',
        'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
        'is_instruction_tuned': True
    }
]

# Runtime controls for local iteration speed.
RUN_SETTINGS = {
    'max_models_per_run': 1
}

# Fast configuration for local/dev runs.
FAST_CONFIG = {
    'model_name': 'Qwen/Qwen2.5-0.5B-Instruct',
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-MiniLM-L6-v2',
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:8]',
    'max_conversations': 8,
    'max_turns_per_conversation': 12,
    'context_window_size': 5,
    'window_size': 4,
    'max_history_tokens': 512,
    'top_keywords': 20,
    'summarization_max_length': 60,
    'summarization_min_length': 15,
    'response_max_new_tokens': 12,
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'fast_modern_eval',
    'results_file': 'fast_modern_eval_results.json',
    'verbose': True
}

# Default configuration
DEFAULT_CONFIG = {
    'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-MiniLM-L6-v2',
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:50]',
    'max_conversations': 50,
    'max_turns_per_conversation': 20,
    'context_window_size': 5,
    'window_size': 3,
    'max_history_tokens': 512,
    'top_keywords': 20,
    'summarization_max_length': 100,
    'summarization_min_length': 20,
    'response_max_new_tokens': 100,
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'conversation_context_comparison',
    'results_file': 'experiment_results.txt',
    'verbose': True
}

# Configuration for more extensive experiments
EXTENDED_CONFIG = {
    'model_name': 'Qwen/Qwen2.5-0.5B-Instruct',  # Modern instruction-tuned baseline
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-mpnet-base-v2',  # More accurate embedding model
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:200]',
    'max_conversations': 200,
    'max_turns_per_conversation': 30,
    'context_window_size': 8,  # Larger context window
    'window_size': 5,  # Larger sliding window
    'max_history_tokens': 768,  # More tokens for full history
    'top_keywords': 30,  # More keywords
    'summarization_max_length': 150,
    'summarization_min_length': 30,
    'response_max_new_tokens': 100,
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'extended_conversation_analysis',
    'results_file': 'extended_experiment_results.txt',
    'verbose': True
}

# Maximum conversation length configuration
MAX_LENGTH_CONFIG = {
    'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',  # Modern small instruction model
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-MiniLM-L6-v2',
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:100]',
    'max_conversations': 100,
    'max_turns_per_conversation': 50,  # Maximum turns per conversation
    'context_window_size': 10,  # Larger context window for longer context
    'window_size': 7,  # Larger sliding window
    'max_history_tokens': 1024,  # More tokens for full history
    'top_keywords': 50,  # More keywords
    'summarization_max_length': 200,
    'summarization_min_length': 50,
    'response_max_new_tokens': 100,
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'maximum_length_conversation_analysis',
    'results_file': 'max_length_experiment_results.json',
    'verbose': True
}

# Lightweight configuration for quick tests
LIGHT_CONFIG = {
    'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-MiniLM-L6-v2',
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:50]',  # 50 conversations for comprehensive testing
    'max_conversations': 50,  # Number of conversations to process
    'max_turns_per_conversation': 50,  # Increased turns per conversation for longer conversations
    'context_window_size': 8,  # Increased context window for longer conversations
    'window_size': 5,  # Increased sliding window
    'max_history_tokens': 1024,  # More tokens for full history
    'top_keywords': 30,  # More keywords
    'summarization_max_length': 100,
    'summarization_min_length': 20,
    'response_max_new_tokens': 20,  # Very reduced to prevent hanging
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'comprehensive_test',
    'results_file': 'comprehensive_test_results.txt',
    'verbose': True
}

# Extended multi-turn conversation analysis (aligned with research abstract)
# Focus: Context retention, coherence, and user intent across extended interactions
EXTENDED_MULTI_TURN_CONFIG = {
    'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-MiniLM-L6-v2',
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:75]',  # More conversations for statistical significance
    'max_conversations': 75,  # Increased for better analysis
    'max_turns_per_conversation': 60,  # Extended conversations to test context drift
    'context_window_size': 10,  # Larger context window for better retention
    'window_size': 7,  # Larger sliding window
    'max_history_tokens': 1536,  # Extended token limit for full history method
    'top_keywords': 40,  # More keywords for better extraction
    'summarization_max_length': 150,  # Longer summaries for better context
    'summarization_min_length': 40,
    'response_max_new_tokens': 20,  # Kept low to prevent hanging
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'extended_multiturn_analysis',
    'results_file': 'extended_multiturn_results.txt',
    'verbose': True
}

# High-turn conversation stress test - Testing memory limits at extreme lengths
HIGH_TURN_STRESS_TEST = {
    'model_name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    'summarizer_model': 'sshleifer/distilbart-cnn-6-6',
    'embedding_model': 'all-MiniLM-L6-v2',
    'dataset_name': 'blended_skill_talk',
    'dataset_split': 'train[:100]',  # More conversations for robust data
    'max_conversations': 100,  # Comprehensive testing
    'max_turns_per_conversation': 80,  # Extremely long conversations
    'context_window_size': 12,  # Very large context window
    'window_size': 8,  # Large sliding window
    'max_history_tokens': 2048,  # Maximum token limit
    'top_keywords': 50,  # Maximum keywords
    'summarization_max_length': 200,  # Very long summaries
    'summarization_min_length': 50,
    'response_max_new_tokens': 20,  # Kept low to prevent hanging
    'evaluation_metrics': ['ssa', 'bleu', 'rouge'],
    'experiment_name': 'high_turn_stress_test',
    'results_file': 'high_turn_stress_test_results.txt',
    'verbose': True
}