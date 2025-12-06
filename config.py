"""
Configuration file for the conversational AI experiment.
"""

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

