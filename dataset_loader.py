"""
Dataset loader for multiple dialogue benchmarks.
Supports: MultiWOZ, DSTC, ConvAI, blended_skill_talk, DailyDialog
Aligned with research diagram workflow.
"""

from datasets import load_dataset
import logging

logger = logging.getLogger(__name__)

def extract_turns_blended_skill(dialogue_sample):
    """Extract conversation turns from blended_skill_talk dataset."""
    turns = []
    
    # Start with previous utterances if available
    if dialogue_sample.get("previous_utterance"):
        for utterance in dialogue_sample["previous_utterance"]:
            if utterance and len(utterance.strip()) > 0:
                turns.append(utterance.strip())
    
    # Add free messages as turns
    if dialogue_sample.get("free_messages"):
        for message in dialogue_sample["free_messages"]:
            if message and len(message.strip()) > 0:
                turns.append(message.strip())
    
    return turns

def extract_turns_multiwoz(dialogue_sample):
    """Extract conversation turns from MultiWOZ dataset."""
    turns = []
    
    try:
        # MultiWOZ has 'turns' field with 'utterance' in each turn
        if 'turns' in dialogue_sample:
            for turn in dialogue_sample['turns']:
                if 'utterance' in turn and turn['utterance']:
                    turns.append(turn['utterance'].strip())
        # Alternative structure: direct dialogue field
        elif 'dialogue' in dialogue_sample:
            for turn in dialogue_sample['dialogue']:
                if isinstance(turn, dict) and 'text' in turn:
                    turns.append(turn['text'].strip())
                elif isinstance(turn, str):
                    turns.append(turn.strip())
    except Exception as e:
        logger.warning(f"Error extracting MultiWOZ turns: {e}")
    
    return turns

def extract_turns_daily_dialog(dialogue_sample):
    """Extract conversation turns from DailyDialog dataset."""
    turns = []
    
    try:
        # DailyDialog has 'dialog' field which is a list of utterances
        if 'dialog' in dialogue_sample:
            for utterance in dialogue_sample['dialog']:
                if utterance and len(utterance.strip()) > 0:
                    turns.append(utterance.strip())
        # Alternative: 'dialogue' field
        elif 'dialogue' in dialogue_sample:
            for utterance in dialogue_sample['dialogue']:
                if utterance and len(utterance.strip()) > 0:
                    turns.append(utterance.strip())
    except Exception as e:
        logger.warning(f"Error extracting DailyDialog turns: {e}")
    
    return turns

def extract_turns_convai(dialogue_sample):
    """Extract conversation turns from ConvAI dataset."""
    turns = []
    
    try:
        # ConvAI typically has 'dialog' or 'thread' structure
        if 'dialog' in dialogue_sample:
            for turn in dialogue_sample['dialog']:
                if isinstance(turn, dict):
                    # Look for 'text' or 'utterance' field
                    text = turn.get('text') or turn.get('utterance')
                    if text:
                        turns.append(text.strip())
                elif isinstance(turn, str) and turn.strip():
                    turns.append(turn.strip())
        elif 'thread' in dialogue_sample:
            for message in dialogue_sample['thread']:
                if isinstance(message, str) and message.strip():
                    turns.append(message.strip())
    except Exception as e:
        logger.warning(f"Error extracting ConvAI turns: {e}")
    
    return turns

def load_dialogue_dataset(dataset_name, split='train[:100]'):
    """
    Load a dialogue dataset and return it with appropriate extraction method.
    
    Args:
        dataset_name: Name of the dataset (e.g., 'blended_skill_talk', 'multi_woz_v22', 'daily_dialog')
        split: Dataset split to load (e.g., 'train[:100]')
    
    Returns:
        tuple: (dataset, extraction_function)
    """
    logger.info(f"Loading dataset: {dataset_name}, split: {split}")
    
    try:
        if dataset_name == 'blended_skill_talk':
            dataset = load_dataset('blended_skill_talk', split=split)
            return dataset, extract_turns_blended_skill
        
        elif dataset_name in ['multi_woz_v22', 'multiwoz']:
            # MultiWOZ v2.2 is the latest version
            dataset = load_dataset('multi_woz_v22', split=split)
            return dataset, extract_turns_multiwoz
        
        elif dataset_name == 'daily_dialog':
            dataset = load_dataset('daily_dialog', split=split)
            return dataset, extract_turns_daily_dialog
        
        elif dataset_name in ['conv_ai', 'convai', 'convai2']:
            # ConvAI2 is available on HuggingFace
            dataset = load_dataset('conv_ai_2', split=split)
            return dataset, extract_turns_convai
        
        else:
            logger.error(f"Unknown dataset: {dataset_name}")
            # Fallback to blended_skill_talk
            logger.info("Falling back to blended_skill_talk dataset")
            dataset = load_dataset('blended_skill_talk', split=split)
            return dataset, extract_turns_blended_skill
    
    except Exception as e:
        logger.error(f"Error loading dataset {dataset_name}: {e}")
        logger.info("Falling back to blended_skill_talk dataset")
        dataset = load_dataset('blended_skill_talk', split=split)
        return dataset, extract_turns_blended_skill

def get_conversation_turns(dialogue_sample, extraction_func):
    """
    Extract turns from a dialogue sample using the provided extraction function.
    
    Args:
        dialogue_sample: A single dialogue sample from the dataset
        extraction_func: Function to extract turns from this dataset format
    
    Returns:
        list: List of conversation turns (strings)
    """
    turns = extraction_func(dialogue_sample)
    
    # Filter out empty or very short turns
    turns = [t for t in turns if len(t) > 2]
    
    return turns

def preprocess_and_clean_dataset(dataset, extraction_func, max_conversations=100, min_turns=3):
    """
    Preprocess and clean dataset according to diagram workflow:
    "Preprocessing & Cleaning (Filter noise, normalize turns)"
    
    Args:
        dataset: HuggingFace dataset
        extraction_func: Function to extract turns
        max_conversations: Maximum number of conversations to process
        min_turns: Minimum number of turns required for a conversation
    
    Returns:
        list: List of cleaned conversation turn lists
    """
    logger.info("Preprocessing and cleaning dataset...")
    cleaned_conversations = []
    processed_count = 0
    
    for dialogue_sample in dataset:
        if processed_count >= max_conversations:
            break
        
        turns = get_conversation_turns(dialogue_sample, extraction_func)
        
        # Filter: must have minimum turns
        if len(turns) < min_turns:
            continue
        
        # Clean and normalize each turn
        cleaned_turns = []
        for turn in turns:
            # Remove excessive whitespace
            cleaned_turn = ' '.join(turn.split())
            
            # Skip if turn is too short after cleaning
            if len(cleaned_turn) < 3:
                continue
            
            cleaned_turns.append(cleaned_turn)
        
        # Only add if we still have enough turns after cleaning
        if len(cleaned_turns) >= min_turns:
            cleaned_conversations.append(cleaned_turns)
            processed_count += 1
    
    logger.info(f"Preprocessed {len(cleaned_conversations)} conversations from dataset")
    return cleaned_conversations

# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test each dataset
    datasets_to_test = [
        ('blended_skill_talk', 'train[:5]'),
        ('multi_woz_v22', 'train[:5]'),
        ('daily_dialog', 'train[:5]'),
    ]
    
    for dataset_name, split in datasets_to_test:
        print(f"\n{'='*60}")
        print(f"Testing dataset: {dataset_name}")
        print(f"{'='*60}")
        
        try:
            dataset, extract_func = load_dialogue_dataset(dataset_name, split)
            conversations = preprocess_and_clean_dataset(dataset, extract_func, max_conversations=3)
            
            print(f"Loaded {len(conversations)} conversations")
            for i, conv in enumerate(conversations[:2]):  # Show first 2
                print(f"\nConversation {i+1}: {len(conv)} turns")
                for j, turn in enumerate(conv[:5]):  # Show first 5 turns
                    print(f"  Turn {j+1}: {turn[:80]}{'...' if len(turn) > 80 else ''}")
        
        except Exception as e:
            print(f"Error testing {dataset_name}: {e}")
