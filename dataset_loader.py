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

