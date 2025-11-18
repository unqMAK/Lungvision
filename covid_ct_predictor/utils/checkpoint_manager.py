import json
import logging

def save_checkpoint(checkpoint_file, state):
    try:
        with open(checkpoint_file, 'w') as f:
            json.dump(state, f, indent=4)
        logging.info(f"Checkpoint saved: {checkpoint_file}")
    except Exception as e:
        logging.error(f"Error saving checkpoint: {e}")

def load_checkpoint(checkpoint_file):
    try:
        with open(checkpoint_file, 'r') as f:
            state = json.load(f)
        logging.info(f"Checkpoint loaded: {checkpoint_file}")
        return state
    except Exception as e:
        logging.error(f"Error loading checkpoint: {e}")
        return None 