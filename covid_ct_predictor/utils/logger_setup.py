import logging
import os
from datetime import datetime

def setup_logger(name: str, results_dir: str = "results"):
    """Set up a logger with file and stream handlers."""
    os.makedirs(results_dir, exist_ok=True)
    log_filename = f"covid_ct_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join(results_dir, log_filename)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Stream handler
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger 