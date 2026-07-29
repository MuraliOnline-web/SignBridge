"""
run_training.py

Orchestrates the training pipeline execution for SignBridge.
Loads the training configuration and launches the appropriate pipeline.
"""

import sys
import logging
from signbridge.constants import CONFIG_DIR
from signbridge.utils.config_utils import load_yaml_config
from signbridge.training import run_training_static

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_training")

def main():
    logger.info("Loading training configuration...")
    try:
        config = load_yaml_config(CONFIG_DIR / "training.yaml")
    except Exception as e:
        logger.error(f"Failed to load training configuration: {e}")
        sys.exit(1)
        
    logger.info("Launching Static Training Pipeline...")
    try:
        run_training_static(config)
        logger.info("Training Pipeline Completed Successfully.")
    except Exception as e:
        logger.error(f"Training Pipeline Failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
