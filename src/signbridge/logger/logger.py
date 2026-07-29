import logging
import sys
from pathlib import Path
from signbridge.constants.paths import LOGS_DIR

def setup_logger(name: str, log_file: str = "signbridge.log", level: int = logging.INFO) -> logging.Logger:
    """
    Configures and returns a logger instance.
    
    Args:
        name (str): Name of the logger.
        log_file (str): Name of the log file.
        level (int): Logging level.
        
    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if logger.hasHandlers():
        return logger
        
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console Handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    # File Handler
    log_path = LOGS_DIR / log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    return logger
