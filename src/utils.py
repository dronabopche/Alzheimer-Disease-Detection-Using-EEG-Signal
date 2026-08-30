"""
Utility functions for configuration, reproducibility, and logging.
"""

import os
import random
import yaml
import numpy as np
import torch


def set_seed(seed=42):
    """
    Set random seeds across Python, NumPy, and PyTorch for deterministic execution.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path="configs/config.yaml"):
    """
    Load project configuration from a YAML file.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def ensure_dir(dir_path):
    """
    Ensure that a directory exists, creating parent directories if needed.
    """
    os.makedirs(dir_path, exist_ok=True)
