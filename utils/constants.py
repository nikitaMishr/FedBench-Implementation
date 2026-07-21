"""
constants.py

Central location for project-wide constants.
"""

from pathlib import Path

# =============================================================================
# Project Paths
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = PROJECT_ROOT / "configs"

LOG_DIR = PROJECT_ROOT / "logs"

DATASET_DIR = PROJECT_ROOT / "datasets"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

REPORT_DIR = PROJECT_ROOT / "reporting"

CONFIG_FILE = CONFIG_DIR / "config.yaml"

# =============================================================================
# Network
# =============================================================================

DEFAULT_SERVER_HOST = "0.0.0.0"

DEFAULT_SERVER_PORT = 8080

# =============================================================================
# Models
# =============================================================================

MODELS = {
    "fashion_mnist": "fashion_mnist_cnn",
    "sleep_apnea": "sleep_apnea_cnn",
}

# =============================================================================
# Datasets
# =============================================================================

DATASETS = {
    "fashion_mnist": "fashion_mnist",
    "sleep_apnea": "sleep_apnea",
}

# =============================================================================
# Monitoring
# =============================================================================

MONITORING_TYPES = {
    "cpu": "cpu",
    "memory": "memory",
    "network": "network",
}

# =============================================================================
# Logging
# =============================================================================

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

LOG_FILE = LOG_DIR / "fedbench.log"