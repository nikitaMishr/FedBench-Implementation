"""
config_loader.py

Loads YAML configuration safely.

Author: FedBench Reproduction
"""

from pathlib import Path
from typing import Dict, Any

import yaml


class ConfigLoader:
    """
    Loads YAML configuration.
    """

    def __init__(self, config_path: Path):

        self.config_path = config_path
        self.config: Dict[str, Any] = {}

    def load(self) -> Dict[str, Any]:

        if not self.config_path.exists():

            raise FileNotFoundError(
                f"Configuration file not found:\n{self.config_path}"
            )

        with open(self.config_path, "r", encoding="utf-8") as file:

            self.config = yaml.safe_load(file)

        return self.config

    def get(self, key: str, default=None):

        return self.config.get(key, default)