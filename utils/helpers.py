"""
helpers.py

Common helper functions used across the project.
"""

from pathlib import Path
from datetime import datetime
import os


def create_directory(path: Path) -> None:
    """
    Create directory if it doesn't exist.
    """
    path.mkdir(parents=True, exist_ok=True)


def ensure_directories(paths: list[Path]) -> None:
    """
    Create multiple directories.
    """
    for path in paths:
        create_directory(path)


def current_timestamp() -> str:
    """
    Returns current timestamp.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def current_time_for_filename() -> str:
    """
    Returns timestamp suitable for filenames.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def file_exists(path: Path) -> bool:
    return path.exists()


def get_file_size(path: Path) -> float:
    """
    Returns file size in MB.
    """
    if not path.exists():
        return 0.0

    return round(os.path.getsize(path) / (1024 * 1024), 2)