"""
memory_monitor.py

Monitor system memory.
"""

import psutil


class MemoryMonitor:
    """Memory monitoring utilities."""

    @staticmethod
    def get_memory_usage() -> float:
        """
        Return RAM usage percentage.
        """
        return psutil.virtual_memory().percent

    @staticmethod
    def get_total_memory_gb() -> float:
        """
        Return total RAM in GB.
        """
        return round(
            psutil.virtual_memory().total / (1024 ** 3),
            2,
        )

    @staticmethod
    def get_available_memory_gb() -> float:
        """
        Return available RAM in GB.
        """
        return round(
            psutil.virtual_memory().available / (1024 ** 3),
            2,
        )