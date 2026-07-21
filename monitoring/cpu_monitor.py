"""
cpu_monitor.py

Monitor CPU utilization.
"""

import psutil


class CPUMonitor:
    """CPU monitoring utilities."""

    @staticmethod
    def get_cpu_usage(interval: float = 1.0) -> float:
        """
        Return CPU usage percentage.
        """
        return psutil.cpu_percent(interval=interval)

    @staticmethod
    def get_cpu_count() -> int:
        """
        Return logical CPU core count.
        """
        return psutil.cpu_count(logical=True)