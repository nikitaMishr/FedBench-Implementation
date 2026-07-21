"""
collector.py

Collects all monitoring metrics into a single dictionary.
"""

from monitoring.cpu_monitor import CPUMonitor
from monitoring.memory_monitor import MemoryMonitor
from monitoring.network_monitor import NetworkMonitor
from monitoring.performance_monitor import PerformanceMonitor


class MetricsCollector:
    """
    Collect all benchmark metrics.
    """

    @staticmethod
    def collect():

        cpu_usage = CPUMonitor.get_cpu_usage()

        cpu_cores = CPUMonitor.get_cpu_count()

        memory_usage = MemoryMonitor.get_memory_usage()

        total_memory = MemoryMonitor.get_total_memory_gb()

        available_memory = MemoryMonitor.get_available_memory_gb()

        network = NetworkMonitor.get_network_io()

        training_time = PerformanceMonitor.get_training_time()

        return {

            "cpu_percent": cpu_usage,

            "cpu_cores": cpu_cores,

            "memory_percent": memory_usage,

            "total_memory_gb": total_memory,

            "available_memory_gb": available_memory,

            "bytes_sent": network["bytes_sent"],

            "bytes_received": network["bytes_received"],

            "packets_sent": network["packets_sent"],

            "packets_received": network["packets_received"],

            "training_time": training_time,

        }