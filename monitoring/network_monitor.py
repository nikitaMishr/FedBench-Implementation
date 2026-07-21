"""
network_monitor.py

Monitor network usage.
"""

import psutil


class NetworkMonitor:
    """Network monitoring utilities."""

    @staticmethod
    def get_network_io():
        """
        Return network statistics.
        """
        io = psutil.net_io_counters()

        return {
            "bytes_sent": io.bytes_sent,
            "bytes_received": io.bytes_recv,
            "packets_sent": io.packets_sent,
            "packets_received": io.packets_recv,
        }