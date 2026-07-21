"""
communicator.py

Communication monitoring utilities for FedBench.

This module records communication statistics
between clients and the Flower server.

It does NOT replace Flower networking.
Instead, it measures communication overhead
for benchmarking purposes.
"""

import time


class Communicator:
    """
    Communication statistics collector.
    """

    def __init__(self):

        self.reset_statistics()

    # ---------------------------------------------------------
    # Connection
    # ---------------------------------------------------------

    def connect(self):
        """
        Record connection start.
        """

        self.connection_time = time.perf_counter()

    def disconnect(self):
        """
        Record connection end.
        """

        if self.connection_time is not None:

            self.total_connection_time += (
                time.perf_counter()
                - self.connection_time
            )

            self.connection_time = None

    # ---------------------------------------------------------
    # Data Transfer
    # ---------------------------------------------------------

    def record_sent(self, data):
        """
        Record bytes sent.
        """

        if data is None:
            return

        self.bytes_sent += len(
            str(data).encode("utf-8")
        )

    def record_received(self, data):
        """
        Record bytes received.
        """

        if data is None:
            return

        self.bytes_received += len(
            str(data).encode("utf-8")
        )

    # ---------------------------------------------------------
    # Latency
    # ---------------------------------------------------------

    def start_latency_timer(self):
        """
        Start latency timer.
        """

        self.latency_start = time.perf_counter()

    def stop_latency_timer(self):
        """
        Stop latency timer.
        """

        if self.latency_start is None:
            return

        latency = (
            time.perf_counter()
            - self.latency_start
        )

        self.total_latency += latency

        self.latency_start = None

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def get_statistics(self):
        """
        Return communication statistics.
        """

        return {

            "bytes_sent": self.bytes_sent,

            "bytes_received": self.bytes_received,

            "connection_time": round(
                self.total_connection_time,
                4,
            ),

            "latency": round(
                self.total_latency,
                4,
            ),

        }

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset_statistics(self):
        """
        Reset all counters.
        """

        self.bytes_sent = 0

        self.bytes_received = 0

        self.total_connection_time = 0

        self.total_latency = 0

        self.connection_time = None

        self.latency_start = None