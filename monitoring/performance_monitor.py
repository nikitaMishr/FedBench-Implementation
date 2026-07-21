"""
performance_monitor.py

Measure execution time for training,
evaluation and communication.
"""

import time


class PerformanceMonitor:
    """
    Performance timing utilities.
    """

    _start_time = None

    _training_time = 0.0

    @classmethod
    def start(cls):
        """
        Start timer.
        """
        cls._start_time = time.perf_counter()

    @classmethod
    def stop(cls):
        """
        Stop timer.
        """
        if cls._start_time is None:
            raise RuntimeError("Timer was not started.")

        cls._training_time = (
            time.perf_counter() - cls._start_time
        )

        cls._start_time = None

        return cls._training_time

    @classmethod
    def get_training_time(cls):
        """
        Return last measured training time.
        """
        return cls._training_time