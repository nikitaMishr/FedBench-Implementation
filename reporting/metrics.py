"""
metrics.py

Defines the experiment metrics collected
during federated learning.
"""

from dataclasses import dataclass, asdict


@dataclass
class ExperimentMetrics:
    """
    Stores one experiment record.
    """

    round_number: int

    client_id: int

    device_name: str

    device_type: str

    loss: float

    accuracy: float

    cpu_percent: float

    memory_percent: float

    training_time: float

    bytes_sent: int

    bytes_received: int

    timestamp: str

    def to_dict(self):
        """
        Convert metrics to dictionary.
        """
        return asdict(self)