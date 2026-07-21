"""
exceptions.py

Custom exceptions used throughout the project.
"""


class FedBenchError(Exception):
    """Base exception."""
    pass


class ConfigurationError(FedBenchError):
    """Configuration related errors."""
    pass


class DatasetError(FedBenchError):
    """Dataset related errors."""
    pass


class ModelError(FedBenchError):
    """Model related errors."""
    pass


class CommunicationError(FedBenchError):
    """Communication related errors."""
    pass


class MonitoringError(FedBenchError):
    """Monitoring related errors."""
    pass


class ONNXConversionError(FedBenchError):
    """ONNX conversion errors."""
    pass