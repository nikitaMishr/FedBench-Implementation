"""
strategy.py

FedAvg strategy configuration for FedBench.
"""

from flwr.server.strategy import FedAvg

from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE
from utils.logger import Logger

logger = Logger.get_logger(__name__)

config = ConfigLoader(CONFIG_FILE).load()


# ---------------------------------------------------------
# Evaluation Metrics Aggregation
# ---------------------------------------------------------

def weighted_average(metrics):
    """
    Aggregate evaluation metrics.
    """

    if len(metrics) == 0:
        return {}

    total_examples = sum(
        num_examples
        for num_examples, _ in metrics
    )

    accuracy = sum(
        num_examples * metric["accuracy"]
        for num_examples, metric in metrics
    ) / total_examples

    return {
        "accuracy": accuracy,
    }


# ---------------------------------------------------------
# Training Metrics Aggregation
# ---------------------------------------------------------

def weighted_fit_metrics(metrics):
    """
    Aggregate metrics returned by clients after local training.
    """

    if len(metrics) == 0:
        return {}

    total_examples = sum(
        num_examples
        for num_examples, _ in metrics
    )

    aggregated = {}

    keys = [
        "loss",
        "accuracy",
        "training_time",
        "cpu_percent",
        "memory_percent",
    ]

    for key in keys:

        values = [
            (
                num_examples,
                metric[key],
            )
            for num_examples, metric in metrics
            if key in metric
        ]

        if len(values) == 0:
            continue

        aggregated[key] = sum(
            n * value
            for n, value in values
        ) / total_examples

    return aggregated


# ---------------------------------------------------------
# FedAvg Strategy
# ---------------------------------------------------------

def get_strategy():
    """
    Create and return the FedAvg strategy.
    """

    logger.info("Initializing FedAvg strategy...")

    strategy = FedAvg(

        fraction_fit=1.0,

        fraction_evaluate=1.0,

        min_fit_clients=config["clients"]["min_fit_clients"],

        min_evaluate_clients=config["clients"]["min_fit_clients"],

        min_available_clients=config["clients"]["min_available_clients"],

        fit_metrics_aggregation_fn=weighted_fit_metrics,

        evaluate_metrics_aggregation_fn=weighted_average,

    )

    logger.info("FedAvg strategy initialized.")

    return strategy