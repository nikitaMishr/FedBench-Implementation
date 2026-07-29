"""
strategy.py

FedAvg strategy configuration for FedBench.
Now also collects metrics from ALL clients and
stores them centrally on the SERVER.
"""

from flwr.server.strategy import FedAvg

from reporting.metrics import ExperimentMetrics
from reporting.report_builder import ReportBuilder

from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE
from utils.logger import Logger


logger = Logger.get_logger(__name__)

config = ConfigLoader(CONFIG_FILE).load()

report_builder = ReportBuilder()


# ---------------------------------------------------------
# Evaluation Metrics Aggregation
# ---------------------------------------------------------

def weighted_average(metrics):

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

    if len(metrics) == 0:
        return {}

    total_examples = sum(
        num_examples
        for num_examples, _ in metrics
    )

    # ---------------------------------------------
    # Save EVERY client's metrics
    # ---------------------------------------------

    for num_examples, metric in metrics:

        experiment = ExperimentMetrics(

            round_number=metric["server_round"],

            client_id=metric["client_id"],

            device_name=metric["device_name"],

            device_type=metric["device_type"],

            loss=metric["loss"],

            accuracy=metric["accuracy"],

            cpu_percent=metric["cpu_percent"],

            memory_percent=metric["memory_percent"],

            training_time=metric["training_time"],

            bytes_sent=int(metric["bytes_sent"]),

            bytes_received=int(metric["bytes_received"]),

            timestamp=metric["timestamp"],

        )

        report_builder.save(experiment)

    # ---------------------------------------------
    # Aggregate metrics for Flower History
    # ---------------------------------------------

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
# Send current round number to clients
# ---------------------------------------------------------

def fit_config(server_round: int):

    return {
        "server_round": server_round,
    }


# ---------------------------------------------------------
# FedAvg Strategy
# ---------------------------------------------------------

def get_strategy():

    logger.info("Initializing FedAvg strategy...")

    strategy = FedAvg(

        fraction_fit=1.0,

        fraction_evaluate=1.0,

        min_fit_clients=config["clients"]["min_fit_clients"],

        min_evaluate_clients=config["clients"]["min_fit_clients"],

        min_available_clients=config["clients"]["min_available_clients"],

        fit_metrics_aggregation_fn=weighted_fit_metrics,

        evaluate_metrics_aggregation_fn=weighted_average,

        on_fit_config_fn=fit_config,

    )

    logger.info("FedAvg strategy initialized.")

    return strategy