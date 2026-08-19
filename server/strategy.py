"""
strategy.py

FedAvg strategy configuration for FedBench.
Now also collects metrics from ALL clients and
stores them centrally on the SERVER.
"""
import torch
from flwr.common import ndarrays_to_parameters

from flwr.server.strategy import (
    FedAvg,
    FedProx,
    FedAdam,
    FedAdagrad,
    FedYogi,
)

from models.fashion_mnist_cnn import FashionMNISTCNN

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
# Helper function to get initial model parameters for the strategy
# ---------------------------------------------------------
def get_initial_parameters():
    model = FashionMNISTCNN()

    ndarrays = [
        val.cpu().numpy()
        for _, val in model.state_dict().items()
    ]

    return ndarrays_to_parameters(ndarrays)

# ---------------------------------------------------------
# FedAvg Strategy
# ---------------------------------------------------------

def get_strategy():

    algorithm = config["experiment"].get(
        "algorithm",
        "fedavg"
    ).lower()

    logger.info(
        f"Initializing aggregation algorithm: {algorithm.upper()}"
    )

    common_args = {
        "fraction_fit": 1.0,
        "fraction_evaluate": 1.0,

        "min_fit_clients":
            config["clients"]["min_fit_clients"],

        "min_evaluate_clients":
            config["clients"]["min_fit_clients"],

        "min_available_clients":
            config["clients"]["min_available_clients"],

        "fit_metrics_aggregation_fn":
            weighted_fit_metrics,

        "evaluate_metrics_aggregation_fn":
            weighted_average,

        "on_fit_config_fn":
            fit_config,
    }

    if algorithm == "fedavg":

        strategy = FedAvg(
            **common_args
        )

    elif algorithm == "fedprox":

        strategy = FedProx(
            proximal_mu=config["experiment"].get(
                "proximal_mu",
                0.01,
            ),
            **common_args
        )

    elif algorithm == "fedadam":

        initial_parameters = get_initial_parameters()

        strategy = FedAdam(
            **common_args,
            initial_parameters=initial_parameters,
            eta=0.1,
            eta_l=0.001,
            beta_1=0.9,
            beta_2=0.99,
            tau=1e-3,
        )

    elif algorithm == "fedadagrad":

        initial_parameters = get_initial_parameters()

        strategy = FedAdagrad(
            **common_args,
            initial_parameters=initial_parameters,
            eta=0.1,
            eta_l=0.001,
            tau=1e-3,
        )

    elif algorithm == "fedyogi":

        initial_parameters = get_initial_parameters()

        strategy = FedYogi(
            **common_args,
            initial_parameters=initial_parameters,
            eta=0.1,
            eta_l=0.001,
            beta_1=0.9,
            beta_2=0.99,
            tau=1e-3,
        )

    else:

        raise ValueError(
            f"Unknown aggregation algorithm: {algorithm}"
        )

    logger.info(
        f"{algorithm.upper()} strategy initialized."
    )

    return strategy