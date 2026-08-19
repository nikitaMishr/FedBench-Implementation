"""
client.py

Flower NumPy Client implementation for FedBench.

This module:
- Loads the local dataset partition
- Loads the CNN model
- Trains locally
- Evaluates locally
- Exchanges parameters with the Flower server
"""

from collections import OrderedDict
from typing import List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from datasets.fashion_mnist import FashionMNISTLoader
from models.fashion_mnist_cnn import FashionMNISTCNN
from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE
from utils.device import DeviceManager
from utils.logger import Logger
from monitoring.performance_monitor import PerformanceMonitor
from monitoring.collector import MetricsCollector

from datetime import datetime
from reporting.metrics import ExperimentMetrics
from reporting.report_builder import ReportBuilder
from proxy.proxy import FedBenchProxy

# ---------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------

logger = Logger.get_logger(__name__)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

app_config = ConfigLoader(CONFIG_FILE).load()

ACTIVE_EXPERIMENT = app_config["experiment"]["active"]

EXPERIMENT = app_config[ACTIVE_EXPERIMENT]

DEVICE = DeviceManager.get_device()

# ---------------------------------------------------------------------
# Loss Function
# ---------------------------------------------------------------------

criterion = nn.CrossEntropyLoss()

# ---------------------------------------------------------------------
# ReportBuilder object
# ---------------------------------------------------------------------

report_builder = ReportBuilder()


# ---------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------

def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """
    Convert model parameters into NumPy arrays for Flower.
    """

    return [
        parameter.detach().cpu().numpy()
        for parameter in model.state_dict().values()
    ]


def set_parameters(
    model: nn.Module,
    parameters: List[np.ndarray],
) -> None:
    """
    Load parameters received from the Flower server.
    """

    params_dict = zip(
        model.state_dict().keys(),
        parameters,
    )

    state_dict = OrderedDict(
        {
            key: torch.tensor(value)
            for key, value in params_dict
        }
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def train(
    model: nn.Module,
    train_loader,
    epochs: int,
    global_parameters=None,
    proximal_mu: float = 0.0,
):

    model.train()

    optimizer = optim.Adam(
        model.parameters(),
        lr=EXPERIMENT["learning_rate"],
    )

    # ---------------------------------------------------------
    # Prepare global parameters for FedProx
    # ---------------------------------------------------------

    global_params = None

    if global_parameters is not None:

        global_params = [
            torch.tensor(
                param,
                dtype=torch.float32,
                device=DEVICE,
            )
            for param in global_parameters
        ]

    average_loss = 0
    accuracy = 0

    for epoch in range(epochs):

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            # -------------------------------------------------
            # Normal local training loss
            # -------------------------------------------------

            loss = criterion(outputs, labels)

            # -------------------------------------------------
            # FedProx proximal regularization
            # -------------------------------------------------

            if (
                proximal_mu > 0
                and global_params is not None
            ):

                proximal_term = 0.0

                for local_param, global_param in zip(
                    model.parameters(),
                    global_params,
                ):

                    proximal_term += torch.sum(
                        (local_param - global_param) ** 2
                    )

                loss = (
                    loss
                    + (proximal_mu / 2)
                    * proximal_term
                )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                (predicted == labels)
                .sum()
                .item()
            )

        accuracy = 100 * correct / total

        average_loss = (
            running_loss / len(train_loader)
        )

        logger.info(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Accuracy: {accuracy:.2f}%"
        )

    return average_loss, accuracy


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def test(
    model: nn.Module,
    test_loader,
) -> Tuple[float, float]:
    """
    Evaluate the local model.
    """

    model.eval()

    loss = 0.0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            batch_loss = criterion(outputs, labels)

            loss += batch_loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = correct / total

    average_loss = loss / len(test_loader)

    logger.info(
        f"Evaluation | Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy * 100:.2f}%"
    )

    return average_loss, accuracy


# ---------------------------------------------------------------------
# Flower Client
# ---------------------------------------------------------------------

class FlowerClient(fl.client.NumPyClient):

    def __init__(self, client_id: int):

        self.client_id = client_id

        device_info = app_config["clients"]["devices"][client_id]

        self.device_name = device_info["device_name"]

        self.device_type = device_info["device_type"]

        # ---------------------------------------------------------
        # Communication Proxy
        # ---------------------------------------------------------

        self.proxy = FedBenchProxy()

        self.proxy.connect()


        self.model = FashionMNISTCNN().to(DEVICE)

        self.train_loader, self.test_loader = FashionMNISTLoader(

            batch_size=EXPERIMENT["batch_size"],

            num_clients=app_config["clients"]["total_clients"],

            client_id=client_id,

        ).load()

        logger.info(
            f"Client {client_id} initialized."
        )

    # -------------------------------------------------------------
    # Flower API
    # -------------------------------------------------------------

    def get_parameters(self, config):

        logger.info(
            f"Client {self.client_id}: Sending parameters."
        )

        return get_parameters(self.model)

    def fit(self, parameters, config):

        logger.info(
            f"Client {self.client_id}: Starting local training."
        )

        self.proxy.reset()


        performance = PerformanceMonitor()
        performance.start()

        parameters = self.proxy.receive(parameters)

        set_parameters(
            self.model,
            parameters,
        )

        training_loss, training_accuracy = train(
            self.model,
            self.train_loader,
            epochs=EXPERIMENT["local_epochs"],
            global_parameters=parameters,
            proximal_mu=EXPERIMENT.get(
                "proximal_mu",
                0.0,
            ),
        )


        training_time = performance.stop()

        metrics = MetricsCollector.collect()
        metrics["training_time"] = training_time

        loss, accuracy = test(
            self.model,
            self.test_loader,
        )

        fit_metrics = {

            "client_id": self.client_id,

            "device_name": self.device_name,

            "device_type": self.device_type,

            "loss": float(training_loss),

            "accuracy": float(training_accuracy),

            "cpu_percent": float(metrics["cpu_percent"]),

            "memory_percent": float(metrics["memory_percent"]),

            "training_time": float(metrics["training_time"]),

            "bytes_sent": float(metrics["bytes_sent"]),

            "bytes_received": float(metrics["bytes_received"]),

            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

            "server_round": config.get("server_round", 0),
        }

        # ---------------------------------------------------------
        # Proxy Communication Metrics
        # ---------------------------------------------------------

        proxy_stats = self.proxy.get_statistics()

        logger.info("=" * 50)
        logger.info("Proxy Statistics")

        for key, value in proxy_stats.items():
            logger.info(f"{key}: {value}")

        logger.info("=" * 50)

        logger.info("=" * 60)
        logger.info(f"Client {self.client_id} Monitoring Metrics")
        logger.info("=" * 60)

        for key, value in metrics.items():
            logger.info(f"{key:<20}: {value}")

        logger.info("=" * 60)

        

        round_number = config.get(
            "server_round",
            0,
        )


        logger.info(
            f"Client {self.client_id}: Training finished."
        )

        updated_parameters = get_parameters(self.model)

        updated_parameters = self.proxy.send(updated_parameters)

        return (

            updated_parameters,

            len(self.train_loader.dataset),

            fit_metrics,

        )

    def evaluate(self, parameters, config):

        logger.info(
            f"Client {self.client_id}: Evaluating model."
        )

        parameters = self.proxy.receive(parameters)

        set_parameters(
            self.model,
            parameters,
        )

        loss, accuracy = test(

            self.model,

            self.test_loader,

        )

        return (

            float(loss),

            len(self.test_loader.dataset),

            {

                "accuracy": float(accuracy),

            },

        )
    
    def __del__(self):

        try:
            self.proxy.disconnect()

        except Exception:
            pass
    
# ---------------------------------------------------------------------
# Client Startup
# ---------------------------------------------------------------------

def start_client(
    client_id: int,
    server_ip: str,
):
    """
    Initialize and start a Flower NumPy client.
    """

    logger.info("=" * 60)
    logger.info(f"Starting Client {client_id}")
    logger.info("=" * 60)

    client = FlowerClient(client_id)

    fl.client.start_numpy_client(
        server_address=(
            f"{server_ip}:"
            f"{app_config['server']['port']}"
        ),
        client=client,
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="FedBench Flower Client"
    )

    parser.add_argument(
        "--client-id",
        type=int,
        required=True,
        help="Client ID (0,1,2...)",
    )

    args = parser.parse_args()

    start_client(args.client_id)