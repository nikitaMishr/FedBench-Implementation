"""
server.py

Flower Server for FedBench.
"""

import flwr as fl
from flwr.server import ServerConfig

from reporting.report_builder import ReportBuilder
from server.strategy import get_strategy
from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE
from utils.logger import Logger

logger = Logger.get_logger(__name__)

config = ConfigLoader(CONFIG_FILE).load()

report_builder = ReportBuilder()


def start_server():
    """
    Start the Flower Federated Learning server.
    """

    host = config["server"]["host"]
    port = config["server"]["port"]

    # ---------------------------------------------
    # Active experiment
    # ---------------------------------------------

    active_experiment = config["experiment"]["active"]

    experiment = config[active_experiment]

    # ---------------------------------------------
    # Cleanup old benchmark reports
    # ---------------------------------------------

    report_builder.cleanup()

    # ---------------------------------------------
    # Flower strategy
    # ---------------------------------------------

    strategy = get_strategy()

    logger.info("=" * 60)
    logger.info("Starting Flower Server...")
    logger.info(f"Experiment    : {active_experiment}")
    logger.info(f"Server Address: {host}:{port}")
    logger.info(f"Rounds        : {experiment['rounds']}")
    logger.info("=" * 60)

    # ---------------------------------------------
    # Start Flower Server
    # ---------------------------------------------

    fl.server.start_server(

        server_address=f"{host}:{port}",

        config=ServerConfig(
            num_rounds=experiment["rounds"],
        ),

        strategy=strategy,

    )

    # ---------------------------------------------
    # Finalize Benchmark
    # ---------------------------------------------

    logger.info("=" * 60)
    logger.info("Training completed.")
    logger.info("Generating benchmark reports...")
    logger.info("=" * 60)

    report_builder.finalize()

    logger.info("=" * 60)
    logger.info("Benchmark completed successfully.")
    logger.info("=" * 60)


if __name__ == "__main__":
    start_server()