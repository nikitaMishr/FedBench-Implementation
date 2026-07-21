from pprint import pprint

from utils.logger import Logger
from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE
from utils.seed import set_seed
from utils.device import DeviceManager


def main():

    # Reproducibility
    set_seed(42)

    # Logger
    logger = Logger.get_logger("FedBench")

    # Load Configuration
    config = ConfigLoader(CONFIG_FILE).load()

    active_experiment = config["experiment"]["active"]

    experiment_config = config[active_experiment]

    logger.info("FedBench initialized successfully.")

    logger.info(f"Active Experiment : {active_experiment}")

    logger.info(
        f"Model : {experiment_config['model']}"
    )

    logger.info(
        f"Dataset : {experiment_config['dataset']}"
    )

    logger.info(
        f"Rounds : {experiment_config['rounds']}"
    )

    logger.info(
        f"Device : {DeviceManager.summary()['device']}"
    )

    pprint(DeviceManager.summary())


if __name__ == "__main__":

    main()