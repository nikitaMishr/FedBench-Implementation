"""
logger.py

Central logging utility.

Author: FedBench Reproduction
"""

import logging

from pathlib import Path

import colorlog

from utils.constants import (
    LOG_DIR,
    LOG_FILE,
    LOG_FORMAT,
    DATE_FORMAT,
)


class Logger:

    _configured = False

    @classmethod
    def configure(cls):

        if cls._configured:
            return

        LOG_DIR.mkdir(exist_ok=True)

        formatter = logging.Formatter(
            LOG_FORMAT,
            datefmt=DATE_FORMAT,
        )

        file_handler = logging.FileHandler(LOG_FILE)

        file_handler.setFormatter(formatter)

        console_handler = colorlog.StreamHandler()

        console_handler.setFormatter(
            colorlog.ColoredFormatter(
                "%(log_color)s"
                + LOG_FORMAT,
                datefmt=DATE_FORMAT,
            )
        )

        logging.basicConfig(
            level=logging.INFO,
            handlers=[
                file_handler,
                console_handler,
            ],
        )

        cls._configured = True

    @staticmethod
    def get_logger(name: str):

        Logger.configure()

        return logging.getLogger(name)