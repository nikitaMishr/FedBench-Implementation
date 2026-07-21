"""
proxy.py

FedBench Communication Proxy.

Acts as an intermediate layer between
Flower Client and Flower Server.

Currently it performs:

- Connection management
- Communication logging
- Communication statistics

Later this class will support:

- ONNX conversion
- Compression
- Network simulation
"""

from proxy.communicator import Communicator
from utils.logger import Logger


logger = Logger.get_logger(__name__)


class FedBenchProxy:
    """
    Communication Proxy for FedBench.
    """

    def __init__(self):

        self.communicator = Communicator()

    # ---------------------------------------------------------
    # Connection
    # ---------------------------------------------------------

    def connect(self):

        logger.info("Proxy connected.")

        self.communicator.connect()

    def disconnect(self):

        self.communicator.disconnect()

        logger.info("Proxy disconnected.")

    # ---------------------------------------------------------
    # Send
    # ---------------------------------------------------------

    def send(self, data):

        logger.info("Sending data through Proxy...")

        self.communicator.start_latency_timer()

        self.communicator.record_sent(data)

        self.communicator.stop_latency_timer()

        return data

    # ---------------------------------------------------------
    # Receive
    # ---------------------------------------------------------

    def receive(self, data):

        logger.info("Receiving data through Proxy...")

        self.communicator.start_latency_timer()

        self.communicator.record_received(data)

        self.communicator.stop_latency_timer()

        return data

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def get_statistics(self):

        return self.communicator.get_statistics()

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset(self):

        self.communicator.reset_statistics()