"""
proxy_manager.py

Manage all FedBench proxies.

Responsible for:

- Registering proxies
- Removing proxies
- Accessing proxies
- Collecting statistics
- Resetting proxies
"""

from proxy.proxy import FedBenchProxy
from utils.logger import Logger


logger = Logger.get_logger(__name__)


class ProxyManager:
    """
    Manages all proxies participating
    in the benchmark.
    """

    def __init__(self):

        self.proxies = {}

    # ---------------------------------------------------------
    # Register
    # ---------------------------------------------------------

    def register_proxy(
        self,
        client_id: int,
    ):

        if client_id in self.proxies:

            logger.warning(
                f"Proxy already exists for Client {client_id}"
            )

            return

        self.proxies[client_id] = FedBenchProxy()

        logger.info(
            f"Registered Proxy for Client {client_id}"
        )

    # ---------------------------------------------------------
    # Remove
    # ---------------------------------------------------------

    def remove_proxy(
        self,
        client_id: int,
    ):

        if client_id not in self.proxies:

            return

        del self.proxies[client_id]

        logger.info(
            f"Removed Proxy for Client {client_id}"
        )

    # ---------------------------------------------------------
    # Get Proxy
    # ---------------------------------------------------------

    def get_proxy(
        self,
        client_id: int,
    ):

        return self.proxies.get(client_id)

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    def get_all_statistics(self):

        statistics = {}

        for client_id, proxy in self.proxies.items():

            statistics[client_id] = proxy.get_statistics()

        return statistics

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset_all(self):

        for proxy in self.proxies.values():

            proxy.reset()

    # ---------------------------------------------------------
    # Number of proxies
    # ---------------------------------------------------------

    def total_proxies(self):

        return len(self.proxies)