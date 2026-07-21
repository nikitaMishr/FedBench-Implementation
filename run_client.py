#run_client.py

import argparse

from client.client import start_client

parser = argparse.ArgumentParser()

parser.add_argument(
    "--client-id",
    type=int,
    required=True,
)

parser.add_argument(
    "--server-ip",
    type=str,
    required=True,
    help="IP address of Flower Server",
)

args = parser.parse_args()

start_client(
    client_id=args.client_id,
    server_ip=args.server_ip,
)