"""
graph_generator.py

Generate benchmark graphs for every client separately.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class GraphGenerator:

    def __init__(self):

        self.results_dir = Path("results")

        self.csv_file = self.results_dir / "system_metrics.csv"

    # ---------------------------------------------------
    # Multi-device Line Plot
    # ---------------------------------------------------

    def generate_multi_plot(
        self,
        df,
        metric,
        ylabel,
        filename,
    ):

        plt.figure(figsize=(9, 5))

        clients = sorted(df["client_id"].unique())

        for client in clients:

            client_df = (
                df[df["client_id"] == client]
                .sort_values("round_number")
            )

            label = client_df["device_name"].iloc[0]

            plt.plot(
                client_df["round_number"],
                client_df[metric],
                marker="o",
                linewidth=2,
                label=label,
            )

        plt.title(ylabel)

        plt.xlabel("Round")

        plt.ylabel(ylabel)

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            self.results_dir / filename,
            dpi=300,
        )

        plt.close()

    # ---------------------------------------------------
    # Generate All Graphs
    # ---------------------------------------------------

    def generate(self):

        if not self.csv_file.exists():
            return

        df = pd.read_csv(self.csv_file)

        if len(df) == 0:
            return

        self.generate_multi_plot(
            df,
            "accuracy",
            "Accuracy",
            "accuracy.png",
        )

        self.generate_multi_plot(
            df,
            "loss",
            "Loss",
            "loss.png",
        )

        self.generate_multi_plot(
            df,
            "cpu_percent",
            "CPU Usage (%)",
            "cpu_usage.png",
        )

        self.generate_multi_plot(
            df,
            "memory_percent",
            "Memory Usage (%)",
            "memory_usage.png",
        )

        self.generate_multi_plot(
            df,
            "training_time",
            "Training Time (s)",
            "training_time.png",
        )