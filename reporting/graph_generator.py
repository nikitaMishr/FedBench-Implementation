"""
graph_generator.py

Generate benchmark graphs.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class GraphGenerator:

    def __init__(self, results_dir="results"):

        self.results_dir = Path(results_dir)

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.csv_file = (
            self.results_dir /
            "system_metrics.csv"
        )

    # ---------------------------------------------------
    # Line Plot for every client
    # ---------------------------------------------------

    def generate_multi_plot(
        self,
        df,
        metric,
        ylabel,
        filename,
    ):

        plt.figure(figsize=(9, 5))

        for client in sorted(
            df["client_id"].unique()
        ):

            client_df = (
                df[df["client_id"] == client]
                .sort_values("round_number")
            )

            plt.plot(
                client_df["round_number"],
                client_df[metric],
                marker="o",
                linewidth=2,
                label=client_df["device_name"].iloc[0],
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

        # ------------------------------------------------
        # Basic Line Graphs
        # ------------------------------------------------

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

        self.generate_multi_plot(
            df,
            "bytes_sent",
            "Bytes Sent",
            "bytes_sent.png",
        )

        self.generate_multi_plot(
            df,
            "bytes_received",
            "Bytes Received",
            "bytes_received.png",
        )

        # ------------------------------------------------
        # Total Bytes
        # ------------------------------------------------

        df["total_bytes"] = (
            df["bytes_sent"]
            + df["bytes_received"]
        )

        self.generate_multi_plot(
            df,
            "total_bytes",
            "Total Bytes Transmitted",
            "total_bytes.png",
        )

        # ------------------------------------------------
        # Communication Cost vs Accuracy
        # ------------------------------------------------

        plt.figure(figsize=(8, 5))

        for client in sorted(
            df["client_id"].unique()
        ):

            client_df = df[
                df["client_id"] == client
            ]

            plt.scatter(
                client_df["total_bytes"],
                client_df["accuracy"],
                label=client_df["device_name"].iloc[0],
            )

        plt.xlabel(
            "Communication Cost (Bytes)"
        )
        plt.ylabel("Accuracy")
        plt.title(
            "Communication Cost vs Accuracy"
        )
        plt.grid(True)
        plt.legend()

        plt.savefig(
            self.results_dir
            / "communication_cost_vs_accuracy.png",
            dpi=300,
        )

        plt.close()

        # ------------------------------------------------
        # Training Time vs Accuracy
        # ------------------------------------------------

        plt.figure(figsize=(8, 5))

        for client in sorted(
            df["client_id"].unique()
        ):

            client_df = df[
                df["client_id"] == client
            ]

            plt.scatter(
                client_df["training_time"],
                client_df["accuracy"],
                label=client_df["device_name"].iloc[0],
            )

        plt.xlabel("Training Time (s)")
        plt.ylabel("Accuracy")
        plt.title(
            "Training Time vs Accuracy"
        )
        plt.grid(True)
        plt.legend()

        plt.savefig(
            self.results_dir
            / "training_time_vs_accuracy.png",
            dpi=300,
        )

        plt.close()

        # ------------------------------------------------
        # Cumulative Communication vs Accuracy
        # ------------------------------------------------

        df["cumulative_comm"] = (
            df.groupby("client_id")[
                "total_bytes"
            ].cumsum()
        )

        plt.figure(figsize=(8, 5))

        for client in sorted(
            df["client_id"].unique()
        ):

            client_df = df[
                df["client_id"] == client
            ]

            plt.plot(
                client_df["cumulative_comm"],
                client_df["accuracy"],
                marker="o",
                label=client_df["device_name"].iloc[0],
            )

        plt.xlabel(
            "Cumulative Communication (Bytes)"
        )
        plt.ylabel("Accuracy")
        plt.title(
            "Cumulative Communication vs Accuracy"
        )
        plt.grid(True)
        plt.legend()

        plt.savefig(
            self.results_dir
            / "cumulative_communication_vs_accuracy.png",
            dpi=300,
        )

        plt.close()

        # ------------------------------------------------
        # Client Accuracy vs Global Accuracy
        # ------------------------------------------------

        global_accuracy = (
            df.groupby("round_number")[
                "accuracy"
            ].mean()
        )

        plt.figure(figsize=(9, 5))

        plt.plot(
            global_accuracy.index,
            global_accuracy.values,
            color="black",
            linewidth=3,
            label="Global Accuracy",
        )

        for client in sorted(
            df["client_id"].unique()
        ):

            client_df = df[
                df["client_id"] == client
            ]

            plt.plot(
                client_df["round_number"],
                client_df["accuracy"],
                marker="o",
                label=client_df["device_name"].iloc[0],
            )

        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.title(
            "Client Accuracy vs Global Accuracy"
        )
        plt.grid(True)
        plt.legend()

        plt.savefig(
            self.results_dir
            / "client_vs_global_accuracy.png",
            dpi=300,
        )

        plt.close()

        # ------------------------------------------------
        # Training Time Distribution
        # ------------------------------------------------

        training = (
            df.groupby("device_name")[
                "training_time"
            ].mean()
        )

        plt.figure(figsize=(8, 5))

        training.plot(kind="bar")

        plt.ylabel(
            "Average Training Time (s)"
        )
        plt.title(
            "Training Time Distribution"
        )

        plt.tight_layout()

        plt.savefig(
            self.results_dir
            / "training_time_distribution.png",
            dpi=300,
        )

        plt.close()