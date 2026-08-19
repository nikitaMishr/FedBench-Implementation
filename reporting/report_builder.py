"""
report_builder.py

Build benchmark reports in
algorithm-specific CSV, JSON and XML formats,
and generate performance graphs.
"""

import csv
import json
from pathlib import Path

from reporting.metrics import ExperimentMetrics
from reporting.xml_report import XMLReport
from reporting.graph_generator import GraphGenerator

from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE


class ReportBuilder:
    """
    Handles all benchmark report generation
    for the active aggregation algorithm.
    """

    def __init__(self):

        # -----------------------------------------------------
        # Load configuration
        # -----------------------------------------------------

        config = ConfigLoader(CONFIG_FILE).load()

        algorithm = config["experiment"].get(
            "algorithm",
            "fedavg",
        ).lower()

        # -----------------------------------------------------
        # Algorithm-specific results directory
        # -----------------------------------------------------

        self.results_dir = (
            Path("results") / algorithm
        )

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # -----------------------------------------------------
        # Report files
        # -----------------------------------------------------

        self.csv_file = (
            self.results_dir /
            "system_metrics.csv"
        )

        self.json_file = (
            self.results_dir /
            "system_metrics.json"
        )

        # -----------------------------------------------------
        # Report generators
        # -----------------------------------------------------

        self.xml_report = XMLReport(
            output_dir=self.results_dir
        )

        self.graph_generator = GraphGenerator(
            results_dir=self.results_dir
        )

    # ---------------------------------------------------------
    # Cleanup Previous Results
    # ---------------------------------------------------------

    def cleanup(self):
        """
        Delete only old results belonging to
        the currently selected algorithm.

        Results of other algorithms are preserved.
        """

        if not self.results_dir.exists():
            return

        extensions = {
            ".csv",
            ".json",
            ".xml",
            ".png",
            ".jpg",
            ".jpeg",
            ".pdf",
        }

        for file in self.results_dir.iterdir():

            if (
                file.is_file()
                and file.suffix.lower()
                in extensions
            ):
                file.unlink()

    # ---------------------------------------------------------
    # CSV Report
    # ---------------------------------------------------------

    def save_csv(
        self,
        metrics: ExperimentMetrics,
    ):

        data = metrics.to_dict()

        file_exists = self.csv_file.exists()

        with open(
            self.csv_file,
            "a",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=data.keys(),
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow(data)

    # ---------------------------------------------------------
    # JSON Report
    # ---------------------------------------------------------

    def save_json(
        self,
        metrics: ExperimentMetrics,
    ):

        data = metrics.to_dict()

        if self.json_file.exists():

            with open(
                self.json_file,
                "r",
                encoding="utf-8",
            ) as file:

                try:
                    content = json.load(file)

                except json.JSONDecodeError:
                    content = []

        else:

            content = []

        content.append(data)

        with open(
            self.json_file,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                content,
                file,
                indent=4,
            )

    # ---------------------------------------------------------
    # XML Report
    # ---------------------------------------------------------

    def save_xml(self):
        """
        Generate XML summary from JSON metrics.
        """

        if not self.json_file.exists():
            return

        with open(
            self.json_file,
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        if len(data) == 0:
            return

        avg_accuracy = sum(
            item["accuracy"]
            for item in data
        ) / len(data)

        avg_loss = sum(
            item["loss"]
            for item in data
        ) / len(data)

        avg_cpu = sum(
            item["cpu_percent"]
            for item in data
        ) / len(data)

        avg_memory = sum(
            item["memory_percent"]
            for item in data
        ) / len(data)

        self.xml_report.generate(
            {
                "accuracy": avg_accuracy,
                "loss": avg_loss,
                "cpu_percent": avg_cpu,
                "memory_percent": avg_memory,
            }
        )

    # ---------------------------------------------------------
    # Save Reports
    # ---------------------------------------------------------

    def save(
        self,
        metrics: ExperimentMetrics,
    ):
        """
        Save one experiment record.
        """

        self.save_csv(metrics)
        self.save_json(metrics)

    # ---------------------------------------------------------
    # Finalize Benchmark
    # ---------------------------------------------------------

    def finalize(self):
        """
        Called once after all FL rounds complete.
        """

        self.save_xml()
        self.graph_generator.generate()