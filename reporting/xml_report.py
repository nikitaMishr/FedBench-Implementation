"""
xml_report.py

Generates an XML report describing
the completed benchmark experiment.
"""

import os
import xml.etree.ElementTree as ET

from utils.config_loader import ConfigLoader
from utils.constants import CONFIG_FILE


class XMLReport:

    def __init__(self, output_dir="results"):

        self.config = ConfigLoader(CONFIG_FILE).load()

        self.output_dir = str(output_dir)

        os.makedirs(
            self.output_dir,
            exist_ok=True,
        )

    def generate(self, metrics):

        root = ET.Element("Experiment")

        experiment = self.config["experiment"]["active"]

        exp_cfg = self.config[experiment]

        algorithm = self.config["experiment"].get(
            "algorithm",
            "fedavg",
        )

        ET.SubElement(
            root,
            "ExperimentName",
        ).text = experiment

        ET.SubElement(
            root,
            "Algorithm",
        ).text = algorithm

        ET.SubElement(
            root,
            "Dataset",
        ).text = exp_cfg["dataset"]

        ET.SubElement(
            root,
            "Model",
        ).text = exp_cfg["model"]

        ET.SubElement(
            root,
            "Rounds",
        ).text = str(exp_cfg["rounds"])

        ET.SubElement(
            root,
            "Clients",
        ).text = str(
            self.config["clients"]["total_clients"]
        )

        ET.SubElement(
            root,
            "AverageAccuracy",
        ).text = (
            f"{metrics['accuracy']:.4f}"
        )

        ET.SubElement(
            root,
            "AverageLoss",
        ).text = (
            f"{metrics['loss']:.4f}"
        )

        ET.SubElement(
            root,
            "AverageCPU",
        ).text = (
            f"{metrics['cpu_percent']:.2f}"
        )

        ET.SubElement(
            root,
            "AverageMemory",
        ).text = (
            f"{metrics['memory_percent']:.2f}"
        )

        tree = ET.ElementTree(root)

        tree.write(
            os.path.join(
                self.output_dir,
                "experiment_report.xml",
            ),
            encoding="utf-8",
            xml_declaration=True,
        )