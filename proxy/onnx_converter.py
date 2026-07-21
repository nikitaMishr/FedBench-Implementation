"""
onnx_converter.py

Convert PyTorch models to ONNX format.

The exported ONNX model can later be used
on Android devices, Raspberry Pi,
or any ONNX Runtime supported platform.
"""

from pathlib import Path

import torch
import onnx

from utils.logger import Logger

logger = Logger.get_logger(__name__)


class ONNXConverter:
    """
    Convert PyTorch models into ONNX format.
    """

    def __init__(self):

        self.output_dir = Path("onnx_models")

        self.output_dir.mkdir(
            exist_ok=True
        )

    # ---------------------------------------------------------
    # Export
    # ---------------------------------------------------------

    def export(
        self,
        model,
        input_shape,
        model_name="model",
    ):
        """
        Export a PyTorch model to ONNX.
        """

        model.eval()

        dummy_input = torch.randn(*input_shape)

        output_path = (
            self.output_dir /
            f"{model_name}.onnx"
        )

        torch.onnx.export(

            model,

            dummy_input,

            output_path,

            export_params=True,

            opset_version=18,

            do_constant_folding=True,

            input_names=["input"],

            output_names=["output"],

            dynamic_axes={

                "input": {0: "batch_size"},

                "output": {0: "batch_size"},

            },

        )

        logger.info(
            f"ONNX model exported to {output_path}"
        )

        return output_path

    # ---------------------------------------------------------
    # Verify
    # ---------------------------------------------------------

    def verify(
        self,
        model_path,
    ):
        """
        Verify exported ONNX model.
        """

        model = onnx.load(model_path)

        onnx.checker.check_model(model)

        logger.info(
            "ONNX model verification successful."
        )

        return True