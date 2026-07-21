"""
device.py

Device detection utility.
"""

import platform

import torch


class DeviceManager:

    @staticmethod
    def get_device():

        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    @staticmethod
    def summary():

        return {

            "device": "CUDA"
            if torch.cuda.is_available()
            else "CPU",

            "device_name":
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else platform.processor(),

            "operating_system":
            platform.system(),

            "os_version":
            platform.version(),

            "machine":
            platform.machine(),

            "python":
            platform.python_version(),

        }