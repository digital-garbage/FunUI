"""pytest plugin: run the suite on the CPU, so it works on a machine without a GPU.

    PYTHONPATH=tools python -m pytest -p cpuforce
"""
import os


def pytest_configure(config):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
