"""Whole-device utilization samples with timestamps for the paired speed request windows."""

from contextlib import contextmanager
import subprocess
import os


@contextmanager
def monitor(directory):
    with (directory / "gpu.csv").open("w") as log:
        cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm",
            "--format=csv,nounits",
            "--loop-ms=100",
            *(
                ["-i", os.environ["CUDA_VISIBLE_DEVICES"]]
                if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
                else []
            ),
        ]
        sampler = subprocess.Popen(cmd, stdout=log, stderr=subprocess.DEVNULL)
        try:
            yield
        finally:
            sampler.terminate()
            sampler.wait()
