"""Read the same single-device inventory as the native MuxRT host."""
from contextlib import contextmanager
import json
import os
from threading import Lock
from pathlib import Path
import re
import subprocess


class CudaDevice:
    def __init__(self, host):
        self.probe = Path(host).resolve(strict=True).with_name("muxrt-cuda-probe")
        rows = self._read("inventory")
        if len(rows) != 1:
            raise ValueError("expected one local NVIDIA GPU")
        self.queue, info = next(iter(rows.items()))
        if not re.fullmatch(r"cuda:GPU-[a-zA-Z0-9-]+", self.queue) or not isinstance(info, dict):
            raise ValueError("invalid CUDA inventory")
        self.uuid = self.queue.split(":", 1)[1]
        props = self._read("fingerprint", self.uuid)
        arch = props.get("arch")
        name, driver = props.get("device"), props.get("driver")
        if (props.get("vendor") != "nvidia" or not isinstance(arch, str)
                or not re.fullmatch(r"sm_[1-9][0-9]+", arch)
                or any(not isinstance(s, str) or not s.strip() for s in (name, driver))
                or arch != info.get("arch") or driver != info.get("driver")
                or type(info.get("capacity")) is not int or info["capacity"] < 1):
            raise ValueError("invalid or inconsistent CUDA fingerprint")
        # Preserve the v1 policy wire format for existing offline measurements.
        self.label = f"{name}, {driver}"
        self.hardware = f"{self.label}, {arch[3:-1]}.{arch[-1]}"

    def _read(self, *args):
        try:
            data = json.loads(subprocess.check_output([self.probe, *args], timeout=5))
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"cannot run {self.probe.name} {args[0]} beside the host") from error
        if not isinstance(data, dict):
            raise ValueError("expected a CUDA probe object")
        return data

    def processes(self):
        return self._processes(self._read("usage", self.uuid))

    @staticmethod
    def _processes(rows):
        if not isinstance(rows, dict) or any(not re.fullmatch(r"[1-9][0-9]*", pid) or type(size) is not int or size < 0
               for pid, size in rows.items()):
            raise ValueError("invalid CUDA process sample")
        return {int(pid): size for pid, size in rows.items()}

    @contextmanager
    def monitor(self):
        """Keep NVML in the CUDA plugin, including during high-rate sampling."""
        from .wire import channel, receive

        with channel([self.probe, "monitor", self.uuid], shutdown=5) as proc:
            if receive(proc, 5)[0] != dict(queue=self.queue, unit="bytes"):
                raise ValueError("CUDA monitor device or unit mismatch")
            lock = Lock()

            def sample(pgid):
                # The background poller and explicit endpoint samples share a pipe.
                with lock:
                    proc.stdin.write(b"\n")
                    proc.stdin.flush()
                    rows = self._processes(receive(proc, 5)[0])
                total = 0
                for pid, size in rows.items():
                    try:
                        if os.getpgid(pid) == pgid:
                            total += size
                    except ProcessLookupError:
                        pass
                return total

            yield sample


def hardware(host):
    return CudaDevice(host).hardware
