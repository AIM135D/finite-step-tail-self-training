"""Provide the single-device research queue guard on an assigned Linux host."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
from subprocess import run


def selected_uuid():
    value = os.environ["RSI_GPU_UUID"]
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", value):
        raise ValueError("Supply the physical CUDA GPU UUID from the host inventory")
    return value


def call_smi(query, fields):
    request = ["nvidia-smi", "--id=" + selected_uuid(), f"--query-{query}={fields}", "--format=csv,noheader,nounits"]
    trace = run(request, text=True, capture_output=True, timeout=12, check=True)
    return trace.stdout.strip()


@contextmanager
def gpu_lock():
    directory = Path(os.environ["RSI_GPU_LOCK_DIR"]).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Choose the one shared GPU lock directory for the research host")
    lock = directory / f"rsi-{selected_uuid()}.lock"
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    with os.fdopen(os.open(lock, flags, 0o600), "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another research process holds this GPU slot") from error
        yield


def verify_gpu():
    record = call_smi("gpu", "uuid,name,driver_version,memory.total,memory.free,utilization.gpu")
    uuid, name, driver, total, free, busy = [field.strip() for field in record.split(",")]
    if uuid != selected_uuid():
        raise ValueError("The observed device differs from the assigned GPU")
    active = call_smi("compute-apps", "pid,used_gpu_memory")
    if active:
        raise RuntimeError("The assigned device already has a CUDA compute process")
    if int(free) < int(os.environ["RSI_GPU_MIN_FREE_MIB"]):
        raise RuntimeError("The assigned device does not meet this batch's configured memory bound")
    return {"device": {"uuid": uuid, "name": name, "driver": driver, "memory_total_mib": int(total),
                       "memory_free_mib": int(free), "utilization_pct": int(busy)}, "compute_processes": []}
