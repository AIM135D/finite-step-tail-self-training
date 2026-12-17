"""Bind run outputs to the registered workstation or an explicit Linux data root."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys


def output_directory(config):
    output = Path(config["output"])
    if os.name == "nt":
        if output.drive.casefold() != "d:":
            raise ValueError("Workstation outputs belong on the registered data drive")
        return output
    if sys.platform != "linux" or not output.is_absolute() or "data_root" not in config:
        raise ValueError("Use the workstation or specify an absolute Linux output and data root")
    root = Path(config["data_root"]).resolve(strict=True)
    destination = output.resolve()
    if not root.is_dir() or destination == root or not destination.is_relative_to(root):
        raise ValueError("Run outputs must be inside the registered Linux data root")
    return destination


def bound_input(config, source_config, name):
    """Resolve a relocated input without editing the hash-pinned source configuration."""
    binding = config.get("bound_inputs")
    return Path(source_config[name] if binding is None else binding[name])


def controlled_gpu_guard(config):
    """Use the explicitly pinned host guard, with the legacy workstation entry."""
    if os.name == "nt" and "gpu_lock_source" not in config:
        import launch
        return launch
    path = Path(config["gpu_lock_source"]).resolve(strict=True) / "launch.py"
    if sha256(path.read_bytes()).hexdigest() != config["gpu_lock_sha256"]:
        raise ValueError("The registered device guard changed")
    spec = spec_from_file_location("controlled_gpu",path)
    guard = module_from_spec(spec)
    spec.loader.exec_module(guard)
    return guard
