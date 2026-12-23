"""Names of the devices that genotype products run on, and what the machine has.

Reading a name imports nothing beyond the standard library, so a command line can check --device before the numerical
libraries start.
"""
from __future__ import annotations

import argparse
from typing import Sequence


class DeviceError(RuntimeError):
    """The GPUs that were asked for cannot be used here."""


def parse_device(value):
    """The canonical form of a --device value: cpu, auto, cuda, or cuda:N with one or more GPU numbers."""
    text = str(value).strip().lower()
    if text in ("cpu", "auto", "cuda"):
        return text
    kind, _, listed = text.partition(":")
    numbers = listed.split(",")
    if kind == "cuda" and all(number.isascii() and number.isdigit() for number in numbers):
        numbers = [str(int(number)) for number in numbers]
        if len(set(numbers)) == len(numbers):
            return "cuda:" + ",".join(numbers)
    raise ValueError(f"device must be cpu, auto, cuda, or cuda:N (several GPUs: cuda:0,1); got {value!r}")


def device_name(value):
    """argparse type for --device."""
    try:
        return parse_device(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


DEVICE_HELP = ("where the genotype products run: cpu (default), cuda (every NVIDIA GPU this job can see), cuda:0 or "
               "cuda:0,1 (those GPUs), or auto (the GPUs if there are any, else the CPU)")


def resolve_devices(request: str = "cpu") -> tuple[str, ...]:
    """The GPUs that a --device value names, as ("cuda:0", ...): none for "cpu", every GPU the process can see for
    "cuda", the same or none for "auto", and those listed for "cuda:0" or "cuda:0,1"."""
    name = parse_device(request)
    if name == "cpu":
        return ()
    from .products_cuda import gpu_count
    count = gpu_count(required=name != "auto")
    listed = name.partition(":")[2]
    numbers = [int(number) for number in listed.split(",")] if listed else range(count)
    if listed and max(numbers) >= count:
        raise DeviceError(f"this process sees {count} GPU{'s' * (count != 1)}, numbered from 0")
    return tuple(f"cuda:{number}" for number in numbers)


def choose_devices(request: str, unsupported: Sequence[str], log) -> tuple[str, ...]:
    """The GPUs of a --device value for a run with these features that GPUs do not support: "auto" then stays on the
    CPU, and a request for GPUs is refused. Logs what was chosen."""
    devices = resolve_devices(request)
    if devices and unsupported:
        if parse_device(request) != "auto":
            raise ValueError(f"--device {request} does not support {', '.join(unsupported)}. Use --device cpu.")
        log(f"[device] {', '.join(unsupported)} runs on the CPU; the GPUs are not used.")
        return ()
    if devices:
        log(f"[device] genotype products on {', '.join(devices)}")
    return devices


def free_device_memory(devices: Sequence[str]) -> int:
    """Free bytes on the GPU of `devices` that has the least."""
    if not devices:
        return 0
    from .products_cuda import free_memory
    return min(free_memory(int(device.partition(":")[2] or 0)) for device in devices)
