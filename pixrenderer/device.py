# SPDX-License-Identifier: Apache-2.0
"""Device selection. PyTorch for ROCm presents AMD GPUs as "cuda", so one path serves both vendors."""

from __future__ import annotations

import torch


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """The device to run on. "auto" is the GPU, and an error without one: the CPU has to be asked for by name."""
    if str(device) != "auto":
        return torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU was found by PyTorch (CUDA or ROCm), pass device='cpu' to run without one")
    return torch.device("cuda")


def empty_cache(device: torch.device) -> None:
    """Give unused GPU memory back to the system."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def shares_memory(device: torch.device) -> bool:
    """Whether the GPU uses main memory, as on an APU. Moving tensors to the CPU then frees nothing."""
    return device.type == "cuda" and bool(getattr(torch.cuda.get_device_properties(device), "is_integrated", False))
