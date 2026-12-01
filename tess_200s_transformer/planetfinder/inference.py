"""Shared helpers: device and precision selection, scoring a split, checkpoint I/O."""
from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import LightCurveDataset, Split
from .model import PlanetTransformer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(device: torch.device):
    """bfloat16 on GPUs that support it (A100, L4), float16 on older ones (T4), none on CPU."""
    if device.type != "cuda":
        return None
    # Native bfloat16 needs compute capability 8.0+ (A100, L4). On a T4 (7.5) PyTorch can emulate
    # it, but slowly, so check the hardware directly rather than torch.cuda.is_bf16_supported().
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def autocast(device: torch.device, dtype):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def score_split(model: torch.nn.Module, split: Split, device: torch.device, batch_size: int = 64,
                num_workers: int = 0) -> np.ndarray:
    """Planet probability for every row of a split. Halves the batch size if the GPU runs out of memory."""
    model.eval()
    dtype = amp_dtype(device)
    while True:
        try:
            loader = DataLoader(LightCurveDataset(split), batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=device.type == "cuda")
            scores = []
            for x, _ in loader:
                with autocast(device, dtype):
                    logits = model(x.to(device, non_blocking=True))
                scores.append(torch.sigmoid(logits.float()).cpu().numpy())
            return np.concatenate(scores)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            torch.cuda.empty_cache()
            print(f"GPU out of memory while scoring; retrying with batch size {batch_size}", flush=True)


def save_checkpoint(path: Path, payload: dict) -> None:
    """Write to a temporary file, then rename, so a disconnect never leaves a half-written file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_model(checkpoint: Path, device: torch.device):
    """Rebuild the model from a checkpoint. Returns (model, config, checkpoint payload)."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(payload["config"])
    model = PlanetTransformer.from_config(cfg)
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), cfg, payload
