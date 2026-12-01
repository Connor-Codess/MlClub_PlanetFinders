"""Training configuration.

Defaults follow Salinas et al. (2025, arXiv:2502.07542) wherever the paper gives a value. Settings
the paper does not specify, or that we changed for 200 s data, are marked "not in the paper".
Every scalar field can be overridden on the command line, e.g. `--d-model 256 --lr 5e-4`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class Config:
    # Data
    data: str = "nyu-planet-finders/tess-ffi-200s-train"  # Hugging Face dataset id or local folder
    cache_dir: str = "hf_cache"                           # where downloaded dataset files are kept
    output_dir: str = "runs/run1"                         # checkpoints, logs and metrics
    max_rows: int = 0                                     # cap rows per split (0 = all); for smoke tests

    # Model
    d_model: int = 512          # embedding size (paper: 512)
    n_layers: int = 4           # transformer encoder layers (paper: 4)
    n_heads: int = 4            # attention heads (paper: 4)
    ff_dim: int = 2048          # feed-forward width inside each layer (not in the paper; PyTorch default)
    dropout: float = 0.1        # (paper: 0.1)
    conv_kernels: tuple = (9, 5)   # two conv embedding layers (paper: two)
    conv_strides: tuple = (4, 2)   # total stride 8: ~11,300 cadences -> ~1,400 tokens (not in the paper)

    # Optimization
    batch_size: int = 120             # (paper: 120)
    micro_batch_size: int = 40        # split each batch to fit GPU memory; gradients are accumulated.
                                      # Halved automatically if the GPU runs out of memory.
    eval_batch_size: int = 64         # batch size for validation scoring (also halved on out-of-memory)
    iterations_per_epoch: int = 400   # (paper: 400)
    epochs: int = 200                 # (paper: 200)
    lr: float = 1e-3                  # Adam learning rate (paper: 0.001)
    lr_factor: float = 0.8            # cut the learning rate by 20% on a plateau (paper: 20%)
    lr_patience: int = 5              # epochs without improvement before a cut (paper: 5-10)
    warmup_steps: int = 400           # linear learning-rate warm-up (not in the paper)
    grad_clip: float = 1.0            # gradient-norm clipping (not in the paper)
    early_stop_patience: int = 0      # stop after this many epochs without improvement (0 = off)
    max_hours: float = 0.0            # stop cleanly after this many hours (0 = no limit)
    checkpoint_every: int = 200       # save a resumable checkpoint every N steps
    num_workers: int = 2
    seed: int = 0

    # Augmentation (training only)
    aug_prob: float = 0.5          # probability of applying each augmentation
    noise_std_max: float = 0.05    # added noise std drawn from U(0, noise_std_max), in scaled units
    max_segments: int = 4          # split-and-swap cuts into 2..max_segments pieces

    # Classes
    positive_label: str = "planet"
    groups: dict = field(default_factory=lambda: {
        "planet": ["planet"],
        "eclipsing": ["eclipsing_binary", "false_positive"],
        "non_transit": ["non_transit"],
    })

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        known = {f.name for f in dataclasses.fields(cls)}
        values = {k: (tuple(v) if isinstance(v, list) and k.startswith("conv_") else v)
                  for k, v in values.items() if k in known}
        return cls(**values)


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add a --flag for every scalar Config field."""
    for f in dataclasses.fields(Config):
        if f.type in ("int", "float", "str", int, float, str):
            kind = {"int": int, "float": float, "str": str}.get(f.type, f.type)
            parser.add_argument("--" + f.name.replace("_", "-"), type=kind, default=None,
                                help=f"default: {f.default}")
    parser.add_argument("--conv-strides", type=int, nargs="+", default=None,
                        help="strides of the two conv embedding layers, default: 4 2")


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config()
    for f in dataclasses.fields(Config):
        value = getattr(args, f.name, None)
        if value is not None:
            setattr(cfg, f.name, tuple(value) if f.name == "conv_strides" else value)
    return cfg


def save_config(cfg: Config, path) -> None:
    with open(path, "w") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
