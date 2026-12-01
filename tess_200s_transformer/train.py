"""Train the transformer on the TESS 200 s training set.

Examples:
    python train.py --smoke                                  # 2-minute check that everything runs
    python train.py --output-dir runs/run1                   # full training with the paper's settings
    python train.py --output-dir runs/run1 --resume          # continue after a disconnect
    python train.py --output-dir runs/run1 --resume --max-hours 11.5   # stop cleanly before a time limit

Outputs in --output-dir:
    last.pt       resumable checkpoint (model, optimizer, progress), saved every --checkpoint-every steps
    best.pt       model with the best validation AUC-ROC so far
    best_pr.pt    model with the best validation PR-AUC so far (the metric closest to search quality)
    history.csv   one row of metrics per epoch
    config.json   the settings used
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from planetfinder.augment import Augmenter
from planetfinder.config import Config, add_config_arguments, config_from_args, save_config
from planetfinder.data import BalancedBatchSampler, LightCurveDataset, group_indices, load_split
from planetfinder.inference import amp_dtype, autocast, get_device, save_checkpoint, score_split
from planetfinder.metrics import best_f1_threshold, binary_metrics
from planetfinder.model import PlanetTransformer, token_count

# Settings that may change between a run and its resumption; everything else comes from the checkpoint.
RESUMABLE_OVERRIDES = {"data", "cache_dir", "output_dir", "epochs", "max_hours", "num_workers",
                       "checkpoint_every", "early_stop_patience"}
HISTORY_FIELDS = ["epoch", "global_step", "train_loss", "lr", "val_auc_roc", "val_pr_auc", "val_f1",
                  "val_best_f1", "val_best_threshold", "epoch_minutes", "best"]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def parse_args() -> tuple[Config, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--resume", action="store_true", help="continue from <output-dir>/last.pt if it exists")
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the setup")
    args = parser.parse_args()
    cfg = config_from_args(args)
    if args.smoke:
        cfg.max_rows = cfg.max_rows or 300
        cfg.iterations_per_epoch = 3
        cfg.epochs = 2
        cfg.batch_size = 12
        cfg.micro_batch_size = 2
        cfg.eval_batch_size = 4
        cfg.warmup_steps = 2
        cfg.checkpoint_every = 2
        if args.output_dir is None:
            cfg.output_dir = "runs/smoke"
    return cfg, args


def build_state(cfg: Config) -> dict:
    return {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "lr_base": cfg.lr,
            "best_score": -math.inf, "best_pr": -math.inf, "epochs_since_best": 0, "plateau_count": 0}


def previous_best_pr(history: Path) -> float:
    """Highest validation PR-AUC logged so far, or -inf if there is no history."""
    if not history.exists():
        return -math.inf
    with open(history, newline="") as fh:
        values = [float(row["val_pr_auc"]) for row in csv.DictReader(fh) if row.get("val_pr_auc")]
    values = [v for v in values if not math.isnan(v)]
    return max(values) if values else -math.inf


def main() -> int:
    cfg, args = parse_args()
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    device = get_device()
    dtype = amp_dtype(device)
    torch.backends.cuda.matmul.allow_tf32 = True  # faster float32 matmuls on A100/L4; no effect on T4
    torch.backends.cudnn.allow_tf32 = True
    log(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)}), mixed precision {dtype}"
                               if device.type == "cuda" else " (training on CPU is only practical for --smoke)"))

    last_path, best_path, best_pr_path = out / "last.pt", out / "best.pt", out / "best_pr.pt"
    resume_payload = None
    if args.resume and last_path.exists():
        resume_payload = torch.load(last_path, map_location="cpu", weights_only=False)
        saved = Config.from_dict(resume_payload["config"])
        for name in RESUMABLE_OVERRIDES:
            setattr(saved, name, getattr(cfg, name))
        cfg = saved
        log(f"Resuming from {last_path}: epoch {resume_payload['state']['epoch']}, "
            f"step {resume_payload['state']['step_in_epoch']} of {cfg.iterations_per_epoch}")
    save_config(cfg, out / "config.json")

    torch.manual_seed(cfg.seed)
    log(f"Loading data from {cfg.data}")
    train_split = load_split(cfg.data, "train", cfg.cache_dir, cfg.max_rows)
    val_split = load_split(cfg.data, "validation", cfg.cache_dir, cfg.max_rows)
    for name, split in (("train", train_split), ("validation", val_split)):
        labels, counts = np.unique(split.label, return_counts=True)
        log(f"  {name}: {len(split):,} light curves, length {split.length}, "
            + ", ".join(f"{l} {c:,}" for l, c in zip(labels, counts)))

    groups = group_indices(train_split.label, cfg.groups)
    sampler = BalancedBatchSampler(groups, cfg.batch_size, cfg.iterations_per_epoch, cfg.seed)
    log("Each batch draws " + ", ".join(f"{n} {g}" for g, n in zip(sampler.groups, sampler.per_group)))
    augmenter = Augmenter(cfg.aug_prob, cfg.noise_std_max, cfg.max_segments)
    loader = DataLoader(LightCurveDataset(train_split, cfg.positive_label, augmenter), batch_sampler=sampler,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda")

    model = PlanetTransformer.from_config(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Model: {n_params / 1e6:.1f}M parameters, {train_split.length} cadences -> "
        f"{token_count(train_split.length, cfg.conv_kernels, cfg.conv_strides)} tokens")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    state = build_state(cfg)
    if resume_payload is not None:
        model.load_state_dict(resume_payload["model"])
        optimizer.load_state_dict(resume_payload["optimizer"])
        if resume_payload["scaler"] and scaler.is_enabled():
            # Skipped when switching between GPU types: float16 uses a loss scaler, bfloat16 does not.
            scaler.load_state_dict(resume_payload["scaler"])
        state = resume_payload["state"]
        del resume_payload
    if "best_pr" not in state:
        # Runs started before best_pr.pt existed: only save it for a PR-AUC above anything already
        # logged, so it always holds the best PR-AUC model the run has produced.
        state["best_pr"] = previous_best_pr(out / "history.csv")
        if state["best_pr"] > -math.inf:
            log(f"Best PR-AUC so far in history.csv: {state['best_pr']:.4f}; best_pr.pt is saved when it is beaten")

    def checkpoint() -> None:
        save_checkpoint(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "scaler": scaler.state_dict(), "state": state, "config": cfg.to_dict()})

    def time_up() -> bool:
        return cfg.max_hours > 0 and time.time() - start_time > cfg.max_hours * 3600

    micro = max(1, min(cfg.micro_batch_size, cfg.batch_size))
    while state["epoch"] < cfg.epochs:
        epoch_start = time.time()
        sampler.set_epoch(state["epoch"], state["step_in_epoch"])
        model.train()
        losses, step_times = [], []
        for x, y in loader:
            step_start = time.time()
            while True:
                try:
                    batch_loss = accumulate_gradients(model, optimizer, scaler, loss_fn, x, y, micro, device, dtype)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                    micro //= 2
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    log(f"  GPU out of memory; micro-batch size -> {micro} (same effective batch of {len(x)})")

            warmup = min(1.0, (state["global_step"] + 1) / max(1, cfg.warmup_steps))
            for group in optimizer.param_groups:
                group["lr"] = state["lr_base"] * warmup
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            state["step_in_epoch"] += 1
            state["global_step"] += 1
            losses.append(batch_loss)
            step_times.append(time.time() - step_start)

            if state["step_in_epoch"] % 50 == 0 or state["global_step"] <= 3:
                sec = float(np.mean(step_times[-50:]))
                remaining = (cfg.iterations_per_epoch - state["step_in_epoch"]) * sec
                log(f"  epoch {state['epoch'] + 1} step {state['step_in_epoch']}/{cfg.iterations_per_epoch} "
                    f"loss {np.mean(losses[-50:]):.4f} lr {optimizer.param_groups[0]['lr']:.2e} "
                    f"{sec:.2f} s/step, epoch done in {remaining / 60:.1f} min")
            if state["global_step"] % cfg.checkpoint_every == 0:
                checkpoint()
            if time_up():
                checkpoint()
                log(f"Time limit of {cfg.max_hours} h reached; saved {last_path}. "
                    f"Rerun with --resume to continue.")
                return 0

        val_scores = score_split(model, val_split, device, cfg.eval_batch_size)
        targets = val_split.label == cfg.positive_label
        metrics = binary_metrics(targets, val_scores)
        threshold = best_f1_threshold(targets, val_scores)
        best_f1 = binary_metrics(targets, val_scores, threshold)["f1"]
        # Model selection uses validation AUC-ROC, the paper's headline metric.
        score = metrics["auc_roc"] if not math.isnan(metrics["auc_roc"]) else -mean_loss(losses)

        improved = score > state["best_score"] + 1e-4
        if improved:
            state["best_score"] = score
            state["epochs_since_best"] = 0
            state["plateau_count"] = 0
            save_checkpoint(best_path, {"model": model.state_dict(), "config": cfg.to_dict(),
                                        "epoch": state["epoch"] + 1, "val_metrics": metrics,
                                        "val_best_threshold": threshold, "selected_by": "auc_roc"})
        else:
            state["epochs_since_best"] += 1
            state["plateau_count"] += 1
        pr_improved = not math.isnan(metrics["pr_auc"]) and metrics["pr_auc"] > state["best_pr"] + 1e-4
        if pr_improved:
            state["best_pr"] = metrics["pr_auc"]
            save_checkpoint(best_pr_path, {"model": model.state_dict(), "config": cfg.to_dict(),
                                           "epoch": state["epoch"] + 1, "val_metrics": metrics,
                                           "val_best_threshold": threshold, "selected_by": "pr_auc"})
            if state["plateau_count"] >= cfg.lr_patience:
                state["lr_base"] *= cfg.lr_factor
                state["plateau_count"] = 0
                log(f"  no improvement for {cfg.lr_patience} epochs: learning rate -> {state['lr_base']:.2e}")

        epoch_minutes = (time.time() - epoch_start) / 60
        row = {"epoch": state["epoch"] + 1, "global_step": state["global_step"],
               "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "lr": state["lr_base"], "val_auc_roc": metrics["auc_roc"], "val_pr_auc": metrics["pr_auc"],
               "val_f1": metrics["f1"], "val_best_f1": best_f1, "val_best_threshold": threshold,
               "epoch_minutes": epoch_minutes, "best": improved}
        history = out / "history.csv"
        new_file = not history.exists()
        with open(history, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        log(f"Epoch {row['epoch']}/{cfg.epochs}: train loss {row['train_loss']:.4f}, "
            f"val AUC-ROC {metrics['auc_roc']:.4f}, PR-AUC {metrics['pr_auc']:.4f}, F1@0.5 {metrics['f1']:.3f}, "
            f"best F1 {best_f1:.3f} @ {threshold:.2f}, {epoch_minutes:.1f} min" + ("  [new best]" if improved else "")
            + ("  [new best PR-AUC]" if pr_improved else ""))
        if state["epoch"] == 0 and cfg.max_hours > 0:
            elapsed = (time.time() - start_time) / 3600
            per_epoch = epoch_minutes / 60
            log(f"  at {epoch_minutes:.1f} min per epoch, about "
                f"{int(max(0.0, cfg.max_hours - elapsed) / per_epoch)} more epochs fit in --max-hours {cfg.max_hours}")

        state["epoch"] += 1
        state["step_in_epoch"] = 0
        checkpoint()

        if cfg.early_stop_patience and state["epochs_since_best"] >= cfg.early_stop_patience:
            log(f"No improvement for {cfg.early_stop_patience} epochs; stopping early")
            break
        if time_up():
            log(f"Time limit of {cfg.max_hours} h reached; rerun with --resume to continue")
            return 0

    log(f"Training finished. Best validation AUC-ROC {state['best_score']:.4f}; model saved to {best_path}")
    return 0


def accumulate_gradients(model, optimizer, scaler, loss_fn, x, y, micro, device, dtype) -> float:
    """Forward and backward one batch in micro-batches; gradients add up to the full-batch gradient."""
    optimizer.zero_grad(set_to_none=True)
    batch_loss = 0.0
    for xb, yb in zip(x.split(micro), y.split(micro)):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with autocast(device, dtype):
            logits = model(xb)
        loss = loss_fn(logits.float(), yb) * (len(xb) / len(x))
        scaler.scale(loss).backward()
        batch_loss += loss.item()
    return batch_loss


def mean_loss(losses: list[float]) -> float:
    return float(np.mean(losses)) if losses else 0.0


if __name__ == "__main__":
    sys.exit(main())
