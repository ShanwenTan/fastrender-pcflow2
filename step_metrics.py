"""Collect scalar metrics for each completed optimizer step."""

import json
import math
import os
import time
from uuid import uuid4

import torch


def collect_step_metrics(accelerator, batches, grad_norm):
    losses, progress, counts, frame_counts = zip(*batches)
    losses = torch.stack(losses)
    at_source = [p == 0 for p in progress]
    at_source_mask = torch.tensor(at_source, device=losses.device, dtype=torch.bool)
    weighted_loss = losses * losses.new_tensor(counts)
    scalars = torch.stack((
        weighted_loss.sum(),
        torch.where(at_source_mask, weighted_loss, 0.0).sum(),
        torch.where(at_source_mask, 0.0, weighted_loss).sum(),
        torch.as_tensor(grad_norm, device=losses.device, dtype=losses.dtype).detach(),
    ))
    counters = [sum(counts), sum(n for n, source in zip(counts, at_source, strict=True) if source), sum(frame_counts)]
    if accelerator.device.type == "cuda":
        counters.extend((
            torch.cuda.memory_allocated(accelerator.device),
            torch.cuda.memory_reserved(accelerator.device),
        ))

    ranks, rank_counts = accelerator.gather((
        scalars.unsqueeze(0), torch.tensor([counters], device=losses.device, dtype=torch.int64),
    ))
    ranks, rank_counts = ranks.cpu(), rank_counts.cpu()
    total, source, interior = (sum(values) for values in ranks[:, :3].T.tolist())
    samples, source_samples, frames = rank_counts[:, :3].sum(dim=0).tolist()
    interior_samples = samples - source_samples
    metrics = {
        "bridge_loss": total / samples,
        "bridge_source_fraction": source_samples / samples,
        "grad_norm": float(ranks[:, 3].max()),
        "samples": samples,
        "frames": frames,
    }
    if source_samples:
        metrics["bridge_source_loss"] = source / source_samples
    if interior_samples:
        metrics["bridge_interior_loss"] = interior / interior_samples
    if accelerator.device.type == "cuda":
        gib = 1024 ** 3
        metrics["gpu_allocated_max_gib"], metrics["gpu_reserved_max_gib"] = (
            value / gib for value in rank_counts[:, 3:].max(dim=0).values.tolist()
        )
    return metrics


class StepLogger:
    """Write a local history and optionally send the same scalar rows to W&B."""

    def __init__(self, output_dir, stage):
        self.output_dir = output_dir
        self.stage = stage or "train"
        self.run = None
        self.wandb = None

    def __enter__(self):
        directory = self.output_dir / "metrics"
        directory.mkdir(parents=True, exist_ok=True)
        run_name = f"{self.stage}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
        path = directory / f"{run_name}.jsonl"
        self.file = path.open("x", encoding="utf-8", buffering=1)
        print(f"Step metrics: {path}", flush=True)
        mode = os.environ.get("WANDB_MODE", "disabled")
        if mode not in ("online", "offline"):
            if mode != "disabled":
                print(f"W&B mode {mode!r} is unsupported; keeping local step metrics.", flush=True)
            return self

        try:
            import wandb
        except ImportError as error:
            print(f"W&B is unavailable ({error}); keeping local step metrics.", flush=True)
            return self
        self.wandb = wandb
        try:
            self.run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", "fastrender"),
                name=os.environ.get("WANDB_NAME") or run_name,
                job_type=self.stage,
                dir=str(self.output_dir.resolve()),
                mode=mode,
                settings=wandb.Settings(
                    init_timeout=20, login_timeout=1, finish_timeout=20,
                    save_code=False, disable_code=True, disable_git=True, console="off",
                ),
            )
        except (wandb.errors.Error, OSError) as error:
            print(f"W&B initialization failed ({error}); keeping local step metrics.", flush=True)
        if mode == "online" and self.run is not None:
            print(f"W&B run: {self.run.url}", flush=True)
        return self

    def record(self, row):
        row = {name: value if math.isfinite(value) else None for name, value in row.items()}
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        if self.run is not None:
            try:
                self.run.log({name: value for name, value in row.items() if value is not None}, step=row["step"])
            except (self.wandb.errors.Error, OSError) as error:
                print(f"W&B logging failed ({error}); keeping local step metrics.", flush=True)
                self.finish(exit_code=1)

    def finish(self, exit_code):
        if self.run is not None:
            run, self.run = self.run, None
            try:
                run.finish(exit_code=exit_code)
            except (self.wandb.errors.Error, OSError) as error:
                print(f"W&B finish failed ({error}); local step metrics are saved.", flush=True)

    def __exit__(self, exc_type, exc, traceback):
        self.file.close()
        self.finish(exit_code=int(exc_type is not None))
