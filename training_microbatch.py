"""Bound decoder graphs while keeping the optimizer's global batch unchanged."""

import torch
import torch.distributed as dist


def backward_training_batch(model, pairs, accelerator, *, loss_micro_batch_size):
    if isinstance(loss_micro_batch_size, bool) or not isinstance(loss_micro_batch_size, int) or loss_micro_batch_size < 1:
        raise ValueError("loss_micro_batch_size must be a positive integer")
    if not pairs:
        raise ValueError("Cannot optimize an empty batch")
    sampler = getattr(model, "sample_training_progress", None)
    shared_progress = sampler() if sampler is not None else None
    if sampler is None and loss_micro_batch_size < len(pairs) and getattr(model, "endpoint_probability", 1.0) != 1.0:
        raise ValueError("Split loss batches require fixed progress=0")
    records = []
    component_sums = {}
    for start in range(0, len(pairs), loss_micro_batch_size):
        part = pairs[start:start + loss_micro_batch_size]
        fraction = len(part) / len(pairs)
        # All BF16 loss splits share the same progress.
        if sampler is None:
            loss, progress = model(part, return_progress=True)
        else:
            loss, progress = model(part, progress=shared_progress, return_progress=True)
        invalid = (~torch.isfinite(loss.detach())).to(torch.int32)
        if dist.is_initialized():
            # Make this decision on every rank before any FSDP backward collective.
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
        if invalid.item():
            raise RuntimeError("Non-finite training loss before backward")
        accelerator.backward(loss * fraction)
        records.append((loss.detach(), progress, len(part), sum(len(pair["target"]) for pair in part)))
        already_weighted = getattr(model, "loss_components_progress_weighted", False)
        for key, value in model.loss_components.items():
            value = value.detach() * fraction
            if not already_weighted:
                value = value * (1 - progress)
            component_sums[key] = component_sums.get(key, 0) + value
        del loss
    # One optimizer step follows all parts. These are fully weighted metrics,
    # so callers must not multiply by progress a second time.
    return records, component_sums
