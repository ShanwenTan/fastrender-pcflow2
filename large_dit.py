"""Wan DiT sharding, checkpoints and the per-device CUDA memory budget."""

import os
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from perceptual_decode import decode_for_loss
from perceptual_loss import DEFAULT_CACHE, RGBPerceptualLoss, select_frames, validate_pixel_config
from train_bridge import ProxyBridge
from training_recovery import training_state_path

GIB = 1024 ** 3


class WanDenoiser(nn.Module):
    """Keep DiffSynth's function-style Wan forward inside FSDP root hooks."""

    def __init__(self, dit, model_fn):
        super().__init__()
        self.dit = dit
        self.model_fn = model_fn

    def forward(self, inputs, timestep, context):
        return self.model_fn(
            dit=self.dit, latents=inputs, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=False,
        )


class LargeBridge(ProxyBridge):
    def __init__(self, cfg, device, *, mesh=None):
        pixel = cfg.get("pixel_loss")
        self.pixel_weight = validate_pixel_config(pixel) if pixel is not None else 0.0
        super().__init__(cfg, device, use_lora=False)
        self.loss_components = {}
        if self.pixel_weight:
            self.pixel_frames = pixel.get("frames_per_video", 4)
            self.checkpoint_decoder = pixel.get("checkpoint_decoder", True)
            self.pixel_generator = torch.Generator(device=device).manual_seed(torch.initial_seed())
            self.rgb_loss = RGBPerceptualLoss(
                net=pixel.get("lpips_net", "vgg"),
                cache_dir=pixel.get("cache_dir", DEFAULT_CACHE),
                chunk_size=pixel.get("lpips_chunk_size", 1),
            ).to(device=device, dtype=torch.bfloat16)
        dit = self.pipe.dit
        self.pipe.dit = None
        self.denoiser = WanDenoiser(dit, self.pipe.model_fn)
        if mesh is not None:
            dit.requires_grad_(True)
            if any(p.dtype != torch.bfloat16 for p in dit.parameters()):
                raise TypeError("Expected BF16 Wan DiT parameters for sharding and backward")
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
            for index, block in enumerate(dit.blocks):
                block = checkpoint_wrapper(block)
                dit.blocks[index] = fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
            fully_shard(self.denoiser, mesh=mesh, mp_policy=policy, reshard_after_forward=True)

    def decoded_losses(self, latent, target_rgb, indices):
        # Wan's causal decoder needs all preceding latent tokens.
        required_tokens = 1 + (indices[-1].item() + 3) // 4
        rgb = decode_for_loss(
            self.pipe.vae, latent[:, :, :required_tokens], self.pipe.device,
            checkpoint_decoder=self.checkpoint_decoder,
        )
        rgb = rgb.index_select(2, indices)
        rgb = rgb.permute(0, 2, 1, 3, 4).flatten(0, 1)
        return torch.stack(self.rgb_loss(rgb, target_rgb))

    def training_loss(self, prediction, target, pairs):
        latent = super().training_loss(prediction, target, pairs)
        if not self.pixel_weight:
            return latent
        components = prediction.new_zeros(2)
        for index, pair in enumerate(pairs):
            indices = select_frames(
                len(pair["target"]), self.pixel_frames, device=prediction.device,
                generator=self.pixel_generator,
            )
            frames = [pair["target"][i] for i in indices.tolist()]
            gt = self.pipe.preprocess_video(
                frames, device=self.pipe.device,
            )
            gt = gt.permute(0, 2, 1, 3, 4).flatten(0, 1).detach()
            # Recompute each video's decoder and LPIPS graph during backward.
            terms = checkpoint(
                self.decoded_losses, prediction[index:index + 1], gt, indices,
                use_reentrant=False,
            ) if prediction.requires_grad else self.decoded_losses(
                prediction[index:index + 1], gt, indices,
            )
            components = components + terms
        perceptual, spatial = (components / len(pairs)).unbind()
        weighted = self.pixel_weight * (perceptual + spatial)
        self.loss_components = {
            "latent_loss": latent.detach(), "lpips_loss": perceptual.detach(),
            "grad_loss": spatial.detach(), "pixel_weighted": weighted.detach(),
        }
        return latent + weighted

    def predict_velocity(self, inputs, timestep, context, checkpoint):
        return self.denoiser(inputs, timestep, context)


def configure_memory_budget(device, limit_gib):
    total = torch.cuda.get_device_properties(device).total_memory / GIB
    # NCCL, CUDA contexts and other non-PyTorch allocations need separate room.
    if not 3 < limit_gib <= total:
        raise ValueError(f"Invalid memory budget {limit_gib} GiB for a {total:.2f} GiB GPU")
    torch.cuda.set_per_process_memory_fraction((limit_gib - 3) / total, device)


def check_memory_budget(device, limit_gib):
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    outside_allocator = max(0, total - free - reserved)
    measurements = torch.tensor([
        torch.cuda.max_memory_allocated(device),
        torch.cuda.max_memory_reserved(device),
        torch.cuda.max_memory_reserved(device) + outside_allocator,
    ], device=device, dtype=torch.int64)
    dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
    allocated, max_reserved, estimated_device_used = (value / GIB for value in measurements.tolist())
    if estimated_device_used > limit_gib:
        raise torch.OutOfMemoryError(
            f"Estimated per-GPU device use {estimated_device_used:.2f} GiB exceeded {limit_gib:.2f} GiB"
        )
    return {
        "gpu_peak_allocated_gib": allocated,
        "gpu_peak_reserved_gib": max_reserved,
        "gpu_estimated_peak_device_gib": estimated_device_used,
    }


def save_dit(model, path, *, optimizer=None, training_state=None):
    path = Path(path)
    rank = dist.get_rank()
    name = [f".{path.name}-{uuid4().hex}.incomplete" if rank == 0 else None]
    dist.broadcast_object_list(name, src=0)
    staging = path.with_name(name[0])
    if rank == 0:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        staging.mkdir()
    dist.barrier()
    dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging)
    if training_state is not None:
        torch.save(training_state, training_state_path(staging, rank))
    if optimizer is not None and optimizer.ema_decay is not None:
        with optimizer.ema_parameters():
            dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging / "ema")
    dist.barrier()
    if rank == 0:
        os.rename(staging, path)
    dist.barrier()


def load_dit(model, path):
    path = Path(path)
    if not (path / ".metadata").is_file():
        raise FileNotFoundError(f"DiT checkpoint is incomplete or missing: {path}")
    state = {"dit": model.denoiser.dit.state_dict()}
    dcp.load(state, checkpoint_id=path)
    model.denoiser.dit.load_state_dict(state["dit"], strict=True)
