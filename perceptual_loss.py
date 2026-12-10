"""RGB perceptual and spatial-gradient supervision, without changing inference."""

import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from filelock import FileLock


DEFAULT_CACHE = Path(os.environ.get("TORCH_HOME", Path(__file__).resolve().parent / "cache/torch"))


def gradient_loss(prediction, target):
    """Match horizontal/vertical RGB differences, averaged at each resolution."""
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("Gradient loss expects matching NCHW RGB tensors")
    if min(prediction.shape[-2:]) < 2:
        raise ValueError("Gradient loss requires height and width >= 2")
    dx = prediction[..., 1:] - prediction[..., :-1]
    target_dx = target[..., 1:] - target[..., :-1]
    dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(dx, target_dx) + F.l1_loss(dy, target_dy)


def select_frames(frame_count, count, *, device, generator=None):
    """Sample actual target frames, excluding the fixed RGB anchor and padding."""
    if frame_count < 2 or count < 1:
        raise ValueError("Need at least two real frames and a positive sample count")
    count = min(count, frame_count - 1)
    return (torch.randperm(frame_count - 1, device=device, generator=generator)[:count] + 1).sort().values


class RGBPerceptualLoss(nn.Module):
    """LPIPS v0.1 plus L1 image-gradient matching on RGB in [-1, 1]."""

    def __init__(self, *, net="vgg", cache_dir=DEFAULT_CACHE, chunk_size=1, metric=None):
        super().__init__()
        if net not in ("vgg", "alex"):
            raise ValueError("LPIPS net must be vgg or alex")
        if chunk_size < 1:
            raise ValueError("LPIPS chunk_size must be positive")
        self.chunk_size = chunk_size
        if metric is None:
            try:
                import lpips
            except ImportError as error:
                raise ImportError("Install the dependencies in requirements.txt") from error
            cache_dir = Path(cache_dir).expanduser().resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            if (os.environ.get("FASTRENDER_REQUIRE_LOCAL_LPIPS") == "1" and net == "vgg"
                    and not (cache_dir / "hub/checkpoints/vgg16-397923af.pth").is_file()):
                raise FileNotFoundError("LPIPS VGG16 weights missing from the configured torch cache")
            # Serialize first-use downloads between DDP ranks. Keep all downloads
            # under the project cache instead of the user's default torch cache.
            with FileLock(str(cache_dir / ".lpips-download.lock")):
                previous = torch.hub.get_dir()
                try:
                    torch.hub.set_dir(str(cache_dir / "hub"))
                    # Loading a frozen metric should not change the generator's
                    # random sequence in the baseline/perceptual comparison.
                    with torch.random.fork_rng(devices=[]):
                        metric = lpips.LPIPS(net=net, version="0.1", verbose=False)
                finally:
                    torch.hub.set_dir(previous)
        self.metric = metric.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        # LPIPS includes dropout: keep deterministic evaluation behavior even
        # while the surrounding generator is in training mode.
        self.metric.eval()
        return self

    def forward(self, prediction, target):
        if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
            raise ValueError("LPIPS expects matching NCHW RGB tensors")
        if min(prediction.shape[-2:]) < 64 or prediction.shape[0] < 1:
            raise ValueError("LPIPS requires nonempty RGB images of at least 64x64")
        # Frozen feature weights still allow derivatives with respect to RGB.
        # Do not detach predictions or use no_grad around this calculation.
        target = target.detach()
        perceptual = prediction.new_zeros(())
        for pred, gt in zip(prediction.split(self.chunk_size), target.split(self.chunk_size)):
            perceptual = perceptual + self.metric(pred, gt).sum()
        perceptual = perceptual / prediction.shape[0]
        spatial = gradient_loss(prediction, target)
        return perceptual, spatial


def validate_pixel_config(config):
    weight = float(config.get("lambda", 0.1))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("pixel_loss.lambda must be finite and nonnegative")
    for name, default in (("frames_per_video", 4), ("lpips_chunk_size", 1)):
        value = config.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"pixel_loss.{name} must be a positive integer")
    if not isinstance(config.get("checkpoint_decoder", True), bool):
        raise ValueError("pixel_loss.checkpoint_decoder must be boolean")
    if config.get("lpips_net", "vgg") not in ("vgg", "alex"):
        raise ValueError("pixel_loss.lpips_net must be vgg or alex")
    return weight
