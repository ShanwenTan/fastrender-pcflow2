"""PCFlow equations, adapted to video latents and a fixed first-frame anchor.

Reference: aiimaginglab/PCFlow, 2028210a4252a088891744e35a6e47778c1d7266,
utils/loss.py (MIT; see third_party/PCFlow/LICENSE).
"""
from __future__ import annotations

import math

import torch


FEATURE_KEYS = ("mid_block", "up_block_0", "up_block_1", "up_block_2", "conv_out")
DEFAULT_FEATURE_WEIGHTS = (1.0, 0.5, 0.25, 0.125, 1.0)


def validate_pcflow_config(cfg):
    if cfg.get("objective") != "pcflow_internal":
        raise ValueError("The PCFlow stage requires objective=pcflow_internal")
    if cfg.get("pixel_loss", {}).get("lambda", 0):
        raise ValueError("Disable the legacy pixel loss for PCFlow")
    options = cfg.get("pcflow_loss", {})
    if options.get("gradient_alignment", False):
        raise ValueError("Gradient alignment is deliberately disabled in this variant")
    if options.get("progress_weighting", "one_minus_progress") != "one_minus_progress":
        raise ValueError("This variant requires the user's (1-progress) weighting")
    if options.get("progress_sampling", "uniform_0_to_1_minus_dt") != "uniform_0_to_1_minus_dt":
        raise ValueError("Both stages must sample progress uniformly in [0, 1-dt]")
    segments = options.get("segments", 3)
    if isinstance(segments, bool) or not isinstance(segments, int) or not 1 <= segments <= 16:
        raise ValueError("segments must be an integer in [1, 16]")
    dt = options.get("delta_progress", 0.05)
    if not math.isfinite(dt) or not 0 < dt < 1 / segments:
        raise ValueError("delta_progress must be positive and smaller than one segment")
    for key, default in (("velocity_weight", 0.001), ("sigma_min", 1e-5),
                         ("lambda_min", 0.0), ("lambda_max", 0.5)):
        value = options.get(key, default)
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    if options.get("sigma_min", 1e-5) >= 1:
        raise ValueError("sigma_min must be smaller than 1")
    start = options.get("lambda_start_progress", 0.5)
    if not 0 <= start < 1 - dt:
        raise ValueError("The lambda schedule must activate inside the training progress range")
    if options.get("lambda_max", 0.5) <= options.get("lambda_min", 0):
        raise ValueError("lambda_max must exceed lambda_min")
    size = options.get("feature_window_latents", 5)
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("feature_window_latents must be an integer >= 2")
    normalized_layer_weights(options.get("feature_weights", DEFAULT_FEATURE_WEIGHTS))
    return options


def normalized_layer_weights(weights=DEFAULT_FEATURE_WEIGHTS):
    if len(weights) != len(FEATURE_KEYS) or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Expected five finite, nonnegative layer weights with positive sum")
    total = sum(weights)
    return tuple(w / total for w in weights)


def perceptual_weight(progress, minimum=0.0, maximum=0.5, start=0.5):
    """Paper Eq. 18: 0 until .5, then p-.5 (with the default parameters)."""
    return minimum + (maximum - minimum) * max(0.0, (progress - start) / (1.0 - start))


def segment_end(progress, segments):
    # Official implementation uses searchsorted(side='left'): exact boundaries
    # belong to the preceding segment, except p=0 belongs to the first segment.
    return max(1, math.ceil(progress * segments)) / segments


def path_state(source, target, progress, sigma_min=1e-5):
    return progress * target + (1 - (1 - sigma_min) * progress) * source


def fixed_anchor(value, reference):
    return torch.cat((reference, value[:, :, 1:]), dim=2)


def consistency_endpoints(source, target, state, velocity, next_velocity, progress,
                          *, segments=3, delta_progress=0.05, sigma_min=1e-5, reference=None):
    """Official LCFM boundary rule, including the clean-path boundary target.

    All velocities are dz/dprogress, NOT Wan's reversed-time native output.
    The teacher sees the next ground-truth interpolant, not a student Euler step.
    """
    end = segment_end(progress, segments)
    following = progress + delta_progress
    student = state + (end - progress) * velocity
    if following < end:
        teacher = path_state(source, target, following, sigma_min) + (end - following) * next_velocity.detach()
    else:
        teacher = path_state(source, target, end, sigma_min)
    if reference is not None:
        student = fixed_anchor(student, reference)
        teacher = fixed_anchor(teacher, reference)
    return student, teacher.detach(), end


def masked_latent_mse(prediction, target, model_frames, frame_counts):
    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError("Expected matching BCTHW tensors")
    if prediction.shape[0] != len(frame_counts) or prediction.shape[2] < 2:
        raise ValueError("Invalid batch or latent sequence")
    if model_frames != 1 + 4 * (prediction.shape[2] - 1):
        raise ValueError("Wan temporal latent length does not match model_frames")
    if any(not 0 <= model_frames - n <= 3 for n in frame_counts):
        raise ValueError("Expected 0 to 3 padding frames")
    squared = (prediction[:, :, 1:] - target.detach()[:, :, 1:]).square()
    full, last = squared[:, :, :-1], squared[:, :, -1:]
    weight = squared.new_tensor([(4 - (model_frames - n)) / 4 for n in frame_counts])
    numerator = full.sum((1, 2, 3, 4)) + weight * last.sum((1, 2, 3, 4))
    denominator = full[0].numel() + weight * last[0].numel()
    return (numerator / denominator).mean()


def normalize_feature(feature, eps=1e-10):
    """Official per-channel spatial standardization, independently per frame.

    Video extension of the author's NCHW implementation: do not normalize
    across time, across channels, or across different videos.
    """
    variance, mean = torch.var_mean(feature, dim=(-2, -1), correction=0, keepdim=True)
    return (feature - mean) * torch.rsqrt(variance + eps)


def feature_frame_error(prediction, teacher):
    if prediction.shape != teacher.shape or prediction.ndim != 5:
        raise ValueError("Features must be matching BCTHW tensors")
    return (normalize_feature(prediction) - normalize_feature(teacher.detach())).square().mean((1, 3, 4))


def temporal_feature_weights(index, feature_frames, real_frames, *, device, dtype=torch.bfloat16):
    """Real RGB-frame coverage per feature frame; fixed anchor is excluded."""
    if index == 0:
        return torch.zeros(feature_frames, device=device, dtype=dtype)
    if feature_frames not in (1, 2, 4):
        raise ValueError("Unexpected Wan decoder temporal scale")
    width = 4 // feature_frames
    start = 4 * index - 3
    return torch.tensor([max(0, min(width, real_frames - (start + j * width)))
                         for j in range(feature_frames)], device=device, dtype=dtype)


def choose_feature_window(latent_frames, window_size, *, generator=None):
    size = min(latent_frames, window_size)
    if size < 2:
        raise ValueError("Feature window must contain a non-anchor latent")
    start = int(torch.randint(latent_frames - size + 1, (), generator=generator))
    return start, start + size
