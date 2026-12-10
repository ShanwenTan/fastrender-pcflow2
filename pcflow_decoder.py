"""Differentiable, multiscale internal features from the frozen Wan 2.2 VAE.

Extraction follows PCFlow's mid/three-upsample/output design. Decoder execution
follows DiffSynth's Decoder3d_38, preserving the causal cache at every layer.
The temporal-window extension detaches only the prefix before the window.
Caches INSIDE the supervised window retain their full autograd connection.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from diffsynth.models.wan_video_vae import (
    CACHE_T, CausalConv3d, Decoder3d_38, ResidualBlock, count_conv3d, unpatchify,
)

from pcflow_losses import (
    FEATURE_KEYS, DEFAULT_FEATURE_WEIGHTS, feature_frame_error,
    normalized_layer_weights, temporal_feature_weights,
)


def scaled_chunk(vae, chunk):
    mean, inverse_std = (s.to(device=chunk.device, dtype=chunk.dtype) for s in vae.scale)
    return chunk / inverse_std.view(1, -1, 1, 1, 1) + mean.view(1, -1, 1, 1, 1)


def decode_feature_chunk(vae, chunk, previous_cache, *, first_chunk):
    """Return native features and local caches, with no hooks or shared state."""
    model = vae.model
    decoder = model.decoder
    if not isinstance(decoder, Decoder3d_38) or len(decoder.upsamples) != 4:
        raise TypeError("Internal LCPL currently supports the configured Wan 2.2 VAE (Decoder3d_38)")
    cache = list(previous_cache)
    pointer = [0]
    x = model.conv2(scaled_chunk(vae, chunk))

    def cached_conv(layer, value):
        idx = pointer[0]
        saved = value[:, :, -CACHE_T:].clone()
        if saved.shape[2] < 2 and cache[idx] is not None:
            saved = torch.cat((cache[idx][:, :, -1:].to(saved.device), saved), dim=2)
        result = layer(value, cache[idx])
        cache[idx] = saved
        pointer[0] += 1
        return result

    x = cached_conv(decoder.conv1, x)
    for layer in decoder.middle:
        if isinstance(layer, ResidualBlock):
            x, cache, pointer = layer(x, cache, pointer)
        else:
            x = layer(x)
    features = [x]
    for index, layer in enumerate(decoder.upsamples):
        x, cache, pointer = layer(x, cache, pointer, first_chunk)
        if index < 3:  # exactly the three blocks that increase resolution
            features.append(x)
    for layer in decoder.head:
        x = cached_conv(layer, x) if isinstance(layer, CausalConv3d) else layer(x)
    # Actual RGB output, before any clamp. Patch channels are not RGB channels.
    features.append(unpatchify(x, patch_size=2))
    return tuple(features), tuple(cache)


def internal_decoder_loss(vae, prediction, teacher, real_frames, *, start, end,
                          layer_weights=DEFAULT_FEATURE_WEIGHTS, checkpoint_chunks=True):
    """Mean LCPL over a causal video window, returning raw per-layer errors.

    The teacher branch is frozen/no-grad. Prediction still backpropagates
    through the frozen VAE into the DiT. One joint chunk is checkpointed so its
    high-resolution feature maps need not be retained between backward calls.
    """
    if prediction.shape != teacher.shape or prediction.ndim != 5 or prediction.shape[0] != 1:
        raise ValueError("Decode one matching video pair at a time")
    latent_frames = prediction.shape[2]
    if not 0 <= start < end <= latent_frames or not 0 <= (1 + 4 * (latent_frames - 1)) - real_frames <= 3:
        raise ValueError("Invalid feature window or real-frame count")
    if any(p.requires_grad for p in vae.parameters()):
        raise ValueError("The internal perceptual decoder must be frozen")
    weights = normalized_layer_weights(layer_weights)
    cache_count = count_conv3d(vae.model.decoder)
    pred_cache = (None,) * cache_count
    teacher_cache = (None,) * cache_count
    teacher = teacher.detach()
    # t=0 is the identical fixed anchor. Treat it as prefix even if start=0.
    active_start = max(start, 1)
    for index in range(active_start):
        with torch.no_grad():
            _, pred_cache = decode_feature_chunk(vae, prediction[:, :, index:index+1].detach(), pred_cache, first_chunk=index == 0)
            _, teacher_cache = decode_feature_chunk(vae, teacher[:, :, index:index+1], teacher_cache, first_chunk=index == 0)
    if end <= active_start:
        raise ValueError("Window contains no trainable video frame")
    sums = prediction.new_zeros(len(FEATURE_KEYS))
    coverage = 0
    for index in range(active_start, end):
        # Bind index: backward recomputation happens after this loop advances.
        def joint_chunk(pred, ref, *caches, index=index):
            with torch.no_grad():
                targets, next_ref = decode_feature_chunk(vae, ref, caches[cache_count:], first_chunk=False)
            outputs, next_pred = decode_feature_chunk(vae, pred, caches[:cache_count], first_chunk=False)
            errors = []
            for student_feature, teacher_feature in zip(outputs, targets, strict=True):
                temporal = temporal_feature_weights(
                    index, student_feature.shape[2], real_frames, device=pred.device, dtype=student_feature.dtype,
                )
                errors.append((feature_frame_error(student_feature, teacher_feature) * temporal[None]).sum())
            return (torch.stack(errors), *next_pred, *next_ref)

        args = (prediction[:, :, index:index+1], teacher[:, :, index:index+1], *pred_cache, *teacher_cache)
        if checkpoint_chunks and torch.is_grad_enabled() and prediction.requires_grad:
            result = checkpoint(joint_chunk, *args, use_reentrant=False)
        else:
            result = joint_chunk(*args)
        sums = sums + result[0]
        pred_cache = tuple(result[1:1+cache_count])
        teacher_cache = tuple(result[1+cache_count:])
        coverage += max(0, min(4, real_frames - (4 * index - 3)))
    if coverage <= 0:
        raise ValueError("Window contains no real RGB frames")
    layer_losses = sums / coverage
    total = (layer_losses * layer_losses.new_tensor(weights)).sum()
    return total, layer_losses, coverage
