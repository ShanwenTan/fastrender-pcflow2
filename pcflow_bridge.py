"""PCFlow LCFM + internal LCPL, selected for the Large full stage."""
from __future__ import annotations

import math
import random

import torch

from large_dit import LargeBridge
from pcflow_decoder import internal_decoder_loss
from pcflow_losses import (
    FEATURE_KEYS, DEFAULT_FEATURE_WEIGHTS, validate_pcflow_config, perceptual_weight,
    path_state, fixed_anchor, consistency_endpoints, masked_latent_mse, choose_feature_window,
)
from prompt_rewrite import format_proxy_prompt


class PCFlowBridge(LargeBridge):
    def __init__(self, cfg, device, *, mesh=None):
        self.loss_options = dict(validate_pcflow_config(cfg))
        super().__init__(dict(cfg, pixel_loss={"lambda": 0.0}), device, mesh=mesh)
        self.loss_components_progress_weighted = True
        self.feature_generator = torch.Generator().manual_seed(torch.initial_seed())
        self.inference_steps = cfg.get("inference_steps", self.loss_options.get("segments", 3))
        self.probe_progress = None
        self.probe_index = 0

    def sample_training_progress(self):
        if self.probe_progress:
            progress = self.probe_progress[self.probe_index % len(self.probe_progress)]
            self.probe_index += 1
            return float(progress)
        return random.random() * (1 - self.loss_options.get("delta_progress", 0.05))

    def progress_velocity(self, state, progress, reference, context, use_checkpoint):
        inputs = fixed_anchor(state, reference)
        native_time = self.bridge_start_time * (1 - progress)
        native_velocity = self.predict_velocity(inputs, inputs.new_tensor([1000 * native_time]), context, use_checkpoint)
        # Wan predicts velocity in REVERSED diffusion time; PCFlow predicts dz/dp.
        velocity = -self.bridge_start_time * native_velocity
        return torch.cat((torch.zeros_like(velocity[:, :, :1]), velocity[:, :, 1:]), dim=2)

    def forward(self, pairs, progress=None, checkpoint=True, *, return_progress=False):
        if isinstance(pairs, dict):
            pairs = (pairs,)
        if not pairs:
            raise ValueError("Expected a nonempty video batch")
        progress = self.sample_training_progress() if progress is None else float(progress)
        opts = self.loss_options
        dt = opts.get("delta_progress", 0.05)
        if not math.isfinite(progress) or not 0 <= progress <= 1 - dt:
            raise ValueError("progress must be in [0, 1-delta_progress]")
        source, reference, context = self.conditions(
            [pair["proxy"] for pair in pairs], [pair["reference"] for pair in pairs],
            [format_proxy_prompt(pair["prompt"], pair.get("proxy_type")) for pair in pairs],
            model_frames=self.model_frames,
        )
        target = self.encode_batch((pair["target"] for pair in pairs), model_frames=self.model_frames)
        if source.shape != target.shape or reference.shape != target[:, :, :1].shape:
            raise ValueError("Source/target/reference latent shape mismatch")
        sigma_min = opts.get("sigma_min", 1e-5)
        state = fixed_anchor(path_state(source, target, progress, sigma_min), reference)
        velocity = self.progress_velocity(state, progress, reference, context, checkpoint)
        with torch.no_grad():
            next_state = fixed_anchor(path_state(source, target, progress + dt, sigma_min), reference)
            next_velocity = self.progress_velocity(next_state, progress + dt, reference, context, False)
        student, teacher, boundary = consistency_endpoints(
            source, target, state, velocity, next_velocity, progress,
            segments=opts.get("segments", 3), delta_progress=dt, sigma_min=sigma_min, reference=reference,
        )
        counts = [len(pair["target"]) for pair in pairs]
        endpoint_error = masked_latent_mse(student, teacher, self.model_frames, counts)
        velocity_error = masked_latent_mse(velocity, next_velocity, self.model_frames, counts)
        alpha = opts.get("velocity_weight", 0.001)
        lcfm = endpoint_error + alpha * velocity_error
        lam = perceptual_weight(progress, opts.get("lambda_min", 0), opts.get("lambda_max", 0.5),
                                opts.get("lambda_start_progress", 0.5))
        layer_losses = endpoint_error.new_zeros(len(FEATURE_KEYS))
        lcpl = endpoint_error.new_zeros(())
        frame_coverage = 0
        if lam > 0:
            for index, count in enumerate(counts):
                start, end = choose_feature_window(student.shape[2], opts.get("feature_window_latents", 5),
                                                   generator=self.feature_generator)
                total, levels, coverage = internal_decoder_loss(
                    self.pipe.vae, student[index:index+1], teacher[index:index+1],
                    count, start=start, end=end,
                    layer_weights=opts.get("feature_weights", DEFAULT_FEATURE_WEIGHTS),
                    checkpoint_chunks=checkpoint,
                )
                lcpl = lcpl + total / len(pairs)
                layer_losses = layer_losses + levels / len(pairs)
                frame_coverage += coverage
        # This extra weight is the user's existing FastRender progress policy.
        weight = 1 - progress
        loss = weight * (lcfm + lam * lcpl)
        self.loss_components = {
            "lcfm_loss": weight * lcfm.detach(),
            "lcfm_endpoint_mse": weight * endpoint_error.detach(),
            "lcfm_velocity_mse": weight * velocity_error.detach(),
            "lcfm_velocity_weighted": weight * alpha * velocity_error.detach(),
            "lcpl_raw": lcpl.detach(), "lcpl_weighted": weight * lam * lcpl.detach(),
            "lcpl_lambda": loss.new_tensor(lam), "student_progress": loss.new_tensor(progress),
            "teacher_progress": loss.new_tensor(progress + dt), "segment_end": loss.new_tensor(boundary),
            "lcpl_active": loss.new_tensor(float(lam > 0)),
            "supervised_rgb_frames_per_video": loss.new_tensor(frame_coverage / len(pairs)),
            **{f"lcpl_{key}": value.detach() for key, value in zip(FEATURE_KEYS, layer_losses, strict=True)},
        }
        return (loss, progress) if return_progress else loss

    @torch.no_grad()
    def render(self, proxy, reference, prompt, steps=None, *, proxy_type=None):
        steps = self.inference_steps if steps is None else steps
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 32:
            raise ValueError("Euler steps must be an integer in [1, 32]")
        frames = 1 + 4 * ((len(proxy) - 1 + 3) // 4)
        source, anchor, context = self.conditions(
            [proxy], [reference], [format_proxy_prompt(prompt, proxy_type)], model_frames=frames,
        )
        state = fixed_anchor(source, anchor)
        for index in range(steps):
            velocity = self.progress_velocity(state, index / steps, anchor, context, False)
            state = fixed_anchor(state + velocity / steps, anchor)
        rgb = self.pipe.vae.decode(state, device=self.pipe.device, tiled=False)
        return self.pipe.vae_output_to_video(rgb[:, :, :len(proxy)])
