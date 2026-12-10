import contextlib
import importlib.util
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from pcflow_losses import (
    FEATURE_KEYS, consistency_endpoints, path_state, segment_end, perceptual_weight,
    masked_latent_mse, normalized_layer_weights, normalize_feature,
    feature_frame_error, temporal_feature_weights, choose_feature_window, validate_pcflow_config,
)
from training_microbatch import backward_training_batch


class PCFlowLossTests(unittest.TestCase):
    def test_k1_matches_official_loss_and_gradient(self):
        spec = importlib.util.spec_from_file_location("pcflow_reference_k1", Path(__file__).parents[1] / "third_party/PCFlow/loss.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        args = type("Args", (), {"consistency_alpha": .001, "consistency_k_steps": 1,
                                 "consistency_dt": .05, "conditional": False})()
        source = torch.randn(2, 3, 3, 4, 4)
        target = torch.randn_like(source)
        for p in (0., .4, .8, .95):
            theta = torch.tensor(.25, requires_grad=True)
            expected, *_ = ref.cfm_loss(lambda t,z:theta*z, source[:,:,1:].flatten(1,2),
                target[:,:,1:].flatten(1,2), torch.full((2,1,1,1),p), None, args)
            expected_grad, = torch.autograd.grad(expected,theta)
            state = path_state(source,target,p)
            v = theta*state
            next_v = theta.detach()*path_state(source,target,p+.05)
            a,b,e = consistency_endpoints(source,target,state,v,next_v,p,segments=1)
            self.assertEqual(e,1.)
            actual = masked_latent_mse(a,b,9,[9,9])+.001*masked_latent_mse(v,next_v,9,[9,9])
            actual_grad, = torch.autograd.grad(actual,theta)
            torch.testing.assert_close(actual,expected,rtol=3e-5,atol=2e-7)
            torch.testing.assert_close(actual_grad,expected_grad,rtol=3e-5,atol=2e-7)

    def test_official_lcfm_values_and_gradients(self):
        spec = importlib.util.spec_from_file_location("pcflow_reference", Path(__file__).parents[1] / "third_party/PCFlow/loss.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        args = type("Args", (), {"consistency_alpha": .001, "consistency_k_steps": 3,
                                 "consistency_dt": .05, "conditional": False})()
        # Remove the fixed anchor and flatten video time into channels in the
        # author's image loss. No padding: this compares the exact equations.
        source = torch.randn(2, 3, 3, 4, 4)
        target = torch.randn_like(source)
        for p in (.0, .2, .32, .62, .8, .95):
            theta = torch.tensor(.25, requires_grad=True)
            model = lambda t, z: theta * z
            expected, *_ = ref.cfm_loss(model, source[:, :, 1:].flatten(1, 2), target[:, :, 1:].flatten(1, 2),
                                        torch.full((2, 1, 1, 1), p), None, args)
            expected_grad, = torch.autograd.grad(expected, theta)
            state = path_state(source, target, p)
            velocity = theta * state
            next_velocity = theta.detach() * path_state(source, target, p + .05)
            a, b, _ = consistency_endpoints(source, target, state, velocity, next_velocity, p)
            observed = masked_latent_mse(a, b, 9, [9, 9]) + .001 * masked_latent_mse(velocity, next_velocity, 9, [9, 9])
            grad, = torch.autograd.grad(observed, theta)
            torch.testing.assert_close(observed, expected, rtol=3e-5, atol=2e-7)
            torch.testing.assert_close(grad, expected_grad, rtol=3e-5, atol=2e-7)

    def test_exact_boundary_and_teacher_stop_gradient(self):
        self.assertEqual(segment_end(0, 3), 1/3)
        self.assertEqual(segment_end(1/3, 3), 1/3)
        source = torch.randn(1, 2, 3, 2, 2, requires_grad=True)
        target = torch.randn_like(source)
        v = torch.randn_like(source, requires_grad=True)
        teacher_v = torch.randn_like(source, requires_grad=True)
        a, b, end = consistency_endpoints(source, target, path_state(source, target, .32), v, teacher_v, .32)
        self.assertFalse(b.requires_grad)
        torch.testing.assert_close(b, path_state(source, target, end))
        a.sum().backward()
        self.assertIsNone(teacher_v.grad)

    def test_perfect_trajectory(self):
        source = torch.randn(1, 3, 4, 5, 5)
        target = torch.randn_like(source)
        v = target - (1 - 1e-5) * source
        for p in (.2, .32, .62, .8, .95):
            a, b, _ = consistency_endpoints(source, target, path_state(source, target, p), v, v, p)
            torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-7)

    def test_padding_and_anchor(self):
        p = torch.zeros(1, 1, 3, 1, 1, requires_grad=True)
        target = torch.tensor([100., 1., 2.]).reshape_as(p)
        observed = masked_latent_mse(p, target, 9, [6])
        self.assertAlmostEqual(observed.item(), (1 + .25 * 4) / 1.25)
        observed.backward()
        self.assertEqual(p.grad[0, 0, 0].item(), 0)

    def test_pcflow_conditioning_losses_and_gradients_keep_bf16(self):
        source = torch.randn(1, 2, 3, 4, 4, dtype=torch.bfloat16)
        target = torch.randn_like(source)
        velocity = torch.randn_like(source, requires_grad=True)
        state = path_state(source, target, 0.8)
        student, teacher, _ = consistency_endpoints(source, target, state, velocity, velocity.detach(), 0.8)
        latent = masked_latent_mse(student, teacher, 9, [8])
        features = feature_frame_error(student, teacher).mean()
        for value in (state, student, teacher, latent, features):
            self.assertEqual(value.dtype, torch.bfloat16)
        (latent + features).backward()
        self.assertEqual(velocity.grad.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(velocity.grad).all())

    def test_normalization_matches_author_per_frame(self):
        x = torch.randn(2, 3, 4, 5, 6)
        flat = x.permute(0, 2, 1, 3, 4).flatten(0, 1)
        expected = (flat-flat.mean((2,3), keepdim=True)) / torch.sqrt(flat.var((2,3), correction=0, keepdim=True)+1e-10)
        observed = normalize_feature(x).permute(0, 2, 1, 3, 4).flatten(0, 1)
        torch.testing.assert_close(observed, expected)
        self.assertTrue(torch.isfinite(normalize_feature(torch.ones_like(x))).all())

    def test_layer_weights_and_teacher_detach(self):
        weights = normalized_layer_weights()
        self.assertAlmostEqual(sum(weights), 1)
        self.assertEqual(weights, tuple(w/2.875 for w in (1,.5,.25,.125,1)))
        a = torch.randn(2, 3, 2, 4, 4, requires_grad=True)
        b = torch.randn_like(a, requires_grad=True)
        feature_frame_error(a, b).mean().backward()
        self.assertIsNotNone(a.grad)
        self.assertIsNone(b.grad)

    def test_lambda_progress_schedule(self):
        for p, expected in ((0,0),(.49,0),(.5,0),(.75,.25),(1,.5)):
            self.assertEqual(perceptual_weight(p), expected)
        self.assertAlmostEqual((1-.75)*perceptual_weight(.75), .0625)

    def test_temporal_masks_all_feature_scales(self):
        for frames in (1,2,4):
            self.assertEqual(temporal_feature_weights(0, frames, 158, device="cpu").sum(), 0)
            self.assertEqual(temporal_feature_weights(39, frames, 158, device="cpu").sum(), 4)
            self.assertEqual(temporal_feature_weights(40, frames, 158, device="cpu").sum(), 1)
        g = torch.Generator().manual_seed(42)
        for _ in range(30):
            a,b=choose_feature_window(41,5,generator=g)
            self.assertTrue(0 <= a < b <= 41 and b-a==5)

    def test_curriculum_preserves_original_first_stage(self):
        import json
        from curriculum_bridge import validate_curriculum_config
        c = json.loads((Path(__file__).parents[1]/"configs/train_magpie_large_pcflow_b32.json").read_text())
        self.assertEqual(c["pcflow_loss"]["segments"],1)
        self.assertEqual(c["inference_steps"],1)
        for stage in ("short", "full"):
            merged = dict(c, **c["curriculum"][stage], stage=stage)
            validate_curriculum_config(merged)
            if stage == "short":
                self.assertEqual(merged["objective"], "latent_bridge")
                self.assertEqual(merged["endpoint_probability"], .5)
                self.assertEqual(merged["loss_micro_batch_size"], 1)
            else:
                self.assertEqual(merged["objective"], "pcflow_internal")
                self.assertEqual(merged["endpoint_probability"], 0)
                self.assertGreater(perceptual_weight(.8), 0)

    def test_factory_uses_original_large_only_in_phase_one(self):
        import json
        import curriculum_bridge
        c = json.loads((Path(__file__).parents[1]/"configs/train_magpie_large_pcflow_b32.json").read_text())
        for stage, expected in (("short", "OriginalLargeBridge"), ("full", "PCFlowBridge")):
            cfg = dict(c, **c["curriculum"][stage], stage=stage)
            with patch.object(curriculum_bridge,"OriginalLargeBridge") as original, patch.object(curriculum_bridge,"PCFlowBridge") as pcflow:
                curriculum_bridge.make_bridge(cfg,"cpu",mesh=None)
                chosen = original if expected == "OriginalLargeBridge" else pcflow
                other = pcflow if chosen is original else original
                chosen.assert_called_once_with(cfg,"cpu",mesh=None)
                other.assert_not_called()

    def test_shared_progress_across_microbatches(self):
        class Model(nn.Module):
            loss_components_progress_weighted = True
            endpoint_probability = 0
            def __init__(self):
                super().__init__()
                self.theta = nn.Parameter(torch.tensor(2.))
                self.seen = []
                self.calls = 0
            def sample_training_progress(self):
                self.calls += 1
                return .75
            def forward(self, pairs, progress, return_progress):
                self.seen.append(progress)
                loss = (1-progress) * torch.stack([(self.theta-p["x"])**2 for p in pairs]).mean()
                self.loss_components={"lcfm_loss":loss.detach(),"student_progress":loss.new_tensor(progress)}
                return loss, progress
        class Accelerator:
            autocast=staticmethod(contextlib.nullcontext)
            backward=staticmethod(lambda loss: loss.backward())
        pairs=[{"x":float(i),"target":[0]*5} for i in range(4)]
        a,b=Model(),Model()
        ra, ma = backward_training_batch(a,pairs,Accelerator(),loss_micro_batch_size=4)
        rb, mb = backward_training_batch(b,pairs,Accelerator(),loss_micro_batch_size=2)
        torch.testing.assert_close(a.theta.grad,b.theta.grad)
        torch.testing.assert_close(ma["lcfm_loss"],mb["lcfm_loss"])
        self.assertEqual(b.calls,1)
        self.assertEqual(b.seen,[.75,.75])
        self.assertEqual(mb["student_progress"].item(),.75)


if __name__ == "__main__":
    unittest.main()
