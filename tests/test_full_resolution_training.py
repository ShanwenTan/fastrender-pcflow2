from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.pipelines.wan_video import model_fn_wan_video
from bf16_adamw import BF16AdamW, stochastic_add_
from forward_precision import configure_wan_bf16, rotary_embedding
from large_dit import WanDenoiser
from solar_pairs import fit_frame, read_ref
from training_recovery import capture_training_state, learning_rate_at_step, load_training_state, training_state_path


class FullResolutionTrainingTests(unittest.TestCase):
    def test_wan_bf16_forward_and_backward_with_block_checkpoint(self):
        dit = WanModel(dim=24, in_dim=4, ffn_dim=48, out_dim=4, text_dim=8, freq_dim=8,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=1, num_layers=2,
                       has_image_input=False, seperated_timestep=True, require_vae_embedding=False,
                       require_clip_embedding=False, fuse_vae_embedding_in_latents=True)
        dit = dit.to(torch.bfloat16)
        configure_wan_bf16(dit)
        for index, block in enumerate(dit.blocks):
            dit.blocks[index] = checkpoint_wrapper(block)
        model = WanDenoiser(dit, model_fn_wan_video)
        video = torch.randn(1, 4, 3, 4, 4, dtype=torch.bfloat16)
        text = torch.randn(1, 6, 8, dtype=torch.bfloat16)
        time = torch.tensor([660.], dtype=torch.bfloat16)
        prediction = model(video, time, text)
        self.assertEqual(prediction.dtype, torch.bfloat16)
        prediction.square().mean().backward()
        self.assertEqual(prediction.shape, video.shape)
        for param in model.parameters():
            self.assertEqual(param.grad.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_bf16_rotary_embedding_matches_wan_pair_layout(self):
        values = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.bfloat16)
        freqs = torch.tensor([[[0.0, 1.0]]], dtype=torch.bfloat16)
        expected = torch.tensor([[[-2.0, 1.0, -4.0, 3.0]]], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(rotary_embedding(values, freqs, 2), expected))

    def test_bf16_stochastic_rounding_keeps_sub_ulp_updates(self):
        torch.manual_seed(19)
        weights = torch.ones(32768, dtype=torch.bfloat16)
        update = torch.full_like(weights, -0.0002)
        stochastic_add_(weights, update)
        actual = weights.double().mean().item() - 1.0
        self.assertAlmostEqual(actual, update[0].item(), delta=0.00002)

    def test_warmup_only(self):
        cfg = {"learning_rate": 2e-5, "lr_warmup_steps": 100}
        self.assertAlmostEqual(learning_rate_at_step(cfg, 1), 2e-7, places=15)
        self.assertEqual(learning_rate_at_step(cfg, 100), 2e-5)
        self.assertEqual(learning_rate_at_step(cfg, 1500), 2e-5)
        self.assertEqual(learning_rate_at_step({"learning_rate": 1e-5}, 1), 1e-5)

    def test_native_pixels_and_rejects_wrong_dimensions(self):
        image = Image.new("RGB", (1344, 768), "red")
        image.putpixel((0, 0), (1, 2, 3))
        sample = BytesIO()
        image.save(sample, format="PNG")
        sample.seek(0)
        reference = read_ref(sample, (1344, 768), require_native_size=True)
        self.assertEqual(reference.tobytes(), image.tobytes())
        low_res = Image.new("RGB", (576, 320))
        with self.assertRaisesRegex(ValueError, "native size"):
            fit_frame(low_res, (1344, 768), Image.Resampling.BICUBIC, True, "proxy")

    def test_adamw_ema_and_checkpoint_are_bf16(self):
        weights = nn.Parameter(torch.ones(4096, dtype=torch.bfloat16))
        optimizer = BF16AdamW([weights], lr=0.01, weight_decay=0.01, ema_decay=0.995)
        for _ in range(3):
            weights.grad = torch.full_like(weights, 0.25)
            optimizer.step()
        self.assertLess(weights.double().mean().item(), 0.98)
        ema = optimizer.state[weights]["ema"]
        self.assertGreater(ema.double().mean().item(), weights.double().mean().item())
        snapshot = weights.detach().clone()
        with optimizer.ema_parameters():
            torch.testing.assert_close(weights, ema)
        self.assertTrue(torch.equal(weights, snapshot))
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder)
            cfg = {"max_steps": 2}
            state = capture_training_state(optimizer, SimpleNamespace(), weights.device, cfg, step=3, world_size=1)
            for checkpoint_dtype in (torch.bfloat16, torch.float32):
                state["optimizer"] = [{
                    key: value.to(checkpoint_dtype) if isinstance(value, torch.Tensor) else value
                    for key, value in optimizer.state[weights].items()
                }]
                torch.save(state, training_state_path(checkpoint, 0))
                restored = BF16AdamW([weights], lr=0.01, weight_decay=0.01, ema_decay=0.995)
                load_training_state(checkpoint, restored, cfg, step=3, rank=0, world_size=1)
                for key in ("exp_avg", "exp_avg_sq", "ema"):
                    self.assertEqual(restored.state[weights][key].dtype, torch.bfloat16)
                    self.assertTrue(torch.equal(restored.state[weights][key], optimizer.state[weights][key]))


if __name__ == "__main__":
    unittest.main()
