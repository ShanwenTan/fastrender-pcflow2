"""Real pretrained Wan VAE: feature equivalence + LCPL backward, no DiT run."""
from pathlib import Path
import argparse
import sys
import json
import time

import torch
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.models.wan_video_vae import count_conv3d, unpatchify

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcflow_decoder import decode_feature_chunk, scaled_chunk, internal_decoder_loss
from forward_precision import configure_vae_bf16
from solar_pairs import read_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/Wan2.2-TI2V-5B")
    parser.add_argument("--video", required=True, help="A 1344×768, 24-FPS clip with at least 17 frames")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(53)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    root = Path(args.model_dir)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[ModelConfig(path=str(root/"Wan2.2_VAE.pth"))],
        tokenizer_config=ModelConfig(path=str(root/"google/umt5-xxl")), redirect_common_files=False,
    )
    pipe.freeze_except([])
    pipe.vae.eval()
    configure_vae_bf16(pipe.vae)
    frames, _ = read_clip(args.video,
                          17, (1344,768), 24, require_native_size=True)
    with torch.no_grad():
        video=pipe.preprocess_video(frames, device=device)
        latent=pipe.vae.encode([video[0]],device=device,tiled=False)
    vae=pipe.vae
    decoder=vae.model.decoder
    cache=(None,)*count_conv3d(decoder)
    for index in range(5):
        captured=[]
        def capture(_, __, out):
            captured.append(out[0] if isinstance(out,tuple) else out)
        hooks=[decoder.middle[-1].register_forward_hook(capture)]
        hooks.extend(layer.register_forward_hook(capture) for layer in list(decoder.upsamples)[:3])
        with torch.no_grad():
            chunk=latent[:,:,index:index+1]
            native,native_cache,_=decoder(vae.model.conv2(scaled_chunk(vae,chunk)),feat_cache=list(cache),feat_idx=[0],first_chunk=index==0)
            captured.append(unpatchify(native,patch_size=2))
        for h in hooks:h.remove()
        with torch.no_grad():
            observed,new_cache=decode_feature_chunk(vae,chunk,cache,first_chunk=index==0)
        for a,b in zip(observed,captured,strict=True): torch.testing.assert_close(a,b,rtol=0,atol=0)
        for a,b in zip(new_cache,native_cache,strict=True):
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            else:
                assert a == b
        cache=new_cache
    del cache,captured,observed,new_cache,native_cache,native
    torch.cuda.empty_cache()
    started=time.monotonic()
    ref=(latent+.03*torch.randn_like(latent)).requires_grad_(True)
    pred=(latent+.05*torch.randn_like(latent)).requires_grad_(True)
    baseline, levels, coverage=internal_decoder_loss(vae,pred,ref,14,
                                                    start=1,end=5,checkpoint_chunks=False)
    baseline.backward()
    expected_grad=pred.grad.clone()
    pred.grad=None
    assert ref.grad is None
    checked, checked_levels, _=internal_decoder_loss(vae,pred,ref,14,
                                                   start=1,end=5,checkpoint_chunks=True)
    checked.backward()
    torch.testing.assert_close(checked,baseline,rtol=0,atol=0)
    torch.testing.assert_close(checked_levels,levels,rtol=0,atol=0)
    torch.testing.assert_close(pred.grad,expected_grad,rtol=2e-2,atol=2e-5)
    assert ref.grad is None
    assert all(p.grad is None for p in vae.parameters())
    assert torch.isfinite(pred.grad).all() and pred.grad[:,:,1:].abs().sum()>0
    assert pred.grad[:,:,0].abs().sum()==0
    assert coverage==13
    # Suffix gradients must reach all supervised tokens, including the early
    # tokens whose cached activations influence later decoder chunks.
    assert all(pred.grad[:,:,i].abs().sum()>0 for i in range(1,5))
    with torch.no_grad():
        identical,_,_=internal_decoder_loss(vae,latent,latent,17,start=0,end=5)
    assert identical.item()==0
    print("PCFLOW_DECODER_OK",json.dumps({"loss":float(checked.detach()),"levels":checked_levels.detach().tolist(),
          "gradient_norm":float(pred.grad.norm()),"seconds":time.monotonic()-started,
          "gpu_peak_gib":torch.cuda.max_memory_allocated()/1024**3}),flush=True)


if __name__=="__main__":main()
