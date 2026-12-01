"""Development only: per-step generation probe for seed1 (first frames)."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import mlx.core as mx
from mlx_audio.sts import load
from mlx_audio.sts.models.lfm3_audio.depth import sample, normalize_eos, embed_frames
ROOT = Path(__file__).resolve().parent / "fixtures"
MODEL = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots/000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8"
model = load(str(MODEL))
depth, lm = model.depth_decoder, model.language_model.model
ids = mx.load(str(ROOT / "seed1.safetensors"))["prompt_ids"]
ids = mx.concatenate([ids, mx.array([[125012]])], axis=1)
mx.random.seed(1)
cache = model.make_cache()
hidden = lm(cache=cache, input_embeddings=lm.embed_tokens(ids))[:, -1]
out, history = {}, []
for f in range(3):
    order = mx.random.permutation(12).reshape(1, -1)
    hist = mx.stack(history)[None].swapaxes(-1, -2) if history else None
    codes = mx.zeros((1, 12), mx.int32); revealed = mx.zeros((1, 12), mx.bool_)
    out[f"hidden{f}"] = hidden.astype(mx.float32); out[f"order{f}"] = order
    for p, start in enumerate([0, 4, 8]):
        pick = mx.put_along_axis(mx.zeros((1, 12), mx.bool_), order[:, start:start+4], mx.array(True), axis=-1)
        logits = depth(hidden, codes, ~revealed)
        out[f"logits{f}_{p}"] = logits.astype(mx.float32)
        out[f"codesin{f}_{p}"] = codes
        sampled = sample(logits, 1.0, 128, 1.1, hist)
        codes = mx.where(pick, sampled.astype(mx.int32), codes); revealed = revealed | pick
    codes = normalize_eos(codes, 2016)[0]
    out[f"codes{f}"] = codes
    history.append(codes)
    embed = embed_frames(model.codebook_embedding, codes)
    out[f"embed{f}"] = embed.astype(mx.float32)
    hidden = lm(cache=cache, input_embeddings=embed.reshape(1, 1, -1))[:, -1]
fx = mx.load(str(ROOT / "seed1.safetensors"))["codes"]
print("matches fixture:", [bool((out[f"codes{f}"] == fx[:, f]).all()) for f in range(3)])
mx.save_safetensors(str(ROOT / "steps.safetensors"), out)
