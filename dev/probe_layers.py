"""Development only: per-layer backbone probe for seed1 prefill."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import mlx.core as mx
from mlx_audio.sts import load
from mlx_audio.lm.models.base import create_attention_mask
ROOT = Path(__file__).resolve().parent / "fixtures"
MODEL = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots/000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8"
model = load(str(MODEL))
lm = model.language_model.model
ids = mx.load(str(ROOT / "seed1.safetensors"))["prompt_ids"]
ids = mx.concatenate([ids, mx.array([[125012]])], axis=1)
out = {"ids": ids.astype(mx.int32)}
for k in [0, 1, 2, 3, 5, 12, 24]:
    cache = lm.make_cache()
    x = lm.embed_tokens(ids)
    for layer, c in list(zip(lm.layers, cache))[:k]:
        window = lm.args.sliding_window if layer.layer_type == "sliding_attention" else None
        mask = create_attention_mask(x, c, window_size=window) if layer.is_attention_layer else None
        x = layer(x, mask=mask, cache=c)
    out[f"raw{k}"] = x.astype(mx.float32)
    out[f"normed{k}"] = lm.embedding_norm(x).astype(mx.float32)
mx.save_safetensors(str(ROOT / "layers.safetensors"), out)
print("ok", ids.shape)
