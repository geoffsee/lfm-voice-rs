"""Development only: FP32 CPU LiquidCodec decode of the reference codec IDs.

Separates codec implementation error from BF16 rounding noise: writes
dev/fixtures/torch/codec_f32.safetensors with audio{seed} for each seed fixture.
Usage: dev/.venv/bin/python dev/reference_codec.py
"""
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor

REVISION = "2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures" / "torch"
cache = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
MODEL = cache / "models--LiquidAI--LFM3-Audio-2B/snapshots" / REVISION
torch.set_grad_enabled(False)
codec = AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True).audio_tokenizer.to("cpu", torch.float32).eval()


def snr(a, b):
    return float(10 * torch.log10((b**2).sum() / ((a - b) ** 2).sum()))


out = {}
for seed in (1, 2, 3, 4):
    f = load_file(str(OUT / f"seed{seed}.safetensors"))
    audio = codec.decode(f["codes"].long()[None]).audio_values[0].float().contiguous()
    out[f"audio{seed}"] = audio
    print(f"seed{seed}: PyTorch BF16 (fixture) vs PyTorch FP32: {snr(f['audio'], audio):.3f} dB", flush=True)
save_file(out, str(OUT / "codec_f32.safetensors"))
