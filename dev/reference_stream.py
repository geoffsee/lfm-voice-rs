"""Development only: upstream codec decoded with the reference service's stream windows."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_audio.sts import load

ROOT = Path(__file__).resolve().parent / "fixtures"
MODEL = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots/000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8"
codec = load(str(MODEL)).codec()

# Same window rule as spec-ai utilities/lfm-voice/backend.py StreamDecoder.
def stream(codes, first=3, chunk=6, context=24, lookahead=1):
    frames, emitted, out = [], 0, []
    def decode(until):
        nonlocal emitted
        start = max(0, emitted - context)
        audio = np.asarray(codec.decode(mx.stack(frames[start:], axis=-1)))
        out.append(audio[(emitted - start) * 1920:(until - start) * 1920])
        emitted = until
    for t in range(codes.shape[1]):
        frames.append(codes[:, t])
        need = first if emitted == 0 else chunk
        if len(frames) - emitted >= need + lookahead:
            decode(len(frames) - lookahead)
    if len(frames) > emitted:
        decode(len(frames))
    return np.concatenate(out)

result = {}
for seed in range(1, 5):
    codes = mx.load(str(ROOT / f"seed{seed}.safetensors"))["codes"]
    result[f"stream{seed}"] = mx.array(stream(codes))
    print(seed, result[f"stream{seed}"].shape)
mx.save_safetensors(str(ROOT / "stream.safetensors"), result)
