"""Development only. Run with the existing reference venv; writes only task fixtures."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import json
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_audio.sts import load
from mlx_audio.lm.models.lfm3 import Attention, RMSNorm
from mlx_audio.sts.models.lfm3_audio.depth import HeadRMSNorm

ROOT = Path(__file__).resolve().parent / "fixtures"
ROOT.mkdir(exist_ok=True)
MODEL = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots/000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8"
model = load(str(MODEL))
codec = model.codec()

# Independent native-primitive inputs and reference results.
x = mx.arange(128, dtype=mx.float32).reshape(1, 1, 1, 128) / 19 - 3
x = x.astype(mx.bfloat16)
a = model.language_model.model.layers[2].self_attn
norm = RMSNorm(128)
norm.weight = mx.linspace(.5, 1.5, 128).astype(mx.bfloat16)
head = HeadRMSNorm(128, 1e-5)
head.weight = norm.weight
mx.random.seed(1)
ops = {
    "x": x.astype(mx.float32),
    "norm_weight": norm.weight.astype(mx.float32),
    "rope": a._rope(x, 29).astype(mx.float32),
    "norm": norm(x).astype(mx.float32),
    "head_norm": head(x).astype(mx.float32),
    "permutation": mx.random.permutation(12),
}
logits = mx.arange(2017*12, dtype=mx.float32).reshape(1,12,2017) / 811
ops["logits"] = logits
ops["categorical"] = mx.random.categorical(logits)
spec = mx.array(np.ones((1,6,641), dtype=np.complex64))
ops["istft"] = codec.decoder.istft(spec)
mx.save_safetensors(str(ROOT / "ops.safetensors"), ops)

short = "The quick brown fox jumps over the lazy dog near the river bank."
long = ("The local voice service runs on this Mac. It streams speech as soon "
        "as the first audio is ready. You can interrupt playback whenever you "
        "need to. " * 3)[:400]
manifest = {"mlx": mx.__version__, "revision": MODEL.name, "examples": []}
for seed, voice, text in [(1,"female",short),(2,"male",short),(3,"female",long),(4,"male",long)]:
    mx.random.seed(seed)
    messages = [
        {"role":"system","content":f"Perform TTS in American English using a {voice} voice."},
        {"role":"user","content":[{"type":"text","text":text.strip()}]},
    ]
    prompt = model.processor.apply_chat_template(messages)
    inputs = model.processor.prepare(messages)
    frames, tokens = [], []
    start = time.perf_counter()
    for token, codes in model.stream_slots(
        **inputs, max_tokens=4096, generation_mode="audio",
        temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
        audio_temperature=1.0, audio_top_k=128,
        audio_repetition_penalty=1.1, audio_repetition_window=4096,
    ):
        tokens.append(token)
        if codes is not None and codes[0].item() != 2016:
            frames.append(codes)
    assert tokens[-1] in {124900,125014,model.config.text_end_token_id}
    codes = mx.stack(frames,axis=-1)
    audio = codec.decode(codes)
    mx.eval(audio)
    mx.save_safetensors(str(ROOT / f"seed{seed}.safetensors"), {
        "codes":codes, "audio":audio, "prompt_ids":inputs["input_ids"],
        "prefill_hidden":model.language_model.model(
            mx.concatenate([inputs["input_ids"],mx.array([[model.config.audio_start_token_id]])],axis=1),
            cache=model.make_cache())[:,-1].astype(mx.float32),
    })
    entry = {"seed":seed,"voice":voice,"text":text,"chars":len(text),"prompt":prompt,
             "frames":len(frames),"samples":audio.size,"tokens":tokens,"seconds":time.perf_counter()-start}
    manifest["examples"].append(entry)
    (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in entry.items() if k not in {"prompt","tokens","text"}}),flush=True)
