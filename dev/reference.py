"""Development only: PyTorch/Transformers reference fixtures for the native port.

Runs LiquidAI's standard Transformers implementation (trust_remote_code modeling files
of the pinned checkpoint) in BF16 on $REF_DEVICE (default mps; CPU BF16 depthwise
conv1d is impractically slow). Primitive and per-layer fixtures are computed on the CPU and writes fixtures to dev/fixtures/torch.
Usage: dev/.venv/bin/python dev/reference.py [model_dir]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import torch
from safetensors.torch import save_file
from transformers import AutoModelForMultimodalLM, AutoProcessor

REVISION = "2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures" / "torch"
OUT.mkdir(parents=True, exist_ok=True)
cache = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else cache / "models--LiquidAI--LFM3-Audio-2B/snapshots" / REVISION
torch.set_num_threads(8)
torch.set_grad_enabled(False)
DEV = os.environ.get("REF_DEVICE", "mps")

model = AutoModelForMultimodalLM.from_pretrained(str(MODEL), dtype=torch.bfloat16, device_map=DEV, trust_remote_code=True).eval()
processor = AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True)
codec = processor.audio_tokenizer.to(DEV).eval()
lm = model.model.language_model
depth = model.model.depth_decoder
mod = sys.modules[type(lm).__module__]
audio_mod = sys.modules[type(model).__module__]
f32 = lambda t: t.detach().float().cpu().contiguous()


def prompt_ids(text, voice):
    conversation = [
        {"role": "system", "content": f"Perform TTS in American English using a {voice} voice."},
        {"role": "user", "content": text.strip()},
        {"role": "assistant", "content": "<|audio_start|>"},
    ]
    return processor.apply_chat_template(conversation, continue_final_message=True, tokenize=True,
                                         return_dict=True, return_tensors="pt")["input_ids"].to(DEV)


# Primitives and per-layer states were generated once on the CPU; regenerate by deleting them.
if not (OUT / "layers.safetensors").exists():
  raise SystemExit("generate ops/layers fixtures with REF_DEVICE=cpu first")
_ = """
x = (torch.arange(128, dtype=torch.float32).reshape(1, 1, 1, 128) / 19 - 3).to(torch.bfloat16)
w = torch.linspace(0.5, 1.5, 128).to(torch.bfloat16)
norm = mod.Lfm3RMSNorm(128, eps=1e-5)
norm.weight.data = w.clone()
head = audio_mod.Lfm3AudioRMSNorm(128, eps=1e-5)
head.weight.data = w.clone()
cos, sin = lm.rotary_emb(x, torch.tensor([[29]]), "full_attention")
rope, _ = mod.apply_rotary_pos_emb(x, x, cos, sin)
spec = torch.ones((1, 641, 6), dtype=torch.complex64)
audio, envelope = codec.decoder.istft(spec)
save_file({"x": f32(x), "norm_weight": f32(w), "norm": f32(norm(x)), "head_norm": f32(head(x)),
           "rope": f32(rope), "istft": f32(audio[:, 480:-480] / envelope[480:-480])}, str(OUT / "ops.safetensors"))

short = (HERE / "texts/short.txt").read_text().strip()
long = (HERE / "texts/long400.txt").read_text().strip()
assert len(long) == 400, len(long)

# Per-layer backbone states, teacher-forced prompt (seed-1 prompt plus <|audio_start|>).
ids = prompt_ids(short, "female")
captured = []
hooks = [layer.register_forward_hook(lambda m, a, o: captured.append(o.detach())) for layer in lm.layers]
embeds = lm.embed_tokens(ids)
final = lm(inputs_embeds=embeds, use_cache=False).last_hidden_state
for h in hooks:
    h.remove()
layers = {"ids": ids[0].to(torch.int32), "raw0": f32(embeds), "normed0": f32(lm.embedding_norm(embeds))}
for k in (1, 2, 3, 5, 12, 24):
    layers[f"raw{k}"] = f32(captured[k - 1])
    layers[f"normed{k}"] = f32(lm.embedding_norm(captured[k - 1]))
assert torch.equal(layers["normed24"], f32(final))
save_file(layers, str(OUT / "layers.safetensors"))
"""
short = (HERE / "texts/short.txt").read_text().strip()
long = (HERE / "texts/long400.txt").read_text().strip()

manifest = {"torch": torch.__version__, "revision": REVISION, "device": DEV, "dtype": "bfloat16", "examples": []}
DEPTH_FRAMES = 24
for seed, voice, text in [(1, "female", short), (2, "male", short), (3, "female", long), (4, "male", long)]:
    ids = prompt_ids(text, voice)
    torch.manual_seed(seed)
    start = time.perf_counter()
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=4096,
                         audio_temperature=1.0, audio_top_k=128, audio_repetition_penalty=1.1,
                         audio_repetition_window=4096, return_dict_in_generate=True)
    seconds = time.perf_counter() - start
    tokens = out.sequences[0, ids.shape[1]:].tolist()
    assert tokens[-1] in (124900, 125014), tokens[-10:]
    n = int(out.audio_lengths[0])
    codes = out.audio_codes[0, :, :n]  # (12, frames)
    assert int(codes.max()) < 2016
    one_shot = codec.decode(codes[None]).audio_values[0]

    # Teacher-forced backbone hidden states preceding every frame and the final audio EOS frame.
    frames = codes.T
    eos = torch.full((1, 12), 2016, dtype=frames.dtype, device=frames.device)
    forced = torch.cat((lm.embed_tokens(ids), model.model.get_audio_out_embeds(frames)[None]), dim=1)
    hidden = lm(inputs_embeds=forced, use_cache=False).last_hidden_state[0, ids.shape[1] - 1:]
    # Depth logits for fixed reveal orders and the reference codes.
    g = torch.Generator().manual_seed(1000 + seed)
    count = min(DEPTH_FRAMES, n)
    orders = torch.stack([torch.randperm(12, generator=g) for _ in range(count)])
    logits = torch.empty((count, 3, 12, 2017))
    for t in range(count):
        revealed = torch.zeros(12, dtype=torch.bool, device=DEV)
        for p in range(3):
            logits[t, p] = depth(hidden[t:t + 1], frames[t:t + 1] * revealed, ~revealed[None])[0].float().cpu()
            revealed[orders[t, 4 * p:4 * p + 4].to(DEV)] = True
    fixture = {
        "prompt_ids": ids[0].to(torch.int32).cpu(), "codes": codes.to(torch.int32).cpu().contiguous(),
        "audio": f32(one_shot), "hidden": f32(hidden), "orders": orders.to(torch.int32),
        "depth_logits": logits.contiguous(), "frame_embeds": f32(model.model.get_audio_out_embeds(torch.cat((frames[:4], eos)))),
    }
    if seed == 1:
        latents = codec.quantizer.decode(codes[None]).mT.to(torch.bfloat16)
        emb = codec.from_quantizer(latents)
        fixture["codec_embeddings"] = f32(emb)
        h = codec.decoder.lfm(inputs_embeds=torch.nn.functional.interpolate(emb.mT, emb.shape[1] * 6, mode="nearest-exact").mT,
                              use_cache=False).last_hidden_state
        fixture["codec_hidden"] = f32(h)
        fixture["codec_spectrum"] = f32(codec.decoder.lin(h))
    save_file(fixture, str(OUT / f"seed{seed}.safetensors"))
    entry = {"seed": seed, "voice": voice, "text": text, "chars": len(text), "frames": n,
             "samples": one_shot.numel(), "slots": len(tokens) + 1, "tokens": tokens, "seconds": seconds}
    manifest["examples"].append(entry)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in entry.items() if k not in ("tokens", "text")}), flush=True)
