"""Development only: independent ASR check of native WAVs with OpenAI Whisper.

Whisper is a different model family from LFM3, so it is an independent listener.
Weights are cached under $WHISPER_CACHE (default dev/whisper-cache), never in $HOME.
Usage: dev/.venv/bin/python dev/transcribe.py [--model small.en] a.wav b.wav ...
"""
import argparse
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import whisper

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--model", default="small.en")
parser.add_argument("wavs", nargs="+")
args = parser.parse_args()
cache = os.environ.get("WHISPER_CACHE", str(HERE / "whisper-cache"))
model = whisper.load_model(args.model, device="cpu", download_root=cache)
for path in args.wavs:
    audio, rate = sf.read(path, dtype="float32")
    assert audio.ndim == 1, path
    # Whisper expects 16 kHz; resample the 24 kHz PCM with linear interpolation.
    n = int(round(len(audio) * 16000 / rate))
    audio16 = np.interp(np.arange(n) * rate / 16000, np.arange(len(audio)), audio).astype(np.float32)
    result = model.transcribe(audio16, language="en", fp16=False, temperature=0.0)
    print(f"{Path(path).name}: {len(audio) / rate:.2f}s: {result['text'].strip()!r}", flush=True)
