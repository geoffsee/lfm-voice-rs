"""Development only: transcribe native WAVs with the upstream LFM3 ASR task."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import struct, sys
from pathlib import Path
import numpy as np
from mlx_audio.sts import load

MODEL = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots/000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8"

def read_f32_wav(path):
    data = Path(path).read_bytes()
    pos, rate, samples = 12, None, None
    while pos < len(data):
        tag, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if tag == b"fmt ":
            fmt, channels, rate = struct.unpack("<HHI", body[:8])
            # hound writes WAVE_FORMAT_EXTENSIBLE; its subformat GUID starts with 3 (IEEE float).
            if fmt == 0xFFFE:
                fmt = struct.unpack("<H", body[24:26])[0]
            assert fmt == 3 and channels == 1, (fmt, channels)
        elif tag == b"data":
            samples = np.frombuffer(body, dtype="<f4")
        pos += 8 + size + (size & 1)
    return samples, rate

model = load(str(MODEL))
for path in sys.argv[1:]:
    audio, rate = read_f32_wav(path)
    result = model.generate(audio, task="asr", language="English", sample_rate=rate, max_new_tokens=512)
    print(f"{Path(path).name}: {len(audio) / rate:.2f}s: {result.text!r}", flush=True)
