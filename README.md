# lfm-voice

Offline, resident, native Rust speech synthesis for
[LiquidAI LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B)
(the standard BF16 checkpoint) on [Candle](https://github.com/huggingface/candle).
Metal (macOS) and CUDA (Linux) are both validated: Metal on an M3 Max, CUDA
on an NVIDIA GB10 (aarch64, CUDA 13.0, sm_121). A CPU fallback exists
(FP32, far slower than real time). There is no Python, PyO3, subprocess, or
HTTP service in the runtime.

- One resident `Synthesizer` owns the model on a dedicated worker thread.
- Female and male voices. The default language is American English, and the
  system prompt is `Perform TTS in {language} using a {voice} voice.`
- Output is 24 kHz mono `f32` PCM, streamed in bounded chunks. The first chunk
  holds 3 codec frames (240 ms) and later chunks hold 6 frames (480 ms).
- Errors are typed. Cancellation works during generation and while the
  producer waits on a full queue. Dropping a stream cancels it, and `close()`
  joins the worker.
- Each request reports timing and backpressure statistics.
- A CLI is included. Playback is optional (the `playback` feature), and WAV
  files are written only when `--output` is given.

## Layout

`src/engine.rs` (worker, queues, lifecycle), `src/model.rs` (checkpoint
validation, depth decoder, generation), `src/trunk.rs` (LFM3 trunk:
convolution, attention, caches), `src/codec.rs` (LiquidCodec decode, ISTFT,
streaming ring), `src/sampling.rs` (seeded sampling), `src/weights.rs`
(strict tensor admission), `src/ops.rs` (backends, normalization, RoPE),
`src/input.rs` (requests, segmentation), `src/bin/lfm-voice.rs` (CLI),
`tests/` (admission, lifecycle, offline), `docs/` (architecture, provenance),
`dev/` (reference fixtures, measurement, CUDA validation).
