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

The previous MLX implementation is preserved at git commit `aa850c1`.

## Setup

### macOS (Apple Silicon, Metal)

- Xcode or the Command Line Tools. Candle compiles its Metal shaders at run
  time, so no Metal toolchain step is needed at build time.
- Rust with edition 2024 support (development used `rustc 1.101.0-nightly`).
- About 4.4 GB of memory while the model is resident (see
  [Measurements](#measurements)).

```sh
cargo build --release --features metal
```

### Linux (NVIDIA, CUDA)

- NVIDIA driver and CUDA toolkit with `nvcc` on `PATH` (Candle builds its CUDA
  kernels with `nvcc`; set `CUDA_COMPUTE_CAP` if detection fails).
- Rust with edition 2024 support.

```sh
cargo build --release --features cuda
dev/validate-cuda.sh            # lint, tests, reference gates, measurements
```

`cargo check --features cuda` cannot run on macOS: the `candle-kernels` build
script fails with `NvccNotFound`. Validated on Ubuntu 24.04 aarch64 with an
NVIDIA GB10, CUDA 13.0 (`/usr/local/cuda-13.0/bin` on `PATH`,
`CUDA_COMPUTE_CAP=121`) and Rust 1.99.1 stable; the first release build took
2 min 37 s. Copy `dev/fixtures/torch/` from a machine that ran
`dev/reference.py` before running the reference gates. `dev/measure.sh` falls
back to a Python `getrusage` wrapper for peak RSS when GNU `time` is missing.

`.cargo/config.toml` points `target-dir` and `TMPDIR` at this checkout because
the development machine's system disk was nearly full. Edit or remove it on
other machines.

## Model installation (one time, explicit)

The library and CLI never download anything. Install the pinned snapshot
ahead of time (the `assets/` folder is not needed):

```sh
hf download LiquidAI/LFM3-Audio-2B \
  --revision 2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1 --exclude 'assets/*'
```

`Options::default()` resolves `$HF_HUB_CACHE` (or `$HF_HOME/hub`, or
`~/.cache/huggingface/hub`)
`/models--LiquidAI--LFM3-Audio-2B/snapshots/2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1`.
Weights are memory-mapped and uploaded to the device; they are never copied on
disk. You can pass any directory with the same files through
`Options::model_dir` or `--model-dir`. Loading validates the configuration,
the special token IDs, and every tensor's name, shape, and dtype (unused audio
input tensors are explicitly allowlisted). It fails with `Error::ModelMissing`
or `Error::Checkpoint` rather than guessing.

The weights are licensed under the LFM Open License v1.0 and are not
distributed with this crate; see [docs/provenance.md](docs/provenance.md).

## Offline operation

Nothing in the library or CLI opens a network connection. The test
`cli_runs_with_network_denied` (in `tests/offline.rs`) and `dev/measure.sh`
run the release CLI under `sandbox-exec` with all network access denied and an
empty environment, and both synthesize successfully.

## Library API

```rust
use lfm_voice::{Backend, Options, Request, SpeechEvent, Synthesizer, Voice};

let options = Options { backend: Backend::Auto, ..Options::default() };
let mut synth = Synthesizer::load(options)?;   // resident
let mut request = Request::new("Hello from a native voice.");
request.voice = Voice::Male;               // default Female
request.language = "British English".into(); // default "American English"
request.seed = Some(7);                    // optional, reproducible sampling

let mut stream = synth.synthesize(request)?;  // returns immediately
let cancel = stream.cancellation();           // cloneable, Send
for event in &mut stream {
    match event? {
        SpeechEvent::Audio(chunk) => {
            // chunk.samples: Vec<f32>, mono, chunk.sample_rate == 24_000,
            // chunk.sample_offset: absolute offset within the request.
        }
        SpeechEvent::Done(stats) => println!("{stats:?}"),
    }
}
synth.close()?;   // cancels outstanding work and joins the worker
```

`Backend::Auto` uses CUDA when built with `cuda`, else Metal when built with
`metal`, else the CPU. `Backend::{Cpu, Metal, Cuda}` force a device; asking for
a backend that was not compiled in is `Error::Device`.

Semantics:

- **Success** comes only from `SpeechEvent::Done`. `Error::GenerationLimit`,
  `Error::NoAudio`, `Error::Cancelled`, and the other errors are terminal,
  even when some audio was already streamed.
- **Queueing.** One request can be active and one pending. A third
  `synthesize` call returns `Error::Busy` immediately. A cancelled or dropped
  request frees its slot once the worker notices (about 13 ms in tests).
- **Backpressure.** Each stream has a bounded queue of
  `Options::chunk_capacity` chunks (default 4). When the consumer falls
  behind, the worker waits and does not buffer more audio. The wait is
  reported separately as `Statistics::backpressure_s`.
- **Cancellation.** `SpeechStream::cancel`, `Cancellation::cancel`, dropping
  the stream, and `Synthesizer::close` are checked between layers, MaskGIT
  passes, codec decodes, and queue waits. `cancel_and_wait()` blocks until the
  worker acknowledges.
- **One synthesizer per process.** A second `Synthesizer::load` returns
  `Error::AlreadyLoaded` until the first one is closed or dropped.
- **Input.** Text must be non-empty, at most 1 MB, and free of control
  characters and the reserved `<|` delimiter. The language must appear in
  `LANGUAGES`, and `max_slots` must be in 1..=4096 per segment (default 4096).
  Long text is split at sentence, then word, boundaries into segments of at
  most 400 characters, synthesized in order into one stream.
- **Sampling** follows the reference. Text is greedy with `<|audio|>` and
  `<|audio_out|>` suppressed. Audio uses temperature 1, top-k 128, repetition
  penalty 1.1 over a 4096-frame history, and 3 MaskGIT passes of 4 codebooks
  in random order. Any code 2016 ends speech, and only a text stop (124900 or
  125014) completes a segment.
- **Seeds** drive a ChaCha20 stream on the worker. The same seed gives the
  same audio on the same backend and build. Seeds do not reproduce PyTorch's
  samples, and different backends may produce different, equally valid audio.

Run the example with
`cargo run --release --features metal --example stream -- "Some text."`.

## CLI

```sh
cargo build --release --features metal     # add playback for --play
B=target/release/lfm-voice
$B --text "Hello there." --output hello.wav
echo "Text from stdin." | $B --voice male
$B --file speech.txt --play                # requires --features playback
$B --file speech.txt --device cpu          # force a backend (auto|cpu|metal|cuda)
$B --file speech.txt --cancel-after-ms 1500   # cancellation demo
$B --file speech.txt --consumer-delay-ms 500  # slow-consumer demo
$B --text "Warm runs." --repeat 3          # repeated resident requests
$B --list-languages
```

The CLI writes JSON events (`loaded`, `done` with statistics, and `failed`
with `cancel_to_ack_s`) to stderr. Ctrl-C cancels the request in progress.
Exit codes: 0 success, 2 invalid input, 130 cancelled, 1 any other error.

## Validation

Development-only Python programs in `dev/` (venv `dev/.venv`: PyTorch 2.15,
Transformers 5.24.1, openai-whisper) produce fixtures; they never run at
runtime:

- `reference.py`: the checkpoint's own Transformers modeling code in BF16.
  Primitives and per-layer backbone states on the CPU; seeds 1–4 (short and
  400-character text, both voices) on MPS, because CPU BF16 depthwise
  convolution is impractically slow. Writes prompt IDs, generated codec IDs,
  one-shot audio, teacher-forced backbone states, depth logits for fixed
  reveal orders, frame embeddings, and codec intermediates.
- `reference_codec.py`: FP32 CPU codec decode of the same codec IDs.
- `transcribe.py`: Whisper `small.en` ASR (independent of LFM3).

```sh
cargo fmt --check
cargo clippy --all-targets --features metal,validation -- -D warnings
cargo test --features metal,validation
cargo test --release --features metal,validation --test admission -- --include-ignored --nocapture
cargo test --release --features metal --test lifecycle -- --ignored --nocapture
cargo test --release --features metal --test offline -- --include-ignored
dev/measure.sh tmp/measure metal
```

Every reference comparison uses identical inputs (never shared RNG) and
requires SNR above 30 dB with exact lengths. Results on Metal (M3 Max):

| Check | Result |
| --- | --- |
| RMSNorm / head RMSNorm / partial RoPE / ISTFT primitives (CPU) | 49.1 dB / exact / exact / exact |
| Prompt token IDs, seeds 1–4 | identical |
| Backbone after 1/2/3/5/12/24 layers (CPU BF16 reference) | raw 57.6 / 53.3 / 49.4 / 46.7 / 45.9 / 38.4 dB; final-normed 34.5 dB |
| Teacher-forced backbone over reference codec IDs, seeds 1–4 | 37.6 / 37.6 / 37.6 / 37.4 dB |
| Depth logits, identical hidden state and reveal order (24 frames x 3 passes) | 44.5 / 44.1 / 44.7 / 44.4 dB |
| Depth argmax agreement | 818, 808, 815, 806 of 864 (93–95 %) |
| Sampled-code agreement with a shared uniform draw | 679, 661, 678, 657 of 864 (76–79 %) |
| Frame embeddings | 49.2–50.1 dB |
| Codec one-shot vs PyTorch FP32 decode, seeds 1–4 | 114.3 / 114.6 / 112.9 / 106.7 dB, exact lengths |
| Codec streamed vs native one-shot | 117.0 / 115.0 / 102.8 / 93.8 dB |
| Codec streamed vs PyTorch FP32 one-shot | 113.2 / 112.3 / 103.3 / 95.6 dB |
| Codec vs PyTorch BF16 decode (informational) | 28.8 / 35.8 / 33.7 / 26.8 dB |
| Same-backend seeded determinism (library and engine) | identical |
| Whisper ASR, native unseeded 400-character WAV (female) | matches except one dropped "runs" in the third repetition; ends "You can enter..." where the input is cut mid-word ("int") |
| Whisper ASR, seeded male 400-character WAV and male short WAV | match the text (short: "riverbank" for "river bank") |

The PyTorch BF16 codec is itself only 26.8–35.8 dB from its FP32 decode, so
the native codec runs in FP32 and is gated against the FP32 decode; see
[docs/architecture.md](docs/architecture.md). Sampled codes differ from
PyTorch's because the RNGs differ, and because logits differ by BF16
rounding the agreement under a shared uniform draw is about 77 %.

## Measurements

These numbers come from fresh CLI processes (`dev/measure.sh`, release build,
`--device metal`). The machine was an Apple M3 Max (16 CPUs, 48 GB) under heavy
unrelated load: the 1-minute load average was 36–71 during the runs, and a
461 MB Whisper download overlapped the first runs. Treat them as observations,
not targets. "Cold" is the first request in a process, "warm" any later one.

| Metric | Observed |
| --- | --- |
| Model load (process start to resident) | 0.93–2.8 s at load average about 37; 4.7–20 s at 54–71 |
| Cold first audio | 0.155–0.56 s |
| Warm first audio | 0.13–0.41 s |
| Short text, 64 characters (4.48 s audio, both voices) | 1.59–1.75 s total, RTF 0.35–0.39 at load about 37; up to 5.5 s, RTF 1.22 at load about 70 |
| 400 characters, female (24.24 s audio) | 8.49–20.7 s, RTF 0.35–0.85 |
| 400 characters, male (24.80 s audio) | 9.91–33.2 s, RTF 0.40–1.34 |
| 876 characters, 3 segments (52.24 s audio, lifecycle test) | 18.5 s, RTF 0.354 |
| Peak memory footprint (`/usr/bin/time -l`) | 4.32–4.34 GB |
| Maximum RSS | 5.4–7.5 GB (includes the 4.0 GB memory-mapped checkpoint during load) |
| GPU memory | Candle exposes no allocator telemetry; on unified memory the Metal buffers are part of the footprint above |
| Cancel to acknowledgement, during generation | 0.6–1.2 ms (lifecycle test); 23.9 ms (CLI, 3 s into a 400-character request) |
| Cancel to acknowledgement, blocked on a full queue | 0.33 ms (lifecycle test); 2.1 ms (CLI) |
| Slow consumer, 2 s per chunk (lifecycle test) | 10.16 s total = 1.60 s compute + 8.55 s backpressure |

The first run of a newly built binary took 13–15 s to first audio, while
macOS compiled Candle's Metal shader sources. Later processes running the same
binary did not pay this cost.

### CUDA (NVIDIA GB10)

`dev/validate-cuda.sh` passed in full: fmt, clippy with `cuda,validation`,
unit and offline tests, the reference admission tests and the lifecycle test.
Reference gates on CUDA, seeds 1–4:

| Check | Result |
| --- | --- |
| Backbone after 1/2/3/5/12/24 layers | raw 49.6 / 45.1 / 44.5 / 44.1 / 41.6 / 38.6 dB; final-normed 34.4 dB |
| Teacher-forced backbone | 37.6 / 37.5 / 37.8 / 37.5 dB |
| Depth logits | 44.5 / 44.1 / 44.8 / 44.4 dB |
| Codec one-shot vs PyTorch FP32 | 112.4 / 112.8 / 110.6 / 105.4 dB |
| Codec streamed vs native one-shot | 113.6 / 115.3 / 102.4 / 94.1 dB |
| Codec streamed vs PyTorch FP32 one-shot | 110.9 / 112.2 / 103.2 / 96.3 dB |
| Whisper ASR, unseeded 400-character WAV and a short WAV | both match the text |

Fresh CLI processes (`dev/measure.sh tmp/cuda/measure cuda`) on an idle host
(load average 0.7–1.1):

| Metric | Observed |
| --- | --- |
| Model load | 8.6–10.3 s |
| Cold first audio | 0.94–0.96 s |
| Warm first audio | 0.133–0.143 s |
| Short text (4.48 s / 4.64 s audio) | cold 2.67–2.76 s, RTF 0.59–0.60; warm 1.86–1.95 s, RTF 0.415–0.421 |
| 400 characters, female (24.64 s audio) | cold 10.89–10.93 s, RTF 0.44; warm 10.09–10.17 s, RTF 0.41 |
| 400 characters, male (23.76 s audio) | cold 10.60–10.62 s, RTF 0.45; warm 9.78–9.79 s, RTF 0.41 |
| 876 characters, 3 segments (53.6 s audio, lifecycle test) | 22.5 s, RTF 0.42 |
| Peak RSS (unified memory, includes device buffers) | 3.94–3.95 GB |
| Cancel to acknowledgement, during generation | 0.61–0.90 ms (lifecycle); 2.95 ms (CLI) |
| Cancel to acknowledgement, blocked on a full queue | 1.13 ms (lifecycle); 0.48 ms (CLI) |
| Slow consumer, 600 ms per chunk | 1.25–1.27 s backpressure reported separately from 1.96–2.67 s compute |

`nvidia-smi` reports no memory figures on the GB10 (unified memory), so peak
RSS is the memory measure. Load time and cold first audio are dominated by
reading the BF16 checkpoint and first-use CUDA initialization; they were not
optimized.

## Limitations

- Only this exact checkpoint and revision is supported; loading rejects
  anything else.
- CUDA was validated on one GPU (GB10, sm_121, CUDA 13.0). Other NVIDIA
  GPUs and CUDA versions were not tested.
- The CPU backend runs in FP32 and is far slower than real time. It is
  intended for tests and debugging, not real-time use.
- Seeded output is reproducible only on one backend and build. It does not
  match PyTorch's sampled codes.
- The backbone matches the PyTorch BF16 reference at 34.5–37.6 dB, so
  free-running generations diverge from the reference after a few frames. Both
  are valid samples, and intelligibility was checked with Whisper.
- A GPU kernel that is already running cannot be preempted; cancellation takes
  effect at the next check. GPU or driver failures may abort the process.
- There is one synthesizer per process and requests run one at a time, with
  no batching.
- No text normalization (numbers, abbreviations). Unseeded output varies.
- The `playback` feature compiles and passes clippy, but audible playback was
  not exercised in automated testing.

## Later integration with spec-ai

Nothing in spec-ai was changed. A spec-ai voice component would hold one
`Synthesizer` per process, call `synthesize` for each utterance, and forward
each `AudioChunk` (24 kHz mono `Vec<f32>` with an absolute `sample_offset`) to
its playback path. Barge-in maps to `Cancellation::cancel`, shutdown to
`close()`, and `Error::Busy` gives explicit admission control. The handle is
`Send`, so it can live in an async runtime as long as the blocking iterator
runs under `spawn_blocking` or on a dedicated thread.

## Layout

`src/engine.rs` (worker, queues, lifecycle), `src/model.rs` (checkpoint
validation, depth decoder, generation), `src/trunk.rs` (LFM3 trunk:
convolution, attention, caches), `src/codec.rs` (LiquidCodec decode, ISTFT,
streaming ring), `src/sampling.rs` (seeded sampling), `src/weights.rs`
(strict tensor admission), `src/ops.rs` (backends, normalization, RoPE),
`src/input.rs` (requests, segmentation), `src/bin/lfm-voice.rs` (CLI),
`tests/` (admission, lifecycle, offline), `docs/` (architecture, provenance),
`dev/` (reference fixtures, measurement, CUDA validation).
