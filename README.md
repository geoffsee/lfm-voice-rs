# lfm-voice

Offline, resident, native Rust speech synthesis for
[LiquidAI LFM3-Audio-2B (MLX, 8-bit)](https://huggingface.co/LiquidAI/LFM3-Audio-2B-MLX-8bit)
on Apple Silicon. Inference runs on MLX through
[`oxiglade/mlx-rs`](https://github.com/oxiglade/mlx-rs). There is no Python, PyO3,
subprocess, or HTTP service in the runtime.

- One resident `Synthesizer` owns the model on a dedicated worker thread.
- Female and male voices. The default language is American English, and the
  system prompt is `Perform TTS in {language} using a {voice} voice.`
- Output is 24 kHz mono `f32` PCM, streamed in bounded chunks. The first chunk
  holds 3 codec frames (240 ms) and later chunks hold 6 frames (480 ms).
- Errors are typed. Cancellation works during generation and while the
  producer waits on a full queue. Dropping a stream cancels it, and `close()`
  joins the worker.
- Each request reports timing, backpressure, and MLX memory statistics.
- A CLI is included. Playback is optional (the `playback` feature), and WAV
  files are written only when `--output` is given.

## Status

All gates listed under [Validation](#validation) pass on the development
machine (M3 Max, macOS 27.3). With identical inputs and seeds, the native port
reproduces the upstream `mlx-audio` reference bit for bit: prompt IDs, prefill
hidden states, MaskGIT depth logits, generated codec IDs, one-shot waveforms,
and streamed waveforms. The [limitations](#limitations) section still applies.

## Requirements

- An Apple Silicon Mac with Xcode or the Command Line Tools, plus the Metal
  toolchain (`xcrun --find metal` must succeed) and CMake. `mlx-sys` builds MLX
  0.32.4 from source on the first build, which takes several minutes.
- Rust with edition 2024 support. Development used `rustc 1.101.0-nightly`;
  older stable releases were not tested.
- About 3.2 GB of free memory while a model is resident (see
  [Measurements](#measurements)).

`.cargo/config.toml` points `target-dir`, `TMPDIR`, and the native MLX build
directories at this checkout, because the development machine's system disk
was nearly full. Edit or remove it on other machines.

## Model installation (one time, explicit)

The library and CLI never download anything. Install the snapshot ahead of
time with any Hugging Face client, for example:

```sh
hf download LiquidAI/LFM3-Audio-2B-MLX-8bit \
  --revision 000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8
```

`Options::default()` resolves
`$HF_HUB_CACHE` (or `$HF_HOME/hub`, or `~/.cache/huggingface/hub`)
`/models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots/000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8`.
Weights are read in place and never copied. You can pass any directory with
the same files through `Options::model_dir` or `--model-dir`. Loading
validates the configuration, the special token IDs, and every tensor's name,
shape, and dtype. It fails with `Error::ModelMissing` or `Error::Checkpoint`
rather than guessing.

The weights are licensed under the LFM Open License v1.0 and are not
distributed with this crate; see [docs/provenance.md](docs/provenance.md).

## Library API

```rust
use lfm_voice::{Options, Request, SpeechEvent, Synthesizer, Voice};

let mut synth = Synthesizer::load(Options::default())?;   // resident; ~0.55 s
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

Semantics:

- **Success** comes only from `SpeechEvent::Done`. `Error::GenerationLimit`,
  `Error::NoAudio`, `Error::Cancelled`, and the other errors are terminal,
  even when some audio was already streamed. Callers must not treat partial
  audio as a finished utterance.
- **Queueing.** One request can be active and one pending. A third
  `synthesize` call returns `Error::Busy` immediately. A cancelled or dropped
  request frees its slot once the worker notices, which took about 6 ms in
  tests.
- **Backpressure.** Each stream has a bounded queue of
  `Options::chunk_capacity` chunks (default 4). When the consumer falls
  behind, the worker waits and does not buffer more audio. The wait is
  reported separately as `Statistics::backpressure_s`.
- **Cancellation.** `SpeechStream::cancel`, `Cancellation::cancel`, dropping
  the stream, and `Synthesizer::close` are all checked between layers,
  MaskGIT passes, codec decodes, and queue waits. `cancel_and_wait()` blocks
  until the worker acknowledges.
- **One synthesizer per process.** A second `Synthesizer::load` returns
  `Error::AlreadyLoaded` until the first one is closed or dropped.
- **Input.** Text must be non-empty, at most 1 MB, and free of control
  characters and the reserved `<|` delimiter. The language must appear in
  `LANGUAGES`, and `max_slots` must be in 1..=4096 per segment (default 4096).
  Long text is split at sentence boundaries, then word boundaries, into
  segments of at most 400 Unicode characters. No non-whitespace text is
  dropped. Segments are synthesized in order into one stream with continuous
  offsets.
- **Sampling** follows the reference service. Text sampling is greedy
  (temperature 0, top-k 0, top-p 1, repetition penalty 1, with the `<|audio|>`
  and `<|audio_out|>` placeholders suppressed). Audio sampling uses
  temperature 1, top-k 128, repetition penalty 1.1, and a history of 4096
  frames. MaskGIT makes 3 passes of 4 codebooks each, in a random order. Any
  code 2016 ends the speech frame, and only a final text stop (124900 or
  125014) completes a segment.

Run the example with `cargo run --release --example stream -- "Some text."`.

## CLI

```sh
cargo build --release                      # add --features playback for --play
B=target/release/lfm-voice
$B --text "Hello there." --output hello.wav
echo "Text from stdin." | $B --voice male
$B --file speech.txt --play                # requires --features playback
$B --file speech.txt --cancel-after-ms 1500   # cancellation demo
$B --file speech.txt --consumer-delay-ms 500  # slow-consumer demo
$B --text "Warm runs." --repeat 3          # repeated resident requests
$B --list-languages
```

The CLI writes machine-readable JSON events (`loaded`, `done` with
statistics, and `failed` with `cancel_to_ack_s`) to stderr. Ctrl-C cancels the
request in progress. Exit codes are 0 for success, 2 for invalid input, 130 for
a cancelled request, and 1 for any other error.

## Later integration with spec-ai

Nothing in spec-ai was changed. A later integration only needs the PCM chunk
contract. A spec-ai voice component would hold one `Synthesizer` per process
(for example in its voice service state). It would call `synthesize` for each
utterance and forward each `AudioChunk` (`Vec<f32>`, 24 kHz, mono, absolute
`sample_offset`) to its existing playback or streaming path. Barge-in maps to
`Cancellation::cancel`, and shutdown maps to `close()`. `Error::Busy` gives
explicit admission control in place of an unbounded queue. Because the
`Synthesizer` is `Send` and every MLX object stays on its worker thread, the
handle can live in an async runtime as long as the blocking iterator runs
under `spawn_blocking` or on a dedicated thread. This replaces the current
Python `utilities/lfm-voice` service without changing its 3/6-frame chunking,
its 24-frame left context, or its one-frame lookahead.

## Validation

Development-only Python programs in `dev/` generate fixtures from the reference
mlx-audio environment (MLX 0.32.5). They are not used at runtime:
`reference.py` (seeds 1–4 and primitives), `reference_stream.py` (upstream
codec with the service's streaming windows), `probe_layers.py`
(per-layer backbone), `probe_steps.py` (MaskGIT steps), and `transcribe.py`
(ASR check). Fixtures go in `dev/fixtures/`, which git ignores because they are
derived from the model.

```sh
cargo test                                   # unit + offline tests
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release --features validation --test admission -- --include-ignored
cargo test --release --test lifecycle -- --ignored --nocapture
dev/measure.sh tmp/measure                   # fresh-process measurements
```

Results on the development machine:

| Check | Result |
| --- | --- |
| RMSNorm (both rounding rules), partial RoPE, ISTFT primitives | bit-exact |
| Prompt token IDs, seeds 1–4 | identical |
| Backbone hidden after 0/1/2/3/5/12/24 layers; prefill hidden, seeds 1–4 | bit-exact |
| MaskGIT order, depth logits, sampled codes, frame embeddings (3 frames) | bit-exact |
| Seeded generation, seeds 1–4: codec IDs and slot counts (52/54, 60/62, 320/322, 309/311) | identical to upstream |
| Native one-shot vs upstream one-shot (same IDs) | bit-exact, exact lengths |
| Native streamed vs upstream streamed (same IDs, same windows) | bit-exact, exact lengths |
| Native streamed vs one-shot, seeds 1–4 | 39.89 / 33.98 / 33.37 / 30.56 dB (gate > 30 dB) |
| Engine end to end (seed 1) vs upstream streamed decode | bit-exact (99,840 samples) |
| ASR (upstream LFM3 ASR) of a native unseeded 400-character WAV and a male short WAV | transcripts match the text; the 400-character input ends mid-word ("int"), which was transcribed as "inter-" |

The streamed-vs-one-shot difference is inherent to the reference windowing.
BF16 decoding over a 24-frame window differs slightly from decoding the whole
utterance. Upstream's own streamed decode differs from its one-shot decode by
exactly the same amount, and the native streamed output matches the upstream
streamed output bit for bit.

Matching the reference exactly required four corrections, documented in
[docs/architecture.md](docs/architecture.md): fused bias for linear layers,
RoPE frequencies computed on the device, FP32 single-row `addmm` to cover a
GEMV rounding difference between MLX 0.32.4 and 0.32.5, and a ring-ordered
sliding-window KV cache.

## Measurements

These numbers come from fresh CLI processes (`dev/measure.sh`, release build,
model files in the OS page cache). The machine was an Apple M3 Max (16 CPUs,
48 GB) under heavy unrelated load: the 1-minute load average was 49–60, with
IntelliJ and several esbuild processes using a lot of CPU. Treat the numbers as
observations, not targets. "Cold" is the first request in a process, and
"warm" is any later request.

| Metric | Observed |
| --- | --- |
| Model load (process start to resident) | 0.50–0.60 s |
| Cold first audio (13 fresh CLI processes) | 0.117–0.197 s, plus one outlier at 0.81 s; 0.94 s in a separate example run |
| Warm first audio | 0.078–0.131 s |
| Short text, 64 characters (4.16 s female / 4.80 s male audio) | 0.96–2.03 s total, RTF 0.23–0.42 |
| 400 characters, female (25.60 s audio) | 5.97–7.11 s total, RTF 0.233–0.278 |
| 400 characters, male (24.72 s audio) | 5.50–6.61 s total, RTF 0.222–0.267 |
| 876 characters (3 segments, 53.04 s audio) | 12.13 s, RTF 0.229 |
| MLX active after a request | 2.18 GB |
| MLX peak per request | 2.39 GB (short) to 2.51 GB (400 characters) |
| Process maximum RSS / peak memory footprint (`/usr/bin/time -l`) | 2.44–2.46 GB / 2.95–3.23 GB |
| Cancel to worker acknowledgement, during generation | 0.05–5.3 ms (lifecycle test); 1.6 ms (CLI, 3 s into a 400-character request) |
| Cancel to acknowledgement, while blocked on a full queue | 0.14–1.0 ms (lifecycle test); 1.4 ms (CLI) |
| Slow consumer (400 ms per chunk, short text) | 2.13 s total = 1.11 s compute + 1.02 s backpressure |

For context only, the Python reference service reported 2.24 GB active and
2.44 GB peak MLX memory, 0.13–0.44 s warm first audio, and 9.63 s for 400
characters (24.32 s of audio, RTF 0.40). It ran at a different time under
unknown load, so the two sets of numbers are not a controlled comparison.

## Limitations

- Only Apple Silicon is supported, and only this exact checkpoint
  (affine 8-bit, group size 64, revision above). Loading rejects anything else.
- A Metal kernel that is already running cannot be preempted. Cancellation
  takes effect at the next check, which in practice is milliseconds.
  Catastrophic GPU or driver failures may abort the process rather than
  surface as Rust errors.
- There is one synthesizer per process and requests run one at a time, with
  no batching.
- Seeded output reproduces the reference only on the same MLX kernels.
  Bit-exactness was verified with the pinned MLX 0.32.4 against a 0.32.5
  reference on this machine; other MLX versions or GPUs may produce different,
  equally valid samples.
- The first request in a process sometimes pays for Metal kernel
  compilation (observed up to 0.94 s to first audio). No warm-up pass runs at
  load time.
- Text is rendered exactly as given. There is no text normalization
  (numbers, abbreviations). Unseeded sampling is random, so pronunciation and
  timing vary between runs.
- Intelligibility was checked with the upstream LFM3 ASR task. That model
  family is the same as the synthesizer, so it is not an independent listener
  test.
- The `playback` feature compiles and passes clippy, but audible playback was
  not exercised in automated testing.

## Layout

`src/engine.rs` (worker, queues, lifecycle), `src/model.rs` (LFM3 backbone use,
MaskGIT depth decoder, generation), `src/trunk.rs` (shared LFM3 trunk:
convolution, attention, caches), `src/codec.rs` (LiquidCodec decode, ISTFT,
bounded streaming ring), `src/weights.rs` (strict tensor admission, quantized
ops), `src/ops.rs` (normalization, RoPE, audited FFI), `src/input.rs`
(requests, segmentation), `src/bin/lfm-voice.rs` (CLI), `tests/` (admission,
lifecycle, offline), `docs/` (architecture, provenance).
