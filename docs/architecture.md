# Architecture

## Runtime

One worker thread owns the Candle device, the weights, every tensor, the
caches, the sampler state and their destruction. Requests and PCM queues are
bounded: one active plus one pending request (a third is `Error::Busy`), and
`Options::chunk_capacity` chunks per stream (default 4). Only owned PCM, errors
and statistics cross the worker boundary. `close()` cancels active work, fails
pending requests with `Cancelled`, and joins the worker. Cancellation is
checked between layers, between MaskGIT passes, around codec decodes and
during every bounded queue wait. A GPU kernel that is already running cannot
be preempted.

Backends: `Backend::Auto` picks CUDA if compiled with `cuda`, else Metal if
compiled with `metal`, else the CPU. Accelerators compute the language
backbone and depth decoder in BF16; the CPU path uses FP32 (Candle's CPU BF16
matmul is slow). The codec trunk always runs in FP32, and the ISTFT runs on the
host in FP32 with `rustfft`.

## Checkpoint admission

Loading reads only local files of the standard BF16 checkpoint
(`config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors`,
`audio_tokenizer/{config.json,model.safetensors}`). The configuration must match
the supported architecture exactly. Every tensor must be either required with
an exact name, shape and dtype, or explicitly allowlisted as unused:
`encoder.*` and `mlp.model.*` (audio input path), the tied duplicates
`depth_embeddings.N.to_logits.weight` (shape-checked), and the codec's
`encoder.lfm.*`, `frontend.*`, `to_quantizer.*`, `quantizer.project_in.*`.
Anything else fails with `Error::Checkpoint`.

## Numerics (matching the reference modeling code)

- `Lfm3RMSNorm`: normalize in FP32, round to the activation dtype, then scale.
  Depth output heads (`Lfm3AudioRMSNorm`) scale by the FP32 weight and round once.
- RoPE: inverse frequencies `1/theta^(2i/d)` for the first
  `partial_rotary_factor * d / 2` pairs and zero after that. The backbone and
  depth decoder round cos/sin to BF16 (as the reference does); the codec keeps
  FP32 tables. Rotation is applied in FP32.
- Short convolution: `in_proj` -> (B, C, x); depthwise causal conv (width 7)
  of `B*x` accumulated in FP32; `C * conv`; `out_proj`. The cache keeps the
  last 6 inputs.
- Attention: per-head QK RMSNorm, GQA, FP32 softmax, sigmoid output gate per
  head. Sliding-window layers see the current token and the previous
  `window - 1`. The depth decoder is bidirectional over its 12 positions.
- Depth decoder: `depth_linear(h)` -> 12 x 1024, plus a codebook embedding or
  the mask embedding per position, 3 layers, then per-codebook head norm and
  tied output projection.
- Codec: FSQ [8,7,6,6] latents, `project_out`, `from_quantizer`, repeat x6,
  8-layer trunk (sliding window 30), `lin` -> log magnitude and phase, inverse
  real FFT 1280, window, overlap-add with hop 320, trim 480 on each side,
  divide by the window-squared envelope.

## Generation

Prompt: `<|startoftext|><|im_start|>system\nPerform TTS in {language} using a
{voice} voice.<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|audio_start|>`.
Each slot produces either one speech frame or one greedy text token (with
`<|audio|>` and `<|audio_out|>` suppressed). A frame takes three MaskGIT passes
revealing four codebooks each, in a random permutation. Each codebook is drawn
with repetition penalty 1.1 over that codebook's history (up to 4096 frames),
temperature 1, top-k 128, softmax and a categorical draw. Any code 2016 turns
the frame into end-of-audio and switches to text mode. Only a text stop
(124900 or 125014) completes a segment; slot exhaustion is
`GenerationLimit`, and no frames is `NoAudio`.

Randomness comes from one ChaCha20 stream per request
(`seed_from_u64(seed)`, or OS entropy): per frame one permutation, then one
uniform `f64` per codebook. The same seed reproduces the same audio on the same
backend and build. It does not reproduce PyTorch's samples, and different
backends can diverge because their logits differ by rounding.

## Streaming

The bounded frame ring decodes the first chunk after 3 frames and then every
6 frames, each with up to 24 frames of left context and one frame of
lookahead; 1920 samples per frame at 24 kHz. Offsets are absolute.

## Validation contract

PyTorch fixtures (`dev/reference.py`, `dev/reference_codec.py`) are compared
with identical inputs: per-layer backbone states, teacher-forced backbone
states over the reference codec IDs, depth logits for the reference reveal
orders, frame embeddings, and codec waveforms. Every gate requires SNR above
30 dB and exact lengths. See README for the results.

Finding: the reference BF16 codec decode is only 26.8-35.8 dB from an FP32
decode of the same IDs, so a BF16 native codec could not meet a 30 dB gate
against either. The native codec therefore runs in FP32 and is gated against
PyTorch's FP32 decode (107-115 dB).
