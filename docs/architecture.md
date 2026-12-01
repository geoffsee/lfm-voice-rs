# Architecture and admission contract

This document precedes the model port. Backend: oxiglade/mlx-rs revision
f64029a0cfb778fd9fba5309e31b08c7450ddde7; its mlx-c submodule is
a26f2d584a14ec619ae8db9a09be03becd47598a (MLX 0.32.4).
Reference environment uses MLX 0.32.5: parity must be measured, not assumed.

One worker owns model loading, arrays, caches, explicit RNG state and destruction.
Requests and PCM queues are bounded. Only owned PCM, errors and statistics cross
the worker boundary. Close cancels active work, drains requests and joins.
Cancellation checks occur between kernels/passes and during bounded queue waits;
an executing Metal kernel cannot be preempted.

Loading is local-only, using the shared snapshot without copying weights.
Only the TTS language backbone, codebook embeddings, depth decoder and decode-side
LiquidCodec are used. Packed affine8/group64 language weights remain packed;
embedding lookup dequantizes selected rows only. Required tensors must be admitted
by exact name/shape/dtype. Unused encoder tensors require an explicit allowlist.

Backbone and trunk-layer RMSNorm rounds the normalized input before scaling. The
depth trunk's final norm is a standard fused `nn.RMSNorm` in BF16. Depth output
heads scale by an FP32 weight inside the fused kernel and round once. Full attention partial RoPE uses full-head frequency spacing plus
zero-frequency tail. MaskGIT reveals four codebooks on each of three passes.
Permutation is random even for greedy sampling. Any EOS code normalizes a frame
to EOS and switches to text. Only final text stop indicates success; no frames or
slot exhaustion are errors.

Codec: FP32 FSQ [8,7,6,6], BF16 neural trunk, FP32/complex64 waveform arithmetic.
FFT1280/hop320, repeat6, stored FP32 window, four-block overlap-add, trim480.
Streaming first3/later6, left24/right1 frames; 1920 samples/frame. The bounded ring
uses absolute frame offsets. Independent same-ID one-shot and streamed comparisons
must have exact lengths and SNR strictly above 30 dB.

## Findings from numerical admission

Bit-exact agreement with the MLX 0.32.5 reference required the following
corrections, each found by a per-stage comparison against the dev fixtures:

1. Biased linear layers use a fused `addmm`, as `nn.Linear` does, so they
   round BF16 once rather than once after the matmul and again after the bias.
2. RoPE inverse frequencies are computed with the device `power` kernel. Host
   `powf` differs by a few ULPs, which shifted attention outputs (72 dB after
   the first attention layer).
3. Single-row biased BF16 `addmm` (the depth decoder's input projection) rounds
   differently in the pinned MLX 0.32.4 than in 0.32.5. Computing that case
   from FP32 inputs with one final BF16 rounding reproduces the reference
   exactly. Multi-row calls keep the BF16 kernel, which already matches.
4. The sliding-window cache mirrors mlx-lm's `RotatingKVCache` physical layout
   (ring order, 256 entries including the current token, no mask for a single
   query). Attention is order-invariant mathematically, but BF16 accumulation
   is not; the temporal-order cache diverged at frame 148 of seed 3.

After these corrections, prompt IDs, per-layer backbone states, depth logits,
MaskGIT orders, sampled codes for seeds 1–4, and the one-shot and streamed codec
waveforms all equal the reference. The remaining 30–40 dB difference between
streamed and one-shot decoding is a property of the reference's windowing and
is reproduced exactly by the reference's own streamed decode.

Validation and performance gates are not promises. See README for delivery status.
