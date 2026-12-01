# Provenance

## Inference code

The model code is a Rust/Candle translation of the Transformers modeling files
shipped with LiquidAI/LFM3-Audio-2B at revision
`2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1` (`modeling_lfm3.py`,
`modeling_lfm3_audio.py`, `lfm3_conv.py` and `modeling_liquid_codec.py`). Those files carry "Copyright 2026 The HuggingFace Team"
and are licensed under the Apache License, Version 2.0. The translated modules
(`src/trunk.rs`, `src/model.rs`, `src/codec.rs`, `src/ops.rs`) keep that
notice in an SPDX header:

    Copyright 2026 The HuggingFace Team. All rights reserved.
    Licensed under the Apache License, Version 2.0 (the "License"); you may not
    use these files except in compliance with the License. You may obtain a
    copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

Changes from the originals: translation to Rust; decode-only codec; FP32 codec
trunk instead of BF16; host-side seeded ChaCha20 sampling instead of
`torch.multinomial`; an incremental KV/convolution cache written for this crate.

The earlier MLX port (git commit `aa850c1`) was derived from `mlx-audio` and
`mlx-lm`. No MLX, mlx-rs or mlx-audio code remains on this branch.

## Runtime dependencies

[Candle](https://github.com/huggingface/candle) 0.11.1 (`candle-core`,
`candle-nn`, and their Metal/CUDA kernel crates), MIT OR Apache-2.0.
`rustfft`, `rand`, `rand_chacha`, `tokenizers`, `serde`, `crossbeam-channel`,
`clap`, `hound`, `ctrlc`, `thiserror`, and optionally `rodio`, all MIT and/or
Apache-2.0. `Cargo.lock` records the exact graph. No Python, PyO3, subprocess
or inference server is part of the runtime.

Development-only Python programs in `dev/` (PyTorch 2.15, Transformers 5.24.1,
openai-whisper) generate reference fixtures and ASR transcripts. They never run
at runtime.

## Weights

Weights are not included or redistributed. LiquidAI/LFM3-Audio-2B revision
`2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1` is licensed under the LFM Open
License v1.0. Review it before use or distribution; commercial use above the
license's revenue threshold requires a separate agreement with LiquidAI.

## Validation status by backend

Metal (Apple M3 Max) and the CPU code path were validated on the development
machine. CUDA was built and validated with `dev/validate-cuda.sh` on an NVIDIA
GB10 (Ubuntu 24.04 aarch64, CUDA 13.0, sm_121); results are in README.md. The
CUDA backend compiles only where the CUDA toolkit is installed.
