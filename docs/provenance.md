# Provenance

Port reference: installed mlx_audio/sts/models/lfm3_audio/{model,depth,codec}.py
and mlx_audio/lm/models/{lfm3,lfm2}.py, read without modifying reference projects.
LFM3/depth/codec: Copyright 2026 The HuggingFace Team; adapted from LiquidAI
reference implementations; SPDX-License-Identifier: Apache-2.0.
LFM2 short convolution/MLP helpers: Copyright © 2023–2024 Apple Inc.,
vendored from mlx-lm (MIT). Applicable notices are retained in translated modules.
The package-level mlx-audio MIT declaration does not supersede per-file notices.

Native Rust bindings are MIT/Apache-2.0; MLX is MIT. Cargo.lock records the Rust
dependency graph. No Python, PyO3, subprocess or inference server is part of runtime.
Development Python programs independently generate reference fixtures only.

Weights are not included or redistributed. Cached LiquidAI/LFM3-Audio-2B-MLX-8bit
revision 000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8 uses LFM Open License v1.0.
Review the model's license before use/distribution; commercial revenue thresholds
may require a separate commercial agreement with LiquidAI.
