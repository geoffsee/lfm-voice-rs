#!/bin/sh
# Development only: build, validate and measure on a Linux CUDA host.
# Prerequisites: NVIDIA driver, CUDA toolkit (nvcc on PATH, CUDA_COMPUTE_CAP set if
# autodetection fails), Rust >= 1.89 with edition 2024, and the checkpoint installed:
#   hf download LiquidAI/LFM3-Audio-2B --revision 2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1 --exclude 'assets/*'
# Fixtures in dev/fixtures/torch are produced on the Mac (dev/reference.py) and copied over;
# the reference gates compare identical inputs, so they are backend independent.
# Usage: dev/validate-cuda.sh [output-dir]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/tmp/cuda"}
mkdir -p "$OUT"
cd "$ROOT"
nvidia-smi > "$OUT/nvidia-smi.txt"
cargo fmt --check
cargo clippy --all-targets --features cuda,validation -- -D warnings
cargo test --release --features cuda,validation 2>&1 | tee "$OUT/tests.log"
cargo test --release --features cuda,validation --test admission -- --ignored --nocapture 2>&1 | tee "$OUT/admission.log"
cargo test --release --features cuda --test lifecycle -- --ignored --nocapture 2>&1 | tee "$OUT/lifecycle.log"
cargo build --release --features cuda
# Sample GPU memory once per second while measurements run.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 > "$OUT/gpu-memory.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
dev/measure.sh "$OUT/measure" cuda
echo "Results in $OUT. Transcribe $OUT/measure/*.wav with dev/transcribe.py for the ASR check."
