// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// RMSNorm and RoPE rounding translated from modeling_lfm3.py and
// modeling_lfm3_audio.py of LiquidAI/LFM3-Audio-2B; see docs/provenance.md.
use crate::error::{Error, Result};
use candle_core::{D, DType, Device, Tensor};

/// Compute device requested by the caller.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Backend {
    /// The accelerator compiled in (`cuda`, then `metal`), else the CPU.
    #[default]
    Auto,
    /// Force the CPU (FP32 compute).
    Cpu,
    Metal,
    Cuda,
}

/// Opens the device and picks the neural compute dtype: BF16 on Metal and CUDA,
/// FP32 on the CPU (Candle's CPU BF16 matmul is far slower than FP32).
pub fn open(backend: Backend) -> Result<(Device, DType)> {
    let device = match backend {
        Backend::Cpu => Device::Cpu,
        Backend::Metal => metal()?,
        Backend::Cuda => cuda()?,
        Backend::Auto if cfg!(feature = "cuda") => cuda()?,
        Backend::Auto if cfg!(feature = "metal") => metal()?,
        Backend::Auto => Device::Cpu,
    };
    let dtype = if device.is_cpu() {
        DType::F32
    } else {
        DType::BF16
    };
    Ok((device, dtype))
}
fn metal() -> Result<Device> {
    if !cfg!(feature = "metal") {
        return Err(Error::Device("built without the `metal` feature".into()));
    }
    Device::new_metal(0).map_err(|e| Error::Device(format!("Metal: {e}")))
}
fn cuda() -> Result<Device> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Device("built without the `cuda` feature".into()));
    }
    Device::new_cuda(0).map_err(|e| Error::Device(format!("CUDA: {e}")))
}
pub fn device_name(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Metal(_) => "metal",
        Device::Cuda(_) => "cuda",
    }
}

fn normalize(x: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let variance = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_div(&(variance + eps)?.sqrt()?)?)
}
/// `Lfm3RMSNorm`: normalize in FP32, round to the input dtype, then multiply
/// by the weight in that dtype.
pub fn norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(normalize(x, eps)?
        .to_dtype(x.dtype())?
        .broadcast_mul(weight)?)
}
/// `Lfm3AudioRMSNorm` (depth output heads): scale by the FP32 weight and round once.
pub fn head_norm(x: &Tensor, weight_f32: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(normalize(x, eps)?
        .broadcast_mul(weight_f32)?
        .to_dtype(x.dtype())?)
}
/// Inverse frequencies with LFM3's zero-tail partial rotation: the first
/// `factor * dim / 2` frequencies keep the full-head progression, the rest are zero.
pub fn inv_freq(dim: usize, theta: f32, factor: f32) -> Vec<f32> {
    let angles = (factor * dim as f32) as usize / 2;
    (0..dim / 2)
        .map(|i| {
            if i < angles {
                1.0 / theta.powf((2 * i) as f32 / dim as f32)
            } else {
                0.0
            }
        })
        .collect()
}
/// Rotary tables for `positions`, shape `[n, dim]` in FP32. `round` reproduces
/// the reference casting cos/sin to the activation dtype before applying them in FP32.
pub fn rope_tables(
    freqs: &[f32],
    start: usize,
    n: usize,
    round: Option<DType>,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = freqs.len();
    let mut cos = Vec::with_capacity(n * half * 2);
    let mut sin = Vec::with_capacity(n * half * 2);
    for p in start..start + n {
        for _ in 0..2 {
            for &f in freqs {
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
    }
    let mut cos = Tensor::from_vec(cos, (n, 2 * half), device)?;
    let mut sin = Tensor::from_vec(sin, (n, 2 * half), device)?;
    if let Some(dtype) = round {
        cos = cos.to_dtype(dtype)?.to_dtype(DType::F32)?;
        sin = sin.to_dtype(dtype)?.to_dtype(DType::F32)?;
    }
    Ok((cos, sin))
}
/// Applies RoPE to `[1, heads, n, dim]` in FP32 and rounds to the input dtype.
pub fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let xf = x.to_dtype(DType::F32)?;
    let rotated = Tensor::cat(
        &[
            &xf.narrow(D::Minus1, d / 2, d / 2)?.neg()?,
            &xf.narrow(D::Minus1, 0, d / 2)?,
        ],
        D::Minus1,
    )?;
    Ok(xf
        .broadcast_mul(cos)?
        .add(&rotated.broadcast_mul(sin)?)?
        .to_dtype(x.dtype())?)
}
