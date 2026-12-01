// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// LFM3 rounding/RoPE translated from mlx-audio; see docs/provenance.md.
use crate::error::{Error, Result};
use mlx_rs::{Array, Dtype, ops};

pub fn slice(x: &Array, axis: usize, start: i32, end: i32) -> Result<Array> {
    let indices: Vec<i32> = (start..end).collect();
    Ok(x.take_axis(
        Array::from_slice(&indices, &[indices.len() as i32]),
        axis as i32,
    )?)
}
/// RMS normalization. `scale_before_round` selects the depth heads' rule
/// (FP32 weight inside the fused kernel, one rounding); otherwise the backbone
/// rule (round the normalized input, then multiply the weight).
pub fn norm(x: &Array, weight: &Array, eps: f32, scale_before_round: bool) -> Result<Array> {
    if scale_before_round {
        let w = weight.as_dtype(Dtype::Float32)?;
        return Ok(
            mlx_rs::fast::rms_norm(x.as_dtype(Dtype::Float32)?, Some(&w), eps)?
                .as_dtype(x.dtype())?,
        );
    }
    let y = mlx_rs::fast::rms_norm(x.as_dtype(Dtype::Float32)?, None, eps)?;
    Ok(y.as_dtype(x.dtype())?.multiply(weight)?)
}
/// Standard `nn.RMSNorm`: fused kernel in the input dtype.
pub fn fused_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    Ok(mlx_rs::fast::rms_norm(x, Some(weight), eps)?)
}
pub fn rope(x: &Array, offset: i32, theta: f32, factor: f32) -> Result<Array> {
    let d = x.shape()[3];
    let half = d / 2;
    let rotated = (factor * d as f32) as i32 / 2;
    // Frequencies use the device power kernel; host powf differs by ULPs.
    let exponents: Vec<f32> = (0..half).map(|i| -2.0 * i as f32 / d as f32).collect();
    let keep: Vec<bool> = (0..half).map(|i| i < rotated).collect();
    let inv = ops::select(
        Array::from_slice(&keep, &[half]),
        Array::from_f32(theta).power(Array::from_slice(&exponents, &[half]))?,
        Array::from_f32(0.0),
    )?;
    let positions: Vec<f32> = (offset..offset + x.shape()[2]).map(|p| p as f32).collect();
    let angles = Array::from_slice(&positions, &[x.shape()[2], 1]).multiply(inv)?;
    let angles = ops::concatenate(&[&angles, &angles], -1)?;
    let tail = slice(x, 3, half, d)?.negative()?;
    let rot = ops::concatenate(&[tail, slice(x, 3, 0, half)?], -1)?.as_dtype(Dtype::Float32)?;
    Ok(x.as_dtype(Dtype::Float32)?
        .multiply(angles.cos()?)?
        .add(rot.multiply(angles.sin()?)?)?
        .as_dtype(x.dtype())?)
}
pub fn permutation(key: &Array) -> Result<Array> {
    // SAFETY: Handles are valid and borrowed for this call. Result starts as a
    // fresh owned handle. On failure it is freed; on success ownership transfers.
    unsafe {
        let mut out = mlx_sys::mlx_array_new();
        let stream = mlx_rs::Stream::thread_local_or_default();
        let status = mlx_sys::mlx_random_permutation_arange(
            &mut out,
            12,
            key.as_ptr(),
            stream.as_ref().as_ptr(),
        );
        if status != 0 {
            mlx_sys::mlx_array_free(out);
            return Err(Error::Ffi("permutation"));
        }
        Ok(Array::from_ptr(out))
    }
}
pub fn synchronize() -> Result<()> {
    let stream = mlx_rs::Stream::thread_local_or_default();
    // SAFETY: Stream owns a live native handle; call waits for submitted work.
    if unsafe { mlx_sys::mlx_synchronize(stream.as_ref().as_ptr()) } != 0 {
        return Err(Error::Ffi("synchronize"));
    }
    Ok(())
}
