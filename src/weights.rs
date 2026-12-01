use crate::error::{Error, Result};
use mlx_rs::{
    Array, Dtype,
    ops::{DequantizeOptions, QuantizedMatmulOptions, dequantize, quantized_matmul},
};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

pub struct Weights {
    pub tensors: HashMap<String, Array>,
    required: HashSet<String>,
}
impl Weights {
    pub fn load(path: &Path, codec: bool) -> Result<Self> {
        let mut tensors = Array::load_safetensors(path)?;
        tensors.retain(|k, _| {
            if codec {
                !(k.starts_with("encoder.")
                    || k.starts_with("frontend.")
                    || k.starts_with("to_quantizer.")
                    || k.starts_with("quantizer.project_in."))
            } else {
                !(k.starts_with("audio_tower.") || k.starts_with("audio_projector."))
            }
        });
        if codec {
            for (key, value) in tensors.iter_mut() {
                if key.ends_with("conv.conv.weight") {
                    *value = value.transpose_axes(&[0, 2, 1])?;
                }
            }
        }
        Ok(Self {
            tensors,
            required: HashSet::new(),
        })
    }
    pub fn require(&mut self, name: &str, shape: &[i32], dtype: Dtype) -> Result<()> {
        let a = self.get(name)?;
        if a.shape() != shape || a.dtype() != dtype {
            return Err(Error::Checkpoint(format!(
                "{name}: expected {shape:?}/{dtype:?}, got {:?}/{:?}",
                a.shape(),
                a.dtype()
            )));
        }
        self.required.insert(name.into());
        Ok(())
    }
    pub fn norm(&mut self, name: &str, d: i32) -> Result<()> {
        self.require(&format!("{name}.weight"), &[d], Dtype::Bfloat16)
    }
    pub fn linear(
        &mut self,
        name: &str,
        input: i32,
        output: i32,
        quant: bool,
        bias: bool,
    ) -> Result<()> {
        if quant {
            self.require(
                &format!("{name}.weight"),
                &[output, input / 4],
                Dtype::Uint32,
            )?;
            self.require(
                &format!("{name}.scales"),
                &[output, input / 64],
                Dtype::Bfloat16,
            )?;
            self.require(
                &format!("{name}.biases"),
                &[output, input / 64],
                Dtype::Bfloat16,
            )?;
        } else {
            self.require(&format!("{name}.weight"), &[output, input], Dtype::Bfloat16)?;
        }
        if bias {
            self.require(&format!("{name}.bias"), &[output], Dtype::Bfloat16)?;
        }
        Ok(())
    }
    pub fn finish(&self) -> Result<()> {
        if let Some(k) = self.tensors.keys().find(|k| !self.required.contains(*k)) {
            return Err(Error::Checkpoint(format!("unexpected tensor {k}")));
        }
        for a in self.tensors.values() {
            a.eval()?;
        }
        Ok(())
    }
    pub fn get(&self, name: &str) -> Result<&Array> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::Checkpoint(format!("missing tensor {name}")))
    }
    pub fn apply(&self, name: &str, x: &Array) -> Result<Array> {
        let w = self.get(&format!("{name}.weight"))?;
        let mut y = if w.dtype() == Dtype::Uint32 {
            quantized_matmul(
                x,
                w,
                self.get(&format!("{name}.scales"))?,
                self.get(&format!("{name}.biases"))?,
                QuantizedMatmulOptions {
                    group_size: Some(64),
                    bits: Some(8),
                    transpose: true,
                    ..Default::default()
                },
            )?
        } else if let Some(b) = self.tensors.get(&format!("{name}.bias")) {
            // nn.Linear uses a fused addmm that rounds BF16 once. For a single
            // row, MLX 0.32.4's BF16 addmm (the pinned bindings) rounds
            // differently from the 0.32.5 reference; FP32 inputs with one final
            // rounding reproduce the reference bit-for-bit.
            if x.size() == x.shape()[x.ndim() - 1] as usize {
                let f = |a: &Array| a.as_dtype(Dtype::Float32);
                return Ok(
                    mlx_rs::ops::addmm(f(b)?, f(x)?, f(w)?.transpose()?, None, None)?
                        .as_dtype(x.dtype())?,
                );
            }
            return Ok(mlx_rs::ops::addmm(b, x, w.transpose()?, None, None)?);
        } else {
            x.matmul(w.transpose()?)?
        };
        if let Some(b) = self.tensors.get(&format!("{name}.bias")) {
            y = y.add(b)?;
        }
        Ok(y)
    }
    pub fn embed(&self, name: &str, ids: &Array) -> Result<Array> {
        let w = self.get(&format!("{name}.weight"))?.take_axis(ids, 0)?;
        if w.dtype() != Dtype::Uint32 {
            return Ok(w);
        }
        Ok(dequantize(
            &w,
            self.get(&format!("{name}.scales"))?.take_axis(ids, 0)?,
            &self.get(&format!("{name}.biases"))?.take_axis(ids, 0)?,
            DequantizeOptions {
                group_size: Some(64),
                bits: Some(8),
                ..Default::default()
            },
        )?)
    }
}
