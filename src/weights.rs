//! Strict checkpoint admission: every tensor in a safetensors file must be
//! either required (exact name, shape and dtype) or explicitly allowlisted as unused.
use crate::error::{Error, Result};
use candle_core::{DType, Device, Tensor, safetensors::MmapedSafetensors};
use std::{collections::HashMap, path::Path};

pub struct Weights {
    tensors: HashMap<String, Tensor>,
    pub device: Device,
    /// Neural compute dtype (BF16 on accelerators, FP32 on the CPU).
    pub dtype: DType,
}
pub struct Admission {
    file: MmapedSafetensors,
    header: HashMap<String, (DType, Vec<usize>)>,
    required: HashMap<String, DType>,
}
impl Admission {
    pub fn open(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Err(Error::ModelMissing(path.into()));
        }
        // SAFETY: the checkpoint is a read-only file that is not modified while mapped.
        let file = unsafe { MmapedSafetensors::new(path)? };
        let mut header = HashMap::new();
        for (name, view) in file.tensors() {
            let dtype: DType = view.dtype().try_into()?;
            header.insert(name, (dtype, view.shape().to_vec()));
        }
        Ok(Self {
            file,
            header,
            required: HashMap::new(),
        })
    }
    pub fn require_dtype(&mut self, name: &str, shape: &[usize], dtype: DType) -> Result<()> {
        match self.header.get(name) {
            Some((d, s)) if *d == dtype && s == shape => {
                self.required.insert(name.into(), dtype);
                Ok(())
            }
            Some((d, s)) => Err(Error::Checkpoint(format!(
                "{name}: expected {shape:?}/{dtype:?}, got {s:?}/{d:?}"
            ))),
            None => Err(Error::Checkpoint(format!("missing tensor {name}"))),
        }
    }
    pub fn require(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.require_dtype(name, shape, DType::BF16)
    }
    pub fn norm(&mut self, name: &str, d: usize) -> Result<()> {
        self.require(&format!("{name}.weight"), &[d])
    }
    pub fn linear(&mut self, name: &str, input: usize, output: usize, bias: bool) -> Result<()> {
        self.require(&format!("{name}.weight"), &[output, input])?;
        if bias {
            self.require(&format!("{name}.bias"), &[output])?;
        }
        Ok(())
    }
    /// Shape-checks a tensor that is admitted but not loaded.
    pub fn unused(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.require(name, shape)?;
        self.required.remove(name);
        self.header.remove(name);
        Ok(())
    }
    /// Fails on any tensor neither required nor matched by `ignore`, then
    /// uploads the required tensors. BF16 tensors are cast to `dtype`; FP32 stays FP32.
    pub fn finish(
        self,
        ignore: &dyn Fn(&str) -> bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Weights> {
        let mut names: Vec<_> = self.header.keys().collect();
        names.sort();
        if let Some(k) = names
            .iter()
            .find(|k| !self.required.contains_key(**k) && !ignore(k))
        {
            return Err(Error::Checkpoint(format!("unexpected tensor {k}")));
        }
        let mut tensors = HashMap::new();
        for (name, file_dtype) in &self.required {
            let t = self.file.load(name, device)?;
            let t = if *file_dtype == DType::BF16 {
                t.to_dtype(dtype)?
            } else {
                t
            };
            tensors.insert(name.clone(), t);
        }
        Ok(Weights {
            tensors,
            device: device.clone(),
            dtype,
        })
    }
}
impl Weights {
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::Checkpoint(format!("missing tensor {name}")))
    }
    pub fn insert(&mut self, name: &str, t: Tensor) {
        self.tensors.insert(name.into(), t);
    }
    pub fn take(&mut self, name: &str) -> Result<Tensor> {
        self.tensors
            .remove(name)
            .ok_or_else(|| Error::Checkpoint(format!("missing tensor {name}")))
    }
    /// `nn.Linear` over the last axis of `x`.
    pub fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let w = self.get(&format!("{name}.weight"))?;
        let dims = x.dims().to_vec();
        let input = *dims.last().expect("non-scalar input");
        let rows = x.elem_count() / input;
        let mut out = dims;
        *out.last_mut().expect("non-scalar input") = w.dim(0)?;
        let y = x.reshape((rows, input))?.matmul(&w.t()?)?;
        let y = match self.tensors.get(&format!("{name}.bias")) {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        };
        Ok(y.reshape(out)?)
    }
    pub fn embed(&self, name: &str, ids: &[u32]) -> Result<Tensor> {
        let ids = Tensor::from_slice(ids, ids.len(), &self.device)?;
        Ok(self.get(&format!("{name}.weight"))?.index_select(&ids, 0)?)
    }
}
