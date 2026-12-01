// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// LFM3 trunk (gated short convolution, gated GQA attention with QK norm and
// partial RoPE, sandwich norm, sliding windows) translated from modeling_lfm3.py
// of LiquidAI/LFM3-Audio-2B; see docs/provenance.md.
use crate::{
    error::{Error, Result},
    ops::{inv_freq, norm, rope, rope_tables},
    weights::{Admission, Weights},
};
use candle_core::{D, DType, Tensor};
use candle_nn::kv_cache::KvCache;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Clone, Deserialize, Debug)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f64,
    #[serde(rename = "conv_L_cache")]
    pub conv_l_cache: usize,
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sandwich_norm: bool,
    pub rope_parameters: serde_json::Value,
}
pub enum LayerCache {
    /// The last `conv_L_cache - 1` gated inputs of the short convolution.
    Conv(Option<Tensor>),
    Attention(KvCache),
}
/// Incremental decoding state for one sequence.
pub struct Cache {
    pub layers: Vec<LayerCache>,
    pub offset: usize,
}
pub struct Trunk {
    pub prefix: String,
    pub config: Config,
    /// Dtype the cos/sin tables are rounded through. The backbone and depth
    /// decoder round them to the activation dtype; the codec keeps FP32 tables.
    pub rope_round: Option<DType>,
    freqs: HashMap<String, Vec<f32>>,
}
impl Trunk {
    pub fn new(prefix: &str, config: Config, rope_round: Option<DType>) -> Result<Self> {
        let mut freqs = HashMap::new();
        for kind in &config.layer_types {
            if kind == "conv" || freqs.contains_key(kind) {
                continue;
            }
            let p = &config.rope_parameters[kind.as_str()];
            if p["rope_type"] != "default" {
                return Err(Error::Checkpoint(format!("unsupported RoPE for {kind}")));
            }
            let theta = p["rope_theta"]
                .as_f64()
                .ok_or_else(|| Error::Checkpoint(format!("rope_theta for {kind}")))?;
            let factor = p["partial_rotary_factor"].as_f64().unwrap_or(1.0);
            freqs.insert(
                kind.clone(),
                inv_freq(config.head_dim, theta as f32, factor as f32),
            );
        }
        Ok(Self {
            prefix: prefix.into(),
            config,
            rope_round,
            freqs,
        })
    }
    pub fn admit(&self, w: &mut Admission) -> Result<()> {
        let c = &self.config;
        let d = c.hidden_size;
        w.norm(&format!("{}.embedding_norm", self.prefix), d)?;
        for (i, kind) in c.layer_types.iter().enumerate() {
            let p = format!("{}.layers.{i}", self.prefix);
            w.norm(&format!("{p}.operator_norm"), d)?;
            w.norm(&format!("{p}.ffn_norm"), d)?;
            if c.use_sandwich_norm {
                w.norm(&format!("{p}.post_operator_norm"), d)?;
                w.norm(&format!("{p}.post_ffn_norm"), d)?;
            }
            w.linear(
                &format!("{p}.feed_forward.w1"),
                d,
                c.intermediate_size,
                false,
            )?;
            w.linear(
                &format!("{p}.feed_forward.w3"),
                d,
                c.intermediate_size,
                false,
            )?;
            w.linear(
                &format!("{p}.feed_forward.w2"),
                c.intermediate_size,
                d,
                false,
            )?;
            if kind == "conv" {
                w.linear(&format!("{p}.conv.in_proj"), d, 3 * d, false)?;
                w.linear(&format!("{p}.conv.out_proj"), d, d, false)?;
                w.require(&format!("{p}.conv.conv.weight"), &[d, 1, c.conv_l_cache])?;
            } else {
                let (h, kv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                w.linear(&format!("{p}.self_attn.q_proj"), d, h * hd, false)?;
                w.linear(&format!("{p}.self_attn.k_proj"), d, kv * hd, false)?;
                w.linear(&format!("{p}.self_attn.v_proj"), d, kv * hd, false)?;
                w.linear(&format!("{p}.self_attn.gate_proj"), d, h, false)?;
                w.linear(&format!("{p}.self_attn.o_proj"), h * hd, d, false)?;
                w.norm(&format!("{p}.self_attn.q_norm"), hd)?;
                w.norm(&format!("{p}.self_attn.k_norm"), hd)?;
            }
        }
        Ok(())
    }
    /// Converts the depthwise conv weights `[d, 1, L]` to FP32 taps `[L, d]`.
    pub fn prepare(&self, w: &mut Weights) -> Result<()> {
        for (i, kind) in self.config.layer_types.iter().enumerate() {
            if kind == "conv" {
                let p = format!("{}.layers.{i}.conv.conv", self.prefix);
                let weight = w.take(&format!("{p}.weight"))?;
                let taps = weight.squeeze(1)?.t()?.to_dtype(DType::F32)?.contiguous()?;
                w.insert(&format!("{p}.taps"), taps);
            }
        }
        Ok(())
    }
    pub fn cache(&self) -> Cache {
        Cache {
            layers: self
                .config
                .layer_types
                .iter()
                .map(|k| {
                    if k == "conv" {
                        LayerCache::Conv(None)
                    } else {
                        LayerCache::Attention(KvCache::new(2, 512))
                    }
                })
                .collect(),
            offset: 0,
        }
    }
    pub fn forward(
        &self,
        w: &Weights,
        x: Tensor,
        cache: Option<&mut Cache>,
        causal: bool,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Tensor> {
        let x = self.layers(w, x, cache, causal, check, self.config.layer_types.len())?;
        self.final_norm(w, &x)
    }
    pub fn final_norm(&self, w: &Weights, x: &Tensor) -> Result<Tensor> {
        norm(
            x,
            w.get(&format!("{}.embedding_norm.weight", self.prefix))?,
            self.config.norm_eps,
        )
    }
    /// Runs the first `limit` layers of `x: [1, n, hidden]`, returning the raw residual stream.
    pub fn layers(
        &self,
        w: &Weights,
        mut x: Tensor,
        mut cache: Option<&mut Cache>,
        causal: bool,
        check: &dyn Fn() -> Result<()>,
        limit: usize,
    ) -> Result<Tensor> {
        let c = &self.config;
        let n = x.dim(1)?;
        let offset = cache.as_ref().map_or(0, |c| c.offset);
        let device = x.device().clone();
        let mut tables = HashMap::new();
        for (kind, freqs) in &self.freqs {
            let (cos, sin) = rope_tables(freqs, offset, n, self.rope_round, &device)?;
            let mask = if causal && n > 1 {
                let window =
                    (kind == "sliding_attention").then(|| c.sliding_window.unwrap_or(usize::MAX));
                Some(causal_mask(n, offset, window, &device)?)
            } else {
                None
            };
            tables.insert(kind.as_str(), (cos, sin, mask));
        }
        for (i, kind) in c.layer_types.iter().enumerate().take(limit) {
            check()?;
            let p = format!("{}.layers.{i}", self.prefix);
            let op = norm(&x, w.get(&format!("{p}.operator_norm.weight"))?, c.norm_eps)?;
            let layer = cache.as_deref_mut().map(|c| &mut c.layers[i]);
            let mut y = if kind == "conv" {
                self.conv(w, &p, &op, layer)?
            } else {
                let (cos, sin, mask) = &tables[kind.as_str()];
                self.attention(w, &p, kind, &op, layer, cos, sin, mask.as_ref())?
            };
            if c.use_sandwich_norm {
                y = norm(
                    &y,
                    w.get(&format!("{p}.post_operator_norm.weight"))?,
                    c.norm_eps,
                )?;
            }
            x = (x + y)?;
            let f = norm(&x, w.get(&format!("{p}.ffn_norm.weight"))?, c.norm_eps)?;
            let a = candle_nn::ops::silu(&w.linear(&format!("{p}.feed_forward.w1"), &f)?)?;
            let b = w.linear(&format!("{p}.feed_forward.w3"), &f)?;
            y = w.linear(&format!("{p}.feed_forward.w2"), &(a * b)?)?;
            if c.use_sandwich_norm {
                y = norm(&y, w.get(&format!("{p}.post_ffn_norm.weight"))?, c.norm_eps)?;
            }
            x = (x + y)?;
        }
        if let Some(cache) = cache {
            cache.offset += n;
        }
        Ok(x)
    }
    fn conv(
        &self,
        w: &Weights,
        p: &str,
        x: &Tensor,
        cache: Option<&mut LayerCache>,
    ) -> Result<Tensor> {
        let c = &self.config;
        let (d, taps_len) = (c.hidden_size, c.conv_l_cache);
        let n = x.dim(1)?;
        let bcx = w.linear(&format!("{p}.conv.in_proj"), x)?;
        let b = bcx.narrow(D::Minus1, 0, d)?;
        let gate = bcx.narrow(D::Minus1, d, d)?;
        let v = bcx.narrow(D::Minus1, 2 * d, d)?;
        let bx = (b * v)?;
        let state = match &cache {
            Some(LayerCache::Conv(Some(s))) => s.clone(),
            _ => Tensor::zeros((1, taps_len - 1, d), bx.dtype(), bx.device())?,
        };
        let padded = Tensor::cat(&[&state, &bx], 1)?;
        if let Some(LayerCache::Conv(slot)) = cache {
            *slot = Some(padded.narrow(1, n, taps_len - 1)?.contiguous()?);
        }
        // Depthwise causal convolution, accumulated in FP32 and rounded once.
        let taps = w.get(&format!("{p}.conv.conv.taps"))?;
        let padded = padded.to_dtype(DType::F32)?;
        let mut acc = padded.narrow(1, 0, n)?.broadcast_mul(&taps.get(0)?)?;
        for k in 1..taps_len {
            acc = (acc + padded.narrow(1, k, n)?.broadcast_mul(&taps.get(k)?)?)?;
        }
        let y = (gate * acc.to_dtype(x.dtype())?)?;
        w.linear(&format!("{p}.conv.out_proj"), &y)
    }
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        w: &Weights,
        p: &str,
        kind: &str,
        x: &Tensor,
        cache: Option<&mut LayerCache>,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let c = &self.config;
        let (h, kvh, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let n = x.dim(1)?;
        let p = format!("{p}.self_attn");
        let q = norm(
            &w.linear(&format!("{p}.q_proj"), x)?
                .reshape((1, n, h, hd))?,
            w.get(&format!("{p}.q_norm.weight"))?,
            c.norm_eps,
        )?
        .transpose(1, 2)?;
        let k = norm(
            &w.linear(&format!("{p}.k_proj"), x)?
                .reshape((1, n, kvh, hd))?,
            w.get(&format!("{p}.k_norm.weight"))?,
            c.norm_eps,
        )?
        .transpose(1, 2)?;
        let v = w
            .linear(&format!("{p}.v_proj"), x)?
            .reshape((1, n, kvh, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = rope(&q, cos, sin)?;
        let k = rope(&k, cos, sin)?.contiguous()?;
        let (k, v) = match cache {
            Some(LayerCache::Attention(kv)) => {
                let (k, v) = kv.append(&k, &v)?;
                let total = k.dim(2)?;
                let window = c.sliding_window.unwrap_or(usize::MAX);
                if kind == "sliding_attention" && n == 1 && total > window {
                    (
                        k.narrow(2, total - window, window)?,
                        v.narrow(2, total - window, window)?,
                    )
                } else {
                    (k, v)
                }
            }
            _ => (k, v),
        };
        let m = k.dim(2)?;
        let g = h / kvh;
        // Grouped heads: query head `kv * g + j` reads key/value head `kv`.
        let q = q.contiguous()?.reshape((1, kvh, g * n, hd))?;
        let scores = q.matmul(&k.t()?.contiguous()?)?.to_dtype(DType::F32)?;
        let mut scores = (scores * (hd as f64).powf(-0.5))?;
        if let Some(mask) = mask {
            let width = mask.dim(1)?;
            scores = scores
                .reshape((1, kvh, g, n, m))?
                .broadcast_add(&mask.narrow(1, width - m, m)?)?
                .reshape((1, kvh, g * n, m))?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        let y = probs
            .matmul(&v.contiguous()?)?
            .reshape((1, h, n, hd))?
            .transpose(1, 2)?;
        let gate = candle_nn::ops::sigmoid(&w.linear(&format!("{p}.gate_proj"), x)?)?
            .reshape((1, n, h, 1))?;
        let y = y.broadcast_mul(&gate)?.reshape((1, n, h * hd))?;
        w.linear(&format!("{p}.o_proj"), &y)
    }
}
/// Additive mask `[n, offset + n]` for queries at positions `offset..offset + n`.
/// A sliding window of `w` lets a query see itself and the `w - 1` previous keys.
fn causal_mask(
    n: usize,
    offset: usize,
    window: Option<usize>,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let width = offset + n;
    let values: Vec<f32> = (0..n)
        .flat_map(|i| {
            let q = offset + i;
            (0..width).map(move |j| {
                let visible = j <= q && window.is_none_or(|w| j + w > q);
                if visible { 0.0 } else { f32::NEG_INFINITY }
            })
        })
        .collect();
    Ok(Tensor::from_vec(values, (n, width), device)?)
}
