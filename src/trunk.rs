// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// ShortConv/MLP helpers: Copyright © 2023–2024 Apple Inc. (MIT).
use crate::{
    error::{Error, Result},
    ops::{fused_norm, norm, rope, slice},
    weights::Weights,
};
use mlx_rs::{Array, Dtype, fast, ops};
use serde::Deserialize;

#[derive(Clone, Deserialize, Debug)]
pub struct Config {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub norm_eps: f32,
    #[serde(rename = "conv_L_cache")]
    pub conv_l_cache: i32,
    pub layer_types: Vec<String>,
    pub sliding_window: i32,
    pub use_sandwich_norm: bool,
    pub rope_parameters: serde_json::Value,
}
#[derive(Default)]
pub struct Cache {
    pub conv: Option<Array>,
    pub k: Option<Array>,
    pub v: Option<Array>,
    pub offset: i32,
    pub idx: i32,
}
/// Single-token update of a sliding-window cache, mirroring mlx-lm's
/// `RotatingKVCache` physical layout. Keys are kept in ring order, not temporal
/// order: attention is order-invariant mathematically, but the reference's
/// accumulation order (and therefore BF16 rounding) depends on the layout.
fn rotate(
    k: Array,
    v: Array,
    new_k: Array,
    new_v: Array,
    idx: &mut i32,
    window: i32,
) -> Result<(Array, Array)> {
    let len = k.shape()[2];
    if len < window {
        *idx = len + 1;
        return Ok((
            ops::concatenate(&[k, new_k], 2)?,
            ops::concatenate(&[v, new_v], 2)?,
        ));
    }
    let (k, v) = if len > window {
        *idx = window;
        (
            slice(&k, 2, len - window, len)?,
            slice(&v, 2, len - window, len)?,
        )
    } else {
        (k, v)
    };
    if *idx == window {
        *idx = 0;
    }
    let at = *idx;
    let put = |old: &Array, new: Array| -> Result<Array> {
        Ok(ops::concatenate(
            &[slice(old, 2, 0, at)?, new, slice(old, 2, at + 1, window)?],
            2,
        )?)
    };
    let out = (put(&k, new_k)?, put(&v, new_v)?);
    *idx += 1;
    Ok(out)
}
pub struct Trunk {
    pub prefix: String,
    pub config: Config,
    pub depth_norm: bool,
}
impl Trunk {
    pub fn admit(&self, w: &mut Weights, quant: bool) -> Result<()> {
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
            for name in ["w1", "w3"] {
                w.linear(
                    &format!("{p}.feed_forward.{name}"),
                    d,
                    c.intermediate_size,
                    quant,
                    false,
                )?;
            }
            w.linear(
                &format!("{p}.feed_forward.w2"),
                c.intermediate_size,
                d,
                quant,
                false,
            )?;
            if kind == "conv" {
                w.linear(&format!("{p}.conv.in_proj"), d, 3 * d, quant, false)?;
                w.linear(&format!("{p}.conv.out_proj"), d, d, quant, false)?;
                w.require(
                    &format!("{p}.conv.conv.weight"),
                    &[d, c.conv_l_cache, 1],
                    Dtype::Bfloat16,
                )?;
            } else {
                for (name, n) in [
                    ("q_proj", c.num_attention_heads * c.head_dim),
                    ("k_proj", c.num_key_value_heads * c.head_dim),
                    ("v_proj", c.num_key_value_heads * c.head_dim),
                    ("gate_proj", c.num_attention_heads),
                ] {
                    w.linear(&format!("{p}.self_attn.{name}"), d, n, quant, false)?;
                }
                w.linear(
                    &format!("{p}.self_attn.o_proj"),
                    c.num_attention_heads * c.head_dim,
                    d,
                    quant,
                    false,
                )?;
                w.norm(&format!("{p}.self_attn.q_norm"), c.head_dim)?;
                w.norm(&format!("{p}.self_attn.k_norm"), c.head_dim)?;
            }
        }
        Ok(())
    }
    pub fn cache(&self) -> Vec<Cache> {
        (0..self.config.num_hidden_layers)
            .map(|_| Cache::default())
            .collect()
    }
    pub fn forward(
        &self,
        w: &Weights,
        x: Array,
        caches: Option<&mut [Cache]>,
        causal: bool,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Array> {
        let x = self.layers(w, x, caches, causal, check, self.config.layer_types.len())?;
        self.final_norm(w, &x)
    }
    pub fn final_norm(&self, w: &Weights, x: &Array) -> Result<Array> {
        let weight = w.get(&format!("{}.embedding_norm.weight", self.prefix))?;
        if self.depth_norm {
            fused_norm(x, weight, self.config.norm_eps)
        } else {
            norm(x, weight, self.config.norm_eps, false)
        }
    }
    pub fn layers(
        &self,
        w: &Weights,
        mut x: Array,
        mut caches: Option<&mut [Cache]>,
        causal: bool,
        check: &dyn Fn() -> Result<()>,
        limit: usize,
    ) -> Result<Array> {
        let c = &self.config;
        for (i, kind) in c.layer_types.iter().enumerate().take(limit) {
            check()?;
            let p = format!("{}.layers.{i}", self.prefix);
            let op = norm(
                &x,
                w.get(&format!("{p}.operator_norm.weight"))?,
                c.norm_eps,
                false,
            )?;
            let cache = caches.as_deref_mut().map(|v| &mut v[i]);
            let mut y = if kind == "conv" {
                self.conv(w, &p, &op, cache)?
            } else {
                self.attention(w, &p, kind, &op, cache, causal)?
            };
            if c.use_sandwich_norm {
                y = norm(
                    &y,
                    w.get(&format!("{p}.post_operator_norm.weight"))?,
                    c.norm_eps,
                    false,
                )?;
            }
            x = x.add(y)?;
            let f = norm(
                &x,
                w.get(&format!("{p}.ffn_norm.weight"))?,
                c.norm_eps,
                false,
            )?;
            let a = w.apply(&format!("{p}.feed_forward.w1"), &f)?;
            let b = w.apply(&format!("{p}.feed_forward.w3"), &f)?;
            // Match mlx-audio's SwiGLU BF16 evaluation ordering.
            y = w.apply(
                &format!("{p}.feed_forward.w2"),
                &ops::sigmoid(&a)?.multiply(&a)?.multiply(b)?,
            )?;
            if c.use_sandwich_norm {
                y = norm(
                    &y,
                    w.get(&format!("{p}.post_ffn_norm.weight"))?,
                    c.norm_eps,
                    false,
                )?;
            }
            x = x.add(y)?;
        }
        Ok(x)
    }
    fn conv(&self, w: &Weights, p: &str, x: &Array, cache: Option<&mut Cache>) -> Result<Array> {
        let c = &self.config;
        let d = c.hidden_size;
        let projection = w.apply(&format!("{p}.conv.in_proj"), x)?;
        let b = slice(&projection, 2, 0, d)?;
        let gate = slice(&projection, 2, d, 2 * d)?;
        let v = slice(&projection, 2, 2 * d, 3 * d)?;
        let bx = b.multiply(&v)?;
        let state = cache
            .as_ref()
            .and_then(|c| c.conv.as_ref())
            .cloned()
            .unwrap_or(Array::zeros::<f32>(&[1, c.conv_l_cache - 1, d])?.as_dtype(x.dtype())?);
        let bx = ops::concatenate(&[state, bx], 1)?;
        if let Some(cache) = cache {
            cache.conv = Some(slice(
                &bx,
                1,
                bx.shape()[1] - (c.conv_l_cache - 1),
                bx.shape()[1],
            )?);
            cache.offset += x.shape()[1];
        }
        let y = ops::conv1d(bx, w.get(&format!("{p}.conv.conv.weight"))?, 1, 0, 1, d)?;
        w.apply(&format!("{p}.conv.out_proj"), &gate.multiply(y)?)
    }
    fn attention(
        &self,
        w: &Weights,
        p: &str,
        kind: &str,
        x: &Array,
        cache: Option<&mut Cache>,
        causal: bool,
    ) -> Result<Array> {
        let c = &self.config;
        let n = x.shape()[1];
        let d = c.head_dim;
        let p = format!("{p}.self_attn");
        let q = norm(
            &w.apply(&format!("{p}.q_proj"), x)?
                .reshape(&[1, n, c.num_attention_heads, d])?,
            w.get(&format!("{p}.q_norm.weight"))?,
            c.norm_eps,
            false,
        )?
        .transpose_axes(&[0, 2, 1, 3])?;
        let k = norm(
            &w.apply(&format!("{p}.k_proj"), x)?
                .reshape(&[1, n, c.num_key_value_heads, d])?,
            w.get(&format!("{p}.k_norm.weight"))?,
            c.norm_eps,
            false,
        )?
        .transpose_axes(&[0, 2, 1, 3])?;
        let v = w
            .apply(&format!("{p}.v_proj"), x)?
            .reshape(&[1, n, c.num_key_value_heads, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let offset = cache.as_ref().map_or(0, |c| c.offset);
        let params = c.rope_parameters.get(kind).unwrap_or(&c.rope_parameters);
        let theta = params["rope_theta"].as_f64().unwrap_or(1e6) as f32;
        let factor = params["partial_rotary_factor"].as_f64().unwrap_or(1.0) as f32;
        let q = rope(&q, offset, theta, factor)?;
        let mut k = rope(&k, offset, theta, factor)?;
        let mut v = v;
        let left = offset;
        let sliding = kind == "sliding_attention";
        if let Some(cache) = cache {
            match (cache.k.take(), cache.v.take()) {
                (Some(old_k), Some(old_v)) if sliding && n == 1 => {
                    (k, v) = rotate(old_k, old_v, k, v, &mut cache.idx, c.sliding_window)?;
                }
                (Some(_), Some(_)) if sliding => {
                    return Err(Error::Checkpoint("multi-token sliding cache update".into()));
                }
                (Some(old_k), Some(old_v)) => {
                    k = ops::concatenate(&[old_k, k], 2)?;
                    v = ops::concatenate(&[old_v, v], 2)?;
                }
                _ => cache.idx = n,
            }
            cache.offset += n;
            cache.k = Some(k.clone());
            cache.v = Some(v.clone());
        }
        // Mirror upstream mask selection: no mask for one query, the fused causal
        // mode when the window cannot bind, and an explicit array otherwise.
        // A single sliding query attends to the whole ring, which holds exactly
        // the window including itself.
        let fused = causal && (n == 1 || !sliding || left + n <= c.sliding_window);
        let mask = if causal && !fused {
            let width = k.shape()[2];
            let values: Vec<bool> = (0..n)
                .flat_map(|i| {
                    (0..width).map(move |j| {
                        j <= left + i
                            && (kind != "sliding_attention" || j > left + i - c.sliding_window)
                    })
                })
                .collect();
            Some(Array::from_slice(&values, &[n, width]))
        } else {
            None
        };
        let scale = (d as f32).powf(-0.5);
        let y = match mask.as_ref() {
            Some(m) => fast::scaled_dot_product_attention(q, k, v, scale, m, None)?,
            None if fused && n > 1 => fast::scaled_dot_product_attention(
                q,
                k,
                v,
                scale,
                fast::ScaledDotProductAttentionMask::Causal,
                None,
            )?,
            None => fast::scaled_dot_product_attention(q, k, v, scale, None, None)?,
        }
        .transpose_axes(&[0, 2, 1, 3])?;
        let gate = ops::sigmoid(w.apply(&format!("{p}.gate_proj"), x)?)?.reshape(&[
            1,
            n,
            c.num_attention_heads,
            1,
        ])?;
        w.apply(
            &format!("{p}.o_proj"),
            &y.multiply(gate)?
                .reshape(&[1, n, c.num_attention_heads * d])?,
        )
    }
}
