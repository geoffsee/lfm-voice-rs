// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// Decode-only LiquidCodec translation; see docs/provenance.md.
use crate::{
    error::{Error, Result},
    ops::slice,
    trunk::{Config, Trunk},
    weights::Weights,
};
use mlx_rs::{Array, Dtype, complex64, ops};
use std::{collections::VecDeque, path::Path};

pub const FRAME_SAMPLES: usize = 1920;
const LOOKAHEAD: usize = 1;
pub struct Codec {
    w: Weights,
    trunk: Trunk,
}
impl Codec {
    pub fn load(path: &Path) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        for (key, value) in [
            ("encoder_dim", 512),
            ("quantizer_dim", 256),
            ("n_q", 12),
            ("stft_n_fft", 1280),
            ("stft_hop_length", 320),
            ("stft_win_length", 1280),
            ("stft_frame_stack", 6),
            ("decoder_window", 30),
            ("sampling_rate", 24000),
        ] {
            if config[key].as_i64() != Some(value) {
                return Err(Error::Checkpoint(format!("unsupported codec {key}")));
            }
        }
        if config["fsq_levels"] != serde_json::json!([8, 7, 6, 6]) {
            return Err(Error::Checkpoint("FSQ levels".into()));
        }
        let trunk = Trunk {
            prefix: "decoder.lfm".into(),
            depth_norm: false,
            config: Config {
                hidden_size: 512,
                intermediate_size: 2304,
                num_hidden_layers: 8,
                num_attention_heads: 8,
                num_key_value_heads: 2,
                head_dim: 64,
                norm_eps: 1e-5,
                conv_l_cache: 7,
                layer_types: (0..8)
                    .map(|i| {
                        if [2, 4, 6].contains(&i) {
                            "sliding_attention"
                        } else {
                            "conv"
                        }
                        .into()
                    })
                    .collect(),
                sliding_window: 30,
                use_sandwich_norm: true,
                rope_parameters: serde_json::json!({"sliding_attention":{"rope_theta":1e6}}),
            },
        };
        let mut w = Weights::load(&path.join("model.safetensors"), true)?;
        trunk.admit(&mut w, false)?;
        w.linear("quantizer.project_out", 48, 256, false, true)?;
        w.linear("from_quantizer", 256, 512, false, true)?;
        w.linear("decoder.lin", 512, 1282, false, true)?;
        w.require("decoder.istft.window", &[1280], Dtype::Float32)?;
        w.finish()?;
        Ok(Self { w, trunk })
    }
    pub fn decode(&self, frames: &[[i32; 12]], check: &dyn Fn() -> Result<()>) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        if frames.iter().flatten().any(|&i| !(0..2016).contains(&i)) {
            return Err(Error::InvalidInput("codec ID outside [0,2016)".into()));
        }
        check()?;
        let latent = fsq(frames);
        let x =
            Array::from_slice(&latent, &[1, frames.len() as i32, 48]).as_dtype(Dtype::Bfloat16)?;
        let x = self.w.apply(
            "from_quantizer",
            &self.w.apply("quantizer.project_out", &x)?,
        )?;
        // Repeating via a gather preserves input dtype; no f32 promotion.
        let repeats: Vec<i32> = (0..frames.len() as i32).flat_map(|i| [i; 6]).collect();
        let x = x.take_axis(Array::from_slice(&repeats, &[repeats.len() as i32]), 1)?;
        let h = self.trunk.forward(&self.w, x, None, true, check)?;
        check()?;
        let spectrum = self.w.apply("decoder.lin", &h)?.as_dtype(Dtype::Float32)?;
        let mag = slice(&spectrum, 2, 0, 641)?.exp()?;
        let angle = slice(&spectrum, 2, 641, 1282)?;
        let real = mag.multiply(angle.cos()?)?.as_dtype(Dtype::Complex64)?;
        let imag = mag
            .multiply(angle.sin()?)?
            .as_dtype(Dtype::Complex64)?
            .multiply(Array::from_complex(complex64::new(0., 1.)))?;
        let audio = istft(&real.add(imag)?, self.w.get("decoder.istft.window")?)?.reshape(&[-1])?;
        check()?;
        audio.eval()?;
        let audio = audio.try_as_slice::<f32>()?.to_vec();
        if audio.len() != frames.len() * FRAME_SAMPLES {
            return Err(Error::Checkpoint("codec length mismatch".into()));
        }
        if !audio.iter().all(|x| x.is_finite()) {
            return Err(Error::Nonfinite);
        }
        check()?;
        Ok(audio)
    }
}
pub fn fsq(frames: &[[i32; 12]]) -> Vec<f32> {
    const LEVELS: [i32; 4] = [8, 7, 6, 6];
    const BASIS: [i32; 4] = [1, 8, 56, 336];
    frames
        .iter()
        .flat_map(|frame| {
            frame.iter().flat_map(|&code| {
                (0..4).map(move |i| {
                    let half = (LEVELS[i] / 2) as f32;
                    (((code / BASIS[i]) % LEVELS[i]) as f32 - half) / half
                })
            })
        })
        .collect()
}
pub fn istft(spec: &Array, window: &Array) -> Result<Array> {
    let frames = mlx_rs::fft::irfft(spec, 1280, -1)?.multiply(window)?;
    let audio = overlap_add(&frames)?;
    let envelope = overlap_add(&ops::broadcast_to(
        window.multiply(window)?,
        &[1, spec.shape()[1], 1280],
    )?)?;
    Ok(slice(&audio, 1, 480, audio.shape()[1] - 480)?.divide(slice(
        &envelope,
        1,
        480,
        envelope.shape()[1] - 480,
    )?)?)
}
fn overlap_add(frames: &Array) -> Result<Array> {
    let n = frames.shape()[1];
    let blocks = frames.reshape(&[1, n, 4, 320])?;
    let mut out: Option<Array> = None;
    for j in 0..4 {
        let b = slice(&blocks, 2, j, j + 1)?.reshape(&[1, n, 320])?;
        let before = Array::zeros::<f32>(&[1, j, 320])?;
        let after = Array::zeros::<f32>(&[1, 3 - j, 320])?;
        let term = ops::concatenate(&[before, b, after], 1)?;
        out = Some(match out {
            Some(o) => o.add(term)?,
            None => term,
        });
    }
    Ok(out.expect("four overlap blocks").reshape(&[1, -1])?)
}

/// Bounded frame ring with absolute offsets (never retains a whole waveform).
#[derive(Default)]
pub struct Ring {
    frames: VecDeque<[i32; 12]>,
    base: usize,
    emitted: usize,
    total: usize,
}
impl Ring {
    pub fn push(
        &mut self,
        frame: [i32; 12],
        codec: &Codec,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<Vec<f32>>> {
        self.frames.push_back(frame);
        self.total += 1;
        let need = if self.emitted == 0 { 3 } else { 6 };
        if self.total - self.emitted >= need + LOOKAHEAD {
            return self.piece(self.total - LOOKAHEAD, codec, check).map(Some);
        }
        Ok(None)
    }
    pub fn flush(
        &mut self,
        codec: &Codec,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<Vec<f32>>> {
        if self.total > self.emitted {
            self.piece(self.total, codec, check).map(Some)
        } else {
            Ok(None)
        }
    }
    fn piece(
        &mut self,
        until: usize,
        codec: &Codec,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let start = self.emitted.saturating_sub(24);
        while self.base < start {
            self.frames.pop_front();
            self.base += 1;
        }
        let frames: Vec<_> = self.frames.iter().copied().collect();
        let audio = codec.decode(&frames, check)?;
        let piece = audio
            [(self.emitted - self.base) * FRAME_SAMPLES..(until - self.base) * FRAME_SAMPLES]
            .to_vec();
        self.emitted = until;
        let keep_from = self.emitted.saturating_sub(24);
        while self.base < keep_from {
            self.frames.pop_front();
            self.base += 1;
        }
        debug_assert!(self.frames.len() <= 25);
        Ok(piece)
    }
}
