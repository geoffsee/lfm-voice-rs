// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// Decode-only LiquidCodec translation; see docs/provenance.md.
use crate::{
    error::{Error, Result},
    trunk::{Config, Trunk},
    weights::{Admission, Weights},
};
use candle_core::{DType, Device, Tensor};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{collections::VecDeque, path::Path};

pub const FRAME_SAMPLES: usize = 1920;
const LOOKAHEAD: usize = 1;
pub struct Codec {
    w: Weights,
    trunk: Trunk,
}
impl Codec {
    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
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
            ("sample_rate", 24000),
            ("frame_samples", 1920),
        ] {
            if config[key].as_i64() != Some(value) {
                return Err(Error::Checkpoint(format!("unsupported codec {key}")));
            }
        }
        if config["fsq_levels"] != serde_json::json!([8, 7, 6, 6]) {
            return Err(Error::Checkpoint("FSQ levels".into()));
        }
        let trunk = Trunk::new(
            "decoder.lfm",
            Config {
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
                sliding_window: Some(30),
                use_sandwich_norm: true,
                rope_parameters: serde_json::json!({"sliding_attention":{"rope_theta":1e6,"rope_type":"default"}}),
            },
            None,
        )?;
        let mut a = Admission::open(&path.join("model.safetensors"))?;
        trunk.admit(&mut a)?;
        a.linear("quantizer.project_out", 48, 256, true)?;
        a.linear("from_quantizer", 256, 512, true)?;
        a.linear("decoder.lin", 512, 1282, true)?;
        a.require_dtype("decoder.istft.window", &[1280], DType::F32)?;
        let mut w = a.finish(
            &|n| {
                [
                    "encoder.lfm.",
                    "frontend.",
                    "to_quantizer.",
                    "quantizer.project_in.",
                ]
                .iter()
                .any(|p| n.starts_with(p))
            },
            device,
            dtype,
        )?;
        trunk.prepare(&mut w)?;
        Ok(Self { w, trunk })
    }
    pub fn decode(&self, frames: &[[i32; 12]], check: &dyn Fn() -> Result<()>) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        if frames.iter().flatten().any(|&i| !(0..2016).contains(&i)) {
            return Err(Error::InvalidInput("codec ID outside [0,2016)".into()));
        }
        let (_, _, spectrum) = self.states(frames, check)?;
        check()?;
        let spectrum = spectrum
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let window = self.w.get("decoder.istft.window")?.to_vec1::<f32>()?;
        let mut spec = Vec::with_capacity(frames.len() * 6 * 641);
        for row in spectrum.as_chunks::<1282>().0 {
            for k in 0..641 {
                let mag = row[k].exp();
                let angle = row[k + 641];
                spec.push(Complex32::new(mag * angle.cos(), mag * angle.sin()));
            }
        }
        let audio = istft(&spec, &window)?;
        if audio.len() != frames.len() * FRAME_SAMPLES {
            return Err(Error::Checkpoint("codec length mismatch".into()));
        }
        if !audio.iter().all(|x| x.is_finite()) {
            return Err(Error::Nonfinite);
        }
        check()?;
        Ok(audio)
    }
    pub fn states(
        &self,
        frames: &[[i32; 12]],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        check()?;
        let x = Tensor::from_vec(fsq(frames), (1, frames.len(), 48), &self.w.device)?
            .to_dtype(self.w.dtype)?;
        let emb = self.w.linear(
            "from_quantizer",
            &self.w.linear("quantizer.project_out", &x)?,
        )?;
        let repeats: Vec<u32> = (0..frames.len() as u32).flat_map(|i| [i; 6]).collect();
        let ids = Tensor::from_vec(repeats, frames.len() * 6, &self.w.device)?;
        let x = emb.index_select(&ids, 1)?;
        let h = self.trunk.forward(&self.w, x, None, true, check)?;
        check()?;
        let spectrum = self.w.linear("decoder.lin", &h)?;
        Ok((emb, h, spectrum))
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
/// FP32 inverse real FFT and normalized overlap-add on the CPU.
/// Input is frame-major with 641 one-sided bins per frame; trims 480 samples
/// from each end, exactly matching LiquidCodec's non-centered ISTFT.
pub fn istft(spec: &[Complex32], window: &[f32]) -> Result<Vec<f32>> {
    if window.len() != 1280 || spec.is_empty() || !spec.len().is_multiple_of(641) {
        return Err(Error::InvalidInput("ISTFT shape".into()));
    }
    let n = spec.len() / 641;
    let mut audio = vec![0f32; (n - 1) * 320 + 1280];
    let mut env = vec![0f32; audio.len()];
    let fft = FftPlanner::<f32>::new().plan_fft_inverse(1280);
    let mut buffer = vec![Complex32::default(); 1280];
    for (t, bins) in spec.as_chunks::<641>().0.iter().enumerate() {
        buffer[..641].copy_from_slice(bins);
        for k in 641..1280 {
            buffer[k] = bins[1280 - k].conj();
        }
        fft.process(&mut buffer);
        for k in 0..1280 {
            audio[t * 320 + k] += buffer[k].re / 1280.0 * window[k];
            env[t * 320 + k] += window[k] * window[k];
        }
    }
    let end = audio.len() - 480;
    Ok((480..end).map(|i| audio[i] / env[i]).collect())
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
