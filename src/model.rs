// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// LFM3-Audio generation and MaskGIT depth translation; see docs/provenance.md.
use crate::{
    codec::{Codec, Ring},
    error::{Error, Result},
    ops::{self, Backend, head_norm},
    sampling::{Sampler, argmax},
    trunk::{Config, Trunk},
    weights::{Admission, Weights},
};
use candle_core::{DType, Device, Tensor};
use std::{collections::VecDeque, path::Path};
use tokenizers::Tokenizer;

#[derive(Clone, Copy)]
pub struct Utterance<'a> {
    pub text: &'a str,
    pub voice: &'a str,
    pub language: &'a str,
    pub max_slots: usize,
}
const EMBED: &str = "lfm.model.embed_tokens";
pub struct Model {
    w: Weights,
    backbone: Trunk,
    depth: Trunk,
    pub codec: Codec,
    tokenizer: Tokenizer,
}
impl Model {
    pub fn load(path: &Path, backend: Backend) -> Result<Self> {
        for file in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
            "audio_tokenizer/config.json",
            "audio_tokenizer/model.safetensors",
        ] {
            if !path.join(file).is_file() {
                return Err(Error::ModelMissing(path.join(file)));
            }
        }
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        if config["model_type"] != "lfm3_audio"
            || config["codebooks"] != 12
            || config["audio_vocab_size"] != 2017
            || config["maskgit_steps"] != 3
            || !config["quantization"].is_null()
        {
            return Err(Error::Checkpoint(
                "requires standard BF16 LFM3-Audio checkpoint".into(),
            ));
        }
        let b: Config = serde_json::from_value(config["lfm"].clone())?;
        let d: Config = serde_json::from_value(config["depthformer"].clone())?;
        let expected: Vec<String> = (0..24)
            .map(|i| {
                match i {
                    2 | 6 | 10 | 14 | 18 | 22 => "full_attention",
                    4 | 8 | 12 | 16 | 20 => "sliding_attention",
                    _ => "conv",
                }
                .into()
            })
            .collect();
        if (
            b.hidden_size,
            b.intermediate_size,
            b.num_hidden_layers,
            b.num_attention_heads,
            b.num_key_value_heads,
            b.head_dim,
        ) != (2048, 7680, 24, 16, 4, 128)
            || (
                d.hidden_size,
                d.intermediate_size,
                d.num_hidden_layers,
                d.num_attention_heads,
                d.num_key_value_heads,
                d.head_dim,
            ) != (1024, 2816, 3, 32, 8, 32)
            || b.layer_types != expected
            || d.layer_types != ["full_attention"; 3]
            || !b.use_sandwich_norm
            || d.use_sandwich_norm
            || b.conv_l_cache != 7
            || b.sliding_window != Some(256)
            || b.norm_eps != 1e-5
            || d.norm_eps != 1e-5
            || config["lfm"]["tie_word_embeddings"] != true
            || b.rope_parameters
                != serde_json::json!({"full_attention":{"partial_rotary_factor":0.5,"rope_theta":1000000.0,"rope_type":"default"},"sliding_attention":{"rope_theta":10000,"rope_type":"default"}})
            || d.rope_parameters
                != serde_json::json!({"full_attention":{"partial_rotary_factor":1.0,"rope_theta":1000000.0,"rope_type":"default"}})
        {
            return Err(Error::Checkpoint("unsupported trunk architecture".into()));
        }
        let (device, dtype) = ops::open(backend)?;
        let backbone = Trunk::new("lfm.model", b, Some(dtype))?;
        let depth = Trunk::new("depthformer.model", d, Some(dtype))?;
        let mut a = Admission::open(&path.join("model.safetensors"))?;
        backbone.admit(&mut a)?;
        depth.admit(&mut a)?;
        a.linear(EMBED, 2048, 128000, false)?;
        a.require("codebook_embedding.weight", &[24204, 2048])?;
        a.linear("depth_linear", 2048, 12288, true)?;
        a.require("mask_embedding", &[1024])?;
        for i in 0..12 {
            let p = format!("depth_embeddings.{i}");
            a.linear(&format!("{p}.embedding"), 1024, 2017, false)?;
            a.norm(&format!("{p}.embedding_norm"), 1024)?;
            // Standard checkpoint contains tied output-head copies.
            a.unused(&format!("{p}.to_logits.weight"), &[2017, 1024])?;
        }
        let mut w = a.finish(
            &|n| n.starts_with("encoder.") || n.starts_with("mlp.model."),
            &device,
            dtype,
        )?;
        backbone.prepare(&mut w)?;
        depth.prepare(&mut w)?;
        for i in 0..12 {
            let name = format!("depth_embeddings.{i}.embedding_norm.weight");
            let weight = w.take(&name)?.to_dtype(DType::F32)?;
            w.insert(&name, weight);
        }
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| Error::Checkpoint(e.to_string()))?;
        for (token, id) in [
            ("<|startoftext|>", 124894),
            ("<|im_start|>", 124899),
            ("<|im_end|>", 124900),
            ("<|audio|>", 125031),
            ("<|audio_out|>", 125032),
            ("<|audio_start|>", 125012),
            ("<|text_end|>", 125014),
        ] {
            if tokenizer.token_to_id(token) != Some(id) {
                return Err(Error::Checkpoint(format!("special token {token}")));
            }
        }
        let codec = // The codec runs in FP32: a BF16 decode (as in the reference) is only
        // 27-36 dB from an FP32 decode of the same IDs, and the codec is small.
        Codec::load(&path.join("audio_tokenizer"), &device, DType::F32)?;
        Ok(Self {
            w,
            backbone,
            depth,
            codec,
            tokenizer,
        })
    }
    pub fn device(&self) -> &Device {
        &self.w.device
    }
    /// Includes the assistant audio-start marker, as the reference chat template does.
    pub fn prompt_ids(&self, text: &str, voice: &str, language: &str) -> Result<Vec<i32>> {
        let prompt = format!(
            "<|startoftext|><|im_start|>system\nPerform TTS in {language} using a {voice} voice.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<|audio_start|>",
            text.trim()
        );
        let ids = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        Ok(ids.get_ids().iter().map(|&i| i as i32).collect())
    }
    #[cfg(feature = "validation")]
    pub fn start(&self, ids: &[i32]) -> Result<(Tensor, crate::trunk::Cache)> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let x = self.w.embed(EMBED, &ids)?.reshape((1, ids.len(), 2048))?;
        let mut cache = self.backbone.cache();
        let h = self
            .backbone
            .forward(&self.w, x, Some(&mut cache), true, &|| Ok(()))?;
        Ok((h.narrow(1, ids.len() - 1, 1)?.reshape((1, 2048))?, cache))
    }
    #[cfg(feature = "validation")]
    pub fn step(&self, embed: Tensor, cache: &mut crate::trunk::Cache) -> Result<Tensor> {
        Ok(self
            .backbone
            .forward(&self.w, embed, Some(cache), true, &|| Ok(()))?
            .reshape((1, 2048))?)
    }
    #[cfg(feature = "validation")]
    pub fn prefill_layers(&self, ids: &[i32], limit: usize) -> Result<(Tensor, Tensor)> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        let x = self.w.embed(EMBED, &ids)?.reshape((1, ids.len(), 2048))?;
        let raw = self
            .backbone
            .layers(&self.w, x, None, true, &|| Ok(()), limit)?;
        let normed = self.backbone.final_norm(&self.w, &raw)?;
        Ok((raw, normed))
    }
    pub fn depth_logits(
        &self,
        hidden: &Tensor,
        codes: &[i32; 12],
        masked: &[bool; 12],
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Tensor> {
        let x = self
            .w
            .linear("depth_linear", hidden)?
            .reshape((1, 12, 1024))?;
        let mut embeds = Vec::new();
        for i in 0..12 {
            embeds.push(if masked[i] {
                self.w.get("mask_embedding")?.reshape((1, 1024))?
            } else {
                self.w.embed(
                    &format!("depth_embeddings.{i}.embedding"),
                    &[codes[i] as u32],
                )?
            });
        }
        let embeds = Tensor::cat(&embeds, 0)?.reshape((1, 12, 1024))?;
        let x = self
            .depth
            .forward(&self.w, (x + embeds)?, None, false, check)?;
        let mut logits = Vec::new();
        for i in 0..12 {
            let p = format!("depth_embeddings.{i}");
            let h = head_norm(
                &x.narrow(1, i, 1)?.reshape((1, 1024))?,
                self.w.get(&format!("{p}.embedding_norm.weight"))?,
                1e-5,
            )?;
            logits.push(self.w.linear(&format!("{p}.embedding"), &h)?);
        }
        Ok(Tensor::cat(&logits, 0)?)
    }
    fn sample_frame(
        &self,
        hidden: &Tensor,
        history: &VecDeque<[i32; 12]>,
        rng: &mut Sampler,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<[i32; 12]> {
        let order = rng.permutation();
        let mut codes = [0; 12];
        let mut masked = [true; 12];
        for group in order.as_chunks::<4>().0 {
            check()?;
            let logits = self
                .depth_logits(hidden, &codes, &masked, check)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            if !logits.iter().flatten().all(|x| x.is_finite()) {
                return Err(Error::Nonfinite);
            }
            for &i in group {
                codes[i] = rng.sample(&logits[i], history.iter().map(|f| f[i] as u32)) as i32;
                masked[i] = false;
            }
        }
        if codes.contains(&2016) {
            codes.fill(2016);
        }
        check()?;
        Ok(codes)
    }
    pub fn embed_frame(&self, frame: &[i32; 12]) -> Result<Tensor> {
        let ids: Vec<u32> = frame
            .iter()
            .enumerate()
            .map(|(i, &v)| v as u32 + i as u32 * 2017)
            .collect();
        Ok(self
            .w
            .embed("codebook_embedding", &ids)?
            .sum(0)?
            .reshape((1, 1, 2048))?)
    }
    #[cfg(feature = "validation")]
    pub fn generate_codes(
        &self,
        text: &str,
        voice: &str,
        seed: u64,
        max_slots: usize,
    ) -> Result<(Vec<[i32; 12]>, usize)> {
        let mut frames = Vec::new();
        let slots = self.generate(
            &Utterance {
                text,
                voice,
                language: "American English",
                max_slots,
            },
            &mut Sampler::new(Some(seed)),
            &|| Ok(()),
            &mut |_| Ok(()),
            &mut |f| {
                frames.push(f);
                Ok(())
            },
        )?;
        Ok((frames, slots))
    }
    pub fn generate(
        &self,
        u: &Utterance,
        rng: &mut Sampler,
        check: &dyn Fn() -> Result<()>,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
        record: &mut dyn FnMut([i32; 12]) -> Result<()>,
    ) -> Result<usize> {
        check()?;
        let ids = self.prompt_ids(u.text, u.voice, u.language)?;
        let ids: Vec<u32> = ids.into_iter().map(|i| i as u32).collect();
        let x = self.w.embed(EMBED, &ids)?.reshape((1, ids.len(), 2048))?;
        let mut cache = self.backbone.cache();
        let h = self
            .backbone
            .forward(&self.w, x, Some(&mut cache), true, check)?;
        let mut hidden = h.narrow(1, ids.len() - 1, 1)?.reshape((1, 2048))?;
        let mut history = VecDeque::new();
        let mut ring = Ring::default();
        let mut audio = true;
        let mut frames = 0;
        for step in 0..u.max_slots {
            check()?;
            let embed = if audio {
                let frame = self.sample_frame(&hidden, &history, rng, check)?;
                if frame[0] == 2016 {
                    audio = false;
                } else {
                    frames += 1;
                    record(frame)?;
                    history.push_back(frame);
                    if history.len() > 4096 {
                        history.pop_front();
                    }
                    if let Some(piece) = ring.push(frame, &self.codec, check)? {
                        emit(piece)?;
                    }
                }
                self.embed_frame(&frame)?
            } else {
                let scores = self
                    .w
                    .linear(EMBED, &hidden)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                if !scores.iter().all(|s| s.is_finite()) {
                    return Err(Error::Nonfinite);
                }
                let token = argmax(&scores, &[125031, 125032]);
                if [124900, 125014].contains(&token) {
                    check()?;
                    if frames == 0 {
                        return Err(Error::NoAudio);
                    }
                    if let Some(piece) = ring.flush(&self.codec, check)? {
                        emit(piece)?;
                    }
                    return Ok(step + 1);
                }
                if token == 125012 {
                    audio = true;
                }
                if token == 125015 {
                    return Err(Error::Checkpoint(
                        "unexpected interleaved response to TTS".into(),
                    ));
                }
                self.w.embed(EMBED, &[token])?.reshape((1, 1, 2048))?
            };
            if step + 1 == u.max_slots {
                break;
            }
            hidden = self
                .backbone
                .forward(&self.w, embed, Some(&mut cache), true, check)?
                .reshape((1, 2048))?;
        }
        Err(Error::GenerationLimit(u.max_slots))
    }
}
