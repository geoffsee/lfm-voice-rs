// Copyright 2026 The HuggingFace Team. SPDX-License-Identifier: Apache-2.0
// LFM3-Audio generation and MaskGIT depth port; see docs/provenance.md.
use crate::{
    codec::{Codec, Ring},
    error::{Error, Result},
    ops::{norm, permutation, slice},
    trunk::Trunk,
    weights::Weights,
};
use mlx_rs::{Array, Dtype, ops, random::RandomState};
use std::{collections::VecDeque, path::Path};
use tokenizers::Tokenizer;

/// One prompt segment and its slot budget.
#[derive(Clone, Copy)]
pub struct Utterance<'a> {
    pub text: &'a str,
    pub voice: &'a str,
    pub language: &'a str,
    pub max_slots: usize,
}
const EMBED: &str = "language_model.model.embed_tokens";
pub struct Model {
    w: Weights,
    backbone: Trunk,
    depth: Trunk,
    pub codec: Codec,
    tokenizer: Tokenizer,
}
impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        for file in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "audio_tokenizer/model.safetensors",
        ] {
            if !path.join(file).is_file() {
                return Err(Error::ModelMissing(path.join(file)));
            }
        }
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        if config["model_type"] != "lfm3_audio"
            || config["quantization"]
                != serde_json::json!({"group_size":64,"bits":8,"mode":"affine"})
            || config["codebooks"] != 12
            || config["audio_vocab_size"] != 2017
            || config["maskgit_steps"] != 3
        {
            return Err(Error::Checkpoint(
                "requires exact LFM3 Audio affine8/group64 checkpoint".into(),
            ));
        }
        let backbone = Trunk {
            prefix: "language_model.model".into(),
            depth_norm: false,
            config: serde_json::from_value(config["lfm"].clone())?,
        };
        let depth = Trunk {
            prefix: "depth_decoder.model".into(),
            depth_norm: true,
            config: serde_json::from_value(config["depthformer"].clone())?,
        };
        let b = &backbone.config;
        let d = &depth.config;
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
            || !b.use_sandwich_norm
            || d.use_sandwich_norm
            || b.layer_types.len() != 24
            || d.layer_types != ["full_attention"; 3]
            || b.conv_l_cache != 7
            || b.sliding_window != 256
            || b.norm_eps != 1e-5
            || d.norm_eps != 1e-5
        {
            return Err(Error::Checkpoint("unsupported trunk architecture".into()));
        }
        let expected: Vec<_> = (0..24)
            .map(|i| match i {
                2 | 6 | 10 | 14 | 18 | 22 => "full_attention",
                4 | 8 | 12 | 16 | 20 => "sliding_attention",
                _ => "conv",
            })
            .collect();
        if b.layer_types != expected
            || config["lfm"]["tie_word_embeddings"] != true
            || b.rope_parameters
                != serde_json::json!({
                "full_attention":{"partial_rotary_factor":0.5,"rope_theta":1000000.0,"rope_type":"default"},
                "sliding_attention":{"rope_theta":10000,"rope_type":"default"}})
            || d.rope_parameters
                != serde_json::json!({"full_attention":{"partial_rotary_factor":1.0,"rope_theta":1000000.0,"rope_type":"default"}})
            || config["eos_token_id"] != serde_json::json!([124900, 125014])
        {
            return Err(Error::Checkpoint(
                "unsupported attention or stop protocol".into(),
            ));
        }
        let mut w = Weights::load(&path.join("model.safetensors"), false)?;
        backbone.admit(&mut w, true)?;
        depth.admit(&mut w, false)?;
        w.linear(EMBED, 2048, 128000, true, false)?;
        w.require("codebook_embedding.weight", &[24204, 2048], Dtype::Bfloat16)?;
        w.linear("depth_decoder.depth_linear", 2048, 12288, false, true)?;
        w.require("depth_decoder.mask_embedding", &[1024], Dtype::Bfloat16)?;
        for i in 0..12 {
            w.linear(
                &format!("depth_decoder.depth_embeddings.{i}.embedding"),
                1024,
                2017,
                false,
                false,
            )?;
            w.norm(
                &format!("depth_decoder.depth_embeddings.{i}.embedding_norm"),
                1024,
            )?;
        }
        w.finish()?;
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| Error::Checkpoint(e.to_string()))?;
        for (token, id) in [
            ("<|startoftext|>", 124894),
            ("<|im_start|>", 124899),
            ("<|audio|>", 125031),
            ("<|audio_out|>", 125032),
            ("<|audio_start|>", 125012),
            ("<|text_end|>", 125014),
        ] {
            if tokenizer.token_to_id(token) != Some(id) {
                return Err(Error::Checkpoint(format!("special token {token}")));
            }
        }
        let tc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("tokenizer_config.json"))?)?;
        let bos = tc["bos_token"]
            .as_str()
            .or_else(|| tc["bos_token"]["content"].as_str())
            .ok_or_else(|| Error::Checkpoint("BOS token".into()))?;
        if tokenizer.token_to_id(bos) != Some(124894) {
            return Err(Error::Checkpoint("BOS ID".into()));
        }
        let codec = Codec::load(&path.join("audio_tokenizer"))?;
        Ok(Self {
            w,
            backbone,
            depth,
            codec,
            tokenizer,
        })
    }
    pub fn prompt_ids(&self, text: &str, voice: &str, language: &str) -> Result<Vec<i32>> {
        let bos = self
            .tokenizer
            .id_to_token(124894)
            .ok_or_else(|| Error::Checkpoint("BOS".into()))?;
        let prompt = format!(
            "{bos}<|im_start|>system\nPerform TTS in {language} using a {voice} voice.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            text.trim()
        );
        let ids = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        Ok(ids.get_ids().iter().map(|&i| i as i32).collect())
    }
    #[cfg(feature = "validation")]
    pub fn prefill(&self, ids: &[i32]) -> Result<Array> {
        let x = self
            .w
            .embed(EMBED, &Array::from_slice(ids, &[1, ids.len() as i32]))?;
        let h =
            self.backbone
                .forward(&self.w, x, Some(&mut self.backbone.cache()), true, &|| {
                    Ok(())
                })?;
        slice(&h, 1, h.shape()[1] - 1, h.shape()[1])?
            .reshape(&[1, 2048])
            .map_err(Into::into)
    }
    /// Seeded generation without waveform decoding; returns codec frames and slots used.
    #[cfg(feature = "validation")]
    pub fn generate_codes(
        &self,
        text: &str,
        voice: &str,
        seed: u64,
        max_slots: usize,
    ) -> Result<(Vec<[i32; 12]>, usize)> {
        let mut rng = RandomState::with_seed(seed)?;
        let mut frames = Vec::new();
        let utterance = Utterance {
            text,
            voice,
            language: "American English",
            max_slots,
        };
        let slots = self.generate(
            &utterance,
            &mut rng,
            &|| Ok(()),
            &mut |_| Ok(()),
            &mut |f| {
                frames.push(f);
                Ok(())
            },
        )?;
        Ok((frames, slots))
    }
    #[cfg(feature = "validation")]
    pub fn start(&self, ids: &[i32]) -> Result<(Array, Vec<crate::trunk::Cache>)> {
        let x = self
            .w
            .embed(EMBED, &Array::from_slice(ids, &[1, ids.len() as i32]))?;
        let mut cache = self.backbone.cache();
        let h = self
            .backbone
            .forward(&self.w, x, Some(&mut cache), true, &|| Ok(()))?;
        Ok((
            slice(&h, 1, h.shape()[1] - 1, h.shape()[1])?.reshape(&[1, 2048])?,
            cache,
        ))
    }
    #[cfg(feature = "validation")]
    pub fn step(&self, embed: Array, cache: &mut [crate::trunk::Cache]) -> Result<Array> {
        Ok(self
            .backbone
            .forward(&self.w, embed, Some(cache), true, &|| Ok(()))?
            .reshape(&[1, 2048])?)
    }
    #[cfg(feature = "validation")]
    pub fn depth(&self, hidden: &Array, codes: &Array, masked: &Array) -> Result<Array> {
        self.depth_logits(hidden, codes, masked, &|| Ok(()))
    }
    #[cfg(feature = "validation")]
    pub fn embed_frame(&self, frame: &[i32; 12]) -> Result<Array> {
        self.frame_embed(frame)
    }
    /// Returns (raw, normalized) hidden states after the first `limit` backbone layers.
    #[cfg(feature = "validation")]
    pub fn prefill_layers(&self, ids: &[i32], limit: usize) -> Result<(Array, Array)> {
        let x = self
            .w
            .embed(EMBED, &Array::from_slice(ids, &[1, ids.len() as i32]))?;
        let raw = self.backbone.layers(
            &self.w,
            x,
            Some(&mut self.backbone.cache()),
            true,
            &|| Ok(()),
            limit,
        )?;
        let normed = self.backbone.final_norm(&self.w, &raw)?;
        Ok((raw, normed))
    }
    fn depth_logits(
        &self,
        hidden: &Array,
        codes: &Array,
        masked: &Array,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Array> {
        let x = self
            .w
            .apply("depth_decoder.depth_linear", hidden)?
            .reshape(&[1, 12, 1024])?;
        let mut embeddings = Vec::new();
        for i in 0..12 {
            embeddings.push(self.w.embed(
                &format!("depth_decoder.depth_embeddings.{i}.embedding"),
                &slice(codes, 1, i, i + 1)?.reshape(&[1])?,
            )?);
        }
        let embeds = ops::stack(&embeddings, 1)?;
        let masked = masked.reshape(&[1, 12, 1])?;
        let x = x.add(ops::select(
            masked,
            self.w.get("depth_decoder.mask_embedding")?,
            embeds,
        )?)?;
        let x = self.depth.forward(&self.w, x, None, false, check)?;
        let mut logits = Vec::new();
        for i in 0..12 {
            let p = format!("depth_decoder.depth_embeddings.{i}");
            let h = norm(
                &slice(&x, 1, i, i + 1)?.reshape(&[1, 1024])?,
                self.w.get(&format!("{p}.embedding_norm.weight"))?,
                1e-5,
                true,
            )?;
            logits.push(self.w.apply(&format!("{p}.embedding"), &h)?);
        }
        Ok(ops::stack(&logits, 1)?)
    }
    fn sample_frame(
        &self,
        hidden: &Array,
        history: &VecDeque<[i32; 12]>,
        rng: &mut RandomState,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<[i32; 12]> {
        let order = permutation(&rng.next_key()?)?.reshape(&[1, 12])?;
        let mut codes = Array::zeros::<i32>(&[1, 12])?;
        let mut revealed = Array::zeros::<bool>(&[1, 12])?;
        let history = if history.is_empty() {
            None
        } else {
            let flat: Vec<i32> = history.iter().flatten().copied().collect();
            Some(
                Array::from_slice(&flat, &[1, history.len() as i32, 12])
                    .transpose_axes(&[0, 2, 1])?,
            )
        };
        for start in [0, 4, 8] {
            check()?;
            let pick = Array::zeros::<bool>(&[1, 12])?.put_along_axis(
                slice(&order, 1, start, start + 4)?,
                Array::from_bool(true),
                1,
            )?;
            let logits = self.depth_logits(hidden, &codes, &revealed.logical_not()?, check)?;
            let sampled = sample_audio(logits, history.as_ref(), &rng.next_key()?)?;
            codes = ops::select(&pick, sampled.as_dtype(Dtype::Int32)?, codes)?;
            revealed = revealed.logical_or(pick)?;
        }
        codes.eval()?;
        let mut frame = [0; 12];
        frame.copy_from_slice(codes.try_as_slice::<i32>()?);
        if frame.contains(&2016) {
            frame.fill(2016);
        }
        check()?;
        Ok(frame)
    }
    fn frame_embed(&self, frame: &[i32; 12]) -> Result<Array> {
        let ids: Vec<i32> = frame
            .iter()
            .enumerate()
            .map(|(i, &v)| v + i as i32 * 2017)
            .collect();
        Ok(self
            .w
            .embed("codebook_embedding", &Array::from_slice(&ids, &[12]))?
            .sum_axis(0, false)?
            .reshape(&[1, 1, 2048])?)
    }
    pub fn generate(
        &self,
        utterance: &Utterance,
        rng: &mut RandomState,
        check: &dyn Fn() -> Result<()>,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
        record: &mut dyn FnMut([i32; 12]) -> Result<()>,
    ) -> Result<usize> {
        let Utterance {
            text,
            voice,
            language,
            max_slots,
        } = *utterance;
        let mut ids = self.prompt_ids(text, voice, language)?;
        ids.push(125012);
        let x = self
            .w
            .embed(EMBED, &Array::from_slice(&ids, &[1, ids.len() as i32]))?;
        let mut cache = self.backbone.cache();
        let h = self
            .backbone
            .forward(&self.w, x, Some(&mut cache), true, check)?;
        let mut hidden = slice(&h, 1, h.shape()[1] - 1, h.shape()[1])?.reshape(&[1, 2048])?;
        let mut history = VecDeque::new();
        let mut ring = Ring::default();
        let mut audio = true;
        let mut frames = 0;
        for step in 0..max_slots {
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
                self.frame_embed(&frame)?
            } else {
                let scores = self.w.apply(EMBED, &hidden)?.as_dtype(Dtype::Float32)?;
                let scores = scores.put_along_axis(
                    Array::from_slice(&[125031, 125032], &[1, 2]),
                    Array::from_f32(f32::NEG_INFINITY),
                    -1,
                )?;
                let token = ops::indexing::argmax_axis(&scores, -1, false)?
                    .as_dtype(Dtype::Int32)?
                    .try_item_exact::<i32>()?;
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
                self.w.embed(EMBED, &Array::from_slice(&[token], &[1, 1]))?
            };
            if step + 1 == max_slots {
                break;
            }
            hidden = self
                .backbone
                .forward(&self.w, embed, Some(&mut cache), true, check)?
                .reshape(&[1, 2048])?;
            hidden.eval()?;
            for c in &cache {
                for a in [&c.conv, &c.k, &c.v].into_iter().flatten() {
                    a.eval()?;
                }
            }
        }
        Err(Error::GenerationLimit(max_slots))
    }
}
pub fn sample_audio(logits: Array, history: Option<&Array>, key: &Array) -> Result<Array> {
    let mut scores = logits.as_dtype(Dtype::Float32)?;
    if let Some(ids) = history {
        let picked = scores.take_along_axis(ids, -1)?;
        let picked = ops::select(
            picked.lt(Array::from_f32(0.))?,
            picked.multiply(Array::from_f32(1.1))?,
            picked.divide(Array::from_f32(1.1))?,
        )?;
        scores = scores.put_along_axis(ids, picked, -1)?;
    }
    scores = scores.subtract(scores.logsumexp_axis(-1, true)?)?;
    let indices = ops::argpartition_axis(scores.negative()?, 127, -1)?;
    let indices = slice(&indices, 2, 128, 2017)?;
    scores = scores.put_along_axis(indices, Array::from_f32(f32::NEG_INFINITY), -1)?;
    Ok(mlx_rs::random::categorical(scores, -1, None, key)?)
}
