//! PyTorch reference gates. Generate `dev/fixtures/torch` with dev/reference.py.
//! Real-model gates use identical teacher-forced inputs, never RNG equivalence.
#![cfg(feature = "validation")]
use candle_core::{DType, Device, Tensor};
use lfm_voice::{
    Backend, Options,
    validation::{
        Model, Ring, argmax, head_norm, inv_freq, istft, norm, rope, rope_tables, sample_with,
    },
};
use rustfft::num_complex::Complex32;
use std::{collections::HashMap, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("dev/fixtures/torch")
}
fn load(name: &str) -> HashMap<String, Tensor> {
    candle_core::safetensors::load(fixtures().join(name), &Device::Cpu).unwrap()
}
fn floats(x: &Tensor) -> Vec<f32> {
    x.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}
fn ints(x: &Tensor) -> Vec<i32> {
    x.to_dtype(DType::I64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<i64>()
        .unwrap()
        .into_iter()
        .map(|v| v as i32)
        .collect()
}
fn frames(x: &Tensor) -> Vec<[i32; 12]> {
    let flat = ints(x);
    let n = flat.len() / 12;
    (0..n)
        .map(|t| std::array::from_fn(|q| flat[q * n + t]))
        .collect()
}
fn snr(actual: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(actual.len(), reference.len(), "exact length");
    assert!(actual.iter().chain(reference).all(|x| x.is_finite()));
    let signal: f64 = reference.iter().map(|&x| f64::from(x).powi(2)).sum();
    let noise: f64 = actual
        .iter()
        .zip(reference)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    if noise == 0. {
        f64::INFINITY
    } else {
        10.0 * (signal / noise).log10()
    }
}
fn gate(label: &str, a: &[f32], b: &[f32]) -> bool {
    let s = snr(a, b);
    eprintln!("{label}: {} values, {s:.3} dB", a.len());
    s > 30.0
}
fn model() -> Model {
    Model::load(&Options::default().model_dir, Backend::Auto).unwrap()
}

#[test]
fn primitive_admission() {
    let f = load("ops.safetensors");
    let x = f["x"].to_dtype(DType::BF16).unwrap();
    let w = f["norm_weight"].to_dtype(DType::BF16).unwrap();
    let (cos, sin) = rope_tables(
        &inv_freq(128, 1e6, 0.5),
        29,
        1,
        Some(DType::BF16),
        &Device::Cpu,
    )
    .unwrap();
    let mut ok = true;
    for (label, actual) in [
        ("norm", norm(&x, &w, 1e-5).unwrap()),
        (
            "head_norm",
            head_norm(&x, &w.to_dtype(DType::F32).unwrap(), 1e-5).unwrap(),
        ),
        ("rope", rope(&x, &cos, &sin).unwrap()),
    ] {
        ok &= gate(label, &floats(&actual), &floats(&f[label]));
    }
    let window: Vec<f32> = (0..1280)
        .map(|i| 0.5 - 0.5 * (2. * std::f32::consts::PI * i as f32 / 1280.).cos())
        .collect();
    let actual = istft(&vec![Complex32::new(1., 0.); 6 * 641], &window).unwrap();
    ok &= gate("istft", &actual, &floats(&f["istft"]));
    assert!(ok, "primitive SNR gate >30dB");
}

#[test]
#[ignore = "loads local checkpoint and generated PyTorch fixtures"]
fn reference_admission() {
    let model = model();
    let f = load("layers.safetensors");
    let ids = ints(&f["ids"]);
    let mut ok = true;
    for k in [0, 1, 2, 3, 5, 12, 24] {
        let (raw, normed) = model.prefill_layers(&ids, k).unwrap();
        ok &= gate(
            &format!("layers {k} raw"),
            &floats(&raw),
            &floats(&f[&format!("raw{k}")]),
        );
        ok &= gate(
            &format!("layers {k} normalized"),
            &floats(&normed),
            &floats(&f[&format!("normed{k}")]),
        );
    }
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest["examples"].as_array().unwrap().len(),
        4,
        "all four reference fixtures required"
    );
    let codec_f32 = load("codec_f32.safetensors");
    for entry in manifest["examples"].as_array().unwrap() {
        let seed = entry["seed"].as_u64().unwrap();
        let f = load(&format!("seed{seed}.safetensors"));
        let ids = ints(&f["prompt_ids"]);
        assert_eq!(
            model
                .prompt_ids(
                    entry["text"].as_str().unwrap(),
                    entry["voice"].as_str().unwrap(),
                    "American English"
                )
                .unwrap(),
            ids
        );
        let frames = frames(&f["codes"]);
        let (mut hidden, mut cache) = model.start(&ids).unwrap();
        let reference_hidden = &f["hidden"];
        let count = f["orders"].dim(0).unwrap();
        let orders = ints(&f["orders"]);
        let reference_logits = floats(&f["depth_logits"]);
        let mut arg_same = 0;
        let mut sampled_same = 0;
        let mut decisions = 0;
        let mut native_states = Vec::new();
        let mut native_logits = Vec::new();
        for (t, frame) in frames.iter().enumerate() {
            native_states.extend(floats(&hidden));
            if t < count {
                // Use the exact reference hidden input to isolate the depth trunk.
                let h = reference_hidden
                    .narrow(0, t, 1)
                    .unwrap()
                    .to_device(model.device())
                    .unwrap()
                    .to_dtype(if model.device().is_cpu() {
                        DType::F32
                    } else {
                        DType::BF16
                    })
                    .unwrap();
                let mut codes = [0; 12];
                let mut masked = [true; 12];
                for p in 0..3 {
                    let logits =
                        floats(&model.depth_logits(&h, &codes, &masked, &|| Ok(())).unwrap());
                    let offset = (t * 3 + p) * 12 * 2017;
                    for i in 0..12 {
                        let a = &logits[i * 2017..(i + 1) * 2017];
                        let b = &reference_logits[offset + i * 2017..offset + (i + 1) * 2017];
                        let hist = frames[..t].iter().map(|f| f[i] as u32).collect::<Vec<_>>();
                        arg_same += usize::from(argmax(a, &[]) == argmax(b, &[]));
                        let uniform = ((t * 37 + p * 13 + i * 7) % 997) as f64 / 997.;
                        sampled_same += usize::from(
                            sample_with(a, hist.iter().copied(), uniform)
                                == sample_with(b, hist.iter().copied(), uniform),
                        );
                        decisions += 1;
                    }
                    native_logits.extend(logits);
                    for j in 0..4 {
                        let i = orders[t * 12 + p * 4 + j] as usize;
                        codes[i] = frame[i];
                        masked[i] = false;
                    }
                }
            }
            let embed = model.embed_frame(frame).unwrap();
            if t < 4 {
                ok &= gate(
                    &format!("seed{seed} frame embed {t}"),
                    &floats(&embed),
                    &floats(&f["frame_embeds"].narrow(0, t, 1).unwrap()),
                );
            }
            hidden = model.step(embed, &mut cache).unwrap();
        }
        native_states.extend(floats(&hidden));
        ok &= gate(
            &format!("seed{seed} teacher-forced backbone"),
            &native_states,
            &floats(reference_hidden),
        );
        ok &= gate(
            &format!("seed{seed} identical-input depth logits"),
            &native_logits,
            &reference_logits,
        );
        eprintln!(
            "seed{seed} depth argmax {arg_same}/{decisions}, shared-uniform sampled-code agreement {sampled_same}/{decisions}"
        );
        let one = model.codec.decode(&frames, &|| Ok(())).unwrap();
        let mut ring = Ring::default();
        let mut stream = Vec::new();
        for frame in &frames {
            if let Some(p) = ring.push(*frame, &model.codec, &|| Ok(())).unwrap() {
                stream.extend(p);
            }
        }
        if let Some(p) = ring.flush(&model.codec, &|| Ok(())).unwrap() {
            stream.extend(p);
        }
        assert_eq!(one.len() as u64, entry["samples"].as_u64().unwrap());
        // The gate reference is PyTorch's FP32 decode of the same IDs. The BF16
        // PyTorch decode is itself only 27-36 dB from it, so that comparison is reported only.
        let exact = floats(&codec_f32[&format!("audio{seed}")]);
        ok &= gate(&format!("seed{seed} codec / PyTorch FP32"), &one, &exact);
        let _ = gate(
            &format!("seed{seed} codec / PyTorch BF16 (informational)"),
            &one,
            &floats(&f["audio"]),
        );
        ok &= gate(
            &format!("seed{seed} stream / native one-shot"),
            &stream,
            &one,
        );
        ok &= gate(
            &format!("seed{seed} stream / PyTorch FP32 one-shot"),
            &stream,
            &exact,
        );
        if seed == 1 {
            let (emb, h, s) = model.codec.states(&frames, &|| Ok(())).unwrap();
            for (label, x, key) in [
                ("codec embeddings", emb, "codec_embeddings"),
                ("codec hidden", h, "codec_hidden"),
                ("codec spectrum", s, "codec_spectrum"),
            ] {
                ok &= gate(label, &floats(&x), &floats(&f[key]));
            }
        }
    }
    assert!(ok, "all identical-input SNR gates must exceed 30dB");
}

#[test]
#[ignore = "loads the local 2B checkpoint"]
fn same_backend_seeded_determinism() {
    let model = model();
    let a = model
        .generate_codes("Hello there.", "female", 7, 4096)
        .unwrap();
    let b = model
        .generate_codes("Hello there.", "female", 7, 4096)
        .unwrap();
    assert_eq!(a, b);
    assert!(!a.0.is_empty());
    eprintln!("same-backend seed7: {} frames, {} slots", a.0.len(), a.1);
}
