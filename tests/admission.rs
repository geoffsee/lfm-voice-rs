//! Numerical admission against upstream mlx-audio fixtures in `dev/fixtures`.
//! The real-model tests are ignored by default because they load the local
//! 2B checkpoint; run them with `cargo test --features validation -- --ignored`.
#![cfg(feature = "validation")]
use lfm_voice::{
    Options,
    validation::{Model, Ring, istft, norm, rope},
};
use mlx_rs::{Array, Dtype, complex64};
use std::{collections::HashMap, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("dev/fixtures")
}
fn load(name: &str) -> HashMap<String, Array> {
    Array::load_safetensors(fixtures().join(name)).unwrap()
}
/// Signal-to-noise ratio of `actual` against `reference`, in dB.
fn snr(actual: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(actual.len(), reference.len(), "length mismatch");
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
fn floats(x: &Array) -> Vec<f32> {
    let x = x.as_dtype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
    x.eval().unwrap();
    x.try_as_slice::<f32>().unwrap().to_vec()
}
fn frames(codes: &Array) -> Vec<[i32; 12]> {
    let codes = codes
        .as_dtype(Dtype::Int32)
        .unwrap()
        .reshape(&[-1])
        .unwrap();
    let flat = codes.try_as_slice::<i32>().unwrap();
    let n = flat.len() / 12;
    (0..n)
        .map(|t| std::array::from_fn(|q| flat[q * n + t]))
        .collect()
}

#[test]
fn primitive_admission() {
    let f = load("ops.safetensors");
    let x = f["x"].as_dtype(Dtype::Bfloat16).unwrap();
    let w = f["norm_weight"].as_dtype(Dtype::Bfloat16).unwrap();
    for (key, actual) in [
        ("norm", norm(&x, &w, 1e-5, false).unwrap()),
        ("head_norm", norm(&x, &w, 1e-5, true).unwrap()),
        ("rope", rope(&x, 29, 1e6, 0.5).unwrap()),
    ] {
        let score = snr(&floats(&actual), &floats(&f[key]));
        eprintln!("{key}: {score} dB");
        assert!(score > 60.0, "{key}");
    }
    let spec = Array::from_slice(&vec![complex64::new(1., 0.); 6 * 641], &[1, 6, 641]);
    let window: Vec<f32> = (0..1280)
        .map(|i| 0.5 - 0.5 * (2. * std::f32::consts::PI * i as f32 / 1280.).cos())
        .collect();
    let actual = istft(&spec, &Array::from_slice(&window, &[1280])).unwrap();
    let score = snr(&floats(&actual), &floats(&f["istft"]));
    eprintln!("istft: {score} dB");
    assert!(score > 60.);
}

#[test]
#[ignore = "loads the local 2B checkpoint"]
fn backbone_layer_admission() {
    let model = Model::load(&Options::default().model_dir).unwrap();
    let f = load("layers.safetensors");
    let ids = f["ids"].as_dtype(Dtype::Int32).unwrap();
    let ids = ids.try_as_slice::<i32>().unwrap().to_vec();
    for k in [0, 1, 2, 3, 5, 12, 24] {
        let (raw, normed) = model.prefill_layers(&ids, k).unwrap();
        let a = snr(&floats(&raw), &floats(&f[&format!("raw{k}")]));
        let b = snr(&floats(&normed), &floats(&f[&format!("normed{k}")]));
        eprintln!("layers {k}: raw {a:.2} dB, normed {b:.2} dB");
        assert!(a > 60. && b > 60., "layer {k}");
    }
}

#[test]
#[ignore = "loads the local 2B checkpoint"]
fn real_model_admission() {
    let model = Model::load(&Options::default().model_dir).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("manifest.json")).unwrap()).unwrap();
    let streams = load("stream.safetensors");
    for entry in manifest["examples"].as_array().unwrap() {
        let seed = entry["seed"].as_u64().unwrap();
        let f = load(&format!("seed{seed}.safetensors"));
        let text = entry["text"].as_str().unwrap();
        let voice = entry["voice"].as_str().unwrap();
        let mut ids = model.prompt_ids(text, voice, "American English").unwrap();
        let expected = f["prompt_ids"].as_dtype(Dtype::Int32).unwrap();
        assert_eq!(ids, expected.try_as_slice::<i32>().unwrap());
        ids.push(125012);
        let score = snr(
            &floats(&model.prefill(&ids).unwrap()),
            &floats(&f["prefill_hidden"]),
        );
        eprintln!("seed{seed} prefill: {score:.2} dB");
        assert!(score > 30.);

        let frames = frames(&f["codes"]);
        assert_eq!(frames.len() as u64, entry["frames"].as_u64().unwrap());
        let one = model.codec.decode(&frames, &|| Ok(())).unwrap();
        let mut ring = Ring::default();
        let mut streamed = Vec::new();
        for frame in &frames {
            if let Some(p) = ring.push(*frame, &model.codec, &|| Ok(())).unwrap() {
                streamed.extend(p);
            }
        }
        if let Some(p) = ring.flush(&model.codec, &|| Ok(())).unwrap() {
            streamed.extend(p);
        }
        assert_eq!(one.len() as u64, entry["samples"].as_u64().unwrap());
        let upstream = floats(&f["audio"]);
        let upstream_stream = floats(&streams[&format!("stream{seed}")]);
        for (label, a, b) in [
            ("native one-shot / upstream one-shot", &one, &upstream),
            ("native stream / native one-shot", &streamed, &one),
            ("native stream / upstream one-shot", &streamed, &upstream),
            (
                "native stream / upstream stream",
                &streamed,
                &upstream_stream,
            ),
        ] {
            let score = snr(a, b);
            eprintln!("seed{seed} {label}: {} samples, {score:.2} dB", a.len());
            assert!(score > 30., "seed{seed} {label}");
        }
    }
}

#[test]
#[ignore = "loads the local 2B checkpoint"]
fn seeded_generation_parity() {
    let model = Model::load(&Options::default().model_dir).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("manifest.json")).unwrap()).unwrap();
    for entry in manifest["examples"].as_array().unwrap() {
        let seed = entry["seed"].as_u64().unwrap();
        let f = load(&format!("seed{seed}.safetensors"));
        let expected = frames(&f["codes"]);
        let (actual, slots) = model
            .generate_codes(
                entry["text"].as_str().unwrap(),
                entry["voice"].as_str().unwrap(),
                seed,
                4096,
            )
            .unwrap();
        let same = actual
            .iter()
            .zip(&expected)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "seed{seed}: native {} frames / {slots} slots, upstream {} frames / {} slots, identical prefix {same}",
            actual.len(),
            expected.len(),
            entry["tokens"].as_array().unwrap().len()
        );
        assert_eq!(actual, expected, "seed{seed}");
        assert_eq!(slots, entry["tokens"].as_array().unwrap().len());
    }
}

#[test]
#[ignore = "loads the local 2B checkpoint"]
fn maskgit_step_admission() {
    use lfm_voice::validation::{permutation, sample_audio, slice_cols};
    let f = load("steps.safetensors");
    let model = Model::load(&Options::default().model_dir).unwrap();
    let s = load("seed1.safetensors");
    let mut ids = s["prompt_ids"]
        .as_dtype(Dtype::Int32)
        .unwrap()
        .try_as_slice::<i32>()
        .unwrap()
        .to_vec();
    ids.push(125012);
    let (mut hidden, mut cache) = model.start(&ids).unwrap();
    let mut rng = mlx_rs::random::RandomState::with_seed(1).unwrap();
    let mut history: Vec<[i32; 12]> = Vec::new();
    let ints = |a: &Array| {
        let a = a.as_dtype(Dtype::Int32).unwrap().reshape(&[-1]).unwrap();
        a.try_as_slice::<i32>().unwrap().to_vec()
    };
    for fr in 0..3 {
        let score = snr(&floats(&hidden), &floats(&f[&format!("hidden{fr}")]));
        assert!(score > 60., "frame {fr} hidden {score}");
        let order = permutation(&rng.next_key().unwrap())
            .unwrap()
            .reshape(&[1, 12])
            .unwrap();
        assert_eq!(
            ints(&order),
            ints(&f[&format!("order{fr}")]),
            "frame {fr} order"
        );
        let hist = (!history.is_empty()).then(|| {
            let flat: Vec<i32> = history.iter().flatten().copied().collect();
            Array::from_slice(&flat, &[1, history.len() as i32, 12])
                .transpose_axes(&[0, 2, 1])
                .unwrap()
        });
        let mut codes = Array::zeros::<i32>(&[1, 12]).unwrap();
        let mut revealed = Array::zeros::<bool>(&[1, 12]).unwrap();
        for (p, start) in [0, 4, 8].into_iter().enumerate() {
            let pick = Array::zeros::<bool>(&[1, 12])
                .unwrap()
                .put_along_axis(
                    slice_cols(&order, start, start + 4),
                    Array::from_bool(true),
                    1,
                )
                .unwrap();
            let logits = model
                .depth(&hidden, &codes, &revealed.logical_not().unwrap())
                .unwrap();
            let score = snr(&floats(&logits), &floats(&f[&format!("logits{fr}_{p}")]));
            eprintln!("frame {fr} pass {p}: depth logits {score:.2} dB");
            assert!(score > 60.);
            let sampled = sample_audio(logits, hist.as_ref(), &rng.next_key().unwrap()).unwrap();
            codes =
                mlx_rs::ops::select(&pick, sampled.as_dtype(Dtype::Int32).unwrap(), codes).unwrap();
            revealed = revealed.logical_or(pick).unwrap();
        }
        let frame: [i32; 12] = ints(&codes).try_into().unwrap();
        assert_eq!(
            frame.to_vec(),
            ints(&f[&format!("codes{fr}")]),
            "frame {fr} codes"
        );
        history.push(frame);
        let embed = model.embed_frame(&frame).unwrap();
        assert!(snr(&floats(&embed), &floats(&f[&format!("embed{fr}")])) > 60.);
        hidden = model.step(embed, &mut cache).unwrap();
    }
}
