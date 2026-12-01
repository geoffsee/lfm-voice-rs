//! Real-model lifecycle tests. MLX allows one resident synthesizer per process,
//! so everything runs sequentially inside one test. Run with
//! `cargo test --release --test lifecycle -- --ignored --nocapture`.
use lfm_voice::{
    Error, Options, Request, SAMPLE_RATE, SpeechEvent, SpeechStream, Statistics, Synthesizer, Voice,
};
use std::time::{Duration, Instant};

const SHORT: &str = "The quick brown fox jumps over the lazy dog near the river bank.";

/// Drain a stream, checking chunk invariants; returns (samples, outcome).
fn drain(stream: &mut SpeechStream, delay: Duration) -> (Vec<f32>, Result<Statistics, Error>) {
    let mut audio = Vec::new();
    for event in stream.by_ref() {
        match event {
            Ok(SpeechEvent::Audio(chunk)) => {
                assert_eq!(chunk.sample_rate, SAMPLE_RATE);
                assert_eq!(
                    chunk.sample_offset,
                    audio.len() as u64,
                    "contiguous offsets"
                );
                assert!(!chunk.samples.is_empty());
                assert!(chunk.samples.iter().all(|x| x.is_finite()));
                audio.extend(chunk.samples);
                std::thread::sleep(delay);
            }
            Ok(SpeechEvent::Done(stats)) => return (audio, Ok(stats)),
            Err(e) => return (audio, Err(e)),
        }
    }
    panic!("stream ended without a terminal event");
}
fn seeded(text: &str, voice: Voice, seed: u64) -> Request {
    let mut r = Request::new(text);
    r.voice = voice;
    r.seed = Some(seed);
    r
}

#[test]
#[ignore = "loads the local 2B checkpoint"]
fn resident_lifecycle() {
    let mut synth = Synthesizer::load(Options::default()).unwrap();
    eprintln!("load {:.2}s", synth.load_s);
    assert!(matches!(
        Synthesizer::load(Options::default()),
        Err(Error::AlreadyLoaded)
    ));

    // Seeded end-to-end request equals the upstream streamed reference exactly.
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("dev/fixtures");
    let reference = mlx_rs::Array::load_safetensors(fixtures.join("stream.safetensors")).unwrap();
    let reference = reference["stream1"].as_slice::<f32>().to_vec();
    let (first, stats) = drain(
        &mut synth.synthesize(seeded(SHORT, Voice::Female, 1)).unwrap(),
        Duration::ZERO,
    );
    let stats = stats.unwrap();
    eprintln!("seed1 stats {stats:?}");
    assert_eq!(
        first, reference,
        "engine output matches upstream streamed decode bit-for-bit"
    );
    assert_eq!(stats.slots, 54);
    assert!(stats.first_audio_s.unwrap() < stats.total_s);

    // Repeated resident requests are deterministic per seed; male voice works.
    let (again, _) = drain(
        &mut synth.synthesize(seeded(SHORT, Voice::Female, 1)).unwrap(),
        Duration::ZERO,
    );
    assert_eq!(again, first);
    let (male, stats) = drain(
        &mut synth.synthesize(seeded(SHORT, Voice::Male, 2)).unwrap(),
        Duration::ZERO,
    );
    assert_eq!(male.len(), 115_200);
    assert_eq!(stats.unwrap().slots, 62);

    // Invalid input fails before submission.
    for text in ["", "   ", "<|audio|> hi", "a\u{0}b"] {
        assert!(matches!(
            synth.synthesize(Request::new(text)),
            Err(Error::InvalidInput(_))
        ));
    }
    let mut bad = Request::new(SHORT);
    bad.language = "Klingon".into();
    assert!(matches!(synth.synthesize(bad), Err(Error::InvalidInput(_))));

    // Slot exhaustion is an error even after partial audio.
    let mut limited = seeded(SHORT, Voice::Female, 1);
    limited.max_slots = 20;
    let (partial, outcome) = drain(&mut synth.synthesize(limited).unwrap(), Duration::ZERO);
    assert!(
        matches!(outcome, Err(Error::GenerationLimit(20))),
        "{outcome:?}"
    );
    assert!(
        !partial.is_empty(),
        "partial audio was streamed before the limit"
    );

    // Saturation: one active, one pending, third is Busy without blocking.
    let active = synth.synthesize(seeded(SHORT, Voice::Female, 3)).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let pending = synth.synthesize(seeded(SHORT, Voice::Female, 4)).unwrap();
    let t = Instant::now();
    assert!(matches!(
        synth.synthesize(Request::new(SHORT)),
        Err(Error::Busy)
    ));
    assert!(t.elapsed() < Duration::from_millis(50));
    drop(active);
    drop(pending);
    // Dropped requests free their slots once the worker observes cancellation.
    let t = Instant::now();
    let mut probe = loop {
        match synth.synthesize(seeded(SHORT, Voice::Female, 1)) {
            Ok(s) => break s,
            Err(Error::Busy) if t.elapsed() < Duration::from_secs(5) => {
                std::thread::sleep(Duration::from_millis(5))
            }
            Err(e) => panic!("{e}"),
        }
    };
    eprintln!("slots released after drop in {:?}", t.elapsed());
    let (audio, _) = drain(&mut probe, Duration::ZERO);
    assert_eq!(audio, first);

    // Cancellation during generation, at several points after the first chunk.
    let mut generation_cancel = Vec::new();
    for delay in [0, 37, 151] {
        let mut stream = synth
            .synthesize(seeded(&SHORT.repeat(2), Voice::Female, 5))
            .unwrap();
        assert!(matches!(stream.next(), Some(Ok(SpeechEvent::Audio(_)))));
        std::thread::sleep(Duration::from_millis(delay));
        let t = Instant::now();
        stream.cancel();
        let outcome = stream.next();
        generation_cancel.push(t.elapsed());
        assert!(
            matches!(outcome, Some(Err(Error::Cancelled))),
            "{outcome:?}"
        );
        assert!(stream.next().is_none());
    }

    // Cancellation while the producer is blocked by a full queue.
    let mut stream = synth
        .synthesize(seeded(&SHORT.repeat(3), Voice::Female, 6))
        .unwrap();
    std::thread::sleep(Duration::from_secs(4));
    let t = Instant::now();
    stream.cancel_and_wait().unwrap();
    let backpressure_cancel = t.elapsed();
    eprintln!(
        "cancel latency: generation {generation_cancel:?}, backpressure {backpressure_cancel:?}"
    );

    // Dropping a stream mid-generation frees the worker for the next request.
    let mut stream = synth.synthesize(seeded(SHORT, Voice::Female, 7)).unwrap();
    assert!(matches!(stream.next(), Some(Ok(SpeechEvent::Audio(_)))));
    drop(stream);

    // Slow consumer: completes; backpressure is accounted separately from compute.
    let (audio, stats) = drain(
        &mut synth.synthesize(seeded(SHORT, Voice::Female, 1)).unwrap(),
        Duration::from_millis(300),
    );
    let stats = stats.unwrap();
    eprintln!("slow consumer stats {stats:?}");
    assert_eq!(audio, first);
    assert!(stats.backpressure_s > 0.5, "{stats:?}");
    assert!((stats.compute_s + stats.backpressure_s - stats.total_s).abs() < 1e-6);

    // Long input is segmented at <=400 characters and completes.
    let long = "The local voice service runs on this Mac. It streams speech as soon as the first audio is ready. \
                You can interrupt playback whenever you need to. "
        .repeat(6);
    let (audio, stats) = drain(
        &mut synth.synthesize(seeded(&long, Voice::Male, 8)).unwrap(),
        Duration::ZERO,
    );
    let stats = stats.unwrap();
    eprintln!("long ({} chars) stats {stats:?}", long.chars().count());
    assert_eq!(stats.segments, lfm_voice::segments(&long).len());
    assert!(stats.segments >= 3);
    assert_eq!(audio.len() as f64 / f64::from(SAMPLE_RATE), stats.audio_s);

    // Close joins the worker and releases the process slot.
    synth.close().unwrap();
    assert!(matches!(
        synth.synthesize(Request::new(SHORT)),
        Err(Error::Closed)
    ));
    drop(synth);
    let mut reloaded = Synthesizer::load(Options::default()).unwrap();
    let (audio, _) = drain(
        &mut reloaded
            .synthesize(seeded(SHORT, Voice::Female, 1))
            .unwrap(),
        Duration::ZERO,
    );
    assert_eq!(audio, first);
    reloaded.close().unwrap();
}
