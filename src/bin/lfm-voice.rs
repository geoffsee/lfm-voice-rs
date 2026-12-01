//! Command-line front end: resident native synthesis with streaming output.
//!
//! Audio is written only when `--output` is given, and played only with
//! `--play` (requires the `playback` feature). Ctrl-C cancels the request.
use clap::Parser;
use lfm_voice::{
    Backend, Cancellation, Error, LANGUAGES, Options, Request, SAMPLE_RATE, SpeechEvent,
    Synthesizer, Voice,
};
use std::{
    io::Read,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Offline native LFM3 speech synthesis (Candle: Metal, CUDA, CPU)"
)]
struct Args {
    /// Text to speak. Reads standard input when neither --text nor --file is given.
    #[arg(long, conflicts_with = "file")]
    text: Option<String>,
    /// UTF-8 text file to speak.
    #[arg(long)]
    file: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = Voice::Female)]
    voice: Voice,
    #[arg(long, default_value = "American English")]
    language: String,
    /// Seed for reproducible audio sampling.
    #[arg(long)]
    seed: Option<u64>,
    /// Maximum generated slots per segment (1..=4096).
    #[arg(long, default_value_t = 4096)]
    max_slots: usize,
    /// Local model snapshot. Defaults to the pinned Hugging Face cache revision.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Compute backend (auto selects the compiled accelerator).
    #[arg(long, value_enum, default_value_t = Backend::Auto)]
    device: Backend,
    /// Write 32-bit float mono WAV to this path.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Play audio while it streams (requires the `playback` feature).
    #[arg(long)]
    play: bool,
    /// Cancel the request this many milliseconds after submission.
    #[arg(long)]
    cancel_after_ms: Option<u64>,
    /// Sleep this long after each chunk to simulate a slow consumer.
    #[arg(long, default_value_t = 0)]
    consumer_delay_ms: u64,
    /// Run the request this many times with one resident model.
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    /// Bounded PCM queue capacity in chunks.
    #[arg(long, default_value_t = 4)]
    chunk_capacity: usize,
    /// Print supported languages and exit.
    #[arg(long)]
    list_languages: bool,
}

fn main() {
    let args = Args::parse();
    if args.list_languages {
        for language in LANGUAGES {
            println!("{language}");
        }
        return;
    }
    if let Err(e) = run(args) {
        eprintln!("error: {e}");
        std::process::exit(match e {
            Error::Cancelled => 130,
            Error::InvalidInput(_) => 2,
            _ => 1,
        });
    }
}

fn run(args: Args) -> Result<(), Error> {
    if args.play && !cfg!(feature = "playback") {
        return Err(Error::InvalidInput(
            "rebuild with --features playback to use --play".into(),
        ));
    }
    if args.repeat == 0 {
        return Err(Error::InvalidInput("--repeat must be at least 1".into()));
    }
    let text = match (&args.text, &args.file) {
        (Some(t), _) => t.clone(),
        (None, Some(path)) => std::fs::read_to_string(path)?,
        (None, None) => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    let mut request = Request::new(text);
    request.voice = args.voice;
    request.language = args.language.clone();
    request.seed = args.seed;
    request.max_slots = args.max_slots;
    request.validate()?;

    let mut options = Options {
        chunk_capacity: args.chunk_capacity,
        backend: args.device,
        ..Options::default()
    };
    if let Some(dir) = &args.model_dir {
        options.model_dir = dir.clone();
    }
    let started = Instant::now();
    let mut synth = Synthesizer::load(options)?;
    eprintln!(
        "{}",
        serde_json::json!({"event": "loaded", "load_s": synth.load_s,
        "process_s": started.elapsed().as_secs_f64()})
    );

    let current: Arc<Mutex<Option<Cancellation>>> = Arc::default();
    {
        let current = current.clone();
        ctrlc::set_handler(move || {
            if let Some(c) = current.lock().expect("cancel lock").as_ref() {
                c.cancel();
            }
        })
        .map_err(|e| Error::InvalidInput(format!("signal handler: {e}")))?;
    }
    let mut result = Ok(());
    for run in 0..args.repeat {
        result = speak(&synth, &request, &args, run, &current);
        if result.is_err() {
            break;
        }
    }
    current.lock().expect("cancel lock").take();
    let closed = synth.close();
    result.and(closed)
}

fn speak(
    synth: &Synthesizer,
    request: &Request,
    args: &Args,
    run: usize,
    current: &Mutex<Option<Cancellation>>,
) -> Result<(), Error> {
    let submitted = Instant::now();
    let mut stream = synth.synthesize(request.clone())?;
    let cancel = stream.cancellation();
    *current.lock().expect("cancel lock") = Some(cancel.clone());
    let cancelled_at: Arc<Mutex<Option<Instant>>> = Arc::default();
    if let Some(ms) = args.cancel_after_ms {
        let (cancel, at) = (cancel.clone(), cancelled_at.clone());
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(ms));
            *at.lock().expect("cancel time") = Some(Instant::now());
            cancel.cancel();
        });
    }
    let mut wav = match (&args.output, run) {
        (Some(path), 0) => Some(
            hound::WavWriter::create(
                path,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: SAMPLE_RATE,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )
            .map_err(|e| Error::InvalidInput(format!("WAV output: {e}")))?,
        ),
        _ => None,
    };
    #[cfg(feature = "playback")]
    let mut player = if args.play {
        Some(playback::Player::new()?)
    } else {
        None
    };
    let mut first_chunk = None;
    let mut samples = 0usize;
    let outcome = loop {
        match stream.next() {
            Some(Ok(SpeechEvent::Audio(chunk))) => {
                first_chunk.get_or_insert_with(|| submitted.elapsed().as_secs_f64());
                if !chunk.samples.iter().all(|x| x.is_finite()) {
                    break Err(Error::Nonfinite);
                }
                samples += chunk.samples.len();
                if let Some(w) = wav.as_mut() {
                    for &s in &chunk.samples {
                        w.write_sample(s)
                            .map_err(|e| Error::InvalidInput(format!("WAV output: {e}")))?;
                    }
                }
                #[cfg(feature = "playback")]
                if let Some(p) = player.as_mut() {
                    p.push(chunk.samples, &cancel);
                }
                let wake = Instant::now() + Duration::from_millis(args.consumer_delay_ms);
                while Instant::now() < wake && !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Some(Ok(SpeechEvent::Done(stats))) => break Ok(stats),
            Some(Err(e)) => break Err(e),
            None => break Err(Error::Closed),
        }
    };
    #[cfg(feature = "playback")]
    if let Some(p) = player.take() {
        p.finish(&cancel);
    }
    if let Some(w) = wav {
        w.finalize()
            .map_err(|e| Error::InvalidInput(format!("WAV output: {e}")))?;
    }
    let elapsed = submitted.elapsed().as_secs_f64();
    match outcome {
        Ok(stats) => {
            eprintln!(
                "{}",
                serde_json::json!({"event": "done", "run": run,
                "consumer_first_chunk_s": first_chunk, "consumer_total_s": elapsed,
                "received_samples": samples, "stats": stats})
            );
            Ok(())
        }
        Err(e) => {
            let latency = cancelled_at
                .lock()
                .expect("cancel time")
                .map(|at| at.elapsed().as_secs_f64());
            eprintln!(
                "{}",
                serde_json::json!({"event": "failed", "run": run, "error": e.to_string(),
                "consumer_first_chunk_s": first_chunk, "received_samples": samples,
                "cancel_to_ack_s": latency})
            );
            Err(e)
        }
    }
}

#[cfg(feature = "playback")]
mod playback {
    use lfm_voice::{Cancellation, Error, SAMPLE_RATE};
    use std::time::Duration;

    /// Bounded playback queue: waits while more than a few chunks are queued.
    pub struct Player {
        _stream: rodio::OutputStream,
        sink: rodio::Sink,
    }
    impl Player {
        pub fn new() -> Result<Self, Error> {
            let stream = rodio::OutputStreamBuilder::open_default_stream()
                .map_err(|e| Error::InvalidInput(format!("audio output: {e}")))?;
            let sink = rodio::Sink::connect_new(stream.mixer());
            Ok(Self {
                _stream: stream,
                sink,
            })
        }
        pub fn push(&mut self, samples: Vec<f32>, cancel: &Cancellation) {
            while self.sink.len() > 4 && !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(10));
            }
            self.sink
                .append(rodio::buffer::SamplesBuffer::new(1, SAMPLE_RATE, samples));
        }
        pub fn finish(self, cancel: &Cancellation) {
            while !self.sink.empty() && !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(10));
            }
            self.sink.stop();
        }
    }
}
