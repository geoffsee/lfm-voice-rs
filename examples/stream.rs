//! Minimal streaming consumer: `cargo run --release --example stream -- "Hello there."`
//!
//! Prints one line per PCM chunk and the final statistics. A real consumer
//! would hand `chunk.samples` (mono f32, 24 kHz) to an audio sink.
use lfm_voice::{Options, Request, SpeechEvent, Synthesizer, Voice};

fn main() -> lfm_voice::Result<()> {
    let text = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello from a native voice.".into());
    let mut synth = Synthesizer::load(Options::default())?;
    let mut request = Request::new(text);
    request.voice = Voice::Male;
    for event in synth.synthesize(request)? {
        match event? {
            SpeechEvent::Audio(chunk) => println!(
                "chunk at {:>7} samples: {} samples",
                chunk.sample_offset,
                chunk.samples.len()
            ),
            SpeechEvent::Done(stats) => println!("{}", serde_json::to_string_pretty(&stats)?),
        }
    }
    synth.close()
}
