//! Resident native offline LFM3 speech synthesis on Candle (Metal, CUDA, CPU).
//! All inference arrays stay on a single worker thread. Only owned 24 kHz mono
//! PCM crosses thread boundaries. Dropping a stream cancels it; close joins.
mod codec;
mod engine;
mod error;
mod input;
mod model;
mod ops;
mod sampling;
mod trunk;
#[cfg(feature = "validation")]
pub mod validation;
mod weights;
pub use engine::{
    AudioChunk, Cancellation, Options, REVISION, SAMPLE_RATE, SpeechEvent, SpeechStream,
    Statistics, Synthesizer,
};
pub use error::{Error, Result};
pub use input::{LANGUAGES, Request, Voice, segments};
pub use ops::Backend;
