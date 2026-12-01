/// Typed failures; partial PCM does not imply successful completion.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model is not installed locally: {0}")]
    ModelMissing(std::path::PathBuf),
    #[error("invalid checkpoint: {0}")]
    Checkpoint(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// One active and one pending request already exist.
    #[error("synthesizer busy")]
    Busy,
    /// A resident synthesizer already owns the inference worker in this process.
    #[error("a synthesizer is already loaded in this process")]
    AlreadyLoaded,
    #[error("synthesizer closed")]
    Closed,
    #[error("request cancelled")]
    Cancelled,
    #[error("generation exhausted its {0} slots without a final text stop")]
    GenerationLimit(usize),
    #[error("generation produced no audio")]
    NoAudio,
    #[error("nonfinite audio")]
    Nonfinite,
    #[error("worker panicked")]
    WorkerPanic,
    /// The requested compute device is not available or not compiled in.
    #[error("device unavailable: {0}")]
    Device(String),
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
pub type Result<T> = std::result::Result<T, Error>;
