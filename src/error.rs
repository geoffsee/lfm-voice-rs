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
    /// A resident synthesizer already owns the MLX worker in this process.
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
    #[error("native FFI {0} failed")]
    Ffi(&'static str),
    #[error(transparent)]
    Mlx(#[from] mlx_rs::error::Exception),
    #[error(transparent)]
    Quantization(#[from] mlx_rs::ops::QuantizationError),
    #[error(transparent)]
    MlxIo(#[from] mlx_rs::error::IoError),
    #[error(transparent)]
    Conversion(#[from] mlx_rs::error::ConversionError),
    #[error(transparent)]
    Slice(#[from] mlx_rs::error::AsSliceError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
pub type Result<T> = std::result::Result<T, Error>;
