//! Offline loading behavior that needs no checkpoint.
use lfm_voice::{Error, Options, Synthesizer};

#[test]
fn missing_model_is_a_typed_error_without_network() {
    let dir = std::env::temp_dir().join("lfm-voice-missing-model");
    let options = Options {
        model_dir: dir,
        ..Options::default()
    };
    assert!(matches!(
        Synthesizer::load(options),
        Err(Error::ModelMissing(_))
    ));
    // The process slot is released after a failed load.
    let options = Options {
        model_dir: std::env::temp_dir().join("still-missing"),
        ..Options::default()
    };
    assert!(matches!(
        Synthesizer::load(options),
        Err(Error::ModelMissing(_))
    ));
}

#[test]
fn handles_cross_threads() {
    fn assert_send<T: Send>() {}
    assert_send::<Synthesizer>();
    assert_send::<lfm_voice::SpeechStream>();
    assert_send::<lfm_voice::Cancellation>();
    assert_send::<lfm_voice::AudioChunk>();
}

#[test]
fn invalid_queue_capacity() {
    let options = Options {
        chunk_capacity: 0,
        ..Options::default()
    };
    assert!(matches!(
        Synthesizer::load(options),
        Err(Error::InvalidInput(_))
    ));
}
