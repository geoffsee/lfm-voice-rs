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

/// The release CLI synthesizes with network access denied by the macOS sandbox
/// and an empty environment (no Python, no service, no download).
#[cfg(target_os = "macos")]
#[test]
#[ignore = "loads the local 2B checkpoint"]
fn cli_runs_with_network_denied() {
    let out = std::env::temp_dir().join("lfm-voice-offline.wav");
    let mut cmd = std::process::Command::new("/usr/bin/sandbox-exec");
    cmd.env_clear()
        .env("HOME", std::env::var_os("HOME").unwrap_or_default())
        .args(["-p", "(version 1)(allow default)(deny network*)"])
        .arg(env!("CARGO_BIN_EXE_lfm-voice"))
        .args(["--text", "Offline check.", "--seed", "3", "--output"])
        .arg(&out)
        .arg("--model-dir")
        .arg(Options::default().model_dir);
    let status = cmd.status().unwrap();
    assert!(status.success(), "{status:?}");
    let reader = hound::WavReader::open(&out).unwrap();
    assert_eq!(reader.spec().sample_rate, 24_000);
    assert!(reader.len() > 0);
    std::fs::remove_file(out).unwrap();
}
