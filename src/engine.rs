use crate::{
    error::{Error, Result},
    input::{Request, segments},
    model::{Model, Utterance},
    ops,
};
use crossbeam_channel::{Receiver, SendTimeoutError, Sender, TrySendError, bounded};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

static IN_USE: AtomicBool = AtomicBool::new(false);
pub const SAMPLE_RATE: u32 = 24_000;
const QUEUE_POLL: Duration = Duration::from_millis(5);
/// Model installation revision used by default local cache resolution.
pub const REVISION: &str = "000ea4f93adbfdabd4b24295b5e838f6a1f0ffa8";
/// Loading options. No network operations exist in this API.
#[derive(Debug, Clone)]
pub struct Options {
    pub model_dir: PathBuf,
    pub chunk_capacity: usize,
}
impl Default for Options {
    fn default() -> Self {
        let cache = std::env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HF_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| {
                        PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                            .join(".cache/huggingface")
                    })
                    .join("hub")
            });
        Self {
            model_dir: cache
                .join("models--LiquidAI--LFM3-Audio-2B-MLX-8bit/snapshots")
                .join(REVISION),
            chunk_capacity: 4,
        }
    }
}
/// Owned mono FP32 PCM; offsets are absolute within a request, across segments.
#[derive(Debug)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub sample_offset: u64,
    pub sample_rate: u32,
}
/// Observed worker timings. `compute_s` excludes queue backpressure, not kernel submission overhead.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Statistics {
    pub load_s: f64,
    pub first_audio_s: Option<f64>,
    pub total_s: f64,
    pub compute_s: f64,
    pub backpressure_s: f64,
    pub audio_s: f64,
    pub rtf: f64,
    pub slots: usize,
    pub segments: usize,
    pub mlx_active_bytes: usize,
    pub mlx_peak_bytes: usize,
    pub chunks: usize,
    pub max_queued_chunks: usize,
}
#[derive(Debug)]
pub enum SpeechEvent {
    Audio(AudioChunk),
    Done(Statistics),
}
/// Cloneable cancellation signal, checked between kernels and during queue waits.
#[derive(Clone, Default)]
pub struct Cancellation {
    flag: Arc<AtomicBool>,
}
impl Cancellation {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
    fn check(&self, stop: &AtomicBool) -> Result<()> {
        if self.is_cancelled() || stop.load(Ordering::Acquire) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}
struct Job {
    request: Request,
    cancel: Cancellation,
    pcm: Sender<AudioChunk>,
    done: Sender<Result<Statistics>>,
}
/// Resident native model owner. One engine per process; arrays never cross the worker boundary.
pub struct Synthesizer {
    tx: Option<Sender<Job>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<()>>>,
    capacity: usize,
    pub load_s: f64,
}
impl Synthesizer {
    pub fn load(options: Options) -> Result<Self> {
        if options.chunk_capacity == 0 || options.chunk_capacity > 64 {
            return Err(Error::InvalidInput("chunk_capacity must be 1..=64".into()));
        }
        if IN_USE
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::AlreadyLoaded);
        }
        let (tx, rx) = bounded::<Job>(1);
        let (ready_tx, ready_rx) = bounded(1);
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let capacity = options.chunk_capacity;
        let worker = thread::Builder::new()
            .name("lfm-mlx".into())
            .spawn(move || {
                struct Release;
                impl Drop for Release {
                    fn drop(&mut self) {
                        IN_USE.store(false, Ordering::Release);
                    }
                }
                let _release = Release;
                let load_start = Instant::now();
                let model = match Model::load(&options.model_dir) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return Ok(());
                    }
                };
                ops::synchronize()?;
                let load_s = load_start.elapsed().as_secs_f64();
                let _ = ready_tx.send(Ok(load_s));
                while !flag.load(Ordering::Acquire) {
                    match rx.recv_timeout(QUEUE_POLL) {
                        Ok(job) => {
                            let result = run(&model, &job, &flag, load_s);
                            let _ = job.done.send(result);
                        }
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                    }
                }
                while let Ok(job) = rx.try_recv() {
                    let _ = job.done.send(Err(Error::Cancelled));
                }
                ops::synchronize()?;
                drop(model);
                mlx_rs::memory::clear_cache()?;
                ops::synchronize()?;
                // Do not clear process-global streams: other consumers of MLX may
                // own them. Owned array handles are dropped on this worker.
                Ok(())
            })
            .map_err(|e| {
                IN_USE.store(false, Ordering::Release);
                Error::Io(e)
            })?;
        let load_s = match ready_rx.recv() {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                let _ = worker.join();
                return Err(e);
            }
            Err(_) => {
                let _ = worker.join();
                return Err(Error::WorkerPanic);
            }
        };
        Ok(Self {
            tx: Some(tx),
            stop,
            worker: Some(worker),
            capacity,
            load_s,
        })
    }
    /// Submit one request; one active plus one pending request is allowed.
    /// Saturation returns Busy without blocking.
    pub fn synthesize(&self, request: Request) -> Result<SpeechStream> {
        request.validate()?;
        if self.stop.load(Ordering::Acquire) {
            return Err(Error::Closed);
        }
        let (pcm_tx, pcm_rx) = bounded(self.capacity);
        let (done_tx, done_rx) = bounded(1);
        let cancel = Cancellation::default();
        let job = Job {
            request,
            cancel: cancel.clone(),
            pcm: pcm_tx,
            done: done_tx,
        };
        self.tx
            .as_ref()
            .ok_or(Error::Closed)?
            .try_send(job)
            .map_err(|e| match e {
                TrySendError::Full(_) => Error::Busy,
                TrySendError::Disconnected(_) => Error::Closed,
            })?;
        Ok(SpeechStream {
            pcm: pcm_rx,
            done: done_rx,
            cancel,
            finished: false,
        })
    }
    /// Cancel all work and join the worker. Drop does the same, but cannot report errors.
    pub fn close(&mut self) -> Result<()> {
        self.stop.store(true, Ordering::Release);
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| Error::WorkerPanic)??;
        }
        Ok(())
    }
}
impl Drop for Synthesizer {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
/// Streaming iterator. Drop cancels generation, including a blocked producer.
pub struct SpeechStream {
    pcm: Receiver<AudioChunk>,
    done: Receiver<Result<Statistics>>,
    cancel: Cancellation,
    finished: bool,
}
impl SpeechStream {
    pub fn cancellation(&self) -> Cancellation {
        self.cancel.clone()
    }
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
    /// Wait for worker acknowledgement after cancel, discarding buffered audio.
    pub fn cancel_and_wait(&mut self) -> Result<()> {
        self.cancel();
        while self.pcm.try_recv().is_ok() {}
        self.finished = true;
        match self.done.recv().map_err(|_| Error::Closed)? {
            Err(Error::Cancelled) => Ok(()),
            other => other.map(|_| ()),
        }
    }
}
impl Iterator for SpeechStream {
    type Item = Result<SpeechEvent>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        loop {
            if self.cancel.is_cancelled() {
                while self.pcm.try_recv().is_ok() {}
                self.finished = true;
                return Some(match self.done.recv() {
                    Ok(Err(e)) => Err(e),
                    _ => Err(Error::Cancelled),
                });
            }
            match self.pcm.recv_timeout(QUEUE_POLL) {
                Ok(chunk) => return Some(Ok(SpeechEvent::Audio(chunk))),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    self.finished = true;
                    return Some(
                        self.done
                            .recv()
                            .map_err(|_| Error::Closed)
                            .and_then(|x| x)
                            .map(SpeechEvent::Done),
                    );
                }
            }
        }
    }
}
impl Drop for SpeechStream {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}
fn run(model: &Model, job: &Job, stop: &AtomicBool, load_s: f64) -> Result<Statistics> {
    let check = || job.cancel.check(stop);
    check()?;
    mlx_rs::memory::reset_peak_memory()?;
    let start = Instant::now();
    let mut samples = 0u64;
    let mut stats = Statistics {
        load_s,
        ..Default::default()
    };
    let mut rng = match job.request.seed {
        Some(seed) => mlx_rs::random::RandomState::with_seed(seed)?,
        None => mlx_rs::random::RandomState::new()?,
    };
    for text in segments(&job.request.text) {
        check()?;
        let mut emit = |piece: Vec<f32>| -> Result<()> {
            check()?;
            stats
                .first_audio_s
                .get_or_insert_with(|| start.elapsed().as_secs_f64());
            let count = piece.len();
            let mut chunk = AudioChunk {
                samples: piece,
                sample_offset: samples,
                sample_rate: SAMPLE_RATE,
            };
            let wait_start = Instant::now();
            loop {
                check()?;
                match job.pcm.send_timeout(chunk, QUEUE_POLL) {
                    Ok(()) => break,
                    Err(SendTimeoutError::Timeout(c)) => chunk = c,
                    Err(SendTimeoutError::Disconnected(_)) => return Err(Error::Cancelled),
                }
            }
            stats.backpressure_s += wait_start.elapsed().as_secs_f64();
            samples += count as u64;
            stats.chunks += 1;
            stats.max_queued_chunks = stats.max_queued_chunks.max(job.pcm.len());
            Ok(())
        };
        let utterance = Utterance {
            text,
            voice: job.request.voice.as_str(),
            language: &job.request.language,
            max_slots: job.request.max_slots,
        };
        stats.slots += model.generate(&utterance, &mut rng, &check, &mut emit, &mut |_| Ok(()))?;
        stats.segments += 1;
    }
    check()?;
    stats.total_s = start.elapsed().as_secs_f64();
    stats.compute_s = stats.total_s - stats.backpressure_s;
    stats.audio_s = samples as f64 / f64::from(SAMPLE_RATE);
    stats.rtf = stats.compute_s / stats.audio_s;
    stats.mlx_active_bytes = mlx_rs::memory::active_memory()?;
    stats.mlx_peak_bytes = mlx_rs::memory::peak_memory()?;
    Ok(stats)
}
