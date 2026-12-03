//! `z0-miner benchmark`: raw hashrate per engine and device, without a pool.
//!
//! Each device is measured twice: with a free 512-bit start nonce (what a stock Quantus miner
//! does) and with the nonce's high 256 bits fixed to a z0-style commitment (what the z0 pool
//! requires). The two numbers should agree; the engines precompute the high half either way.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_cpu::{CancelCheck, EngineRange, EngineStatus, MinerEngine};
use pow_core::JobContext;
use primitive_types::U512;
use rand::RngCore;
use serde::Serialize;

use super::engines::{Built, EngineKind};
use crate::nonce_with_prefix;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Random 512-bit start nonce, no constraint.
    Free,
    /// High 256 bits fixed (z0 commitment), low half searched.
    Prefix,
}

#[derive(Clone, Debug)]
pub struct BenchOptions {
    pub duration: Duration,
    pub warmup: Duration,
    pub modes: Vec<Mode>,
    /// `Some(d)`: search with a share target of one hit per `d` hashes and verify every hit on
    /// the CPU. `None`: an unreachable target (pure hashing).
    pub share_difficulty: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BenchResult {
    pub engine: EngineKind,
    /// Device position within the engine (0 for the CPU).
    pub device_index: usize,
    pub device: String,
    pub mode: Mode,
    pub workers: usize,
    pub batch: u64,
    pub seconds: f64,
    pub hashes: u64,
    pub hashrate: f64,
    pub hashrate_text: String,
    pub shares_found: u64,
    /// Hits re-hashed on the CPU that are below the target and keep the prefix.
    pub shares_valid: u64,
}

struct Deadline(Instant);

impl CancelCheck for Deadline {
    fn is_cancelled(&self) -> bool {
        Instant::now() >= self.0
    }
}

#[derive(Default)]
struct Counters {
    hashes: AtomicU64,
    found: AtomicU64,
    valid: AtomicU64,
}

/// Unique nonces covered by a `Found` that the caller continues from `candidate + 1`.
pub(crate) fn found_progress(start: U512, candidate: U512, hash_count: u64) -> u64 {
    let span = candidate.saturating_sub(start).saturating_add(U512::one());
    if span > U512::from(hash_count) {
        hash_count
    } else {
        span.as_u64()
    }
}

/// One worker thread's search until the deadline; the same loop the pool client runs.
fn search_until(engine: &dyn MinerEngine, ctx: &JobContext, mode: Mode, until: Instant, c: &Counters) {
    let mut rng = rand::rng();
    let (mut prefix, mut low) = ([0u8; 32], [0u8; 32]);
    rng.fill_bytes(&mut prefix);
    rng.fill_bytes(&mut low);
    // Keep the low half far from its end so the range never runs out.
    low[0] &= 0x7f;
    let mut start = nonce_with_prefix(&prefix, &low);
    let end = match mode {
        Mode::Free => U512::MAX,
        Mode::Prefix => nonce_with_prefix(&prefix, &[0xff; 32]),
    };
    let cancel = Deadline(until);
    while !cancel.is_cancelled() {
        match engine.search_range(ctx, EngineRange { start, end }, &cancel) {
            EngineStatus::Found { candidate, hash_count, .. } => {
                c.hashes.fetch_add(found_progress(start, candidate.nonce, hash_count), Ordering::Relaxed);
                c.found.fetch_add(1, Ordering::Relaxed);
                let exact = pow_core::hash_from_nonce(ctx, candidate.nonce);
                let prefix_kept = mode == Mode::Free || candidate.work[..32] == prefix;
                if exact == candidate.hash && exact < ctx.target && prefix_kept {
                    c.valid.fetch_add(1, Ordering::Relaxed);
                }
                start = candidate.nonce + U512::one();
            }
            EngineStatus::Exhausted { hash_count } | EngineStatus::Cancelled { hash_count } | EngineStatus::DeviceLost { hash_count } => {
                c.hashes.fetch_add(hash_count, Ordering::Relaxed);
                break;
            }
            EngineStatus::Running { .. } => {}
        }
    }
}

/// One measurement on the calling thread (GPU engines bind buffers to the thread, so the
/// warm-up runs on it too).
fn measure_here(engine: &dyn MinerEngine, ctx: &JobContext, mode: Mode, opts: &BenchOptions, counters: &Counters) -> f64 {
    if !opts.warmup.is_zero() {
        search_until(engine, ctx, mode, Instant::now() + opts.warmup, &Counters::default());
    }
    let t0 = Instant::now();
    search_until(engine, ctx, mode, t0 + opts.duration, counters);
    t0.elapsed().as_secs_f64()
}

fn job(opts: &BenchOptions) -> JobContext {
    let mut header = [0u8; 32];
    rand::rng().fill_bytes(&mut header);
    JobContext::new(header, opts.share_difficulty.map(U512::from).unwrap_or(U512::MAX))
}

fn row(built: &Built, device_index: usize, device: &str, workers: usize, mode: Mode, seconds: f64, c: &Counters) -> BenchResult {
    let hashes = c.hashes.load(Ordering::Relaxed);
    let hashrate = hashes as f64 / seconds.max(1e-9);
    BenchResult {
        engine: built.kind,
        device_index,
        device: device.to_string(),
        mode,
        workers,
        batch: built.batch,
        seconds,
        hashes,
        hashrate,
        hashrate_text: pow_core::format_hashrate(hashrate),
        shares_found: c.found.load(Ordering::Relaxed),
        shares_valid: c.valid.load(Ordering::Relaxed),
    }
}

/// Benchmark one engine.
///
/// The CPU engine is measured once per mode with all its workers running together. GPU engines
/// are measured device by device, one at a time: one thread per device is started in device
/// order (the upstream engines hand devices to new threads in that order) and stays alive for
/// all of that device's measurements, because the CUDA engine does not survive a worker thread
/// exiting.
pub fn run(built: &Built, opts: &BenchOptions) -> Vec<BenchResult> {
    let mut out = Vec::new();
    if built.devices.is_empty() {
        for &mode in &opts.modes {
            let (ctx, counters) = (job(opts), Counters::default());
            let seconds = std::thread::scope(|s| {
                let handles: Vec<_> = (0..built.workers).map(|_| s.spawn(|| measure_here(built.engine.as_ref(), &ctx, mode, opts, &counters))).collect();
                handles.into_iter().map(|h| h.join().expect("bench thread")).fold(0.0f64, f64::max)
            });
            out.push(row(built, 0, &format!("{} threads", built.workers), built.workers, mode, seconds, &counters));
        }
        return out;
    }
    // GPU: `turn` passes from device thread to device thread; each first touches the engine
    // (which binds it to its device) in spawn order.
    let turn = std::sync::Mutex::new(0usize);
    let cv = std::sync::Condvar::new();
    let rows = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for (i, device) in built.devices.iter().enumerate() {
            let (turn, cv, rows) = (&turn, &cv, &rows);
            s.spawn(move || {
                let mut t = turn.lock().unwrap();
                while *t != i {
                    t = cv.wait(t).unwrap();
                }
                for &mode in &opts.modes {
                    let (ctx, counters) = (job(opts), Counters::default());
                    let seconds = measure_here(built.engine.as_ref(), &ctx, mode, opts, &counters);
                    rows.lock().unwrap().push(row(built, i, device, 1, mode, seconds, &counters));
                }
                super::engines::clear_thread_state(built.kind);
                *t += 1;
                cv.notify_all();
                // Stay alive until every device is done (see above).
                while *t < built.devices.len() {
                    t = cv.wait(t).unwrap();
                }
            });
        }
    });
    out.extend(rows.into_inner().unwrap());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::miner::engines::build_cpu;

    #[test]
    fn cpu_benchmark_counts_and_verifies() {
        let opts = BenchOptions {
            duration: Duration::from_millis(300),
            warmup: Duration::ZERO,
            modes: vec![Mode::Free, Mode::Prefix],
            share_difficulty: Some(500),
        };
        let rows = run(&build_cpu(2), &opts);
        assert_eq!(rows.len(), 2);
        for r in &rows {
            assert!(r.hashes > 0 && r.hashrate > 0.0);
            assert!(r.shares_found > 0, "difficulty 500 must produce hits");
            assert_eq!(r.shares_found, r.shares_valid, "every CPU hit verifies and keeps the prefix");
        }
        let json = serde_json::to_string(&rows).unwrap();
        assert!(json.contains("\"mode\":\"prefix\"") && json.contains("\"engine\":\"cpu\""));
    }

    #[test]
    fn found_progress_is_the_distance_to_the_hit() {
        let s = U512::from(100u64);
        assert_eq!(found_progress(s, U512::from(100u64), 4096), 1);
        assert_eq!(found_progress(s, U512::from(109u64), 4096), 10);
        // An engine that counted less than the distance is believed.
        assert_eq!(found_progress(s, U512::from(10_000u64), 4096), 4096);
    }
}
