//! z0-miner client: receives pool jobs and runs Quantus engines (CPU, CUDA, wgpu) over the low
//! half of the nonce with the high half fixed to the job's z0 commitment.
//!
//! The pool server builds the same sources: keep them free of pool-only dependencies.
//! `crate::proto`, `crate::tls` and `crate::nonce_with_prefix` are all they may use from the
//! crate root.

#[path = "miner/bench.rs"]
pub mod bench;
#[path = "miner/cli.rs"]
pub mod cli;
#[path = "miner/endpoint.rs"]
pub mod endpoint;
#[path = "miner/engines.rs"]
pub mod engines;

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use engine_cpu::{EngineRange, EngineStatus, JobIdCancelCheck, MinerEngine};
use pow_core::JobContext;
use primitive_types::U512;
use rand::RngCore;
use tokio::sync::mpsc;

use crate::nonce_with_prefix;
use crate::proto::{self, PoolJob, PoolMessage};

#[derive(Clone, Debug)]
struct ActiveJob {
    job_id: u64,
    pre_hash: [u8; 32],
    prefix: [u8; 32],
    share_target: U512,
}

impl ActiveJob {
    fn parse(j: &PoolJob) -> Option<Self> {
        let share_target = U512::from_big_endian(&proto::hex64(&j.share_target)?);
        if share_target.is_zero() {
            return None;
        }
        Some(Self { job_id: j.job_id, pre_hash: proto::hex32(&j.pre_hash)?, prefix: proto::hex32(&j.nonce_prefix)?, share_target })
    }
}

#[derive(Default)]
pub struct MinerStats {
    pub hashes: AtomicU64,
    pub shares_sent: AtomicU64,
    pub shares_accepted: AtomicU64,
    pub shares_rejected: AtomicU64,
    pub quantus_blocks: AtomicU64,
    pub z0_blocks: AtomicU64,
}

struct Shared {
    job: RwLock<Option<ActiveJob>>,
    /// Bumped on every new job; engines cancel when it changes.
    generation: AtomicU64,
    /// Set when Workers is dropped: workers leave.
    stop: AtomicBool,
}

impl Shared {
    fn set_job(&self, job: Option<ActiveJob>) {
        let mut active = self.job.write().unwrap();
        // Publish the job and its generation under the same lock so a worker
        // cannot tag an old job with the replacement's generation.
        self.generation.fetch_add(1, Ordering::SeqCst);
        *active = job;
    }
}

struct Share {
    generation: u64,
    job_id: u64,
    nonce: [u8; 64],
}

/// The worker threads, one per engine handle. They outlive pool connections: GPU engines bind
/// device state to the thread that first used it, and the CUDA engine does not survive that
/// thread exiting (seen on Windows: CUDA_ERROR_NOT_INITIALIZED on the next thread), so a
/// reconnect must reuse the same threads.
pub struct Workers {
    shared: Arc<Shared>,
    shares: mpsc::UnboundedReceiver<Share>,
}

impl Workers {
    pub fn spawn(engines: Vec<Arc<dyn MinerEngine>>, stats: Arc<MinerStats>) -> Self {
        let shared = Arc::new(Shared { job: RwLock::new(None), generation: AtomicU64::new(0), stop: AtomicBool::new(false) });
        let (share_tx, shares) = mpsc::unbounded_channel();
        for engine in engines {
            let (shared, tx, stats) = (shared.clone(), share_tx.clone(), stats.clone());
            std::thread::spawn(move || worker(engine, shared, tx, stats));
        }
        Self { shared, shares }
    }

    /// No pool connection: stop searching and forget shares of the old connection's jobs.
    fn idle(&mut self) {
        self.shared.set_job(None);
        while self.shares.try_recv().is_ok() {}
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
    }
}

fn worker(engine: Arc<dyn MinerEngine>, shared: Arc<Shared>, shares: mpsc::UnboundedSender<Share>, stats: Arc<MinerStats>) {
    // Nonces per `search_range` call. The engines report their hash count only when a call
    // returns, so the range is searched in slices of about one second: the hashrate display
    // then follows the device instead of jumping between zero and a multiple.
    let mut slice: u64 = 1 << 16;
    loop {
        if shared.stop.load(Ordering::SeqCst) {
            return;
        }
        let (job, generation) = {
            let active = shared.job.read().unwrap();
            (active.clone(), shared.generation.load(Ordering::SeqCst))
        };
        let Some(job) = job else {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        let ctx = JobContext { header: job.pre_hash, difficulty: U512::MAX / job.share_target, target: job.share_target };
        let mut low = [0u8; 32];
        rand::rng().fill_bytes(&mut low);
        let mut start = nonce_with_prefix(&job.prefix, &low);
        let end = nonce_with_prefix(&job.prefix, &[0xff; 32]);
        let cancel = JobIdCancelCheck { current_job_id: &shared.generation, my_job_id: generation };
        loop {
            let slice_end = start.saturating_add(U512::from(slice - 1)).min(end);
            let t0 = std::time::Instant::now();
            match engine.search_range(&ctx, EngineRange { start, end: slice_end }, &cancel) {
                EngineStatus::Exhausted { hash_count } if slice_end < end => {
                    stats.hashes.fetch_add(hash_count, Ordering::Relaxed);
                    start = slice_end + U512::one();
                    let secs = t0.elapsed().as_secs_f64();
                    if secs < 0.5 && slice < 1 << 40 {
                        slice *= 2;
                    } else if secs > 2.0 && slice > 1 << 10 {
                        slice /= 2;
                    }
                }
                EngineStatus::Found { candidate, hash_count, .. } => {
                    // The search resumes right after the hit, so only the nonces up to it are
                    // new work (GPU engines count the whole launch).
                    stats.hashes.fetch_add(bench::found_progress(start, candidate.nonce, hash_count), Ordering::Relaxed);
                    // Engines may only vary the low half; never send a nonce off the prefix.
                    if candidate.work[..32] == job.prefix {
                        let _ = shares.send(Share { generation, job_id: job.job_id, nonce: candidate.work });
                    }
                    if candidate.nonce >= end {
                        break;
                    }
                    start = candidate.nonce + U512::one();
                }
                EngineStatus::Exhausted { hash_count } | EngineStatus::Cancelled { hash_count } => {
                    stats.hashes.fetch_add(hash_count, Ordering::Relaxed);
                    break;
                }
                EngineStatus::DeviceLost { .. } => {
                    log::error!("{} engine lost its device; worker exiting", engine.name());
                    return;
                }
                EngineStatus::Running { .. } => {}
            }
        }
    }
}

/// Connect to the pool and mine until the connection fails (the workers stop with it).
pub async fn run(
    pool: SocketAddr,
    fingerprint: &str,
    token: &str,
    account: &str,
    engines: Vec<Arc<dyn MinerEngine>>,
    stats: Arc<MinerStats>,
) -> anyhow::Result<()> {
    let mut workers = Workers::spawn(engines, stats.clone());
    run_with(&mut workers, pool, fingerprint, token, account, stats).await
}

/// Connect to the pool and mine on existing workers until the connection fails. The workers
/// are left idle and can be used for the next connection.
pub async fn run_with(workers: &mut Workers, pool: SocketAddr, fingerprint: &str, token: &str, account: &str, stats: Arc<MinerStats>) -> anyhow::Result<()> {
    workers.idle();
    let result = session(workers, pool, fingerprint, token, account, stats).await;
    workers.idle();
    result
}

async fn session(workers: &mut Workers, pool: SocketAddr, fingerprint: &str, token: &str, account: &str, stats: Arc<MinerStats>) -> anyhow::Result<()> {
    let conn = crate::tls::connect(pool, fingerprint, proto::ALPN).await?;
    let (mut send, recv) = conn.open_bi().await?;
    proto::write_message(&mut send, &PoolMessage::Hello { token: token.into(), account: account.into() }).await?;
    // Read on a task of its own: a read cancelled by an outgoing share would lose bytes.
    let mut inbox = proto::spawn_reader(recv);
    let shared = workers.shared.clone();
    let share_rx = &mut workers.shares;
    loop {
        tokio::select! {
            msg = proto::next_message(&mut inbox) => match msg? {
                PoolMessage::Job(j) => match ActiveJob::parse(&j) {
                    Some(job) => {
                        log::debug!("job {} prefix {}", job.job_id, &j.nonce_prefix[..16]);
                        shared.set_job(Some(job));
                    }
                    None => log::warn!("ignoring malformed job {}", j.job_id),
                },
                PoolMessage::ShareAck { accepted, reason, found, .. } => {
                    if accepted {
                        stats.shares_accepted.fetch_add(1, Ordering::Relaxed);
                    } else {
                        stats.shares_rejected.fetch_add(1, Ordering::Relaxed);
                        log::warn!("share rejected: {}", reason.unwrap_or_default());
                    }
                    for f in found {
                        if f == "quantus" {
                            stats.quantus_blocks.fetch_add(1, Ordering::Relaxed);
                            log::info!("share was a Quantus block");
                        } else {
                            stats.z0_blocks.fetch_add(1, Ordering::Relaxed);
                            log::info!("share was a z0 block ({f})");
                        }
                    }
                }
                other => anyhow::bail!("unexpected message from pool: {other:?}"),
            },
            Some(share) = share_rx.recv() => {
                // A search can finish after cancellation or after idle() drains the
                // queue. Job IDs alone cannot distinguish jobs across reconnects.
                if share.generation != shared.generation.load(Ordering::SeqCst) {
                    continue;
                }
                stats.shares_sent.fetch_add(1, Ordering::Relaxed);
                proto::write_message(&mut send, &PoolMessage::Share { job_id: share.job_id, nonce: hex::encode(share.nonce) }).await?;
            }
        }
    }
}

#[cfg(test)]
#[path = "miner/tests.rs"]
mod tests;
