use super::*;
use engine_cpu::{CancelCheck, EngineCandidate, FoundOrigin};
use sha2::{Digest, Sha256};
use std::sync::mpsc as sync;

// Hold a search across a job change, as can happen when a GPU launch completes
// after cancellation. The test decides exactly when its result reaches the worker.
struct Search {
    header: [u8; 32],
    range: EngineRange,
    reply: sync::SyncSender<EngineStatus>,
}

impl Search {
    fn found(self) -> [u8; 64] {
        let nonce = self.range.start;
        let work = nonce.to_big_endian();
        self.reply
            .send(EngineStatus::Found {
                candidate: EngineCandidate { nonce, work, hash: U512::zero() },
                hash_count: 1,
                origin: FoundOrigin::Unknown,
            })
            .unwrap();
        work
    }
}

struct ControlledEngine(mpsc::UnboundedSender<Search>);

impl MinerEngine for ControlledEngine {
    fn name(&self) -> &'static str {
        "controlled"
    }

    fn prepare_context(&self, header_hash: [u8; 32], difficulty: U512) -> JobContext {
        JobContext::new(header_hash, difficulty)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn search_range(&self, ctx: &JobContext, range: EngineRange, cancel: &dyn CancelCheck) -> EngineStatus {
        if cancel.is_cancelled() {
            return EngineStatus::Cancelled { hash_count: 0 };
        }
        let (reply, result) = sync::sync_channel(1);
        if self.0.send(Search { header: ctx.header, range, reply }).is_err() {
            return EngineStatus::DeviceLost { hash_count: 0 };
        }
        result.recv_timeout(Duration::from_secs(10)).unwrap_or(EngineStatus::DeviceLost { hash_count: 0 })
    }
}

fn pool() -> (quinn::Endpoint, String) {
    let cert = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    let fingerprint = hex::encode(Sha256::digest(cert.cert.der()));
    let id = crate::tls::Identity {
        cert: cert.cert.der().clone(),
        key: rustls::pki_types::PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()),
        fingerprint: fingerprint.clone(),
    };
    (crate::tls::server("127.0.0.1:0".parse().unwrap(), &id, proto::ALPN).unwrap(), fingerprint)
}

async fn accept(pool: &quinn::Endpoint) -> (quinn::Connection, quinn::SendStream, quinn::RecvStream) {
    let conn = pool.accept().await.unwrap().await.unwrap();
    let (send, mut recv) = conn.accept_bi().await.unwrap();
    assert_eq!(proto::read_message(&mut recv).await.unwrap(), PoolMessage::Hello { token: "test".into(), account: "worker".into() });
    (conn, send, recv)
}

fn job(job_id: u64, marker: u8) -> PoolMessage {
    PoolMessage::Job(PoolJob {
        job_id,
        pre_hash: hex::encode([marker; 32]),
        nonce_prefix: hex::encode([marker; 32]),
        share_target: hex::encode([0xff; 64]),
    })
}

async fn replaced_job(reconnect: bool, reuse_id: bool) {
    let (pool, fingerprint) = pool();
    let addr = pool.local_addr().unwrap();
    let (search_tx, mut searches) = mpsc::unbounded_channel();
    let stats = Arc::new(MinerStats::default());
    let mut workers = Workers::spawn(vec![Arc::new(ControlledEngine(search_tx))], stats.clone());
    let shared = workers.shared.clone();
    let client_stats = stats.clone();
    let client = tokio::spawn(async move {
        loop {
            let _ = run_with(&mut workers, addr, &fingerprint, "test", "worker", client_stats.clone()).await;
        }
    });

    // Always stop the client, including when the test reaches its deadline.
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        let (mut conn, mut send, mut recv) = accept(&pool).await;
        proto::write_message(&mut send, &job(7, 1)).await.unwrap();
        let old = searches.recv().await.unwrap();
        assert_eq!(old.header, [1; 32]);

        if reconnect {
            conn.close(0u32.into(), b"test reconnect");
            (conn, send, recv) = accept(&pool).await;
        }
        let new_id = if reuse_id { 7 } else { 8 };
        proto::write_message(&mut send, &job(new_id, 2)).await.unwrap();
        // Confirm the replacement was processed before releasing the old search.
        while shared.job.read().unwrap().as_ref().is_none_or(|j| j.pre_hash != [2; 32]) {
            tokio::task::yield_now().await;
        }
        old.found();
        let current = searches.recv().await.unwrap();
        assert_eq!(current.header, [2; 32]);
        let nonce = current.found();
        let received = proto::read_message(&mut recv).await.unwrap();
        let sent = stats.shares_sent.load(Ordering::Relaxed);
        conn.close(0u32.into(), b"test complete");
        (received, sent, new_id, nonce)
    })
    .await;
    client.abort();
    let _ = client.await;
    drop(searches);
    pool.close(0u32.into(), b"test complete");
    let (received, sent, job_id, nonce) = result.expect("local pool test exceeded its deadline");
    assert_eq!(
        received,
        PoolMessage::Share { job_id, nonce: hex::encode(nonce) },
        "a late result from the replaced job must not reach the pool"
    );
    assert_eq!(sent, 1, "discarded shares must not count as sent");
}

#[tokio::test]
async fn drops_late_share_after_job_replacement() {
    replaced_job(false, false).await;
}

#[tokio::test]
async fn drops_late_share_when_pool_reuses_job_id() {
    replaced_job(false, true).await;
}

#[tokio::test]
async fn drops_late_share_after_reconnect_with_reused_job_id() {
    replaced_job(true, true).await;
}
