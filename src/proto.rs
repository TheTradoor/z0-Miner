//! z0-pool/1 wire protocol between the pool and its miners.
//!
//! Same framing as the Quantus miner protocol (4-byte big-endian length, then JSON), but its own
//! ALPN and message set, because the Quantus job has no nonce-prefix or share-target field.

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const ALPN: &[u8] = b"z0-pool/1";
pub const MAX_MESSAGE_SIZE: u32 = 2048;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum PoolMessage {
    /// Miner -> pool, first message: shared token and the miner's account name.
    Hello { token: String, account: String },
    /// Pool -> miner: replaces any previous job.
    Job(PoolJob),
    /// Miner -> pool: a nonce meeting the job's share target.
    Share { job_id: u64, nonce: String },
    /// Pool -> miner: verdict on one share.
    ShareAck { job_id: u64, accepted: bool, reason: Option<String>, found: Vec<String> },
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct PoolJob {
    pub job_id: u64,
    /// Quantus header pre-hash (32 bytes hex).
    pub pre_hash: String,
    /// Required high 256 bits of the nonce (z0 commitment, 32 bytes hex).
    pub nonce_prefix: String,
    /// Shares must satisfy hash < share_target (U512, 64 bytes big-endian hex).
    pub share_target: String,
}

pub async fn write_message<W: AsyncWrite + Unpin>(w: &mut W, msg: &PoolMessage) -> std::io::Result<()> {
    let json = serde_json::to_vec(msg).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if json.len() > MAX_MESSAGE_SIZE as usize {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "message too large"));
    }
    w.write_all(&(json.len() as u32).to_be_bytes()).await?;
    w.write_all(&json).await?;
    Ok(())
}

pub async fn read_message<R: AsyncRead + Unpin>(r: &mut R) -> std::io::Result<PoolMessage> {
    let mut len = [0u8; 4];
    r.read_exact(&mut len).await?;
    let len = u32::from_be_bytes(len);
    if len > MAX_MESSAGE_SIZE {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("message size {len} too large")));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).await?;
    serde_json::from_slice(&buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Read messages on a task of their own and hand them over through a channel.
///
/// `read_message` is not cancellation-safe: dropped half-way (as a `tokio::select!` branch that
/// lost to another one) it has already taken bytes off the stream, and the next read starts in
/// the middle of a frame. Receiving from the channel is cancellation-safe. The task ends with
/// the first error (which is delivered) or when the receiver is dropped.
pub fn spawn_reader<R: AsyncRead + Unpin + Send + 'static>(mut r: R) -> tokio::sync::mpsc::Receiver<std::io::Result<PoolMessage>> {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    tokio::spawn(async move {
        loop {
            let msg = tokio::select! {
                msg = read_message(&mut r) => msg,
                // Nobody is listening any more: stop, whatever was half read no longer matters.
                _ = tx.closed() => return,
            };
            let failed = msg.is_err();
            if tx.send(msg).await.is_err() || failed {
                return;
            }
        }
    });
    rx
}

/// The next message of a `spawn_reader` channel; a closed channel is a lost connection.
pub async fn next_message(rx: &mut tokio::sync::mpsc::Receiver<std::io::Result<PoolMessage>>) -> std::io::Result<PoolMessage> {
    match rx.recv().await {
        Some(msg) => msg,
        None => Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "connection closed")),
    }
}

pub fn hex32(s: &str) -> Option<[u8; 32]> {
    hex::decode(s).ok()?.try_into().ok()
}

pub fn hex64(s: &str) -> Option<[u8; 64]> {
    hex::decode(s).ok()?.try_into().ok()
}

#[cfg(test)]
mod reader_tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    fn share(i: u64) -> PoolMessage {
        PoolMessage::Share { job_id: i, nonce: format!("{i:0128x}") }
    }

    /// Every test here runs under a deadline: a regression fails, it does not hang.
    async fn within<F: std::future::Future>(f: F) -> F::Output {
        tokio::time::timeout(std::time::Duration::from_secs(20), f).await.expect("test ran into its deadline")
    }

    async fn frame(msg: &PoolMessage) -> Vec<u8> {
        let mut out = Vec::new();
        write_message(&mut out, msg).await.unwrap();
        out
    }

    /// Frames arriving a few bytes at a time while another select branch keeps winning: every
    /// message still comes out whole and in order.
    #[tokio::test]
    async fn reader_survives_a_busy_select() {
        within(busy_select()).await
    }

    async fn busy_select() {
        const N: u64 = 200;
        let (mut w, r) = tokio::io::duplex(64);
        let writer = tokio::spawn(async move {
            for i in 0..N {
                for chunk in frame(&share(i)).await.chunks(3) {
                    w.write_all(chunk).await.unwrap();
                    tokio::task::yield_now().await;
                }
            }
        });
        let mut rx = spawn_reader(r);
        let mut tick = tokio::time::interval(std::time::Duration::from_micros(50));
        let mut next = 0;
        while next < N {
            tokio::select! {
                biased;
                _ = tick.tick() => {}
                msg = next_message(&mut rx) => {
                    assert_eq!(msg.unwrap(), share(next));
                    next += 1;
                }
            }
        }
        writer.await.unwrap();
        // The writer is gone: the reader reports the end once and stops.
        assert!(next_message(&mut rx).await.is_err());
        assert!(rx.recv().await.is_none());
    }

    /// What the reader replaces: the same traffic read directly in the select loses its place.
    #[tokio::test]
    async fn direct_read_in_select_loses_its_place() {
        within(direct_read()).await
    }

    async fn direct_read() {
        // Room for the whole frame: nothing reads while the second half is written.
        let (mut w, mut r) = tokio::io::duplex(4096);
        let bytes = frame(&share(1)).await;
        w.write_all(&bytes[..6]).await.unwrap();
        tokio::select! {
            biased;
            _ = read_message(&mut r) => panic!("half a frame cannot be a message"),
            _ = tokio::time::sleep(std::time::Duration::from_millis(20)) => {}
        }
        w.write_all(&bytes[6..]).await.unwrap();
        drop(w);
        assert!(read_message(&mut r).await.is_err());
    }
}
