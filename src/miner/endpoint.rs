//! Where the shipped miners connect by default: the z0 pool of each network.
//!
//! A miner needs only the pool's website. `GET <site>/api/config` names each lane's host and
//! port (the operator's `pool.public_host`), and for QPoW the certificate fingerprint to pin and
//! the lane token; `POST <site>/api/register` turns a z0 payout address into a worker id. So a
//! pool can move its Stratum or QUIC host without a new miner release.
//!
//! The pool server builds the same sources: keep it free of pool-only dependencies.

use std::time::Duration;

use serde_json::{json, Value};

/// The z0 pool on mainnet: the host of its website and API (HTTPS). Released miners connect to
/// the lanes this site lists. Change this one constant to point the release at another pool.
pub const MAINNET_POOL_HOST: &str = "pool.z0.network";

/// Lane ports a pool uses when its site cannot be asked (docs/unified-pool.md 1.1).
pub const SHA256D_PORT: u16 = 7070;
pub const SCRYPT_PORT: u16 = 7077;
pub const QPOW_PORT: u16 = 7777;

/// Rig name used when none is given.
pub const DEFAULT_RIG: &str = "rig1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Network {
    Main,
    Test,
    Dev,
}

impl std::str::FromStr for Network {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "main" | "mainnet" | "z0-main" => Ok(Self::Main),
            "test" | "testnet" | "z0-test" => Ok(Self::Test),
            "dev" | "z0-dev" => Ok(Self::Dev),
            other => Err(format!("unknown network `{other}` (main, test or dev)")),
        }
    }
}

impl Network {
    pub fn name(self) -> &'static str {
        match self {
            Self::Main => "z0-main",
            Self::Test => "z0-test",
            Self::Dev => "z0-dev",
        }
    }

    /// The default pool website of this network; `None` where no public pool exists yet.
    pub fn pool_site(self) -> Option<String> {
        match self {
            Self::Main => Some(format!("https://{MAINNET_POOL_HOST}")),
            Self::Test => None,
            // A local z0-poold (its default `http.listen`).
            Self::Dev => Some("http://127.0.0.1:8080".into()),
        }
    }

    /// The lane address used when the site does not answer and no `--pool` is given.
    pub fn fallback_lane(self, algo: &str) -> Option<String> {
        let port = lane_port(algo)?;
        match self {
            Self::Main => Some(format!("{}:{port}", fallback_host(MAINNET_POOL_HOST))),
            Self::Test => None,
            Self::Dev => Some(format!("127.0.0.1:{port}")),
        }
    }

    /// Prefix of this network's z0 addresses.
    pub fn address_prefix(self) -> &'static str {
        match self {
            Self::Main => "z01",
            Self::Test => "z0t1",
            Self::Dev => "z0dev1",
        }
    }
}

fn lane_port(algo: &str) -> Option<u16> {
    match algo {
        "sha256d" => Some(SHA256D_PORT),
        "scrypt" => Some(SCRYPT_PORT),
        "qpow" => Some(QPOW_PORT),
        _ => None,
    }
}

/// The mining host behind a pool website when the site cannot be asked: `pool.x` -> `mine.x`
/// (the z0 pool's website is behind a proxy that carries no Stratum or QUIC).
fn fallback_host(site_host: &str) -> String {
    match site_host.strip_prefix("pool.") {
        Some(rest) => format!("mine.{rest}"),
        None => site_host.to_string(),
    }
}

/// One lane as the pool's `/api/config` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lane {
    pub host: String,
    pub port: u16,
    /// QPoW: the pool certificate's SHA-256 to pin.
    pub cert_sha256: Option<String>,
    /// QPoW: the lane token (public, shown on the pool's setup page).
    pub token: Option<String>,
    /// The network the pool says it runs.
    pub network: String,
}

impl Lane {
    pub fn address(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_secs(20)).user_agent(concat!("z0-miner/", env!("CARGO_PKG_VERSION"))).build()
}

fn body(r: Result<ureq::Response, ureq::Error>, url: &str) -> anyhow::Result<Value> {
    let (ok, text) = match r {
        Ok(r) => (true, r.into_string()?),
        Err(ureq::Error::Status(code, r)) => (false, format!("HTTP {code}: {}", r.into_string().unwrap_or_default())),
        Err(e) => anyhow::bail!("{url}: {e}"),
    };
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({"error": text}));
    if !ok {
        anyhow::bail!("{url}: {}", v["error"].as_str().map(str::to_string).unwrap_or(text));
    }
    Ok(v)
}

/// Pick `algo`'s lane out of a `/api/config` document.
pub fn lane_from_config(cfg: &Value, algo: &str) -> anyhow::Result<Lane> {
    let lane = cfg["lanes"]
        .as_array()
        .and_then(|a| a.iter().find(|l| l["algo"] == algo))
        .ok_or_else(|| anyhow::anyhow!("the pool lists no {algo} lane"))?;
    let host = lane["host"].as_str().filter(|h| !h.is_empty()).ok_or_else(|| anyhow::anyhow!("the pool's {algo} lane has no host"))?;
    let port = lane["port"].as_u64().and_then(|p| u16::try_from(p).ok()).filter(|p| *p > 0).ok_or_else(|| anyhow::anyhow!("the pool's {algo} lane has no port"))?;
    let s = |k: &str| lane[k].as_str().map(str::trim).filter(|x| !x.is_empty()).map(str::to_string);
    Ok(Lane {
        host: host.to_string(),
        port,
        cert_sha256: s("cert_sha256"),
        token: s("token"),
        network: cfg["pool"]["network"].as_str().unwrap_or("").to_string(),
    })
}

/// Ask the pool's website for `algo`'s lane.
pub fn fetch_lane(site: &str, algo: &str) -> anyhow::Result<Lane> {
    let url = format!("{}/api/config", site.trim_end_matches('/'));
    let cfg = body(agent().get(&url).call(), &url)?;
    lane_from_config(&cfg, algo)
}

/// Register `address` with the pool: its worker id (the same address gets the same id back).
pub fn register(site: &str, address: &str) -> anyhow::Result<String> {
    let url = format!("{}/api/register", site.trim_end_matches('/'));
    let v = body(agent().post(&url).set("Content-Type", "application/json").send_string(&json!({"address": address}).to_string()), &url)?;
    v["worker_id"].as_str().map(str::to_string).ok_or_else(|| anyhow::anyhow!("{url}: no worker_id in the answer"))
}

/// A worker name is `<worker-id>.<rig>`: the rig part keeps to what Stratum usernames allow.
pub fn username(worker_id: &str, rig: &str) -> String {
    let rig: String = rig.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')).take(32).collect();
    format!("{worker_id}.{}", if rig.is_empty() { DEFAULT_RIG } else { &rig })
}

/// Cheap check before asking the pool: the address belongs to `network`.
pub fn check_address(network: Network, address: &str) -> anyhow::Result<()> {
    let prefix = network.address_prefix();
    // `z01` is also the start of nothing else: test and dev addresses are `z0t1` and `z0dev1`.
    anyhow::ensure!(address.starts_with(prefix), "`{address}` is not a {} address (they start with {prefix})", network.name());
    Ok(())
}

/// What a miner prints at start: where it mines and who is paid.
pub fn first_run_message(network: Network, site: Option<&str>, lane: &str, user: &str, address: Option<&str>) -> String {
    let site = site.unwrap_or("(no pool website)");
    let worker = user.split('.').next().unwrap_or(user);
    let payout = match address {
        Some(a) => format!("payout address {a} (registered as worker {worker})"),
        None => format!("payout: the z0 address registered for worker {worker} (look it up on {site})"),
    };
    format!("network {}, pool {site}, lane {lane}, worker {user}; {payout}. Rewards are paid in Z0 after maturity.", network.name())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        assert_eq!(Network::Main.pool_site().unwrap(), format!("https://{MAINNET_POOL_HOST}"));
        assert_eq!(Network::Main.fallback_lane("qpow").unwrap(), "mine.z0.network:7777");
        assert_eq!(Network::Main.fallback_lane("sha256d").unwrap(), "mine.z0.network:7070");
        assert_eq!(Network::Dev.fallback_lane("scrypt").unwrap(), "127.0.0.1:7077");
        assert!(Network::Test.pool_site().is_none());
        assert_eq!("mainnet".parse::<Network>().unwrap(), Network::Main);
        assert!("x".parse::<Network>().is_err());
        assert_eq!(username("z0abc", "my rig!"), "z0abc.myrig");
        assert_eq!(username("z0abc", ""), "z0abc.rig1");
        check_address(Network::Main, "z01qqq").unwrap();
        assert!(check_address(Network::Main, "z0dev1qqq").is_err());
        assert!(check_address(Network::Main, "dgb1q0yax").is_err());
    }

    #[test]
    fn lane_from_the_pool_config() {
        let cfg = json!({"pool": {"network": "z0-main"}, "lanes": [
            {"algo": "sha256d", "host": "mine.example", "port": 3333, "protocol": "Stratum v1 (TCP)"},
            {"algo": "qpow", "host": "mine.example", "port": 9933, "cert_sha256": "ab12", "token": "t0k"}]});
        let q = lane_from_config(&cfg, "qpow").unwrap();
        assert_eq!((q.address(), q.cert_sha256.as_deref(), q.token.as_deref(), q.network.as_str()), ("mine.example:9933".into(), Some("ab12"), Some("t0k"), "z0-main"));
        let s = lane_from_config(&cfg, "sha256d").unwrap();
        assert_eq!((s.address(), s.cert_sha256), ("mine.example:3333".into(), None));
        assert!(lane_from_config(&cfg, "scrypt").is_err());
        let msg = first_run_message(Network::Main, Some("https://pool.example"), "mine.example:9933", "z0abc.rig1", Some("z01xyz"));
        assert!(msg.contains("z01xyz") && msg.contains("z0-main") && msg.contains("mine.example:9933"));
    }
}
