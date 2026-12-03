//! Engine selection for z0-miner: the upstream quantus-miner engines (CPU, CUDA, wgpu) behind
//! one `--engine cpu|cuda|wgpu|auto` switch, with device listing and selection.
//!
//! All engines implement the upstream `MinerEngine` trait and are driven the same way: the
//! caller fixes the nonce's high 256 bits (the z0 commitment) and lets the engine search the
//! low half. The CUDA and wgpu engines live behind the cargo features `cuda` and `wgpu`.

use std::sync::Arc;

use engine_cpu::{FastCpuEngine, MinerEngine};
use serde::Serialize;

/// CUDA nonces per kernel launch. Upstream's own default is 32M; a launch is also the
/// engine's reaction time to a new job, so z0-miner starts lower (see docs/mining-qpow.md).
pub const DEFAULT_CUDA_BATCH: u32 = 8 << 20;
/// wgpu nonces per dispatch.
pub const DEFAULT_WGPU_BATCH: u32 = 4 << 20;
/// CPU hashes between cancellation checks.
pub const CPU_BATCH: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    Cpu,
    Cuda,
    Wgpu,
}

impl EngineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Wgpu => "wgpu",
        }
    }

    /// Whether this build contains the engine.
    pub fn compiled(self) -> bool {
        match self {
            Self::Cpu => true,
            Self::Cuda => cfg!(feature = "cuda"),
            Self::Wgpu => cfg!(feature = "wgpu"),
        }
    }
}

/// `--engine` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineChoice {
    Auto,
    Only(EngineKind),
}

impl std::str::FromStr for EngineChoice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Only(EngineKind::Cpu)),
            "cuda" | "nvidia" => Ok(Self::Only(EngineKind::Cuda)),
            "wgpu" | "gpu" | "vulkan" | "dx12" | "metal" => Ok(Self::Only(EngineKind::Wgpu)),
            other => Err(format!("unknown engine {other:?} (cpu, cuda, wgpu, auto)")),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct EngineOptions {
    /// CPU threads; `None` = all logical cores.
    pub cpu_workers: Option<usize>,
    /// GPU devices to use (indices from `z0-miner devices` for that engine); `None` = the
    /// engine's default selection.
    pub devices: Option<Vec<usize>>,
    /// Nonces per GPU launch; `None` = the engine default.
    pub gpu_batch: Option<u32>,
    /// wgpu: also mine on integrated GPUs when a discrete one is present.
    pub allow_integrated: bool,
    /// Pause between GPU launches in milliseconds (0 = none).
    pub throttle_ms: u64,
}

/// A ready engine: `workers` threads should call `search_range` on it. GPU engines bind each
/// worker thread to one device, in `devices` order.
pub struct Built {
    pub kind: EngineKind,
    pub engine: Arc<dyn MinerEngine>,
    pub workers: usize,
    /// One entry per GPU device (empty for the CPU engine).
    pub devices: Vec<String>,
    /// Nonces per launch (GPU) or per cancellation check (CPU).
    pub batch: u64,
}

pub fn cpu_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

pub fn build_cpu(workers: usize) -> Built {
    Built { kind: EngineKind::Cpu, engine: Arc::new(FastCpuEngine::new(CPU_BATCH)), workers: workers.max(1), devices: vec![], batch: CPU_BATCH }
}

#[cfg(feature = "cuda")]
pub fn build_cuda(opts: &EngineOptions) -> anyhow::Result<Built> {
    use anyhow::anyhow;
    if let Some(devices) = &opts.devices {
        // The upstream engine opens every CUDA device it sees; the driver's own filter is the
        // device selection. It must be set before the driver initialises.
        let list = devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        std::env::set_var("CUDA_VISIBLE_DEVICES", &list);
        log::info!("CUDA devices limited to {list} (CUDA_VISIBLE_DEVICES)");
    }
    nvrtc::prepare();
    let batch = opts.gpu_batch.unwrap_or(DEFAULT_CUDA_BATCH);
    let engine = engine_cuda::CudaEngine::try_new(batch, opts.throttle_ms).map_err(|e| anyhow!("CUDA engine: {e}{}", nvrtc::hint()))?;
    let devices = engine.device_names();
    Ok(Built { kind: EngineKind::Cuda, workers: devices.len(), devices, engine: Arc::new(engine), batch: batch as u64 })
}

#[cfg(not(feature = "cuda"))]
pub fn build_cuda(_opts: &EngineOptions) -> anyhow::Result<Built> {
    anyhow::bail!("this z0-miner was built without the CUDA engine (rebuild with --features cuda)")
}

#[cfg(feature = "wgpu")]
pub fn build_wgpu(opts: &EngineOptions) -> anyhow::Result<Built> {
    let batch = opts.gpu_batch.unwrap_or(DEFAULT_WGPU_BATCH);
    let engine = engine_gpu::GpuEngine::try_new_with_devices(batch, opts.throttle_ms, opts.allow_integrated, opts.devices.clone())
        .map_err(|e| anyhow::anyhow!("wgpu engine: {e}"))?;
    let devices = engine.device_names();
    Ok(Built { kind: EngineKind::Wgpu, workers: devices.len(), devices, engine: Arc::new(engine), batch: batch as u64 })
}

#[cfg(not(feature = "wgpu"))]
pub fn build_wgpu(_opts: &EngineOptions) -> anyhow::Result<Built> {
    anyhow::bail!("this z0-miner was built without the wgpu engine (rebuild with --features wgpu)")
}

pub fn build(kind: EngineKind, opts: &EngineOptions) -> anyhow::Result<Built> {
    match kind {
        EngineKind::Cpu => Ok(build_cpu(opts.cpu_workers.unwrap_or_else(cpu_count))),
        EngineKind::Cuda => build_cuda(opts),
        EngineKind::Wgpu => build_wgpu(opts),
    }
}

/// `--engine auto`: CUDA if it starts, else wgpu, else the CPU. A GPU engine that is compiled
/// in but fails to start is reported and skipped.
pub fn build_auto(opts: &EngineOptions) -> Built {
    for kind in [EngineKind::Cuda, EngineKind::Wgpu] {
        if !kind.compiled() {
            continue;
        }
        match build(kind, opts) {
            Ok(b) => return b,
            Err(e) => log::warn!("auto: {} not usable: {e}", kind.as_str()),
        }
    }
    log::warn!("auto: no GPU engine usable, mining on the CPU");
    build(EngineKind::Cpu, opts).expect("the CPU engine always starts")
}

/// Free the calling thread's GPU buffers of an engine kind. Call it on a thread that used a
/// GPU engine before the thread ends or the engine is dropped: the upstream engines keep
/// per-thread device state, and wgpu can hang on exit when it is torn down late.
pub fn clear_thread_state(kind: EngineKind) {
    match kind {
        #[cfg(feature = "cuda")]
        EngineKind::Cuda => engine_cuda::CudaEngine::clear_worker_resources(),
        #[cfg(feature = "wgpu")]
        EngineKind::Wgpu => engine_gpu::GpuEngine::clear_worker_resources(),
        _ => {}
    }
}

/// One line of `z0-miner devices`.
#[derive(Clone, Debug, Serialize)]
pub struct DeviceInfo {
    pub engine: EngineKind,
    /// Index to pass to `--devices` with this engine.
    pub index: usize,
    pub name: String,
    /// wgpu backend (Vulkan, Dx12, Metal); "CUDA" for the CUDA engine; "" for the CPU.
    pub backend: String,
    pub kind: String,
    /// Used when no `--devices` is given.
    pub default: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DeviceReport {
    pub devices: Vec<DeviceInfo>,
    /// Engines that are missing from this build or failed to start, with the reason.
    pub unavailable: Vec<(EngineKind, String)>,
}

/// Enumerate what each engine can mine on. The CUDA entry starts the CUDA engine (the upstream
/// engine has no cheaper probe), so it also proves that the driver and NVRTC load.
pub fn list_devices() -> DeviceReport {
    let mut report = DeviceReport { devices: vec![], unavailable: vec![] };
    report.devices.push(DeviceInfo {
        engine: EngineKind::Cpu,
        index: 0,
        name: format!("{} logical cores", cpu_count()),
        backend: String::new(),
        kind: "Cpu".into(),
        default: true,
        detail: "--cpu-workers N".into(),
    });
    match build_cuda(&EngineOptions { gpu_batch: Some(1 << 16), ..Default::default() }) {
        Ok(b) => {
            for (index, name) in b.devices.iter().enumerate() {
                report.devices.push(DeviceInfo {
                    engine: EngineKind::Cuda,
                    index,
                    name: name.clone(),
                    backend: "CUDA".into(),
                    kind: "DiscreteGpu".into(),
                    default: true,
                    detail: String::new(),
                });
            }
        }
        Err(e) => report.unavailable.push((EngineKind::Cuda, e.to_string())),
    }
    #[cfg(feature = "wgpu")]
    {
        let adapters = engine_gpu::list_adapters();
        if adapters.is_empty() {
            report.unavailable.push((EngineKind::Wgpu, "no Vulkan, DX12 or Metal adapter found".into()));
        }
        for a in adapters {
            report.devices.push(DeviceInfo {
                engine: EngineKind::Wgpu,
                index: a.index,
                name: a.name,
                backend: a.backend,
                kind: a.device_type,
                default: a.default_selected,
                detail: format!("kernel {}; {}", a.kernel, a.driver),
            });
        }
    }
    #[cfg(not(feature = "wgpu"))]
    report.unavailable.push((EngineKind::Wgpu, "not in this build (--features wgpu)".into()));
    report
}

/// NVRTC (the CUDA kernel compiler) lookup help.
///
/// The upstream CUDA engine loads NVRTC by a fixed list of file names derived from CUDA 12.4
/// (`nvrtc.dll`, `nvrtc64_120_0.dll`, `libnvrtc.so`, `libnvrtc.so.12`, ...). A CUDA 13 toolkit on
/// Windows ships `nvrtc64_130_0.dll`, which is not on that list, and the engine then reports
/// that NVRTC is missing. On Windows we look for any installed `nvrtc64_*.dll` and make it
/// reachable under the neutral name `nvrtc.dll` in a per-user cache directory (hard link, or a
/// copy if linking fails), without touching the toolkit.
#[cfg(feature = "cuda")]
mod nvrtc {
    #[cfg(windows)]
    pub fn prepare() {
        if let Err(e) = prepare_windows() {
            log::debug!("NVRTC lookup: {e}");
        }
    }

    #[cfg(not(windows))]
    pub fn prepare() {}

    pub fn hint() -> &'static str {
        if cfg!(windows) {
            ". NVRTC comes with the NVIDIA CUDA Toolkit (12.x or 13.x): install it, or put nvrtc64_*.dll next to z0-miner.exe as nvrtc.dll"
        } else {
            ". NVRTC comes with the NVIDIA CUDA Toolkit: libnvrtc.so or libnvrtc.so.12 must be on LD_LIBRARY_PATH (for example /usr/local/cuda/lib64)"
        }
    }

    #[cfg(windows)]
    fn prepare_windows() -> anyhow::Result<()> {
        use std::path::PathBuf;
        let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(d) = exe.parent() {
                dirs.insert(0, d.to_path_buf());
            }
        }
        // Names the upstream engine can load by itself: nothing to do if one is reachable.
        let direct = ["nvrtc.dll", "nvrtc64.dll", "nvrtc64_12.dll", "nvrtc64_124.dll", "nvrtc64_124_0.dll", "nvrtc64_120_4.dll", "nvrtc64_120_0.dll"];
        if dirs.iter().any(|d| direct.iter().any(|n| d.join(n).is_file())) {
            return Ok(());
        }
        // Toolkit directories: CUDA_PATH, CUDA_PATH_V13_2, ... (bin and bin\x64), then PATH.
        let mut search: Vec<PathBuf> = Vec::new();
        for (k, v) in std::env::vars_os() {
            if k.to_string_lossy().to_ascii_uppercase().starts_with("CUDA_PATH") {
                let root = PathBuf::from(v);
                search.push(root.join("bin").join("x64"));
                search.push(root.join("bin"));
            }
        }
        search.extend(dirs.iter().cloned());
        let mut found: Option<PathBuf> = None;
        for d in &search {
            let Ok(rd) = std::fs::read_dir(d) else { continue };
            let mut names: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    let n = p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                    n.starts_with("nvrtc64_") && n.ends_with(".dll") && !n.contains("builtins") && !n.contains("alt")
                })
                .collect();
            names.sort();
            if let Some(p) = names.pop() {
                found = Some(p);
                break;
            }
        }
        let src = found.ok_or_else(|| anyhow::anyhow!("no nvrtc64_*.dll under CUDA_PATH* or PATH"))?;
        let cache = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join("z0-miner").join("nvrtc");
        std::fs::create_dir_all(&cache)?;
        let dst = cache.join("nvrtc.dll");
        let fresh = match (std::fs::metadata(&src), std::fs::metadata(&dst)) {
            (Ok(s), Ok(d)) => s.len() == d.len() && d.modified().ok() >= s.modified().ok(),
            _ => false,
        };
        if !fresh {
            let _ = std::fs::remove_file(&dst);
            if std::fs::hard_link(&src, &dst).is_err() {
                std::fs::copy(&src, &dst)?;
            }
        }
        // nvrtc.dll loads its builtins DLL by name: keep the toolkit directory on the path too.
        let mut path: Vec<PathBuf> = vec![cache.clone()];
        if let Some(d) = src.parent() {
            path.push(d.to_path_buf());
        }
        path.extend(std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default());
        std::env::set_var("PATH", std::env::join_paths(path)?);
        log::info!("NVRTC: using {} (as {})", src.display(), dst.display());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nonce_with_prefix;
    use engine_cpu::{EngineRange, EngineStatus};
    use pow_core::JobContext;
    use primitive_types::U512;
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicBool;

    const PRE_HASH: [u8; 32] = [0x5a; 32];

    fn prefix() -> [u8; 32] {
        let mut p = [0u8; 32];
        for (i, b) in p.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(0xc3);
        }
        p
    }

    /// Every nonce in `[start, end]` whose hash is below the target, found by repeated
    /// `search_range` calls. Engines may report any hit of a launch first (wgpu reports the
    /// first thread to win), so both sides of each hit are searched again.
    fn all_hits(engine: &dyn MinerEngine, ctx: &JobContext, start: U512, end: U512) -> BTreeSet<[u8; 64]> {
        let never = AtomicBool::new(false);
        let cancel = engine_cpu::AtomicBoolCancelCheck(&never);
        let mut out = BTreeSet::new();
        let mut todo = vec![(start, end)];
        while let Some((s, e)) = todo.pop() {
            if s > e {
                continue;
            }
            match engine.search_range(ctx, EngineRange { start: s, end: e }, &cancel) {
                EngineStatus::Found { candidate, .. } => {
                    assert!(candidate.nonce >= s && candidate.nonce <= e, "{}: hit outside the range", engine.name());
                    assert_eq!(candidate.work, candidate.nonce.to_big_endian());
                    assert_eq!(candidate.hash, pow_core::hash_from_nonce(ctx, candidate.nonce), "{}: wrong hash", engine.name());
                    assert!(candidate.hash < ctx.target, "{}: hit above the target", engine.name());
                    out.insert(candidate.work);
                    if candidate.nonce > s {
                        todo.push((s, candidate.nonce - U512::one()));
                    }
                    todo.push((candidate.nonce + U512::one(), e));
                }
                EngineStatus::Exhausted { .. } => {}
                other => panic!("{}: unexpected status {other:?}", engine.name()),
            }
        }
        out
    }

    /// The job every engine test uses: a z0 prefix, a low half that starts just below a carry
    /// out of the low 64 bits (CUDA varies only those per launch), 60k nonces, about 1 in 2000
    /// valid.
    fn job() -> (JobContext, U512, U512) {
        let ctx = JobContext::new(PRE_HASH, U512::from(2000u64));
        let mut low = [0x11u8; 32];
        low[24..].copy_from_slice(&(u64::MAX - 20_000).to_be_bytes());
        let start = nonce_with_prefix(&prefix(), &low);
        (ctx, start, start + U512::from(59_999u64))
    }

    fn cpu_reference() -> BTreeSet<[u8; 64]> {
        let (ctx, start, end) = job();
        // Independent of every engine: the plain reference hash, nonce by nonce.
        let mut set = BTreeSet::new();
        let mut n = start;
        while n <= end {
            if pow_core::hash_from_nonce(&ctx, n) < ctx.target {
                set.insert(n.to_big_endian());
            }
            n += U512::one();
        }
        set
    }

    #[test]
    fn known_vector() {
        // hash_squeeze_twice(pre_hash || nonce) for the job above at its first nonce; the value
        // is cross-checked against z0-qpow (z0 consensus) in tests/miner_vector.rs.
        let (ctx, start, _) = job();
        let hash = pow_core::hash_from_nonce(&ctx, start).to_big_endian();
        assert_eq!(hex::encode(hash), KNOWN_HASH);
        assert_eq!(start.to_big_endian()[..32], prefix());
    }

    pub(crate) const KNOWN_HASH: &str = "93586886166b5dbd346dceb7d46e9f306cc7a0a8115a3b3930b0738fddd44e41316a038cbec027ad4cceb9c9617caaea2a41595192cd8bfc5ab6d345f5aba011";

    #[test]
    fn cpu_engine_finds_exactly_the_valid_nonces_under_the_prefix() {
        let (ctx, start, end) = job();
        let reference = cpu_reference();
        assert!(reference.len() > 10, "test job should have a few dozen hits, got {}", reference.len());
        let got = all_hits(&FastCpuEngine::new(CPU_BATCH), &ctx, start, end);
        assert_eq!(got, reference);
        assert!(got.iter().all(|w| w[..32] == prefix()), "a hit left the z0 prefix");
    }

    /// GPU engines against the CPU reference on the same job and prefix. Without a usable
    /// device the test prints SKIPPED and passes; set Z0_REQUIRE_GPU=1 to make that a failure.
    fn gpu_matches_cpu(kind: EngineKind) {
        let opts = EngineOptions { gpu_batch: Some(16_384), ..Default::default() };
        let built = match build(kind, &opts) {
            Ok(b) => b,
            Err(e) => {
                assert!(std::env::var_os("Z0_REQUIRE_GPU").is_none(), "{} engine required but unavailable: {e}", kind.as_str());
                eprintln!("SKIPPED {}: {e}", kind.as_str());
                return;
            }
        };
        let (ctx, start, end) = job();
        let reference = cpu_reference();
        let got = all_hits(built.engine.as_ref(), &ctx, start, end);
        clear_thread_state(kind);
        assert!(got.iter().all(|w| w[..32] == prefix()), "a hit left the z0 prefix");
        if kind == EngineKind::Cuda {
            // The CUDA kernel's documented contract: about 3e-7 of valid nonces can be missed,
            // nothing invalid is ever returned (every hit is re-hashed on the CPU).
            assert!(got.is_subset(&reference));
            assert!(reference.len() - got.len() <= 1, "CUDA missed {} of {} hits", reference.len() - got.len(), reference.len());
        } else {
            assert_eq!(got, reference, "{} and the CPU disagree on the valid nonces", kind.as_str());
        }
        eprintln!("RAN {} on {:?}: {} valid nonces, identical to the CPU reference", kind.as_str(), built.devices, got.len());
    }

    #[test]
    fn wgpu_engine_matches_cpu_under_the_prefix() {
        gpu_matches_cpu(EngineKind::Wgpu);
    }

    #[test]
    fn cuda_engine_matches_cpu_under_the_prefix() {
        gpu_matches_cpu(EngineKind::Cuda);
    }

    #[test]
    fn engine_choice_parses() {
        assert_eq!("auto".parse::<EngineChoice>(), Ok(EngineChoice::Auto));
        assert_eq!("CUDA".parse::<EngineChoice>(), Ok(EngineChoice::Only(EngineKind::Cuda)));
        assert_eq!("wgpu".parse::<EngineChoice>(), Ok(EngineChoice::Only(EngineKind::Wgpu)));
        assert_eq!("cpu".parse::<EngineChoice>(), Ok(EngineChoice::Only(EngineKind::Cpu)));
        assert!("opencl".parse::<EngineChoice>().is_err());
    }
}
