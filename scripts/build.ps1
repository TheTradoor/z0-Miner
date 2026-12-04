# Build the z0-miner release archive for Windows (MSVC) into dist\.
#
#   scripts\build.ps1            CPU + wgpu + CUDA   z0-miner-<version>-windows-x86_64-cuda.zip
#   scripts\build.ps1 -NoCuda    CPU + wgpu          z0-miner-<version>-windows-x86_64.zip
#   scripts\build.ps1 -Jobs 6 -TargetDir D:\z0-target
#
# CUDA is loaded at run time, so no CUDA toolkit is needed to build. Needs Rust
# (x86_64-pc-windows-msvc) with the MSVC build tools.
# CUDA archives carry NVIDIA NVRTC from -CudaDir (default CUDA_PATH), with NVIDIA's EULA.
param([switch]$NoCuda, [int]$Jobs = 0, [string]$TargetDir = "", [string]$CudaDir = $env:CUDA_PATH)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$features = if ($NoCuda) { "wgpu" } else { "wgpu,cuda" }
$suffix = if ($NoCuda) { "" } else { "-cuda" }

$env:CARGO_INCREMENTAL = "0"
$cargoArgs = @("build", "--release", "--locked", "--manifest-path", (Join-Path $root "Cargo.toml"),
    "--no-default-features", "--features", $features)
if ($Jobs -gt 0) { $cargoArgs += @("-j", "$Jobs") }
if ($TargetDir) { $cargoArgs += @("--target-dir", $TargetDir) } else { $TargetDir = Join-Path $root "target" }
cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

$version = (Select-String -Path (Join-Path $root "Cargo.toml") -Pattern "^version = `"(.*)`"" | Select-Object -First 1).Matches[0].Groups[1].Value
$name = "z0-miner-$version-windows-x86_64$suffix"
$dist = Join-Path $root "dist"
$out = Join-Path $dist $name
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $out | Out-Null
Copy-Item (Join-Path $TargetDir "release\z0-miner.exe") $out
Copy-Item (Join-Path $root "README.md") (Join-Path $out "README.md")
Copy-Item (Join-Path $root "LICENSE") (Join-Path $out "LICENSE")
Copy-Item (Join-Path $root "NOTICE") (Join-Path $out "NOTICE")
Copy-Item (Join-Path $root "start\mine.bat") $out
if (-not $NoCuda) {
    if (-not $CudaDir) { throw "set -CudaDir or CUDA_PATH for the NVRTC files" }
    Copy-Item (Join-Path $CudaDir "bin\x64\nvrtc64_*.dll") $out
    Copy-Item (Join-Path $CudaDir "bin\x64\nvrtc-builtins64_*.dll") $out
    Copy-Item (Join-Path $CudaDir "EULA.txt") (Join-Path $out "NVIDIA-EULA.txt")
}
$zip = Join-Path $dist "$name.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path $out -DestinationPath $zip
$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
Set-Content -Path "$zip.sha256" -Value "$hash  $name.zip"
Write-Host "built $zip (features: $features)"
& (Join-Path $out "z0-miner.exe") --version
