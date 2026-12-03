#!/usr/bin/env bash
# Build the z0-miner release archive for Linux into dist/.
#
#   scripts/build.sh             CPU + wgpu + CUDA   z0-miner-<version>-linux-<arch>-cuda.tar.gz
#   scripts/build.sh --no-cuda   CPU + wgpu          z0-miner-<version>-linux-<arch>.tar.gz
#
# CUDA is loaded at run time, so no CUDA toolkit is needed to build.
# Set HEAVY to a wrapper command (for example a memory-capped scope) to run cargo under it.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
features="wgpu,cuda"
suffix="-cuda"
if [ "${1:-}" = "--no-cuda" ]; then
    features="wgpu"
    suffix=""
fi

export CARGO_INCREMENTAL=0
${HEAVY:-} cargo build --release --locked --manifest-path "$root/Cargo.toml" \
    --no-default-features --features "$features"

version="$(sed -n "s/^version = \"\(.*\)\"/\1/p" "$root/Cargo.toml" | head -1)"
name="z0-miner-$version-linux-$(uname -m)$suffix"
out="$root/dist/$name"
rm -rf "$out" && mkdir -p "$out"
cp "${CARGO_TARGET_DIR:-$root/target}/release/z0-miner" "$out/"
cp "$root/README.md" "$out/README.md"
cp "$root/LICENSE" "$out/LICENSE"
cp "$root/NOTICE" "$out/NOTICE"
tar -C "$root/dist" -czf "$root/dist/$name.tar.gz" "$name"
(cd "$root/dist" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "built $root/dist/$name.tar.gz (features: $features)"
"$out/z0-miner" --version
