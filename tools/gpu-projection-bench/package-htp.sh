#!/usr/bin/env bash
# Run from the repo root in the already configured Android cross-build environment.
set -euo pipefail
build=${1:-build-phone-npu}
test -f "$build/CMakeCache.txt" || { echo "Missing Android CMake cache in $build" >&2; exit 1; }
cmake -S . -B "$build" -DGGML_HEXAGON=ON
cmake --build "$build" --target htp-ffn-split-bench ggml-hexagon htp-v79 -j 8
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$build/bin/htp-ffn-split-bench" "$tmp/"
cp "$build/ggml/src/ggml-hexagon/libggml-htp-v79.so" "$tmp/"
for lib in "$build"/bin/libggml*.so "$build"/bin/libc++_shared.so; do
    if [ -f "$lib" ]; then cp -L "$lib" "$tmp/"; fi
done
tr -d '\r' < tools/gpu-projection-bench/run-htp.sh > "$tmp/run-htp.sh"
tar -czf "$build/ffn-htp.tar.gz" -C "$tmp" .
echo "Ready: $build/ffn-htp.tar.gz"
