#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD:$HOME/phone-layer-lock-v3/lib:${LD_LIBRARY_PATH:-}"
export ADSP_LIBRARY_PATH="$PWD"
export GGML_HEXAGON_NDEV=1 GGML_HEXAGON_NHVX=6 GGML_HEXAGON_HOSTBUF=1
export GGML_HEXAGON_PROFILE=0 GGML_HEXAGON_VERBOSE=0
unset GGML_HEXAGON_FFN_DOWN_KSPLIT GGML_RPC_PHONE_GRAPH_PREP_TRACE GGML_RPC_PHONE_CHUNK_TIMELINE
model=${1:-}
if [[ -z "$model" ]]; then
    shopt -s nullglob nocaseglob
    models=("$HOME"/models/*qwen*32b*q4_k_m*.gguf)
    if (( ${#models[@]} != 1 )); then
        echo 'Specify one single-file model: bash run-htp.sh "$HOME/models/your-model.gguf"' >&2
        exit 1
    fi
    model=${models[0]}
fi
test -r "$model" || { echo "Cannot read $model" >&2; exit 1; }
echo "Using $model"
chmod +x ./htp-ffn-split-bench
out="$HOME/ffn-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "$out"
echo "Results: $out"
./htp-ffn-split-bench "$model" "$out/smoke.csv" 0 192 20,25,100 2 5 2>&1 | tee "$out/smoke.log"
test "$(wc -l < "$out/smoke.csv")" -eq 13
if [[ ${2:-full} == smoke ]]; then exit 0; fi
./htp-ffn-split-bench "$model" "$out/npu-profile.csv" 0,1 128,192,256,512,1024 5,10,15,20,25,30,40,50 2 5 2>&1 | tee "$out/profile.log"
test "$(wc -l < "$out/npu-profile.csv")" -eq 321
echo "PASS: $out/npu-profile.csv"
