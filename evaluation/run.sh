#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/slime-image/env.sh
port=31864
for name in "$@"; do
    model="/root/autodl-tmp/models/$name"
    gpu_log="$name.gpu.csv"
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 1 > "$gpu_log" &
    gpu_pid=$!
    python -m sglang.launch_server --model-path "$model" --host 127.0.0.1 --port "$port" \
        --dtype bfloat16 --context-length 16384 --max-running-requests 64 \
        --mem-fraction-static 0.86 --attention-backend flashinfer --disable-cuda-graph \
        > "$name.server.log" 2>&1 &
    server_pid=$!
    trap 'kill "$server_pid" "$gpu_pid" 2>/dev/null || true' EXIT
    ready=0
    for ((i=0;i<300;i++)); do
        kill -0 "$server_pid" || break
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 2
    done
    if (( ! ready )); then
        tail -50 "$name.server.log"
        exit 1
    fi
    python evaluate.py "$model" "$port"
    kill "$server_pid" "$gpu_pid" 2>/dev/null || true
    wait "$server_pid" "$gpu_pid" 2>/dev/null || true
    trap - EXIT
done
