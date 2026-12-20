#!/usr/bin/env bash
# Phase 2 live gate (L2-P3): trap-guarded llama-server + cat-ai-probes vram slot2_contention.
# Usage: tools/live_gate.sh [OUT_DIR]   (default: data/phase2_live_gate, gitignored)
# Refuses to run if llama-server is already running or desktop VRAM is >= 3000 MiB.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(realpath -m "${1:-$REPO/data/phase2_live_gate}")"
mkdir -p "$OUT"
cd "$REPO"

SERVER_PID=""
SAMPLER_PID=""

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }

teardown() {
  local rc=$?
  set +e
  if [[ -n "$SAMPLER_PID" ]]; then kill "$SAMPLER_PID" 2>/dev/null; wait "$SAMPLER_PID" 2>/dev/null; fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID"
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -0 "$SERVER_PID" 2>/dev/null && kill -KILL "$SERVER_PID"
    wait "$SERVER_PID" 2>/dev/null
  fi
  sleep 3
  echo "vram_after_teardown_mib=$(vram_used)" | tee -a "$OUT/meta.txt"
  echo "llama_server_left=$(pgrep -c -x llama-server || true)" | tee -a "$OUT/meta.txt"
  echo "exit_code=$rc" | tee -a "$OUT/meta.txt"
}
trap teardown EXIT INT TERM

# Preconditions
if pgrep -x llama-server >/dev/null; then echo "llama-server already running; aborting"; exit 2; fi
BASE=$(vram_used)
if (( BASE >= 3000 )); then echo "desktop VRAM ${BASE} MiB >= 3000 MiB; aborting"; exit 3; fi

# Exact argv from config/models.yaml (ServerLaunchConfig.build_command)
mapfile -t ARGV < <(.venv/bin/python - <<'EOF'
from pathlib import Path
from cat_ai.config import load_config
cfg = load_config(Path("config"))
srv = cfg.models.current_profile.server
for a in srv.build_command("./models/Qwen3-30B-A3B-Q4_K_M.gguf",
                           alias=cfg.models.current_profile.roles["executive"].model):
    print(a)
EOF
)

{
  echo "date=$(date -Is)"
  echo "commit=$(git rev-parse HEAD)"
  echo "branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "dirty=$(git status --porcelain | wc -l)"
  echo "gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
  echo "llama_server=$(llama-server --version 2>&1 | grep -m1 version)"
  echo "model_sha256_head=$(head -c 16777216 models/Qwen3-30B-A3B-Q4_K_M.gguf | sha256sum | cut -c1-16) (first 16 MiB)"
  echo "model_bytes=$(stat -c %s models/Qwen3-30B-A3B-Q4_K_M.gguf)"
  echo "python=$(.venv/bin/python --version)"
  echo "argv=${ARGV[*]}"
  echo "vram_baseline_mib=$BASE"
} | tee "$OUT/meta.txt"

# Independent 1 Hz VRAM sampler
( while true; do echo "$(date +%s) $(vram_used)"; sleep 1; done ) > "$OUT/vram_samples.txt" &
SAMPLER_PID=$!

"${ARGV[@]}" > "$OUT/llama_server.log" 2>&1 &
SERVER_PID=$!

# Wait for health (model load), up to 300 s
for i in $(seq 1 300); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "llama-server exited during load"; tail -20 "$OUT/llama_server.log"; exit 4; fi
  if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then echo "healthy after ${i}s"; break; fi
  sleep 1
  [[ $i == 300 ]] && { echo "health timeout"; exit 5; }
done
echo "vram_loaded_mib=$(vram_used)" | tee -a "$OUT/meta.txt"

.venv/bin/cat-ai-probes --probe vram slot2_contention --json-out "$OUT/c14_probes.json" 2>&1 | tee "$OUT/probe_stdout.txt"
echo "vram_peak_sampler_mib=$(awk '{print $2}' "$OUT/vram_samples.txt" | sort -n | tail -1)" | tee -a "$OUT/meta.txt"
