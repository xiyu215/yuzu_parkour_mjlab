#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-Click Viser Replay Script for Unitree Go2 Extreme Parkour (opt_v4)
#
# Usage:
#   /home/wpx/play_v4.sh                    # Auto-pick latest opt_v4 checkpoint, smart num_envs
#   /home/wpx/play_v4.sh -c <path/model.pt> # Replay a specific checkpoint
#   /home/wpx/play_v4.sh -n 8               # Override num_envs (auto: 4 if training, 8 if idle)
#   /home/wpx/play_v4.sh -p 8080            # Override Viser port (default: 8080)
#   /home/wpx/play_v4.sh --fg               # Run in foreground
#   /home/wpx/play_v4.sh --logs             # Tail container logs
#   /home/wpx/play_v4.sh --status           # Show replay & GPU status
#   /home/wpx/play_v4.sh --stop             # Stop running replay container
# ==============================================================================

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
CACHE_DIR="/home/wpx/docker/mjlab/cache"
IMAGE="yuzu-parkour-mjlab:go2"
CONTAINER_NAME="parkour-play"
TRAIN_CONTAINER="parkour-train"
TASK="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0"
LOG_ROOT="${REPO_DIR}/logs/rsl_rl/unitree_go2_parkour_mjlab"

CKPT=""
NUM_ENVS=""
PORT="8080"
FOREGROUND=0
ACTION="start"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--checkpoint) CKPT="$2"; shift 2 ;;
    -n|--num-envs)   NUM_ENVS="$2"; shift 2 ;;
    -p|--port)       PORT="$2"; shift 2 ;;
    -t|--task)       TASK="$2"; shift 2 ;;
    --fg)            FOREGROUND=1; shift ;;
    --logs)          ACTION="logs"; shift ;;
    --status)        ACTION="status"; shift ;;
    --stop)          ACTION="stop"; shift ;;
    -h|--help)
      sed -n '4,16p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

case "$ACTION" in
  logs)
    docker logs -f --tail 100 "${CONTAINER_NAME}"
    exit 0
    ;;
  status)
    echo "=== Containers ==="
    docker ps -a --filter "name=parkour" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    echo "=== GPU ==="
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
    exit 0
    ;;
  stop)
    if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
      docker rm -f "${CONTAINER_NAME}"
      echo "[OK] Stopped ${CONTAINER_NAME}."
    else
      echo "[INFO] ${CONTAINER_NAME} is not running."
    fi
    exit 0
    ;;
esac

# Auto-detect latest opt_v4 checkpoint (fallback to any latest checkpoint)
if [[ -z "${CKPT}" ]]; then
  CKPT=$(python3 - "${LOG_ROOT}" << 'PYEOF'
import glob, os, re, sys
root = sys.argv[1]
def pick(pattern):
    files = glob.glob(os.path.join(root, pattern, "model_*.pt"))
    if not files:
        return ""
    def key(p):
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
        return (os.path.getmtime(p), int(m.group(1)) if m else -1)
    return max(files, key=key)
print(pick("*opt_v4*") or pick("*"))
PYEOF
)
fi

if [[ "${CKPT}" == "/workspace/yuzu_parkour_mjlab/"* ]]; then
  CKPT="${REPO_DIR}/${CKPT#/workspace/yuzu_parkour_mjlab/}"
fi
if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  echo "[ERROR] Checkpoint not found: ${CKPT:-<none>}" >&2
  exit 1
fi

# Convert host checkpoint path to container path
if [[ "${CKPT}" == "${REPO_DIR}/"* ]]; then
  CONTAINER_CKPT="/workspace/yuzu_parkour_mjlab/${CKPT#${REPO_DIR}/}"
elif [[ "${CKPT}" == "/workspace/yuzu_parkour_mjlab/"* ]]; then
  CONTAINER_CKPT="${CKPT}"
else
  echo "[ERROR] Checkpoint must be inside ${REPO_DIR}: ${CKPT}" >&2
  exit 1
fi

# Auto-select safe num_envs based on whether training container is occupying GPU
TRAIN_RUNNING=0
if docker ps --format '{{.Names}}' | grep -qx "${TRAIN_CONTAINER}"; then
  TRAIN_RUNNING=1
fi

if [[ -z "${NUM_ENVS}" ]]; then
  if [[ "${TRAIN_RUNNING}" -eq 1 ]]; then
    NUM_ENVS=4
    echo "[INFO] Training container (${TRAIN_CONTAINER}) is active -> auto-setting --num_envs 4 (VRAM safe)."
  else
    NUM_ENVS=8
    echo "[INFO] GPU is idle -> auto-setting --num_envs 8."
  fi
fi

# Replace any existing replay container cleanly
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "[INFO] Stopping existing ${CONTAINER_NAME}..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

echo "=========================================="
echo "  Viser Replay (${CONTAINER_NAME})"
echo "  Checkpoint : ${CKPT}"
echo "  Num Envs   : ${NUM_ENVS}"
echo "  Port       : 127.0.0.1:${PORT}"
echo "=========================================="

DOCKER_ARGS=(
  run --rm --gpus all
  --name "${CONTAINER_NAME}"
  -p "127.0.0.1:${PORT}:8080"
  -v "${CACHE_DIR}:/root/.cache"
  -v "${REPO_DIR}:/workspace/yuzu_parkour_mjlab"
  -w /workspace/yuzu_parkour_mjlab
)

CMD=(
  /app/.venv/bin/python scripts/rsl_rl/play.py
  --task "${TASK}"
  --checkpoint "${CONTAINER_CKPT}"
  --num_envs "${NUM_ENVS}"
  --viewer viser
)

if [[ "${FOREGROUND}" -eq 1 ]]; then
  exec docker "${DOCKER_ARGS[@]}" "${IMAGE}" "${CMD[@]}"
fi

docker "${DOCKER_ARGS[@]}" -d "${IMAGE}" "${CMD[@]}" >/dev/null

echo "[INFO] Waiting for Viser server to start..."
for i in $(seq 1 40); do
  if docker logs "${CONTAINER_NAME}" 2>&1 | grep -qi "viser (listening"; then
    echo ""
    echo "[OK] Viser is READY!"
    echo "  1) On your local PC, ensure SSH tunnel is open:"
    echo "     ssh -N -L ${PORT}:127.0.0.1:${PORT} liunx"
    echo "  2) Open in browser: http://localhost:${PORT}"
    echo "  3) Free camera: Scene -> Camera -> uncheck 'Track camera'"
    echo "  4) Stop replay: /home/wpx/play_v4.sh --stop"
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "[ERROR] ${CONTAINER_NAME} exited unexpectedly!" >&2
    exit 1
  fi
  sleep 2
done

echo "[WARN] Viser did not print ready banner within 80s; check logs with: /home/wpx/play_v4.sh --logs"
