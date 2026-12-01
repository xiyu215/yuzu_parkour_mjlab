#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-Click Viser Replay & Evaluation Script for Go2 Student Extreme Parkour
#
# Usage:
#   ./play_student.sh                    # Auto-pick latest Student checkpoint, Viser replay
#   ./play_student.sh -c <path/model.pt> # Replay a specific Student checkpoint
#   ./play_student.sh -n 8               # Override num_envs (auto: 4 if training, 8 if idle)
#   ./play_student.sh -p 8080            # Override Viser port (default: 8080)
#   ./play_student.sh --eval             # Quantitative 4-terrain evaluation (default num_envs=64)
#   ./play_student.sh --export           # Also export deploy JIT policies (policy.pt & depth_latest.pt)
#   ./play_student.sh --fg               # Run Viser in foreground
#   ./play_student.sh --logs             # Tail container logs
#   ./play_student.sh --status           # Show replay & GPU status
#   ./play_student.sh --stop             # Stop running replay container
# ==============================================================================

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
CACHE_DIR="/home/wpx/docker/mjlab/cache"
IMAGE="yuzu-parkour-mjlab:go2"
CONTAINER_NAME="parkour-play"
TRAIN_CONTAINER="parkour-train"
TASK="Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0"
LOG_ROOT="${REPO_DIR}/logs/rsl_rl/unitree_go2_parkour_student_mjlab"

CKPT=""
NUM_ENVS=""
PORT="8080"
FOREGROUND=0
EVAL_MODE=0
EXPORT_JIT=0
ACTION="start"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--checkpoint) CKPT="$2"; shift 2 ;;
    -n|--num-envs)   NUM_ENVS="$2"; shift 2 ;;
    -p|--port)       PORT="$2"; shift 2 ;;
    -t|--task)       TASK="$2"; shift 2 ;;
    --eval|--evaluate) EVAL_MODE=1; shift ;;
    --export)        EXPORT_JIT=1; shift ;;
    --fg)            FOREGROUND=1; shift ;;
    --logs)          ACTION="logs"; shift ;;
    --status)        ACTION="status"; shift ;;
    --stop)          ACTION="stop"; shift ;;
    -h|--help)
      sed -n '4,18p' "$0"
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

# Auto-detect latest Student checkpoint
if [[ -z "${CKPT}" ]]; then
  CKPT=$(python3 - "${LOG_ROOT}" << 'PYEOF'
import glob, os, re, sys
root = sys.argv[1]
files = glob.glob(os.path.join(root, "*", "model_*.pt"))
if not files:
    sys.exit(0)
def key(p):
    m = re.search(r"model_(\d+)\.pt$", os.path.basename(p))
    return (os.path.getmtime(p), int(m.group(1)) if m else -1)
print(max(files, key=key))
PYEOF
)
fi

if [[ "${CKPT}" == "/workspace/yuzu_parkour_mjlab/"* ]]; then
  CKPT="${REPO_DIR}/${CKPT#/workspace/yuzu_parkour_mjlab/}"
elif [[ -n "${CKPT}" && "${CKPT}" != /* ]]; then
  CKPT="${REPO_DIR}/${CKPT}"
fi

if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  echo "[ERROR] Student checkpoint not found: ${CKPT:-<none under ${LOG_ROOT}>}" >&2
  exit 1
fi

if [[ "${CKPT}" == "${REPO_DIR}/"* ]]; then
  CONTAINER_CKPT="/workspace/yuzu_parkour_mjlab/${CKPT#${REPO_DIR}/}"
else
  echo "[ERROR] Checkpoint must be inside ${REPO_DIR}: ${CKPT}" >&2
  exit 1
fi

TRAIN_RUNNING=0
if docker ps --format '{{.Names}}' | grep -qx "${TRAIN_CONTAINER}"; then
  TRAIN_RUNNING=1
fi

EXTRA_CMD=()
if [[ "${EXPORT_JIT}" -eq 1 ]]; then
  EXTRA_CMD+=(--export)
fi

if [[ "${EVAL_MODE}" -eq 1 ]]; then
  if [[ -z "${NUM_ENVS}" ]]; then
    NUM_ENVS=64
  fi
  echo "=========================================="
  echo "  Student Quantitative Eval"
  echo "  Checkpoint : ${CKPT}"
  echo "  Num Envs   : ${NUM_ENVS}"
  echo "=========================================="
  exec docker run --rm --gpus all --ipc=host \
    --name "parkour-student-eval" \
    -v "${CACHE_DIR}:/root/.cache" \
    -v "${REPO_DIR}:/workspace/yuzu_parkour_mjlab" \
    -w /workspace/yuzu_parkour_mjlab \
    "${IMAGE}" \
    /app/.venv/bin/python scripts/rsl_rl/play.py \
    --task "${TASK}" \
    --checkpoint "${CONTAINER_CKPT}" \
    --num_envs "${NUM_ENVS}" \
    --evaluate \
    "${EXTRA_CMD[@]}"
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

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "[INFO] Stopping existing ${CONTAINER_NAME}..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

echo "=========================================="
echo "  Student Viser Replay (${CONTAINER_NAME})"
echo "  Checkpoint : ${CKPT}"
echo "  Num Envs   : ${NUM_ENVS}"
echo "  Port       : 127.0.0.1:${PORT}"
echo "=========================================="

DOCKER_ARGS=(
  run --rm --gpus all --ipc=host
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
  "${EXTRA_CMD[@]}"
)

if [[ "${FOREGROUND}" -eq 1 ]]; then
  exec docker "${DOCKER_ARGS[@]}" "${IMAGE}" "${CMD[@]}"
fi

docker "${DOCKER_ARGS[@]}" -d "${IMAGE}" "${CMD[@]}" >/dev/null

echo "[INFO] Waiting for Viser server to start..."
for i in $(seq 1 40); do
  if docker logs "${CONTAINER_NAME}" 2>&1 | grep -qi "viser (listening"; then
    echo ""
    echo "[OK] Student Viser is READY!"
    echo "  1) On your local PC, ensure SSH tunnel is open:"
    echo "     ssh -N -L ${PORT}:127.0.0.1:${PORT} liunx"
    echo "  2) Open in browser: http://localhost:${PORT}"
    echo "  3) Free camera: Scene -> Camera -> uncheck 'Track camera'"
    echo "  4) Stop replay: ./play_student.sh --stop"
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "[ERROR] ${CONTAINER_NAME} exited unexpectedly!" >&2
    exit 1
  fi
  sleep 2
done

echo "[WARN] Viser did not print ready banner within 80s; check logs with: ./play_student.sh --logs"
