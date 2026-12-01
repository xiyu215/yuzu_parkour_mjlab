#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-Click Student Distillation / Resume Script for Go2 Extreme Parkour (mjlab)
# ==============================================================================

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
CACHE_DIR="/home/wpx/docker/mjlab/cache"
IMAGE="yuzu-parkour-mjlab:go2"
CONTAINER_NAME="parkour-train"
TASK="Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0"
STUDENT_EXP_ROOT="${REPO_DIR}/logs/rsl_rl/unitree_go2_parkour_student_mjlab"
DEFAULT_TEACHER_CKPT="logs/rsl_rl/unitree_go2_parkour_mjlab/2026-12-01_05-46-46_opt_v4_resume/model_8000.pt"

ADD_ITERS="5000"
NUM_ENVS="192"
RUN_NAME=""
DETACH=1
CUSTOM_CKPT=""
FORCE_FRESH=0
SEED="1"

usage() {
  cat << 'EOF'
用法: ./train_student.sh [训练/追加轮数] [选项]

智能识别首训或续训：
  - 若 logs/rsl_rl/unitree_go2_parkour_student_mjlab/ 下已有 Student 权重：默认自动从最新权重续训。
  - 若尚无 Student 权重（或传入 --fresh）：从 8000 轮 v4 Teacher 权重从头蒸馏。

选项:
  [数字]                    训练或追加轮数 (默认: 5000)
  -n, --num-envs <整数>     并行环境数 (默认: 192)
  -c, --checkpoint <路径>   手动指定权重路径 (Teacher 或 Student .pt，支持相对/绝对路径)
  --fresh                   忽略已有 Student 权重，强制从默认 Teacher (model_8000.pt) 从头蒸馏
  -r, --run-name <名称>     日志目录后缀 (默认: 首训 student_v1 / 续训 student_v1_resume)
  -s, --seed <整数>         随机种子 (默认: 1)
  --fg, --foreground        前台运行 (默认后台运行，断开 SSH 不中断)
  --logs                    实时查看当前训练日志 (Ctrl+C 仅退出查看，不停止训练)
  --status                  查看训练容器状态与 GPU 占用
  --stop                    停止正在运行的 parkour-train 容器
  -h, --help                显示此帮助

示例:
  ./train_student.sh 100                  # 后台训练 100 轮（首训用 Teacher 8000，之后自动续训）
  ./train_student.sh 5000                 # 后台自动从最新 Student 权重续训 5000 轮
  ./train_student.sh 500 --fg             # 前台跑 500 轮
  ./train_student.sh --fresh 1000         # 忽略旧 Student 权重，从 Teacher 8000 重新蒸馏 1000 轮
  ./train_student.sh --logs               # 实时看日志
  ./train_student.sh --status             # 看容器和显存状态
  ./train_student.sh --stop               # 停止训练
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --logs)
      exec docker logs -f --tail 80 "${CONTAINER_NAME}"
      ;;
    --status)
      echo "=== 训练容器状态 ==="
      docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.ID}}\t{{.Names}}\t{{.Status}}"
      echo "=== GPU 状态 ==="
      nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
      exit 0
      ;;
    --stop)
      docker rm -f "${CONTAINER_NAME}" 2>/dev/null && echo "[INFO] 已停止 ${CONTAINER_NAME}" || echo "[INFO] ${CONTAINER_NAME} 未在运行"
      exit 0
      ;;
    --fg|--foreground)
      DETACH=0
      shift
      ;;
    --fresh)
      FORCE_FRESH=1
      shift
      ;;
    -n|--num-envs)
      NUM_ENVS="${2:-}"
      shift 2
      ;;
    -c|--checkpoint)
      CUSTOM_CKPT="${2:-}"
      shift 2
      ;;
    -r|--run-name)
      RUN_NAME="${2:-}"
      shift 2
      ;;
    -s|--seed)
      SEED="${2:-}"
      shift 2
      ;;
    *)
      if [[ "$1" =~ ^[0-9]+$ ]]; then
        ADD_ITERS="$1"
        shift
      else
        echo "未知参数: $1" >&2
        usage
        exit 1
      fi
      ;;
  esac
done

normalize_ckpt() {
  local p="$1"
  if [[ "$p" == "/workspace/yuzu_parkour_mjlab/"* ]]; then
    echo "${p#/workspace/yuzu_parkour_mjlab/}"
  elif [[ "$p" == "${REPO_DIR}/"* ]]; then
    echo "${p#${REPO_DIR}/}"
  else
    echo "$p"
  fi
}

IS_RESUME=0
CKPT=""

if [[ -n "${CUSTOM_CKPT}" ]]; then
  CKPT="$(normalize_ckpt "${CUSTOM_CKPT}")"
  if [[ "${CKPT}" == *"student"* ]]; then
    IS_RESUME=1
  fi
elif [[ "${FORCE_FRESH}" -eq 0 && -d "${STUDENT_EXP_ROOT}" ]]; then
  LATEST_STUDENT=$(python3 - "${STUDENT_EXP_ROOT}" << 'PYEOF'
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
  if [[ -n "${LATEST_STUDENT}" ]]; then
    CKPT="$(normalize_ckpt "${LATEST_STUDENT}")"
    IS_RESUME=1
  fi
fi

if [[ -z "${CKPT}" ]]; then
  CKPT="${DEFAULT_TEACHER_CKPT}"
  IS_RESUME=0
fi

if [[ ! -f "${REPO_DIR}/${CKPT}" ]]; then
  echo "错误: 找不到权重文件 ${REPO_DIR}/${CKPT}" >&2
  exit 1
fi

if [[ -z "${RUN_NAME}" ]]; then
  if [[ "${IS_RESUME}" -eq 1 ]]; then
    RUN_NAME="student_v1_resume"
  else
    RUN_NAME="student_v1"
  fi
fi

if docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; then
  echo "错误: 容器 ${CONTAINER_NAME} 正在运行中，如需重启请先执行 ./train_student.sh --stop" >&2
  exit 1
fi
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

DOCKER_MODE=()
if [[ "${DETACH}" -eq 1 ]]; then
  DOCKER_MODE=(-d)
else
  if [[ -t 0 && -t 1 ]]; then
    DOCKER_MODE=(-it)
  else
    DOCKER_MODE=(-i)
  fi
fi

EXTRA_FLAGS=()
if [[ "${IS_RESUME}" -eq 1 ]]; then
  EXTRA_FLAGS+=(--resume)
  echo "[INFO] 模式: Student 续训"
else
  echo "[INFO] 模式: 从 Teacher 权重首次蒸馏"
fi
echo "[INFO] 加载权重: ${CKPT}"
echo "[INFO] 轮数: ${ADD_ITERS} | num_envs=${NUM_ENVS} | run_name=${RUN_NAME} | seed=${SEED}"

docker run --rm "${DOCKER_MODE[@]}" --name "${CONTAINER_NAME}" --gpus all --ipc=host \
  -v "${CACHE_DIR}:/root/.cache" \
  -v "${REPO_DIR}:/workspace/yuzu_parkour_mjlab" \
  -w /workspace/yuzu_parkour_mjlab \
  "${IMAGE}" \
  /app/.venv/bin/python scripts/rsl_rl/train.py \
  --task "${TASK}" \
  "${EXTRA_FLAGS[@]}" \
  --checkpoint "${CKPT}" \
  --num_envs "${NUM_ENVS}" \
  --max_iterations "${ADD_ITERS}" \
  --seed "${SEED}" \
  --run_name "${RUN_NAME}"

if [[ "${DETACH}" -eq 1 ]]; then
  echo "[INFO] 已在后台启动容器 ${CONTAINER_NAME}"
  echo "  查看日志: ./train_student.sh --logs"
  echo "  查看状态: ./train_student.sh --status"
  echo "  停止训练: ./train_student.sh --stop"
fi
