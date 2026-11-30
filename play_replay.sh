#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
CACHE_DIR="/home/wpx/docker/mjlab/cache"
IMAGE="yuzu-parkour-mjlab:go2"
CONTAINER_NAME="parkour-play"
DEFAULT_EXP_DIR="logs/rsl_rl/unitree_go2_parkour_mjlab"

TASK="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0"
CHECKPOINT=""
NUM_ENVS="16"
PORT="8080"
EVAL_MODE=0
SEED=""
EXTRA_ARGS=()

usage() {
  cat << 'EOF'
用法: ./play_replay.sh [选项]

一键启动 Go2 Parkour 3D 回放 (Viser) 或定量评测。
不传参数时，默认加载最新训练目录中轮次最高的 checkpoint，开 16 个环境并在 8080 端口启动 Viser。

选项:
  -c, --checkpoint <路径|轮次号>  指定权重文件；也可以直接填数字 (如 -c 21500)，
                                  会自动在最新训练目录中找 model_21500.pt
  -n, --num-envs <数量>           并行环境数量 (默认: 16；边训练边看建议 4~16；25 可铺满 5x5 地形)
  -p, --port <端口>               宿主机映射端口 (默认: 8080)
  -t, --task <teacher|student|完整TaskID>
                                  任务类型，支持简写 teacher / student (默认: teacher)
      --eval                      改为定量评测模式 (不启网页，直接跑各障碍通关率)
      --seed <整数>               指定地形随机种子
      --list                      列出所有实验目录及 checkpoint 范围后退出
  -h, --help                      显示本帮助信息

示例:
  ./play_replay.sh                        # 看最新权重 (16 个环境, 8080 端口)
  ./play_replay.sh -n 4                   # 边训练边看，省显存只开 4 个环境
  ./play_replay.sh -c 20000 -n 25         # 看最新训练的第 20000 轮，铺满 5x5 地形
  ./play_replay.sh -c logs/rsl_rl/fix_v7_stable600/2026-11-28_12-06-47/model_599.pt
  ./play_replay.sh -t student -c logs/rsl_rl/.../model_500.pt
  ./play_replay.sh --eval -n 20           # 用最新权重跑定量评测

本机 Windows 查看步骤:
  1. Windows 终端执行:  ssh -L 8080:127.0.0.1:8080 liunx
  2. 在登录后的终端里运行:  cd /home/wpx/yuzu_parkour_mjlab && ./play_replay.sh
  3. Windows 浏览器打开:  http://localhost:8080
  4. 看完直接按 Ctrl+C 退出，容器会自动清理。
EOF
}

list_checkpoints() {
  echo "=== 可用实验目录与 Checkpoint ==="
  for d in "$REPO_DIR"/logs/rsl_rl/*/*; do
    [ -d "$d" ] || continue
    local cnt
    cnt=$(find "$d" -maxdepth 1 -name 'model_*.pt' 2>/dev/null | wc -l)
    if [ "$cnt" -gt 0 ]; then
      local first last
      first=$(find "$d" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' | sort -V | head -n1)
      last=$(find "$d" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' | sort -V | tail -n1)
      echo "  ${d#"$REPO_DIR"/}  (${cnt} 个: ${first} ~ ${last})"
    fi
  done | sort
}

find_latest_run_dir() {
  local exp_root="$REPO_DIR/$DEFAULT_EXP_DIR"
  if [ ! -d "$exp_root" ]; then
    echo "错误: 找不到目录 $exp_root" >&2
    exit 1
  fi
  local latest_dir=""
  for d in $(ls -dt "$exp_root"/*/ 2>/dev/null); do
    if find "$d" -maxdepth 1 -name 'model_*.pt' | grep -q .; then
      latest_dir="${d%/}"
      break
    fi
  done
  if [ -z "$latest_dir" ]; then
    echo "错误: $exp_root 下没有找到任何 model_*.pt" >&2
    exit 1
  fi
  echo "$latest_dir"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--checkpoint)
      CHECKPOINT="${2:-}"
      shift 2
      ;;
    -n|--num-envs)
      NUM_ENVS="${2:-}"
      shift 2
      ;;
    -p|--port)
      PORT="${2:-}"
      shift 2
      ;;
    -t|--task)
      case "${2:-}" in
        teacher|Teacher)
          TASK="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0"
          ;;
        student|Student)
          TASK="Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0"
          ;;
        *)
          TASK="${2:-}"
          ;;
      esac
      shift 2
      ;;
    --eval)
      EVAL_MODE=1
      shift
      ;;
    --seed)
      SEED="${2:-}"
      shift 2
      ;;
    --list)
      list_checkpoints
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

# 解析 checkpoint
if [ -z "$CHECKPOINT" ]; then
  LATEST_DIR=$(find_latest_run_dir)
  LATEST_FILE=$(find "$LATEST_DIR" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' | sort -V | tail -n 1)
  CHECKPOINT="${LATEST_DIR#"$REPO_DIR"/}/${LATEST_FILE}"
elif [[ "$CHECKPOINT" =~ ^[0-9]+$ ]]; then
  LATEST_DIR=$(find_latest_run_dir)
  CHECKPOINT="${LATEST_DIR#"$REPO_DIR"/}/model_${CHECKPOINT}.pt"
else
  CHECKPOINT="${CHECKPOINT#"$REPO_DIR"/}"
fi

if [ ! -f "$REPO_DIR/$CHECKPOINT" ]; then
  echo "错误: 找不到权重文件: $REPO_DIR/$CHECKPOINT" >&2
  echo "提示: 运行 ./play_replay.sh --list 查看可用权重。" >&2
  exit 1
fi

# 清理残留同名容器
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "[INFO] 清理旧的 $CONTAINER_NAME 容器..."
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi

CMD_ARGS=(
  scripts/rsl_rl/play.py
  --task "$TASK"
  --checkpoint "$CHECKPOINT"
  --num_envs "$NUM_ENVS"
)

if [ "$EVAL_MODE" -eq 1 ]; then
  CMD_ARGS+=(--evaluate)
fi
if [ -n "$SEED" ]; then
  CMD_ARGS+=(--seed "$SEED")
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "========================================"
echo "  任务      : $TASK"
echo "  权重      : $CHECKPOINT"
echo "  环境数    : $NUM_ENVS"
if [ "$EVAL_MODE" -eq 1 ]; then
  echo "  模式      : 定量评测 (--evaluate)"
else
  echo "  模式      : Viser 3D 回放"
  echo "  访问地址  : http://localhost:${PORT}"
  echo "  转发提示  : 本机执行 ssh -L ${PORT}:127.0.0.1:${PORT} liunx"
fi
echo "  退出方式  : 按 Ctrl+C 自动停止并清理容器"
echo "========================================"

DOCKER_PORT_ARGS=()
if [ "$EVAL_MODE" -eq 0 ]; then
  DOCKER_PORT_ARGS=(-p "127.0.0.1:${PORT}:8080")
fi

TTY_ARGS=(-i); [ -t 0 ] && [ -t 1 ] && TTY_ARGS=(-it)
exec docker run --rm "${TTY_ARGS[@]}" \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --shm-size=4g \
  "${DOCKER_PORT_ARGS[@]}" \
  -v "$CACHE_DIR:/root/.cache" \
  -v "$REPO_DIR:/workspace/yuzu_parkour_mjlab" \
  -w /workspace/yuzu_parkour_mjlab \
  --entrypoint /app/.venv/bin/python \
  "$IMAGE" \
  "${CMD_ARGS[@]}"
