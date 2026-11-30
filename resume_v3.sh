#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
CACHE_DIR="/home/wpx/docker/mjlab/cache"
IMAGE="yuzu-parkour-mjlab:go2"
CONTAINER_NAME="parkour-train"
EXP_ROOT="$REPO_DIR/logs/rsl_rl/unitree_go2_parkour_mjlab"
TASK="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0"

# 默认参数：追加 49000 轮（从 1000 轮续训到 50000 轮），后台运行
ADD_ITERS="49000"
RUN_NAME="opt_v3_resume"
DETACH=1
CUSTOM_CKPT=""
SEED="1"

usage() {
  cat << 'EOF'
用法: ./resume_v3.sh [追加轮数] [选项]

一键从最新 opt_v3 训练目录的最高轮次权重续训（完全独立，不依赖其他脚本）。
不传参数时：默认后台追加训练 49000 轮（从 model_999.pt 续训到 50000 轮）。

选项:
  [数字]                  追加训练轮数 (默认: 49000)
  --fg, --foreground      前台运行 (默认后台运行，断开 SSH 不中断)
  -c, --checkpoint <路径> 指定权重路径 (可填相对仓库路径或绝对路径)
  -s, --seed <整数>       随机种子 (默认: 1)
  --logs                  实时查看当前训练日志 (Ctrl+C 仅退出查看，不停止训练)
  --status                查看训练容器状态与 GPU 占用
  --stop                  停止正在运行的 parkour-train 容器
  -h, --help              显示此帮助

示例:
  ./resume_v3.sh                        # 后台自动从最新 opt_v3 权重续训 49000 轮 (到 50000 轮)
  ./resume_v3.sh 4000                   # 后台追加 4000 轮
  ./resume_v3.sh 49000 --fg             # 前台运行
  ./resume_v3.sh --logs                 # 实时看日志
  ./resume_v3.sh --status               # 看状态和显存
  ./resume_v3.sh --stop                 # 停止训练
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --logs)
      exec docker logs -f --tail 80 "$CONTAINER_NAME"
      ;;
    --status)
      echo "=== 训练容器状态 ==="
      docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.ID}}\t{{.Names}}\t{{.Status}}"
      echo "=== GPU 状态 ==="
      nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
      exit 0
      ;;
    --stop)
      docker rm -f "$CONTAINER_NAME" 2>/dev/null && echo "[INFO] 已停止 $CONTAINER_NAME" || echo "[INFO] $CONTAINER_NAME 未在运行"
      exit 0
      ;;
    --fg|--foreground)
      DETACH=0
      shift
      ;;
    -c|--checkpoint)
      CUSTOM_CKPT="${2:-}"
      shift 2
      ;;
    -s|--seed)
      SEED="${2:-1}"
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

# 寻找最新 opt_v3 目录下最高轮次的 model_*.pt
if [ -n "$CUSTOM_CKPT" ]; then
  CKPT="${CUSTOM_CKPT#"$REPO_DIR"/}"
else
  LATEST_V3_DIR=""
  for d in $(ls -dt "$EXP_ROOT"/*opt_v3*/ 2>/dev/null); do
    if find "$d" -maxdepth 1 -name 'model_*.pt' | grep -q .; then
      LATEST_V3_DIR="${d%/}"
      break
    fi
  done
  if [ -z "$LATEST_V3_DIR" ]; then
    echo "错误: 在 $EXP_ROOT 下没有找到包含 model_*.pt 的 opt_v3 目录。" >&2
    exit 1
  fi
  LATEST_FILE=$(find "$LATEST_V3_DIR" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' | sort -V | tail -n 1)
  CKPT="${LATEST_V3_DIR#"$REPO_DIR"/}/${LATEST_FILE}"
fi

if [ ! -f "$REPO_DIR/$CKPT" ]; then
  echo "错误: 找不到权重文件 $REPO_DIR/$CKPT" >&2
  exit 1
fi

if docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; then
  echo "错误: 容器 $CONTAINER_NAME 正在运行中，如需重启请先执行 ./resume_v3.sh --stop" >&2
  exit 1
fi
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

DOCKER_MODE=()
if [ "$DETACH" -eq 1 ]; then
  DOCKER_MODE=(-d)
else
  if [ -t 0 ] && [ -t 1 ]; then
    DOCKER_MODE=(-it)
  else
    DOCKER_MODE=(-i)
  fi
fi

echo "[INFO] 续训权重: $CKPT"
echo "[INFO] 追加轮数: $ADD_ITERS (run_name=$RUN_NAME, seed=$SEED)"

docker run --rm "${DOCKER_MODE[@]}" --name "$CONTAINER_NAME" --gpus all --ipc=host \
  -v "$CACHE_DIR:/root/.cache" \
  -v "$REPO_DIR:/workspace/yuzu_parkour_mjlab" \
  -w /workspace/yuzu_parkour_mjlab \
  "$IMAGE" \
  /app/.venv/bin/python scripts/rsl_rl/train.py \
  --task "$TASK" \
  --resume \
  --checkpoint "$CKPT" \
  --max_iterations "$ADD_ITERS" \
  --seed "$SEED" \
  --run_name "$RUN_NAME"

if [ "$DETACH" -eq 1 ]; then
  echo "[INFO] 已在后台启动容器 $CONTAINER_NAME"
  echo "  查看日志: ./resume_v3.sh --logs"
  echo "  查看状态: ./resume_v3.sh --status"
  echo "  停止训练: ./resume_v3.sh --stop"
fi
