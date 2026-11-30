#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
CACHE_DIR="/home/wpx/docker/mjlab/cache"
IMAGE="yuzu-parkour-mjlab:go2"
CONTAINER_NAME="parkour-train"
DEFAULT_EXP_DIR="logs/rsl_rl/unitree_go2_parkour_mjlab"

TASK="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0"
SEED="1"
MAX_ITERS=""
NUM_ENVS=""
EXP_NAME=""
RUN_NAME=""
RESUME=0
CHECKPOINT=""
DETACH=0
EXTRA_ARGS=()

usage() {
  cat << 'EOF'
用法: ./run_train.sh [选项]

一键启动 / 管理 Go2 Parkour 训练容器 (已包含 std 上限钳位与 entropy_coef=0.005 修复)。
不传参数时，默认前台从零开始训练 Teacher (seed=1, 50000 轮)。

选项:
  -d, --detach                    后台运行训练容器 parkour-train (推荐，断开 SSH 不中断)
  -t, --task <teacher|student|完整TaskID>
                                  任务类型，支持简写 teacher / student (默认: teacher)
  -r, --resume <路径|轮次号>      从指定权重续训 (自动加上 --resume --checkpoint)；
                                  填数字如 -r 1000 会自动在最新训练目录找 model_1000.pt
  -c, --checkpoint <路径>         加载权重但不续训 (如训 student 时传入 teacher 权重)
  -s, --seed <整数>               随机种子 (默认: 1)
  -m, --max-iterations <整数>     最大训练轮数 (默认使用配置 50000)
  -n, --num-envs <整数>           覆盖并行环境数 (默认使用配置 4096)
  -e, --experiment-name <名称>    自定义日志实验目录名 (默认 unitree_go2_parkour_mjlab)
      --run-name <后缀>           日志目录名可选后缀 (如 --run-name std_fix)
      --status                    查看当前训练容器状态与 GPU 占用
      --logs                      实时追踪后台训练日志 (Ctrl+C 仅退出查看，不中断训练)
      --stop                      停止正在运行的 parkour-train 容器
  -h, --help                      显示本帮助信息

常用示例:
  ./run_train.sh -d --run-name std_fix          # 后台从零开始训 Teacher (推荐)
  ./run_train.sh -d -r 1000 --run-name resume   # 后台从最新目录的 model_1000.pt 续训
  ./run_train.sh -d -t student -c logs/rsl_rl/.../model_xxx.pt  # 后台蒸馏 Student
  ./run_train.sh --logs                         # 看实时训练日志
  ./run_train.sh --status                       # 看运行状态和显存
  ./run_train.sh --stop                         # 停止训练
EOF
}

find_latest_run_dir() {
  local exp_root="$REPO_DIR/$DEFAULT_EXP_DIR"
  for d in $(ls -dt "$exp_root"/*/ 2>/dev/null); do
    if find "$d" -maxdepth 1 -name 'model_*.pt' | grep -q .; then
      echo "${d%/}"
      return 0
    fi
  done
  echo "错误: $exp_root 下没有找到任何 model_*.pt" >&2
  exit 1
}

show_status() {
  echo "=== 训练容器状态 ==="
  docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.ID}}\t{{.Names}}\t{{.Status}}"
  echo "=== GPU 状态 ==="
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--detach)
      DETACH=1
      shift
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
    -r|--resume)
      RESUME=1
      CHECKPOINT="${2:-}"
      shift 2
      ;;
    -c|--checkpoint)
      CHECKPOINT="${2:-}"
      shift 2
      ;;
    -s|--seed)
      SEED="${2:-}"
      shift 2
      ;;
    -m|--max-iterations)
      MAX_ITERS="${2:-}"
      shift 2
      ;;
    -n|--num-envs)
      NUM_ENVS="${2:-}"
      shift 2
      ;;
    -e|--experiment-name)
      EXP_NAME="${2:-}"
      shift 2
      ;;
    --run-name)
      RUN_NAME="${2:-}"
      shift 2
      ;;
    --status)
      show_status
      exit 0
      ;;
    --logs)
      exec docker logs -f --tail 80 "$CONTAINER_NAME"
      ;;
    --stop)
      if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
        docker stop "$CONTAINER_NAME" >/dev/null
        echo "[INFO] 已停止训练容器 $CONTAINER_NAME"
      else
        echo "[INFO] 当前没有运行中的 $CONTAINER_NAME 容器"
      fi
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

# 防止重复启动
if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "错误: 训练容器 $CONTAINER_NAME 已经在运行中！" >&2
  echo "提示: 运行 ./run_train.sh --logs 查看日志，或 ./run_train.sh --stop 先停止。" >&2
  exit 1
fi
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

# 解析 checkpoint 路径
if [ -n "$CHECKPOINT" ]; then
  if [[ "$CHECKPOINT" =~ ^[0-9]+$ ]]; then
    LATEST_DIR=$(find_latest_run_dir)
    CHECKPOINT="${LATEST_DIR#"$REPO_DIR"/}/model_${CHECKPOINT}.pt"
  else
    CHECKPOINT="${CHECKPOINT#"$REPO_DIR"/}"
  fi
  if [ ! -f "$REPO_DIR/$CHECKPOINT" ]; then
    echo "错误: 找不到权重文件: $REPO_DIR/$CHECKPOINT" >&2
    exit 1
  fi
fi

CMD_ARGS=(
  scripts/rsl_rl/train.py
  --task "$TASK"
  --seed "$SEED"
)
if [ -n "$MAX_ITERS" ]; then
  CMD_ARGS+=(--max_iterations "$MAX_ITERS")
fi
if [ -n "$NUM_ENVS" ]; then
  CMD_ARGS+=(--num_envs "$NUM_ENVS")
fi
if [ -n "$EXP_NAME" ]; then
  CMD_ARGS+=(--experiment_name "$EXP_NAME")
fi
if [ -n "$RUN_NAME" ]; then
  CMD_ARGS+=(--run_name "$RUN_NAME")
fi
if [ "$RESUME" -eq 1 ]; then
  CMD_ARGS+=(--resume)
fi
if [ -n "$CHECKPOINT" ]; then
  CMD_ARGS+=(--checkpoint "$CHECKPOINT")
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "========================================"
echo "  任务      : $TASK"
echo "  种子      : $SEED"
[ -n "$RUN_NAME" ]   && echo "  后缀      : $RUN_NAME"
[ -n "$MAX_ITERS" ]  && echo "  最大轮数  : $MAX_ITERS"
[ -n "$CHECKPOINT" ] && echo "  权重      : $CHECKPOINT (resume=$RESUME)"
if [ "$DETACH" -eq 1 ]; then
  echo "  运行模式  : 后台守护 (容器名: $CONTAINER_NAME)"
else
  echo "  运行模式  : 前台运行 (Ctrl+C 停止)"
fi
echo "========================================"

if [ "$DETACH" -eq 1 ]; then
  CID=$(docker run -d --rm \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --shm-size=8g \
    -v "$CACHE_DIR:/root/.cache" \
    -v "$REPO_DIR:/workspace/yuzu_parkour_mjlab" \
    -w /workspace/yuzu_parkour_mjlab \
    --entrypoint /app/.venv/bin/python \
    "$IMAGE" \
    "${CMD_ARGS[@]}")
  echo "[OK] 已后台启动，容器 ID: ${CID:0:12}"
  echo "  查看实时日志: ./run_train.sh --logs"
  echo "  查看状态显存: ./run_train.sh --status"
  echo "  停止本次训练: ./run_train.sh --stop"
else
  TTY_ARGS=(-i)
  [ -t 0 ] && [ -t 1 ] && TTY_ARGS=(-it)
  exec docker run --rm "${TTY_ARGS[@]}" \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --shm-size=8g \
    -v "$CACHE_DIR:/root/.cache" \
    -v "$REPO_DIR:/workspace/yuzu_parkour_mjlab" \
    -w /workspace/yuzu_parkour_mjlab \
    --entrypoint /app/.venv/bin/python \
    "$IMAGE" \
    "${CMD_ARGS[@]}"
fi
