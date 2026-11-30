#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/wpx/yuzu_parkour_mjlab"
EXP_ROOT="$REPO_DIR/logs/rsl_rl/unitree_go2_parkour_mjlab"

# 默认参数：续训 4000 轮（即从 1000 轮继续训到 5000 轮），默认后台守护运行
ADD_ITERS="${1:-4000}"
RUN_NAME="opt_v2_resume"

usage() {
  cat << 'EOF'
用法: ./resume_v2.sh [追加轮数] [--fg] [-c 指定权重路径]

一键从最新的 opt_v2 训练目录的最高轮次 checkpoint 续训。
  不传参数时：默认后台追加训练 4000 轮（例如从 model_1000.pt 继续训到 5000 轮）。

示例:
  ./resume_v2.sh                  # 后台自动从最新 opt_v2 权重再训 4000 轮
  ./resume_v2.sh 9000             # 后台自动从最新 opt_v2 权重再训 9000 轮
  ./resume_v2.sh 4000 --fg        # 前台运行（Ctrl+C 停止）
  ./resume_v2.sh 4000 -c logs/rsl_rl/unitree_go2_parkour_mjlab/.../model_1000.pt

常用查看命令:
  ./run_train.sh --logs           # 实时看训练日志
  ./run_train.sh --status         # 看运行状态和 GPU 显存
  ./run_train.sh --stop           # 停止训练
EOF
}

DETACH_FLAG="-d"
CUSTOM_CKPT=""

# 解析参数
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

ARGS=("$@")
i=0
while [ $i -lt ${#ARGS[@]} ]; do
  arg="${ARGS[$i]}"
  case "$arg" in
    -h|--help)
      usage
      exit 0
      ;;
    --fg|--foreground)
      DETACH_FLAG=""
      ;;
    -c|--checkpoint)
      i=$((i + 1))
      CUSTOM_CKPT="${ARGS[$i]:-}"
      ;;
    *)
      if [[ "$arg" =~ ^[0-9]+$ ]]; then
        ADD_ITERS="$arg"
      else
        echo "未知参数: $arg" >&2
        usage
        exit 1
      fi
      ;;
  esac
  i=$((i + 1))
done

# 自动寻找最新 opt_v2 目录下的最高轮次权重
if [ -n "$CUSTOM_CKPT" ]; then
  CKPT="${CUSTOM_CKPT#"$REPO_DIR"/}"
else
  LATEST_V2_DIR=""
  for d in $(ls -dt "$EXP_ROOT"/*opt_v2*/ 2>/dev/null); do
    if find "$d" -maxdepth 1 -name 'model_*.pt' | grep -q .; then
      LATEST_V2_DIR="${d%/}"
      break
    fi
  done
  if [ -z "$LATEST_V2_DIR" ]; then
    echo "错误: 在 $EXP_ROOT 下没有找到包含 model_*.pt 的 opt_v2 目录。" >&2
    exit 1
  fi
  LATEST_FILE=$(find "$LATEST_V2_DIR" -maxdepth 1 -name 'model_*.pt' -printf '%f\n' | sort -V | tail -n 1)
  CKPT="${LATEST_V2_DIR#"$REPO_DIR"/}/${LATEST_FILE}"
fi

if [ ! -f "$REPO_DIR/$CKPT" ]; then
  echo "错误: 找不到权重文件 $REPO_DIR/$CKPT" >&2
  exit 1
fi

echo "[INFO] 即将续训权重: $CKPT (追加轮数: $ADD_ITERS)"
if [ -n "$DETACH_FLAG" ]; then
  exec "$REPO_DIR/run_train.sh" -d -r "$CKPT" -m "$ADD_ITERS" --run-name "$RUN_NAME"
else
  exec "$REPO_DIR/run_train.sh" -r "$CKPT" -m "$ADD_ITERS" --run-name "$RUN_NAME"
fi
