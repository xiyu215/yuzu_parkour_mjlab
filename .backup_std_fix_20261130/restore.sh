#!/usr/bin/env bash
set -euo pipefail
REPO="/home/wpx/yuzu_parkour_mjlab"
BACKUP="$(cd "$(dirname "$0")" && pwd)"
for f in \
  "parkour_tasks/parkour_tasks/extreme_parkour_task/config/go2/agents/parkour_rl_cfg.py" \
  "scripts/rsl_rl/modules/actor_critic_with_encoder.py" \
  "scripts/rsl_rl/modules/ppo_with_extractor.py"; do
  cp -a "$BACKUP/$f" "$REPO/$f"
  echo "Restored $f"
done
