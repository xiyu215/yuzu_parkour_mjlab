"""Train Extreme Parkour Teacher (PPO) or Student (Depth Distillation) on mjlab."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

# Ensure local modules are importable when invoked as `python scripts/rsl_rl/train.py`.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT), str(_REPO_ROOT / "parkour_tasks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parkour_tasks  # noqa: F401  # triggers register_mjlab_task
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from modules.on_policy_runner_with_extractor import OnPolicyRunnerWithExtractor
from parkour_mjlab.envs import ParkourManagerBasedRlEnv
from vecenv_wrapper import ParkourRslRlVecEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Go2 Extreme Parkour on mjlab.")
    parser.add_argument(
        "--task",
        type=str,
        default="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0",
        help="Registered mjlab task ID.",
    )
    parser.add_argument("--num_envs", type=int, default=None, help="Override number of parallel envs.")
    parser.add_argument("--num_rows", type=int, default=None, help="Override terrain rows.")
    parser.add_argument("--num_cols", type=int, default=None, help="Override terrain cols.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--max_iterations", type=int, default=None, help="Override max RL iterations.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch/Warp device.")
    parser.add_argument("--experiment_name", type=str, default=None, help="Override log experiment name.")
    parser.add_argument("--run_name", type=str, default="", help="Optional suffix for log directory.")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint (resume or teacher for student).")
    parser.add_argument("--headless", action="store_true", default=True, help="Headless training (always true in mjlab train).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    available = list_tasks()
    if args.task not in available:
        raise ValueError(f"Unknown task '{args.task}'. Available tasks: {available}")

    env_cfg = load_env_cfg(args.task, play=False)
    agent_cfg = load_rl_cfg(args.task)

    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.num_rows is not None and env_cfg.scene.terrain and env_cfg.scene.terrain.terrain_generator:
        env_cfg.scene.terrain.terrain_generator.num_rows = args.num_rows
    if args.num_cols is not None and env_cfg.scene.terrain and env_cfg.scene.terrain.terrain_generator:
        env_cfg.scene.terrain.terrain_generator.num_cols = args.num_cols
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.experiment_name is not None:
        agent_cfg.experiment_name = args.experiment_name
    if args.run_name:
        agent_cfg.run_name = args.run_name

    env_cfg.seed = args.seed
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device

    log_root = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir_name += f"_{agent_cfg.run_name}"
    log_dir = (log_root / log_dir_name).resolve()
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging experiment in directory: {log_dir}")

    raw_env = ParkourManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    env = ParkourRslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunnerWithExtractor(
        env, agent_cfg.to_dict(), log_dir=str(log_dir), device=args.device
    )

    ckpt_path = args.checkpoint
    if args.resume and ckpt_path is None:
        candidates = sorted(log_root.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise FileNotFoundError(f"--resume specified but no checkpoints found under {log_root}")
        ckpt_path = str(candidates[-1])

    if agent_cfg.depth_encoder is not None and ckpt_path is None:
        raise ValueError(
            "Student distillation requires a trained Teacher (or Student) checkpoint! "
            "Pass --checkpoint <path/to/teacher_model_xxxx.pt> (or --resume)."
        )

    if ckpt_path is not None:
        print(f"[INFO] Loading checkpoint from: {ckpt_path}")
        runner.load(ckpt_path)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
