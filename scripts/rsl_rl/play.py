"""Play / visualize / export trained Go2 Extreme Parkour Teacher or Student policy on mjlab."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT), str(_REPO_ROOT / "parkour_tasks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parkour_tasks  # noqa: F401
from exporter import export_deploy_policy_as_jit, export_teacher_policy_as_jit
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from modules.on_policy_runner_with_extractor import OnPolicyRunnerWithExtractor
from parkour_mjlab.envs import ParkourManagerBasedRlEnv
from vecenv_wrapper import ParkourRslRlVecEnvWrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play trained Go2 Extreme Parkour policy on mjlab.")
    parser.add_argument(
        "--task",
        type=str,
        default="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0",
        help="Registered mjlab task ID.",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model_xxxx.pt checkpoint.")
    parser.add_argument("--num_envs", type=int, help="Defaults to 16 for play or 160 for evaluation.")
    parser.add_argument("--evaluate", action="store_true", help="Score one episode per environment across terrain types and levels.")
    parser.add_argument("--seed", type=int, help="Terrain and reset seed (evaluation default: 17).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device.")
    parser.add_argument("--viewer", type=str, choices=["viser", "none"], default="viser", help="Viewer mode.")
    parser.add_argument("--steps", type=int, default=500, help="Number of steps when --viewer none.")
    parser.add_argument("--export", action="store_true", default=False, help="Export JIT deploy policy.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task = args.task
    if args.evaluate and not task.endswith("-Eval-v0"):
        task = task.removesuffix("-v0") + "-Eval-v0"
    env_cfg = load_env_cfg(task, play=not args.evaluate)
    agent_cfg = load_rl_cfg(task)
    env_cfg.scene.num_envs = args.num_envs if args.num_envs is not None else (160 if args.evaluate else 16)
    if args.seed is not None:
        env_cfg.seed = args.seed
    if args.evaluate:
        env_cfg.seed = 17 if args.seed is None else args.seed
        gen = env_cfg.scene.terrain.terrain_generator
        gen.num_cols = sum(sub.proportion > 0 for sub in gen.sub_terrains.values())
        env_cfg.parkours["base_parkour"].enable_distance_level_curriculum = False

    raw_env = ParkourManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    env = ParkourRslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    if args.evaluate:
        terrain = raw_env.scene.terrain
        cells = torch.arange(env.num_envs, device=env.device) % (gen.num_rows * gen.num_cols)
        terrain.terrain_types[:] = cells % gen.num_cols
        terrain.terrain_levels[:] = cells // gen.num_cols
        raw_env.reset(seed=env_cfg.seed)

    runner = OnPolicyRunnerWithExtractor(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint, load_optimizer=False)
    estimator = runner.get_estimator_inference_policy(device=args.device)
    is_student = agent_cfg.depth_encoder is not None

    num_prop = int(agent_cfg.policy.actor.num_prop)
    num_scan = int(agent_cfg.policy.actor.num_scan)
    num_priv_explicit = int(agent_cfg.policy.actor.num_priv_explicit)
    priv_start = num_prop + num_scan
    priv_end = priv_start + num_priv_explicit

    if is_student:
        depth_encoder = runner.get_depth_encoder_inference_policy(device=args.device)
        depth_actor = runner.get_inference_depth_policy(device=args.device)
        if args.export:
            export_dir = os.path.join(os.path.dirname(args.checkpoint), "exported")
            p_path, d_path = export_deploy_policy_as_jit(
                runner.alg.depth_actor,
                runner.alg.estimator,
                runner.alg.depth_encoder,
                runner.obs_normalizer,
                export_dir,
            )
            print(f"[INFO] Exported Student deploy JIT policies: {p_path}, {d_path}")

        depth_prediction: torch.Tensor | None = None

        def _compute_action(obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
            nonlocal depth_prediction
            obs = obs_dict["policy"].clone()
            depth_cam = obs_dict["depth_camera"]
            with torch.inference_mode():
                if depth_prediction is not None:
                    depth_prediction = depth_encoder.reset_episodes(raw_env.episode_length_buf == 0, depth_prediction)
                if depth_prediction is None or raw_env.common_step_counter % 5 == 0:
                    obs_prop_depth = obs[:, :num_prop].clone()
                    obs_prop_depth[:, 6:8] = 0.0
                    depth_prediction = depth_encoder(depth_cam, obs_prop_depth)
                obs[:, 6:8] = 1.5 * depth_prediction[:, -2:]
                obs[:, priv_start:priv_end] = estimator.inference(obs[:, :num_prop])
                return runner.alg.depth_actor(
                    runner.obs_normalizer(obs),
                    hist_encoding=True,
                    scandots_latent=depth_prediction[:, :-2],
                )
    else:
        actor = runner.alg.policy.actor
        actor.eval()
        if args.export:
            export_dir = os.path.join(os.path.dirname(args.checkpoint), "exported")
            p_path = export_teacher_policy_as_jit(
                actor,
                runner.alg.estimator,
                runner.obs_normalizer,
                export_dir,
            )
            print(f"[INFO] Exported Teacher JIT policy: {p_path}")

        def _compute_action(obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
            obs = obs_dict["policy"].clone()
            with torch.inference_mode():
                obs[:, priv_start:priv_end] = estimator.inference(obs[:, :num_prop])
                return actor(runner.obs_normalizer(obs), hist_encoding=True)

    if args.evaluate:
        parkour = raw_env.parkour_manager.get_term("base_parkour")
        names = parkour.total_terrain_names[0, :, 0].tolist()
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        goals = torch.zeros_like(cells)
        lengths = torch.zeros_like(cells)
        diverged = torch.zeros_like(active)
        returns = torch.zeros(env.num_envs, device=env.device)
        obs_dict = raw_env.get_observations()
        with torch.inference_mode():
            for _ in range(raw_env.max_episode_length):
                _, reward, dones, info = env.step(_compute_action(obs_dict))
                obs_dict = info["observations"]
                lengths += active
                returns[active] += reward[active]
                done_ids = dones.nonzero(as_tuple=True)[0]
                first = active[done_ids]
                finished = done_ids[first]
                goals[finished] = info["terminal_goal_idx"][first]
                diverged[finished] = raw_env.termination_manager.get_term("nan_detection")[finished]
                active[finished] = False
                if not active.any():
                    break
        if active.any():
            raise RuntimeError("An evaluation episode exceeded the configured horizon.")
        print(f"EVAL seed={env_cfg.seed} waypoints={parkour.num_goals} checkpoint={args.checkpoint}")
        for column, name in enumerate([*names, "all"]):
            group = cells % gen.num_cols == column if column < gen.num_cols else torch.ones_like(active)
            if group.any():
                count = int(group.sum())
                passes = int((goals[group] >= parkour.num_goals).sum())
                print(f"EVAL {name} passes={passes}/{count} goals={goals[group].float().mean():.3f} "
                      f"steps={lengths[group].float().mean():.1f} reward={returns[group].mean():.3f} "
                      f"numerical={int(diverged[group].sum())}")
    elif args.viewer == "viser":
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(raw_env, _compute_action).run()
    else:
        _, extras = env.get_observations()
        obs_dict = extras["observations"]
        for _ in range(args.steps):
            actions = _compute_action(obs_dict)
            _, _, _, info = env.step(actions)
            obs_dict = info["observations"]
        print(f"[INFO] Completed {args.steps} headless rollout steps.")

    env.close()


if __name__ == "__main__":
    main()
