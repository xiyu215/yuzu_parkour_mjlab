"""Comprehensive regression test suite for yuzu_parkour_mjlab (covers all audit findings)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "scripts" / "rsl_rl"), str(ROOT), str(ROOT / "parkour_tasks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parkour_tasks  # noqa: F401
from exporter import export_deploy_policy_as_jit, export_teacher_policy_as_jit
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from modules.on_policy_runner_with_extractor import OnPolicyRunnerWithExtractor
from parkour_mjlab.envs import ParkourManagerBasedRlEnv
from vecenv_wrapper import ParkourRslRlVecEnvWrapper


def test_task_registry() -> None:
    tasks = [t for t in list_tasks() if "Parkour" in t]
    print(f"[CHECK 1] Registered Parkour tasks ({len(tasks)}): {tasks}")
    assert "Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0" in tasks
    assert "Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0" in tasks
    teacher = load_env_cfg("Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0")
    evaluation = load_env_cfg("Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0")
    assert teacher.curriculum == {}
    assert teacher.parkours["base_parkour"].enable_distance_level_curriculum
    assert "reward_waypoint" in teacher.rewards and "reward_waypoint" not in evaluation.rewards


def test_teacher_ppo_rollout_and_resume() -> None:
    from types import SimpleNamespace

    obs = torch.randn(4, 753)
    env = SimpleNamespace(num_envs=4, num_actions=12, get_observations=lambda: (obs, {"observations": {}}))
    config = load_rl_cfg("Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0")
    config.num_steps_per_env = config.algorithm.num_mini_batches = config.algorithm.num_learning_epochs = 1
    runner = OnPolicyRunnerWithExtractor(env, config.to_dict(), device="cpu")
    alg = runner.alg
    start = alg.num_prop + alg.num_scan
    end = start + alg.priv_states_dim
    with torch.no_grad():
        expected = obs.clone()
        expected[:, start:end] = alg.estimator(obs[:, :alg.num_prop])
        alg.act(obs, obs, hist_encoding=True)
        alg.process_env_step(torch.ones(4), torch.zeros(4), {})
        alg.compute_returns(obs)
    torch.testing.assert_close(alg.storage.observations[0], expected)
    torch.testing.assert_close(alg.storage.estimator_targets[0], obs[:, start:end])
    modes = []
    hook = alg.policy.actor.register_forward_pre_hook(lambda module, args: modes.append(args[1]))
    alg.update(hist_encoding=True)
    hook.remove()
    assert modes == [True]
    runner.current_learning_iteration = 60
    alg.counter = 65
    alg.optimizer.param_groups[0]["lr"] = 0.000123
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = os.path.join(tmp, "teacher.pt")
        runner.save(checkpoint)
        alg.counter = 0
        runner.load(checkpoint)
    assert runner.current_learning_iteration == 61 and alg.counter == 65
    assert alg.learning_rate == 0.000123


def test_goal_speed_tracks_command_throughout_episode() -> None:
    from types import SimpleNamespace

    task = "Mjlab-Extreme-Parkour-Teacher-Unitree-Go2"
    name = "reward_tracking_goal_vel"
    train = load_env_cfg(task + "-v0").rewards[name]
    evaluation = load_env_cfg(task + "-Eval-v0").rewards[name]
    goals = torch.tensor([[[13.2, 0.0]], [[5.2, 0.0]], [[13.2, 0.0]]])
    event = SimpleNamespace(target_pos_rel=torch.tensor([[1., 0.]]).repeat(3, 1), env_goals=goals,
                            num_goals=1, next_goal_threshold=0.2, env_origins=torch.zeros(3, 3))
    robot = SimpleNamespace(root_link_lin_vel_w=torch.tensor([[0.4, 0., 0.], [0.2, 0., 0.], [0.8, 0., 0.]]),
                            root_link_pos_w=torch.zeros(3, 3))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=robot)}, step_dt=0.02,
                          max_episode_length=1000, episode_length_buf=torch.tensor([0, 0, 1000]),
                          parkour_manager=SimpleNamespace(get_term=lambda name: event),
                          command_manager=SimpleNamespace(get_command=lambda name: torch.full((3, 1), 0.4)))
    for term in (train, evaluation):
        value = term.func(env, **term.params)
        torch.testing.assert_close(value, torch.tensor([1.0, 0.5, 1.0]), atol=5e-5, rtol=0.0)


def test_waypoint_and_edges_on_an_asymmetric_platform() -> None:
    from parkour_mjlab.terrains.parkour_terrain_generator_cfg import ParkourSubTerrainBaseCfg
    from parkour_mjlab.terrains.utils import parkour_field_to_hfield

    cfg = ParkourSubTerrainBaseCfg(size=(2.0, 1.0), horizontal_scale=0.1, vertical_scale=0.01,
                                   slope_threshold=0.75, edge_width_thresh=0.05)
    @parkour_field_to_hfield
    def platform(difficulty, cfg, num_goals):
        height = np.zeros((21, 11), dtype=np.int16)
        height[7:12, 2:5] = 30
        return height, np.array([[0.9, 0.3]]), np.array([0.3])

    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    _, origin, goals, _, mask = platform(0.0, cfg, 1, spec, np.random.default_rng(1))
    np.testing.assert_allclose(origin[:2] + goals[0], [0.9, 0.3])
    assert np.flatnonzero(mask[:, 3]).tolist() == [6, 12]
    print("  [PASS] Physical waypoint and edge width on an asymmetric platform")


def test_heightfield_prism_contacts() -> None:
    import mujoco_warp as mjw

    wp.set_device("cuda:0")
    for slope in (0.0, 8.0):
        normal = np.array([-slope, 0.0, 1.0]) / np.hypot(slope, 1.0)
        centers = np.array([
            np.array([x, y, slope * (x + 0.05)]) + offset * normal
            for x in np.linspace(-0.044, 0.044, 13)
            for y in np.linspace(-0.09, 0.09, 11)
            for offset in (-0.008, 0.003, 0.014)
        ])
        for shape, size in (("sphere", ".022"), ("cylinder", ".011 .0325")):
            xml = f"""<mujoco>
              <asset><hfield name="tile" nrow="10" ncol="10" size=".45 .45 .8 .5"/></asset>
              <worldbody><geom type="hfield" hfield="tile"/>
                <body><freejoint/><geom type="{shape}" size="{size}"/></body>
              </worldbody></mujoco>"""
            model = mujoco.MjModel.from_xml_string(xml)
            if slope:
                model.hfield_data.reshape(10, 10)[:, 5:] = 1
            poses = np.tile(model.qpos0, (len(centers), 1))
            poses[:, :3] = centers
            data = mujoco.MjData(model)
            expected = np.empty(len(poses))
            for i, pose in enumerate(poses):
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                expected[i] = data.contact.dist.min(initial=0.0)

            gpu_model = mjw.put_model(model)
            gpu_data = mjw.make_data(model, nworld=len(poses), nconmax=32, njmax=80)
            wp.copy(gpu_data.qpos, wp.array(poses, dtype=wp.float32, device="cuda:0"))
            mjw.kinematics(gpu_model, gpu_data)
            mjw.collision(gpu_model, gpu_data)
            n = int(gpu_data.nacon.numpy()[0])
            actual = np.zeros(len(poses))
            np.minimum.at(actual, gpu_data.contact.worldid.numpy()[:n], gpu_data.contact.dist.numpy()[:n])
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4, err_msg=f"{shape}, slope={slope}")
    print("  [PASS] 1,716 flat and steep terrain contacts agree with CPU MuJoCo")


def test_teacher_reset_raycast_ppo_and_export() -> str:
    print("\n[CHECK 2] Teacher env (forced auto-reset, spawn Z, overhead raycast, LP-ACRL, PPO, JIT export)...")
    env_cfg = load_env_cfg("Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0", play=False)
    rl_cfg = load_rl_cfg("Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0")
    env_cfg.scene.num_envs = 8
    # Short episode length (0.12s = 6 steps) to GUARANTEE auto-reset fires during step()!
    env_cfg.episode_length_s = 0.12
    assert env_cfg.scene.terrain and env_cfg.scene.terrain.terrain_generator
    env_cfg.scene.terrain.terrain_generator.num_rows = 2
    env_cfg.scene.terrain.terrain_generator.num_cols = 5
    from parkour_tasks.extreme_parkour_task.config.go2.parkour_mdp_cfg import make_curriculum_cfg

    env_cfg.curriculum = make_curriculum_cfg()
    env_cfg.curriculum["lp_acrl"].stage_length_steps = 5
    env_cfg.curriculum["lp_acrl"].min_samples = 1

    # Verify Teacher action delay matches Student 1-step (20ms) delay (Plan B / opt_v5_delay).
    assert env_cfg.actions["joint_pos"].use_delay is True
    assert env_cfg.actions["joint_pos"].history_length == 8

    raw_env = ParkourManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    env = ParkourRslRlVecEnvWrapper(raw_env)

    # The source USD includes a third cylinder just above each foot.
    robot_model = raw_env.sim.mj_model
    for leg in ("FL", "FR", "RL", "RR"):
        geom = robot_model.geom(f"robot/{leg}_calf_col_2")
        assert geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
        np.testing.assert_allclose(geom.size[:2], [0.0155, 0.015])
        np.testing.assert_allclose(geom.pos, [0.008013331, 0.0, -0.187450215], atol=1e-8)
        assert geom.contype[0] & geom.conaffinity[0]
    print("  [PASS] All four source distal calf cylinders participate in collisions")

    # Check all interior vertices in the generated heightfields, including off-center tiles.
    terrain = raw_env.scene.terrain.terrain_generator_class
    edge = raw_env.reward_manager.get_term_cfg("reward_feet_edge").func
    masks = torch.as_tensor(terrain.x_edge_maskes, device=env.device)
    rows, cols, nx, ny = masks.shape
    sx, sy = terrain.cfg.size
    x = torch.linspace(0, sx, nx, device=env.device)[1:-1]
    y = torch.linspace(0, sy, ny, device=env.device)[1:-1]
    xy = torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1)
    for row in range(rows):
        for col in range(cols):
            corner = terrain._get_sub_terrain_position(row, col)[:2]
            world_xy = xy + torch.as_tensor(corner, dtype=xy.dtype, device=env.device)
            assert torch.equal(edge.edges_at(world_xy), masks[row, col, 1:-1, 1:-1])
    outside = torch.tensor([[rows * sx, 0.0], [0.0, -cols * sy]], device=env.device)
    assert not edge.edges_at(outside).any()
    print(f"  [PASS] Terrain edge lookup: {rows * cols * (nx-2) * (ny-2)} vertices")

    # Drive each real actuator through stall, half speed, overspeed and reverse braking.
    from mjlab.actuator import ActuatorCmd

    ratios = torch.tensor([0, .5, -.5, 1.2, 1.2, -1.2, -1.2, 0], device=env.device)[:, None]
    demand = torch.tensor([100, 100, -100, 100, -100, -100, 100, 0], device=env.device)[:, None]
    for motor, speed, limit, half in zip(raw_env.scene["robot"].actuators, (52.4, 30.1), (35, 40), (17.5, 22.5), strict=True):
        vel = (ratios * speed).expand_as(motor.stiffness)
        zero = torch.zeros_like(vel)
        cmd = ActuatorCmd(position_target=zero, velocity_target=vel, effort_target=demand, pos=zero, vel=vel)
        want = torch.tensor([limit, half, -half, 0, -limit, 0, limit, 0], device=env.device)[:, None]
        torch.testing.assert_close(motor.compute(cmd), want.expand_as(vel))
    print("  [PASS] Both motor groups match the Isaac torque-speed envelope")

    # A timeout bootstraps PPO; a fall or completed course ends the return, even at the horizon.
    robot = raw_env.scene["robot"]
    fallen_id = torch.tensor([1], device=env.device)
    pose = robot.data.default_root_state[fallen_id].clone()
    pose[:, :2] = robot.data.root_link_pos_w[fallen_id, :2]
    pose[:, 2] = 1.0
    pose[:, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=env.device)
    robot.write_root_state_to_sim(pose, env_ids=fallen_id)
    raw_env.episode_length_buf[[0, 3]] = raw_env.max_episode_length - 1
    course = raw_env.parkour_manager.get_term("base_parkour")
    course.cur_goal_idx[[2, 3]] = course.num_goals
    course.reach_goal_timer[4] = 100
    _, _, done, info = env.step(torch.zeros(8, 12, device=env.device))
    assert done[:4].tolist() == [1, 1, 1, 1]
    got = info["time_outs"][:4].tolist()
    assert got == [True, False, False, False], f"PPO timeout mask: {got}"
    assert info["terminal_goal_idx"][:4].tolist() == [0, 0, course.num_goals, course.num_goals]
    waypoint = raw_env.reward_manager.get_term_cfg("reward_waypoint")
    assert abs((waypoint.func(raw_env) * waypoint.weight * raw_env.step_dt)[4].item() - waypoint.weight) < 1e-6
    env.step(torch.zeros(8, 12, device=env.device))
    assert waypoint.func(raw_env)[4].item() == 0.0
    env.reset()
    print("  [PASS] PPO bootstraps only a pure time limit")

    # Check spawn Z: must be near default pos z=0.40 (NOT terrain_origin.z + 0.40 > 0.9m!).
    spawn_z = raw_env.scene["robot"].data.root_link_pos_w[:, 2]
    print(f"  Spawn Z min/max: {spawn_z.min().item():.3f} / {spawn_z.max().item():.3f}")
    assert spawn_z.max().item() < 0.60, f"Robot spawned too high: {spawn_z}"

    # Check overhead raycast: zero misses (all distances > 0) from 20m overhead.
    ray_dists = raw_env.scene["height_scanner"].data.distances
    miss_count = int((ray_dists < 0).sum().item())
    print(f"  RayCast distances min/max: {ray_dists.min().item():.2f}/{ray_dists.max().item():.2f}, misses={miss_count}")
    assert miss_count == 0, f"Height scanner had {miss_count} missed rays!"

    # Regression 1: height_scanner must never hit any robot/* body geom (group=2 self-occlusion).
    ray_geomid = wp.to_torch(raw_env.scene["height_scanner"]._ray_geomid)
    mj_model = raw_env.sim.mj_model
    hit_gids = ray_geomid[ray_geomid >= 0].unique().tolist()
    robot_hits = []
    for gid in hit_gids:
        bid = int(mj_model.geom_bodyid[int(gid)])
        bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("robot/"):
            robot_hits.append((int(gid), bname))
    assert not robot_hits, f"Height scanner hit robot bodies: {robot_hits}"
    print("  [PASS] Regression 1: height_scanner zero self-occlusion")
    obs, _ = env.get_observations()
    assert obs.shape == (8, 753)
    assert torch.isfinite(obs).all()

    # Step 15 times -> guarantees multiple auto-resets via step() (verifies Bug 1 fix!).
    reset_count = 0
    for step_i in range(15):
        obs, rew, dones, info = env.step(torch.zeros((8, 12), device="cuda:0"))
        assert info["terminal_goal_idx"].numel() == int(dones.sum().item())
        reset_count += int(dones.sum().item())
        assert torch.isfinite(obs).all(), f"Non-finite obs at step {step_i}"
        assert torch.isfinite(rew).all(), f"Non-finite reward at step {step_i}"
    print(f"  Forced auto-resets triggered cleanly: {reset_count}")
    assert reset_count >= 8, "Expected at least 8 auto-resets!"

    # Run 2 PPO iterations + export Teacher JIT policy.
    rl_cfg.num_steps_per_env = 8
    rl_cfg.max_iterations = 2
    rl_cfg.save_interval = 2
    tmpdir = tempfile.mkdtemp(prefix="yuzu_mjlab_test_")
    runner = OnPolicyRunnerWithExtractor(env, rl_cfg.to_dict(), log_dir=tmpdir, device="cuda:0")
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
    ckpts = sorted(Path(tmpdir).glob("model_*.pt"))
    assert len(ckpts) >= 1, "No Teacher checkpoint saved"
    teacher_ckpt = str(ckpts[-1])

    jit_path = export_teacher_policy_as_jit(
        runner.alg.policy.actor,
        runner.alg.estimator,
        runner.obs_normalizer,
        os.path.join(tmpdir, "exported_teacher"),
    )
    loaded = torch.jit.load(jit_path)
    out = loaded(torch.zeros(2, 753))
    assert out.shape == (2, 12) and torch.isfinite(out).all()
    print(f"  Teacher PPO + JIT export PASSED! ({jit_path})")

    env.close()
    return teacher_ckpt


def test_student_camera_dr_distillation_and_export(teacher_ckpt: str) -> None:
    print("\n[CHECK 3] Student env (camera DR, sky depth fix, learn_vision() distillation, deploy JIT export)...")
    env_cfg = load_env_cfg("Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0", play=False)
    rl_cfg = load_rl_cfg("Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0")
    env_cfg.scene.num_envs = 8
    env_cfg.episode_length_s = 0.20  # trigger auto-reset during learn_vision too
    assert env_cfg.scene.terrain and env_cfg.scene.terrain.terrain_generator
    env_cfg.scene.terrain.terrain_generator.num_rows = 2
    env_cfg.scene.terrain.terrain_generator.num_cols = 5

    # Verify camera DR is enabled and student training cfg aligns with v4 teacher.
    assert "random_camera_position" in env_cfg.events
    assert env_cfg.scene.terrain.terrain_generator.sub_terrains["parkour_demo"].proportion == 0.0
    assert env_cfg.commands["base_velocity"].ranges.lin_vel_x == (0.3, 1.0)

    raw_env = ParkourManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    env = ParkourRslRlVecEnvWrapper(raw_env)

    # Regression 2: camera pitch DR span > 1.0 deg with zero roll leak (right-axis Z < 1e-4).
    mj_model = raw_env.sim.mj_model
    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "robot/depth_camera")
    assert cam_id >= 0, "robot/depth_camera not found in MjModel"
    cam_quat = raw_env.sim.model.cam_quat[:, cam_id].to(dtype=torch.float32)
    qw, qx, qy, qz = cam_quat[:, 0], cam_quat[:, 1], cam_quat[:, 2], cam_quat[:, 3]
    # Camera optical axis (-Z in camera frame) Z-component in base frame is -(1 - 2*(qx^2 + qy^2)).
    pitch_deg = torch.rad2deg(torch.asin(torch.clamp(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))
    # Camera right axis (+X in camera frame) Z-component in base frame is 2*(qx*qz - qw*qy).
    right_z = 2.0 * (qx * qz - qw * qy)
    pitch_span = float((pitch_deg.max() - pitch_deg.min()).item())
    max_roll_leak = float(right_z.abs().max().item())
    print(f"  Camera DR: pitch_span={pitch_span:.2f} deg, max_roll_leak={max_roll_leak:.6f}")
    assert pitch_span > 1.0, f"Camera pitch DR not active! pitch_deg={pitch_deg.tolist()}"
    assert max_roll_leak < 1e-4, f"Camera roll leak detected! max_roll_leak={max_roll_leak}"
    print("  [PASS] Regression 2: camera pitch DR active with zero roll leak")

    # Regression 3: first-frame depth right after env.reset() must be valid (not constant 0.5 sky).
    obs_reset, extras_reset = env.reset()
    depth_reset = extras_reset["observations"]["depth_camera"]
    depth_std = float(depth_reset.std().item())
    print(f"  Reset first-frame depth std={depth_std:.4f}")
    assert depth_std > 0.05, f"Stale/constant first-frame depth after reset! std={depth_std}"
    print("  [PASS] Regression 3: first-frame depth valid after reset()")

    # Regression 4: get_observations() must be idempotent (no double-stepping stateful buffers).
    obs_term = raw_env.observation_manager._group_obs_term_cfgs["policy"][0].func
    img_term = raw_env.observation_manager._group_obs_term_cfgs["depth_camera"][0].func
    hist_before = obs_term._obs_history_buffer.clone()
    depth_buf_before = img_term.depth_buffer.clone()
    _ = raw_env.get_observations()
    _ = raw_env.get_observations()
    assert torch.equal(obs_term._obs_history_buffer, hist_before), "get_observations() mutated _obs_history_buffer!"
    assert torch.equal(img_term.depth_buffer, depth_buf_before), "get_observations() mutated depth_buffer!"
    print("  [PASS] Regression 4: get_observations() idempotent")

    obs, extras = env.get_observations()
    depth = extras["observations"]["depth_camera"]
    yaw_ok = extras["observations"]["delta_yaw_ok"]
    top_row_mean = float(depth[:, 0, :].mean().item())
    print(f"  Student obs: {tuple(obs.shape)}, depth: {tuple(depth.shape)}, top_row_mean={top_row_mean:.3f}")
    assert obs.shape == (8, 753)
    assert depth.shape == (8, 58, 87)
    assert yaw_ok.shape == (8, 1)
    assert torch.isfinite(depth).all()
    # Sky pixels at top of frame must map to far (+0.5), NOT near (-0.5)!
    assert top_row_mean > 0.2, f"Sky pixels mis-mapped as near obstacle! top_row_mean={top_row_mean}"

    # Regression 5: obervation_delta_yaw_ok must be symmetric via abs(delta_yaw) < threshold.
    yaw_term = raw_env.observation_manager._group_obs_term_cfgs["delta_yaw_ok"][0].func
    saved_yaw = yaw_term.delta_yaw.clone()
    saved_step = raw_env.common_step_counter
    try:
        raw_env.common_step_counter = 1  # avoid recomputing delta_yaw from robot pose
        yaw_term.delta_yaw = torch.tensor(
            [-3.0, -0.61, -0.59, 0.0, 0.59, 0.61, 2.5, -1.5], device=raw_env.device
        )
        ok = yaw_term(raw_env, parkour_name="base_parkour", threshold=0.6).squeeze(-1)
        expected = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], device=raw_env.device)
        assert torch.equal(ok, expected), f"delta_yaw_ok asymmetric: got {ok.tolist()}, expected {expected.tolist()}"
    finally:
        yaw_term.delta_yaw = saved_yaw
        raw_env.common_step_counter = saved_step
    print("  [PASS] Regression 5: obervation_delta_yaw_ok symmetric abs() check")

    # Run 1 distillation iteration (learn_vision) loading Teacher checkpoint!
    rl_cfg.depth_encoder.num_steps_per_env = 6
    rl_cfg.max_iterations = 1
    rl_cfg.save_interval = 1
    with tempfile.TemporaryDirectory(prefix="yuzu_mjlab_student_") as tmpdir:
        runner = OnPolicyRunnerWithExtractor(env, rl_cfg.to_dict(), log_dir=tmpdir, device="cuda:0")
        # Regression 6: depth_encoder_cfg not mutated by pop() and hidden_dims respected.
        assert "backbone_class_name" in runner.depth_encoder_cfg
        assert "encoder_class_name" in runner.depth_encoder_cfg
        assert runner.alg.depth_encoder.recurrent_size == rl_cfg.depth_encoder.hidden_dims
        runner.load(teacher_ckpt, load_optimizer=False)
        assert runner.current_learning_iteration == 0
        env.episode_length_buf[0] = raw_env.max_episode_length - rl_cfg.depth_encoder.num_steps_per_env
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
        hidden = runner.alg.depth_encoder.hidden_states
        assert hidden[:, 0].count_nonzero() == 0, "New student episode inherited visual memory"
        assert hidden[:, 1].count_nonzero() > 0, "Ongoing student episode lost its visual memory"
        # Regression 7: log_vision counts depth_encoder num_steps_per_env (6), not PPO's 24.
        assert runner.tot_timesteps == 6 * 8, f"Expected tot_timesteps=48, got {runner.tot_timesteps}"
        # Regression 8: depth_encoder gradients are clipped by update_depth_actor.
        enc_grad_norm = torch.sqrt(
            sum(p.grad.detach().pow(2).sum() for p in runner.alg.depth_encoder.parameters() if p.grad is not None)
        ).item()
        assert enc_grad_norm <= runner.alg.max_grad_norm + 1e-3, (
            f"depth_encoder grad norm {enc_grad_norm} exceeded max_grad_norm {runner.alg.max_grad_norm}"
        )
        # Regression 9: get_inference_depth_policy sets depth_actor to eval().
        runner.get_inference_depth_policy(device="cuda:0")
        assert not runner.alg.depth_actor.training
        print("  [PASS] Visual memory resets, timesteps, grad clipping & eval mode verified")

        p_path, d_path = export_deploy_policy_as_jit(
            runner.alg.depth_actor,
            runner.alg.estimator,
            runner.alg.depth_encoder,
            runner.obs_normalizer,
            os.path.join(tmpdir, "exported_student"),
        )
        p_jit = torch.jit.load(p_path)
        d_jit = torch.jit.load(d_path)
        d_out = d_jit(torch.zeros(1, 58, 87), torch.zeros(1, 53))
        p_out = p_jit(torch.zeros(1, 753), d_out[:, :-2])
        assert d_out.shape == (1, 34) and p_out.shape == (1, 12)
        d_out_b2 = d_jit(torch.zeros(2, 58, 87), torch.zeros(2, 53))
        assert d_out_b2.shape == (2, 34) and torch.isfinite(d_out_b2).all()
        assert torch.isfinite(p_out).all()
        print(f"  Student learn_vision() + deploy JIT export PASSED! ({p_path}, {d_path})")

    env.close()


if __name__ == "__main__":
    test_task_registry()
    test_teacher_ppo_rollout_and_resume()
    test_goal_speed_tracks_command_throughout_episode()
    test_waypoint_and_edges_on_an_asymmetric_platform()
    test_heightfield_prism_contacts()
    teacher_ckpt = test_teacher_reset_raycast_ppo_and_export()
    test_student_camera_dr_distillation_and_export(teacher_ckpt)
    print("\nALL REGRESSION & AUDIT CHECKS PASSED!")
