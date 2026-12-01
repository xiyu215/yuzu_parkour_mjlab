
from __future__ import annotations

import os
import statistics
import time
import torch
from collections import deque

import rsl_rl
from rsl_rl.env import VecEnv
try:
    from rsl_rl.modules import EmpiricalNormalization
except ImportError:
    # Older rsl_rl releases export this class from a dedicated module.
    try:
        from rsl_rl.modules.normalization import EmpiricalNormalization
    except ImportError:
        EmpiricalNormalization = None
from .actor_critic_with_encoder import ActorCriticRMA
try:
    from rsl_rl.utils import store_code_state
except ImportError:
    def store_code_state(log_dir, repositories):
        return []
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from .feature_extractors import DefaultEstimator
from .ppo_with_extractor import PPOWithExtractor 
from .distillation_with_extractor import DistillationWithExtractor 
from copy import copy 

class OnPolicyRunnerWithExtractor(OnPolicyRunner):
    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.estimator_cfg = train_cfg["estimator"]
        self.depth_encoder_cfg = train_cfg["depth_encoder"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        self.mean_hist_latent_loss = 0.
        self._configure_multi_gpu()
        if not hasattr(self, 'multi_gpu_cfg'):
            self.multi_gpu_cfg = None

        if self.alg_cfg["class_name"] == "PPOWithExtractor":
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "DistillationWithExtractor":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]
        
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs
        estimator_class = eval(self.estimator_cfg.pop("class_name"))
        estimator: DefaultEstimator = estimator_class(**self.estimator_cfg).to(self.device)
        policy_class = eval(self.policy_cfg.pop("class_name"))
        policy: ActorCriticRMA = policy_class(
                                             num_privileged_obs, self.env.num_actions, **self.policy_cfg
                                            ).to(self.device)

        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # initialize algorithm

        self.learn = self.learn_rl if self.depth_encoder_cfg is None else self.learn_vision
        if self.depth_encoder_cfg is not None:
            alg_class = eval(self.alg_cfg.pop("class_name"))
            self.alg: DistillationWithExtractor = alg_class(
                                                    policy = policy, 
                                                    estimator= estimator, 
                                                    estimator_paras= self.estimator_cfg,
                                                    depth_encoder_cfg = self.depth_encoder_cfg,
                                                    learning_rate = self.alg_cfg['learning_rate'],
                                                    policy_cfg = self.policy_cfg, 
                                                    max_grad_norm = self.alg_cfg['max_grad_norm'],
                                                    device=self.device, 
                                                    multi_gpu_cfg=self.multi_gpu_cfg
                                                    )
        else:
            self.dagger_update_freq = self.alg_cfg.pop("dagger_update_freq")
            alg_class = eval(self.alg_cfg.pop("class_name"))
            self.alg: PPOWithExtractor = alg_class(
                                                    policy, 
                                                    estimator, 
                                                    self.estimator_cfg,
                                                    **self.alg_cfg, 
                                                    device=self.device, 
                                                    multi_gpu_cfg=self.multi_gpu_cfg
                                                    )

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]

        if self.empirical_normalization:
            if EmpiricalNormalization is None:
                raise RuntimeError(
                    "empirical_normalization requires an rsl_rl EmpiricalNormalization implementation. "
                    "Install a compatible rsl-rl-lib version or disable empirical_normalization."
                )
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=1.0e8).to(
                self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
        if self.depth_encoder_cfg is None:

            self.alg.init_storage(
                self.training_type,
                self.env.num_envs,
                self.num_steps_per_env,
                [num_obs],
                [num_privileged_obs],
                [self.env.num_actions],
            )

        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.logger_type = str(self.cfg.get("logger", "tensorboard")).lower()
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]


    def train_mode(self):
        self.alg.policy.train()
        if hasattr(self.alg, "estimator") and self.alg.estimator is not None:
            self.alg.estimator.train()
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        self.alg.policy.eval()
        if hasattr(self.alg, "estimator") and self.alg.estimator is not None:
            self.alg.estimator.eval()
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def learn_rl(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        self.alg: PPOWithExtractor
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs, extras = self.env.get_observations()
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            hist_encoding = it % self.dagger_update_freq == 0

            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs, hist_encoding)
                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # perform normalization
                    obs = self.obs_normalizer(obs)
                    if self.privileged_obs_type is not None:
                        privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                    else:
                        privileged_obs = obs

                    # process the step
                    self.alg.process_env_step(rewards, dones, infos)

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop
                # compute returns
                if self.training_type == "rl":
                    self.alg.compute_returns(privileged_obs)

            # update policy
            loss_dict = self.alg.update(hist_encoding=hist_encoding)
            if hist_encoding:
                print("Updating dagger...")
                self.mean_hist_latent_loss = self.alg.update_dagger()
            loss_dict['hist_latent'] = self.mean_hist_latent_loss

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def learn_vision(self, num_learning_iterations, init_at_random_ep_len=False):
        if not isinstance(self.alg, DistillationWithExtractor):
            raise TypeError('A algorithm must be DistillationWithExtractor, not a ', self.alg)
        else:
            self.alg: DistillationWithExtractor
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs, extras = self.env.get_observations()
        additional_obs = {}
        additional_obs["delta_yaw_ok"] = extras['observations']['delta_yaw_ok'].to(self.device).reshape(-1).bool()
        additional_obs["depth_camera"] = extras["observations"]['depth_camera'].to(self.device)
        obs = obs.to(self.device)

        self.alg.policy.eval()
        self.alg.estimator.eval()
        self.alg.depth_encoder.train()
        self.alg.depth_actor.train()

        self.start_learning_iteration = copy(self.current_learning_iteration)

        ep_infos = []
        lenbuffer = deque(maxlen=100)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        start_iter = self.current_learning_iteration
        tot_iter = self.current_learning_iteration + num_learning_iterations
        num_pretrain_iter = 10
        priv_start = self.alg.num_prop + self.alg.num_scan
        priv_end = priv_start + self.alg.priv_states_dim
        depth_latent_and_yaw = None
        for it in range(start_iter, tot_iter):
            start = time.time()
            actions_buffer = []
            delta_yaw_ok_buffer = []
            yaws_buffer = []
            for _ in range(self.depth_encoder_cfg['num_steps_per_env']):
                if depth_latent_and_yaw is None or self.env.unwrapped.common_step_counter % 5 == 0:
                    obs_prop_depth = obs[:, :self.depth_encoder_cfg['num_prop']].clone()
                    obs_prop_depth[:, 6:8] = 0
                    depth_latent_and_yaw = self.alg.depth_encoder(additional_obs["depth_camera"].clone(), obs_prop_depth)  # clone is crucial to avoid in-place operation
                    yaws_buffer.append(obs[:, 6:8].detach() - 1.5 * depth_latent_and_yaw[:, -2:])
                depth_latent = depth_latent_and_yaw[:, :-2]
                yaw = 1.5 * depth_latent_and_yaw[:, -2:]
                with torch.no_grad():
                    obs_teacher = obs.clone()
                    obs_teacher[:, priv_start:priv_end] = self.alg.estimator.inference(obs_teacher[:, :self.alg.num_prop])
                    actions_teacher = self.alg.policy.act_inference(obs_teacher, hist_encoding=True, scandots_latent=None)
                    delta_yaw_ok_buffer.append(torch.nonzero(additional_obs["delta_yaw_ok"]).size(0) / additional_obs["delta_yaw_ok"].numel())
                obs_student = obs.clone()
                obs_student[additional_obs["delta_yaw_ok"], 6:8] = yaw.detach()[additional_obs["delta_yaw_ok"]]
                obs_student[:, priv_start:priv_end] = self.alg.estimator.inference(obs_student[:, :self.alg.num_prop])
                actions_student = self.alg.depth_actor(obs_student, hist_encoding=True, scandots_latent=depth_latent)
                actions_buffer.append(actions_teacher.detach() - actions_student)
                
                if it < num_pretrain_iter:
                    # Step the environment
                    obs, _, dones, infos = self.env.step(actions_teacher.detach().to(self.env.device))
                    # Move to device
                    obs, dones = (obs.to(self.device), dones.to(self.device))
                else:
                    # Step the environment
                    obs, _, dones, infos = self.env.step(actions_student.detach().to(self.env.device))
                    # Move to device
                    obs, dones = (obs.to(self.device), dones.to(self.device))
                depth_latent_and_yaw = self.alg.depth_encoder.reset_episodes(dones, depth_latent_and_yaw)
                additional_obs['delta_yaw_ok'] = infos["observations"]['delta_yaw_ok'].to(self.device).reshape(-1).bool()
                additional_obs['depth_camera'] = infos["observations"]['depth_camera'].to(self.device)
                # perform normalization
                obs = self.obs_normalizer(obs)
                if self.log_dir is not None:
                    if "episode" in infos:
                        ep_infos.append(infos["episode"])
                    elif "log" in infos:
                        ep_infos.append(infos["log"])
                    # Update episode length
                    cur_episode_length += 1
                    # Clear data for completed episodes
                    # -- common
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                    cur_episode_length[new_ids] = 0

            stop = time.time()
            collection_time = stop - start
            start = stop
            delta_yaw_ok_percentage = sum(delta_yaw_ok_buffer) / len(delta_yaw_ok_buffer)
            actions_buffer = torch.cat(actions_buffer, dim=0)
            yaws_buffer = torch.cat(yaws_buffer, dim=0)
            loss_dict = self.alg.update_depth_actor(actions_buffer, yaws_buffer)

            stop = time.time()
            learn_time = stop - start
            self.alg.depth_encoder.detach_hidden_states()
            depth_latent_and_yaw = depth_latent_and_yaw.detach()

            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log_vision(locals())
                if (it-self.start_learning_iteration < 2500 and it % self.save_interval == 0) or \
                (it-self.start_learning_iteration < 5000 and it % (2*self.save_interval) == 0) or \
                (it-self.start_learning_iteration >= 5000 and it % (5*self.save_interval) == 0):
                        self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs, width=80, pad=35):
        ep_infos = locs["ep_infos"]
        if ep_infos:
            keys = sorted({key for info in ep_infos for key in info})
            merged = {}
            for key in keys:
                values = [
                    torch.as_tensor(
                        info[key], device=self.device, dtype=torch.float32
                    ).reshape(-1)
                    for info in ep_infos
                    if key in info
                ]
                merged[key] = torch.cat(values).mean()
            locs = dict(locs, ep_infos=[merged])

        collection_size = self.num_steps_per_env * self.env.num_envs
        self.tot_timesteps += collection_size
        iteration_time = locs["collection_time"] + locs["learn_time"]
        self.tot_time += iteration_time
        fps = int(collection_size / max(iteration_time, 1e-6))

        ep_string = ""
        if locs.get("ep_infos"):
            for key in locs["ep_infos"][0]:
                vals = []
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    v = ep_info[key]
                    if not isinstance(v, torch.Tensor):
                        v = torch.tensor([float(v)], device=self.device)
                    elif v.ndim == 0:
                        v = v.unsqueeze(0)
                    vals.append(v.to(self.device, dtype=torch.float32))
                if vals:
                    mean_val = torch.mean(torch.cat(vals)).item()
                    tag = key if "/" in key else f"Episode/{key}"
                    if self.writer is not None:
                        self.writer.add_scalar(tag, mean_val, locs["it"])
                    ep_string += f"{f'{tag}:':>{pad}} {mean_val:.4f}\n"

        if self.writer is not None:
            for key, value in locs.get("loss_dict", {}).items():
                self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
            self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
            self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
            if len(locs.get("rewbuffer", [])) > 0:
                self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
                self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])

        header = f" Learning iteration {locs['it']}/{locs['tot_iter']} "
        log_string = f"{'#' * width}\n{header.center(width, ' ')}\n"
        log_string += f"{'Computation:':>{pad}} {fps} steps/s (collection: {locs['collection_time']:.3f}s, learning: {locs['learn_time']:.3f}s)\n"
        for key, value in locs.get("loss_dict", {}).items():
            log_string += f"{f'Mean {key} loss:':>{pad}} {value:.4f}\n"
        if len(locs.get("rewbuffer", [])) > 0:
            log_string += f"{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"
            log_string += f"{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"
        log_string += ep_string
        log_string += f"{'-' * width}\n{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
        print(log_string)

    def log_vision(self, locs, width=80, pad=35):
        
        steps_per_env = self.depth_encoder_cfg["num_steps_per_env"]
        collection_size = steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            keys = sorted({key for info in locs["ep_infos"] for key in info})
            for key in keys:
                vals = []
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    v = ep_info[key]
                    if not isinstance(v, torch.Tensor):
                        v = torch.tensor([float(v)], device=self.device)
                    elif v.ndim == 0:
                        v = v.unsqueeze(0)
                    vals.append(v.to(self.device, dtype=torch.float32).reshape(-1))
                if vals:
                    value = torch.mean(torch.cat(vals)).item()
                    # log to logger and terminal
                    if "/" in key:
                        if self.writer is not None:
                            self.writer.add_scalar(key, value, locs["it"])
                        ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                    else:
                        if self.writer is not None:
                            self.writer.add_scalar("Episode/" + key, value, locs["it"])
                        ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        
        fps = int(collection_size / max(locs["collection_time"] + locs["learn_time"], 1e-6))

        # -- Losses
        if self.writer is not None:
            for key, value in locs["loss_dict"].items():
                self.writer.add_scalar(f"Loss_depth/{key}", value, locs["it"])
            self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
            self.writer.add_scalar('Loss_depth/delta_yaw_ok_percent', locs['delta_yaw_ok_percentage'], locs["it"])

            self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
            self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
            self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

            if len(locs["lenbuffer"]) > 0:
                self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
                if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                    self.writer.add_scalar(
                        "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                    )
        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["lenbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Delta yaw ok percentage:':>{pad}} {locs['delta_yaw_ok_percentage']:.4f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Delta yaw ok percentage:':>{pad}} {locs['delta_yaw_ok_percentage']:.4f}\n"""

            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time / (locs['it'] - locs['start_iter'] + 1) * (
                               locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])))}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            'estimator_state_dict': self.alg.estimator.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()
        if self.depth_encoder_cfg is not None :
            saved_dict['depth_encoder_state_dict'] = self.alg.depth_encoder.state_dict()
            saved_dict['depth_actor_state_dict'] = self.alg.depth_actor.state_dict()
            saved_dict["depth_optimizer_state_dict"] = self.alg.depth_actor_optimizer.state_dict()
        else:
            saved_dict["ppo_update_counter"] = self.alg.counter
            saved_dict["optimizer_state_dict"] = self.alg.optimizer.state_dict()
            saved_dict["estimator_optimizer_state_dict"] = self.alg.estimator_optimizer.state_dict()
            saved_dict["history_optimizer_state_dict"] = self.alg.hist_encoder_optimizer.state_dict()
        # save model
        torch.save(saved_dict, path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, weights_only=False)
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        self.alg.estimator.load_state_dict(loaded_dict['estimator_state_dict'])
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        if self.empirical_normalization:
            if resumed_training:
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        is_student = self.depth_encoder_cfg is not None
        has_depth = "depth_encoder_state_dict" in loaded_dict
        if is_student:
            if has_depth:
                self.alg.depth_encoder.load_state_dict(loaded_dict["depth_encoder_state_dict"])
                self.alg.depth_actor.load_state_dict(loaded_dict["depth_actor_state_dict"])
            else:
                self.alg.depth_actor.load_state_dict(self.alg.policy.actor.state_dict())

        if load_optimizer and resumed_training and is_student == has_depth:
            if is_student:
                # Earlier student checkpoints contain only the unused PPO optimizer.
                if "depth_optimizer_state_dict" in loaded_dict:
                    self.alg.depth_actor_optimizer.load_state_dict(loaded_dict["depth_optimizer_state_dict"])
            else:
                self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
                self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
                completed = loaded_dict["iter"] + 1
                history_updates = (completed + self.dagger_update_freq - 1) // self.dagger_update_freq
                self.alg.counter = loaded_dict.get("ppo_update_counter", completed + history_updates)
                if "estimator_optimizer_state_dict" in loaded_dict:
                    self.alg.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
                if "history_optimizer_state_dict" in loaded_dict:
                    self.alg.hist_encoder_optimizer.load_state_dict(loaded_dict["history_optimizer_state_dict"])
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
            self.current_learning_iteration = loaded_dict["iter"] + 1
        return loaded_dict["infos"]

    def get_estimator_inference_policy(self, device=None):
        self.alg: PPOWithExtractor
        self.alg.estimator.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.estimator.to(device)
        return self.alg.estimator
    
    def get_depth_encoder_inference_policy(self, device=None):
        self.alg.depth_encoder.eval()
        if device is not None:
            self.alg.depth_encoder.to(device)
        return self.alg.depth_encoder

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.policy.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def get_inference_depth_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        self.alg.depth_actor.eval()
        if device is not None:
            self.alg.depth_actor.to(device)
        policy = self.alg.depth_actor
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x, hist_encoding=True, scandots_latent=None: self.alg.depth_actor(
                self.obs_normalizer(x), hist_encoding=hist_encoding, scandots_latent=scandots_latent
            )  # noqa: E731
        return policy
