# LP-ACRL 自动课程：与核心库的接口说明

本文档说明 `parkour_isaaclab/envs/mdp/curriculums.py` 里的 `LPAutomaticCurriculum`
是如何接进仿真循环的，重点回答一个问题：**每一步里，哪些数据是有效的、写到哪一步会被谁读到**。

参考实现：Li, Li, Hutter, *Scaling Rough Terrain Locomotion with Automatic Curriculum
Reinforcement Learning*, arXiv:2601.17428, 2026。

---

## 1. 一张图看时序

整个接口只依赖一个入口：`CurriculumManager.compute(env_ids)`。
它在 `ParkourManagerBasedRLEnv._reset_idx` 的**第一行**被调用（`parkour_manager_based_rl_env.py:253`）。

```
step()                                          parkour_manager_based_rl_env.py
  ├─ parkour_manager.compute(dt)                :117   目标点/label 更新
  ├─ episode_length_buf += 1                     :120
  ├─ termination_manager.compute()               :123   谁结束了
  ├─ reward_manager.compute(dt)                  :129   _episode_sums += 本步奖励  << 回报在这里
  └─ _reset_idx(reset_env_ids)                   :142
       ① curriculum_manager.compute(env_ids)     :253   ★ LP-ACRL 在这里
       ② scene.reset(env_ids)                   :255
       ③ parkour_manager.reset(env_ids)         :258   ParkourEvent._resample_command
       ④ event_manager.apply("reset")           :263   reset_root_state 把机器人搬过去
       ⑤ observation/action manager reset       :269,272
       ⑥ reward_manager.reset(env_ids)          :275   _episode_sums 在这里清零
       ⑦ curriculum_manager.reset(env_ids)      :278   把 ① 返回的 dict 写进 extras["log"]
       ⑧ command_manager.reset(env_ids)         :281   速度指令在这时采样
       ⑨ event/termination/recorder reset       :284-291
       ⑩ episode_length_buf[env_ids] = 0        :293
```

`ParkourManagerBasedRLEnv` 里 **curriculum 排在 reward 清零之前**，这是整个设计成立的前提。

---

## 2. 每个数据源在 ① 时刻是否可用

| 数据 | ① 时刻状态 | 为什么 |
|---|---|---|
| `env.reward_manager._episode_sums` | **刚结束那一回合的完整累加值** | ⑥ 才清零（`reward_manager.py` 里 `_episode_sums[key][env_ids] = 0.0`） |
| `env.episode_length_buf[env_ids]` | 上一回合的真实长度 | ⑩ 才清零；值为 0 说明是构造时的首次 reset |
| `env.scene.terrain.terrain_levels` / `terrain_types` | 可读可写 | ③ 会读它，④ 会用它决定出生点 |
| `env.scene.terrain.env_origins` | **对正在 reset 的 env 是旧值** | ③ 才根据新的 level/type 刷新 |
| `ParkourEvent.env_goals` / `cur_target_pos` | **旧值** | ③ 才刷新 |
| 速度指令 `command_manager.get_command()` | 上一回合的指令 | ⑧ 才重新采样 |

这就是模块里两条硬规则的原因：

- 用 `_episode_sums` 算回报，**不额外维护 buffer**；
- **不要**在课程里读 `env_origins` / `env_goals` / 当前指令，它们是上一个任务的残留。

---

## 3. 三个写入点分别被谁消费

### 3.1 写 `terrain.terrain_levels` 与 `terrain.terrain_types`（① 时刻）

```python
terrain.terrain_types[env_ids]  = col          # 列号，不是子地形索引
terrain.terrain_levels[env_ids] = level        # 0 .. num_rows-1
```

消费者是 ③ 的 `ParkourEvent._resample_command`（`parkour_event.py:133`）：

```python
self.env_origins[env_ids] = self.terrain.terrain_origins[levels[env_ids], types[env_ids]]
self.env_class[env_ids]   = self.terrain_class[levels[env_ids], types[env_ids]]
...
self.env_per_terrain_name = self.total_terrain_names[levels, types]
self.env_goals[:]         = self.terrain_goals[levels, types]  # 目标点
```

所以课程**只写这两个数组就够了**，出生点、目标点、地形名都会被 ③ 自动刷新，
不需要在课程里重复计算。④ 的 `reset_root_state` 再按刷新后的 `env_origins` 把机器人搬过去。

> **易错点：列号 vs 子地形索引**
> `terrain_generator.terrain_type[row, col]` 存的是**子地形索引**（0..5），
> 而 `terrain.terrain_types` 存的是**列号**（0..num_cols-1）。
> teacher 配置是 40 列 / 5 种类型，类型 1 占列 8-15；直接把类型索引写进 `terrain_types`
> 会让机器人跑到错误的地形上。模块里通过 `terrain_names[0, :, 0]`（第 0 行 = 每一列的类型）
> 按名字分组来得到列号。

### 3.2 关闭原有的距离课程（构造时）

`ParkourEvent._resample_command` 原本还会按"跑了多远"给 `terrain_levels ±1`。
它在 ③ 执行，晚于 ①，所以会**覆盖**课程刚写的等级。因此：

```python
if self.cfg.enable_distance_level_curriculum:   # parkour_events_cfg.py
    ...  # 距离 → move_up/move_down → terrain_levels ±1 → clip
```

`LPAutomaticCurriculum.__init__` 在 `auto_disable_distance_curriculum=True` 时把该 flag 置 False。
注意只门控了"改等级"的那一段，**刷新 `env_origins`/goals/terrain name 的那一段必须保留**。

### 3.3 写速度区间（① 时刻）

```python
command_term.set_lin_vel_x_range(env_ids, lo, hi)   # uniform_parkour_command.py
```

`UniformParkourCommand` 里维护了一对 per-env 持久区间 `vel_x_lo/vel_x_hi`，
默认值就是 `cfg.ranges.lin_vel_x`，所以不接课程时行为完全不变。`_resample_command` 改成：

```python
lo, hi = self.vel_x_lo[env_ids], self.vel_x_hi[env_ids]
self.vel_command_b[env_ids, 0] = lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)
```

消费者有两个：

- ⑧ 的 `command_manager.reset` → 回合开始时的第一次采样；
- `step()` 里的 `command_manager.compute(dt)` → 每 `resampling_time_range=(6.0, 6.0)` 秒的中途重采样。

因此区间**必须是持久的**：一回合 20 秒里会重采样约 3-4 次，如果只在 reset 时生效一次，
6 秒后就会被换回全局区间，任务空间随之失效。

---

## 4. 回报与学习进度

```python
total_return = torch.stack(list(env.reward_manager._episode_sums.values())).sum(dim=0)
```

- 这是**未经 clip** 的逐项累加（`ParkourRewardManager.compute` 只把总奖励 clip 到 ≥0，
  但 `_episode_sums` 存的是原始项），所以是"任务回报"，含负权重项。
- 用一次 `torch.stack(...).sum(0)` 算完，避免在 reset 路径上逐项分配。

每个 stage（`stage_length_steps`，按 `env.common_step_counter` 计时）：

```
R̄_ζ   = 本 stage 内 ζ 的平均回合回报
LP_ζ  = R̄_ζ(本 stage) − R̄_ζ(上 stage)
c_ζ  ∝ exp(LP_ζ / β)                      # 论文式 (7)
c    ← (1−ε)·c + ε·uniform，再 floor 到 min_prob 并归一化
```

三个实现细节（都是实测踩出来的）：

1. **首次 reset 不计入统计** —— `episode_length_buf == 0` 的那次是构造时的全局 reset，
   `_episode_sums` 全为 0，算进去会污染第一个 stage。
2. **LP 只在相邻 stage 之间定义** —— 若某个任务在 stage j 被采过、stage j+1 没被采到、
   stage j+3 又被采到，就**不能**拿 j+3 减 j 当作一次"学习进度"（那会把三个 stage 的进步
   记成一次，数值虚高）。实现里用 `_last_seen_stage` 记录每个任务最后被采的 stage，
   只有 `_last_seen_stage == stage - 1` 才认为有有效基线。
3. **样本数不足的任务靠乐观初始化重新被采到** —— `count < min_samples` 的任务给
   `max(LP) + optimism_margin`，否则 softmax 一旦把它压到接近 0 就再也采不到。
   `optimistic_init=False` 时改为保持上一轮概率（二者都不删任务，避免重归一化改变 `min_prob` 语义）。

> 注意第 3 点的副作用：任务空间很大而 `num_envs` 很小时，大量任务长期处于"未测量"状态，
> 它们全都拿同一个最高分，softmax 会被这些平票任务主导，真正的 LP 差异反而被摊平。
> 实际调参时要么让 `num_envs / num_tasks` 不太低，要么调小 `optimism_margin`。

---

## 5. 日志路径

① 返回的 dict 存在 `CurriculumManager._curriculum_state`，⑦ 时被展平成
`Curriculum/<term_name>/<key>` 写进 `extras["log"]`，再由 runner 写进 TensorBoard。

约束（`curriculum_manager.py` + runner）：

- value 只能是 Python `float`/`int` 或**单元素** tensor —— 多元素 tensor 上 `.item()` 会抛错；
- 不能返回 numpy 标量（runner 里 `torch.Tensor([value])` 会抛错）；
- 含 `/` 的 key 原样成为 TensorBoard tag，不含 `/` 的会被加上 `Episode/` 前缀。

当前输出的 key（只在 stage 切换那一步返回，其余步返回 `None`）：

```
Curriculum/lp_acrl/mean_lp              平均学习进度
Curriculum/lp_acrl/max_prob             最热任务概率（分布尖锐度）
Curriculum/lp_acrl/mean_lin_vel_cmd     本批平均指令速度
Curriculum/lp_acrl/mean_terrain_level   本批平均地形等级
```

`log_per_type_level=True` 时额外输出 `stage`、`num_tasks`、`entropy`、`visited_ratio`、
`num_floored`，以及 `p_type/<name>`、`p_level/<i>`、`p_vel/<i>`
（来自 floor 之前的 softmax，所以每个轴的和为 1）。

> 已知问题：IsaacLab 2.3.2 的 `CurriculumManager.get_active_iterable_terms` 对
> dict 返回值有 bug，**打开 GUI 的 Curriculum 调试面板会报错**。headless 训练和
> TensorBoard 不受影响。

---

## 6. 迁移到别的项目

模块只碰四个面，全部做了防御式访问：

| 接口 | 缺失时的退化行为 |
|---|---|
| `env.scene.terrain.terrain_generator_class.terrain_names` | 直接报错（地形识别是核心功能） |
| `env.scene.terrain.terrain_types` | 视为单地形 |
| `env.reward_manager._episode_sums` | 必须存在（学习信号） |
| `<command term>.set_lin_vel_x_range` | 速度维度退化为单桶，沿用全局 `ranges` |

接入只需要三步：

```python
# 1. 导出
#    parkour_isaaclab/envs/mdp/__init__.py
from .curriculums import *

# 2. 定义
@configclass
class CurriculumCfg:
    lp_acrl = curriculums.LPAutomaticCurriculumCfg(
        lin_vel_buckets=[(0.3, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 1.6)],
        temperature=1.0,
        stage_length_steps=4000,
    )

# 3. 挂到 env cfg
curriculum: CurriculumCfg = CurriculumCfg()
```

如果目标项目的 env 也是"curriculum 先于 reward 清零"的 reset 顺序，就直接可用；
如果不是，需要把 `curriculum_manager.compute()` 挪到 reward 清零之前，
或者改成用自己的 episode-return buffer 累积。
