"""Register Go2 Extreme Parkour Teacher & Student tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from .agents.rsl_student_ppo_cfg import unitree_go2_parkour_student_rl_cfg
from .agents.rsl_teacher_ppo_cfg import unitree_go2_parkour_teacher_rl_cfg
from .parkour_student_cfg import unitree_go2_student_parkour_env_cfg
from .parkour_teacher_cfg import unitree_go2_teacher_parkour_env_cfg

register_mjlab_task(
    task_id="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0",
    env_cfg=unitree_go2_teacher_parkour_env_cfg(play=False),
    play_env_cfg=unitree_go2_teacher_parkour_env_cfg(play=True),
    rl_cfg=unitree_go2_parkour_teacher_rl_cfg(),
)

register_mjlab_task(
    task_id="Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0",
    env_cfg=unitree_go2_teacher_parkour_env_cfg(eval_mode=True),
    play_env_cfg=unitree_go2_teacher_parkour_env_cfg(play=True),
    rl_cfg=unitree_go2_parkour_teacher_rl_cfg(),
)

register_mjlab_task(
    task_id="Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0",
    env_cfg=unitree_go2_student_parkour_env_cfg(play=False),
    play_env_cfg=unitree_go2_student_parkour_env_cfg(play=True),
    rl_cfg=unitree_go2_parkour_student_rl_cfg(),
)

register_mjlab_task(
    task_id="Mjlab-Extreme-Parkour-Student-Unitree-Go2-Eval-v0",
    env_cfg=unitree_go2_student_parkour_env_cfg(eval_mode=True),
    play_env_cfg=unitree_go2_student_parkour_env_cfg(play=True),
    rl_cfg=unitree_go2_parkour_student_rl_cfg(),
)
