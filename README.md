# Go2 Extreme Parkour · mjlab

## 在训练主机上运行

在 `liunx` 上进入移植目录。项目镜像已包含陡坡高度场的 GPU 接触修正。以下命令可重建镜像并定义运行函数。

```bash
cd /home/wpx/yuzu_parkour_mjlab
docker build -t yuzu-parkour-mjlab:go2 docker
mjparkour() {
  docker run --rm --gpus all --shm-size=8g \
    -v /home/wpx/docker/mjlab/cache:/root/.cache \
    -v /home/wpx/yuzu_parkour_mjlab:/workspace/yuzu_parkour_mjlab \
    -w /workspace/yuzu_parkour_mjlab \
    --entrypoint /app/.venv/bin/python yuzu-parkour-mjlab:go2 "$@"
}
```

### 评测已有教师

```bash
teacher=logs/rsl_rl/go2_four_terrain_20261129/2026-11-29_14-59-28_distance_waypoints/model_22900.pt
mjparkour scripts/rsl_rl/play.py --evaluate --checkpoint "$teacher" --seed 17 --num_envs 160
```

每次评测覆盖沟槽、跨栏、台阶和跳石四类障碍，各有五档难度。160 个环境对应每格 8 局。每个环境只计第一个完整回合，每局最多 20 秒。输出包括走完 8 个目标的局数、平均到达目标数、平均步数、回报以及数值异常终止数。比较两个策略时，请使用同一组种子和环境数。

### 训练教师与视觉学生

```bash
mjparkour scripts/rsl_rl/train.py --task Mjlab-Extreme-Parkour-Teacher-Unitree-Go2-v0 --seed 1
mjparkour scripts/rsl_rl/train.py --task Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0 --seed 1 --checkpoint "$teacher"
```

学生从选定教师的权重开始，第一个学生检查点记为第 0 轮。续训时使用对应任务并传入 `--resume --checkpoint` 和学生或教师自己的检查点。每次运行写入 `logs/rsl_rl/<experiment_name>/` 下的新目录。可用 `--max_iterations` 指定本次更新轮数。评测学生时，在评测命令后传入 `--task Mjlab-Extreme-Parkour-Student-Unitree-Go2-v0` 并使用学生检查点。

### 回归测试

```bash
mjparkour parkour_test/test_mjlab_port.py
```

回归测试使用小批量环境检查地形边缘、电机扭矩、PPO 终止语义、教师更新、相机、学生蒸馏和 JIT 导出。临时权重写在容器内。

## 上游 Isaac Lab 项目说明

Isaaclab based Parkour locomotion 

Base model: [Extreme-Parkour](https://extreme-parkour.github.io/)

https://github.com/user-attachments/assets/aa9f7ece-83c1-404f-be50-6ae6a3ba3530


## How to install 

```
cd IsaacLab ## going to IsaacLab
```

```
https://github.com/CAI23sbP/Isaaclab_Parkour.git ## cloning this repo
```

```
cd Isaaclab_Parkour && pip3 install -e .
```

```
cd parkour_tasks && pip3 install -e .
```

## How to train policies

### 1.1. Training Teacher Policy

```
python scripts/rsl_rl/train.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-v0 --seed 1 --headless
```

### 1.2. Training Student Policy

```
python scripts/rsl_rl/train.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-v0 --seed 1 --headless
```

## How to play your policy 

### 2.1. Pretrained Teacher Policy 

Download Teacher Policy by this [link](https://drive.google.com/file/d/1JtGzwkBixDHUWD_npz2Codc82tsaec_w/view?usp=sharing)


### 2.2. Playing Teacher Policy 

```
python scripts/rsl_rl/play.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 --num_envs 16
```

[Screencast from 2025년 08월 16일 12시 43분 38초.webm](https://github.com/user-attachments/assets/ff1f58db-2439-449c-b596-5a047c526f1f)


### 2.3. Evaluation Teacher Policy

```
python scripts/rsl_rl/evaluation.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Eval-v0 
```

### 3.1 Pretrained Student Policy 

Download Student Policy by this [link](https://drive.google.com/file/d/1qter_3JZgbBcpUnTmTrexKnle7sUpDVe/view?usp=sharing)

### 3.2. Playing Student Policy 

```
python scripts/rsl_rl/play.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Play-v0 --num_envs 16
```

https://github.com/user-attachments/assets/82a5cecb-ffbf-4a46-8504-79188a147c40


### 3.3. Evaluation Student Policy

```
python scripts/rsl_rl/evaluation.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Eval-v0 
```

## How to deploy in IsaacLab

[Screencast from 2025년 08월 20일 18시 55분 01초.webm](https://github.com/user-attachments/assets/4fb1ba4b-1780-49b0-a739-bff0b95d9b66)

### 4.1. Deployment Teacher Policy 

```
python scripts/rsl_rl/demo.py --task Isaac-Extreme-Parkour-Teacher-Unitree-Go2-Play-v0 
```


### 4.2. Deployment Student Policy 

```
python scripts/rsl_rl/demo.py --task Isaac-Extreme-Parkour-Student-Unitree-Go2-Play-v0 
```

## Testing your modules

```
cd parkour_test/ ## You can test your modules in here
```

## Visualize Control (ParkourViewportCameraController)

```
press 1 or 2: Going to environment

press 8: camera forward    

press 4: camera leftward   

press 6: camera rightward   

press 5: camera backward

press 0: Use free camera (can use mouse)

press 1: Not use free camera (default)
```


## How to Deploy sim2sim or sim2real

it is a future work, i will open this repo as soon as possible

* [x] sim2sim: isaaclab to mujoco

* [ ] sim2real: isaaclab to real world

see this [repo](https://github.com/CAI23sbP/go2_parkour_deploy)


### TODO list

* [x] Opening code for training Teacher model  

* [x] Opening code for training Distillation 

* [x] Opening code for deploying policy in IsaacLab by demo: code refer [site](https://isaac-sim.github.io/IsaacLab/main/source/overview/showroom.html)  

* [x] Opening code for deploying policy by sim2sim (mujoco)

* [ ] Opening code for deploying policy in real world 

## Citation

If you use this code for your research, you **must** cite the following paper:

```
@article{cheng2023parkour,
title={Extreme Parkour with Legged Robots},
author={Cheng, Xuxin and Shi, Kexin and Agarwal, Ananye and Pathak, Deepak},
journal={arXiv preprint arXiv:2309.14341},
year={2023}
}
```

```
@article{mittal2023orbit,
   author={Mittal, Mayank and Yu, Calvin and Yu, Qinxi and Liu, Jingzhou and Rudin, Nikita and Hoeller, David and Yuan, Jia Lin and Singh, Ritvik and Guo, Yunrong and Mazhar, Hammad and Mandlekar, Ajay and Babich, Buck and State, Gavriel and Hutter, Marco and Garg, Animesh},
   journal={IEEE Robotics and Automation Letters},
   title={Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments},
   year={2023},
   volume={8},
   number={6},
   pages={3740-3747},
   doi={10.1109/LRA.2023.3270034}
}
```

```
Copyright (c) 2025, Sangbaek Park

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software …

The use of this software in academic or scientific publications requires
explicit citation of the following repository:

https://github.com/CAI23sbP/Isaaclab_Parkour
```

## contact us 

```
sbp0783@hanyang.ac.kr
```
