# Isaac Lab 深度图训练：CUDA 非法显存访问排查教程

记录日期：2026-09-11。适用场景：本项目学生策略训练中，读取深度图并调用 torchvision Resize 时报告 `CUDA error: an illegal memory access was encountered`。

## 1. 先看结论与当前状态

这是 GPU 内核访问了无效显存地址的错误。它不同于通常的 `CUDA out of memory`（显存分配不足），也不能仅凭这条错误认定显卡损坏。

本次日志在深度图缩放操作处报告异常，但 CUDA 默认异步执行，真正出错的操作可能更早。

目前已在 `observations.py` 的两个深度图读取入口加入 `.clone().contiguous()`，保留原来的裁剪、BICUBIC 插值和归一化。这个改动用于让后续处理使用独立的连续存储，属于防御性修改，尚未通过长时间训练证明它解决了根因。

已经完成 Python 语法检查；尚未完成 GPU 复现和训练稳定性验证。语法通过不代表 CUDA 运行正确。

## 2. 如何读这次报错

关键日志：

```text
Learning iteration 53365/102000
Time elapsed: 02:13:52

observations.py, in _process_depth_image
    depth_image = self.resize_transform(depth_image[None, :]).squeeze()

torch._C._nn._upsample_bicubic2d_aa(...)
RuntimeError: CUDA error: an illegal memory access was encountered
```

调用链可以简化为：

```text
学生策略输出动作
  → env.step()
  → observation_manager.compute()
  → 读取 distance_to_camera 深度图
  → 裁剪图像
  → torchvision Resize（BICUBIC + 抗锯齿内核）
  → 检测到 CUDA 非法显存访问
```

这里能确认的是“异常在缩放调用处被报告”，不能确认“缩放内核就是第一处出错的代码”。训练运行较长时间后才失败，也不足以证明一定是缓冲区竞争或内存泄漏。

后面连续出现的 `omni.physx.fabric.plugin`、`DirectGpuHelper.cpp` 和退出清理警告，可能是 CUDA 上下文已出错后的连带失败。排查时应同时查找更早的第一条 GPU 错误，不要只盯住最后一条 PhysX 日志。

## 3. 为什么报错行可能不是真正出错行

CPU 向 GPU 提交操作后，通常不必等待 GPU 完成就继续运行。因此可能发生：

```text
CPU：提交操作 A → 提交操作 B → 调用操作 C 时收到错误
GPU：执行操作 A → 操作 B 发生非法访问
```

Python 堆栈指向 C，实际问题却在 B。

定位时可以在启动训练前设置 `CUDA_LAUNCH_BLOCKING=1`，让 CUDA 调用同步执行，以便错误更接近实际出错位置报告。这会降低速度，也可能改变并发时序，所以不应将它当成长期修复。

## 4. 这次实际修改了什么

文件：[parkour_isaaclab/envs/mdp/observations.py](parkour_isaaclab/envs/mdp/observations.py)，类：`image_features`。

### 正常观测入口：`__call__()`

原代码：

```python
depth_images = self.camera_sensor.data.output["distance_to_camera"].squeeze(-1)
```

当前代码：

```python
depth_images = (
    self.camera_sensor.data.output["distance_to_camera"]
    .squeeze(-1)
    .clone()
    .contiguous()
)
```

### 环境重置入口：`reset()`

当前代码：

```python
depth_images = (
    self.camera_sensor.data.output["distance_to_camera"]
    .squeeze(-1)
    .clone()
    .contiguous()[env_ids]
)
```

这里先复制整批相机图像，再选取需要重置的环境。即使只重置少量环境，也会产生整批复制开销，后续可以根据性能测量决定是否优化。

### 三个操作分别有什么作用

| 操作 | 作用 | 是否改变数值 |
| --- | --- | --- |
| `squeeze(-1)` | 当最后一维为 1 时移除它，例如 `[N,H,W,1] → [N,H,W]`；通常仍共享存储 | 否 |
| `clone()` | 分配独立存储并复制数据 | 正常同步条件下不改变 |
| `contiguous()` | 保证结果布局连续；已经连续时通常直接返回原张量 | 否 |

本地 `RayCasterCamera` 实现会按环境索引写入 `distance_to_camera` 输出缓冲区。独立副本能使复制完成后的处理不再依赖源缓冲区之后的内容变化。

需要纠正一个容易误解的说法：**`clone()` 并不是跨 CUDA stream 的同步屏障。** 如果生产者仍在另一个 stream 中写入、且没有正确同步，复制本身也可能与写入重叠。它也修复不了更早发生的非法访问。本次日志尚未证明存在这种竞争。

代码中关于“防止异步更新导致失效”的注释应理解为修改意图，而不是已验证的根因结论。裁剪发生在复制之后，裁剪结果也可能再次成为非连续视图；这本身不证明错误，因为正常的 PyTorch 算子通常支持相应步长布局。

## 5. 会不会影响训练

正常同步条件下，这次复制操作不会改变深度数值、图像分辨率、策略结构、损失函数或观测更新频率。`clone()` 也不是 `detach()`，不会自动切断梯度链。

主要代价是 GPU 内存复制和临时显存占用。假设深度图为 float32，整批副本大小约为：

```text
副本字节数 = 环境数量 N × 高度 H × 宽度 W × 4
```

例如 `N=256、H=60、W=80` 时，一份整批副本约为 4.69 MiB。这只是说明计算方法，不是本次训练的实际配置，也不包含插值临时张量和内存分配器缓存。

正常观测每 5 个仿真步处理一次，重置还会另外处理图像，所以实际开销取决于并行环境数、分辨率和重置频率，需要测量 `steps/s` 与显存占用。

一般可使用结构兼容的既有 checkpoint 继续训练。恢复了哪些模型、优化器和迭代状态，取决于本项目 runner 的加载实现；仿真状态和随机数状态未必完整恢复，因此不保证逐步复现原轨迹。

## 6. 下次遇到时，按这个顺序排查

### 第一步：结束失败进程，在新进程里重启

非法访问发生后，同一个进程中的 CUDA 上下文通常已无法正常继续工作。不要捕获异常后继续训练，也不要期望 `torch.cuda.empty_cache()` 能修复它。

保留完整日志和最后一个成功保存的 checkpoint。通常先重启训练进程；只有进程重启仍持续失败，才进一步检查驱动或 GPU 状态。

### 第二步：开启同步定位，保留原训练参数

在实际运行 Isaac Lab 的容器或 Python 环境中、启动训练之前执行：

```bash
export CUDA_LAUNCH_BLOCKING=1
export HYDRA_FULL_ERROR=1
```

然后运行原来的训练命令。`HYDRA_FULL_ERROR` 用于展开 Hydra 错误信息，不负责同步 GPU。

本项目支持 `--resume`、`--load_run` 和 `--checkpoint`。以下是基于 README 学生任务名称的模板；请替换运行目录和模型文件名，并补回原命令中的其他参数：

```bash
python scripts/rsl_rl/train.py \
  --task Isaac-Extreme-Parkour-Student-Unitree-Go2-v0 \
  --seed 1 \
  --headless \
  --resume \
  --load_run '替换为已有运行目录名' \
  --checkpoint '替换为已有模型文件名.pt'
```

这里的 `python` 指能启动 Isaac Lab 的原有环境解释器，不能随意换成宿主机系统 Python。如果通过 Docker 或启动脚本运行，确认环境变量实际传入训练进程。启动后检查日志中 `Loading model checkpoint from:` 的路径。

定位结束后，正式训练前关闭同步调试：

```bash
unset CUDA_LAUNCH_BLOCKING
unset HYDRA_FULL_ERROR
```

### 第三步：根据新的第一处报错缩小范围

| 新日志的结果 | 下一步 |
| --- | --- |
| 第一处错误移到相机更新、ray casting 或 PhysX | 检查对应输入、索引、GPU 内核和更早的日志 |
| 仍在 Resize | 记录输入形状、dtype、device、stride，并单独复现缩放 |
| 开启同步后不再出现 | 可能与时序有关，但也可能尚未达到触发条件；关闭同步后继续验证 |
| 出现明确的 `CUDA out of memory` | 单独按显存不足排查，包括新增副本的开销 |

必要时可在相机读取、裁剪和 resize 前后临时插入 `torch.cuda.synchronize()`，用分段同步缩小故障区间。同步只能帮助定位，不能证明前一个可见 Python 操作就是根因。

### 第四步：检查深度图形状和内容

以下代码仅供临时调试，可放在 `_process_depth_image()` 的开头，位于原来的裁剪调用之前；尚未加入当前训练代码：

```python
print(
    "depth:", depth_image.shape, depth_image.dtype,
    depth_image.device, depth_image.stride(),
    "contiguous:", depth_image.is_contiguous(),
)
assert depth_image.ndim == 2, depth_image.shape
# 当前裁剪是 depth_image[:-2, 4:-4]
assert depth_image.shape[0] > 2 and depth_image.shape[1] > 8, depth_image.shape
print(
    "nan:", torch.isnan(depth_image).sum().item(),
    "inf:", torch.isinf(depth_image).sum().item(),
)
```

不要长期开启逐图打印和 `.item()` 检查：它们会产生大量日志并引入同步，明显影响速度。

深度图中的 `Inf` 可能表示射线没有命中物体，具体取决于传感器的裁剪配置。它可能在插值中传播出 `NaN`、影响策略输入，但 **NaN/Inf 本身不等于非法显存访问**。因此不要不加区分地用 `assert torch.isfinite(...).all()` 判断内存错误，也不要盲目替换全部异常值；先确认传感器语义，再决定如何处理。

### 第五步：一次只改变一个变量

如果错误仍指向 resize，可在独立诊断实验中比较 BICUBIC 与 BILINEAR：

```python
interpolation=torchvision.transforms.InterpolationMode.BILINEAR
```

当前代码没有做这个修改。BILINEAR 会改变深度图插值结果，因此会改变训练输入，不能称为“无影响修复”，也不能保证它更稳定。若仅某一种插值失败，应进一步检查版本组合并制作最小复现。

减少环境数也可用于缩小复现规模，但会改变负载与训练采样条件。少环境暂时不报错，并不能单独证明显存不足。不要同时改插值、环境数和软件版本，否则难以判断哪项改变起了作用。

### 第六步：记录运行环境

在训练使用的环境中执行：

```bash
nvidia-smi
python -c 'import torch, torchvision; print("torch:", torch.__version__); print("torchvision:", torchvision.__version__); print("torch CUDA:", torch.version.cuda); print("GPU:", torch.cuda.get_device_name(0))'
```

同时记录 Isaac Sim、Isaac Lab、容器镜像版本和完整启动命令。`nvidia-smi` 显示的 CUDA 版本通常反映驱动支持能力，不等于 PyTorch 实际使用的 CUDA 运行时版本。

如果不同任务或新进程也频繁失败，再检查主机驱动日志中的 Xid 等 GPU 错误，以及版本兼容性。不要仅凭本次堆栈直接升级 PyTorch 或驱动。

日志中的 `Compile with TORCH_USE_CUDA_DSA` 是编译期诊断提示。对已经安装好的 PyTorch 包，单纯设置同名环境变量通常不会启用设备端断言；它也不意味着必须首先重编译 PyTorch。

## 7. 怎样判断这次改动是否有效

先确认训练进程使用的是修改后的文件。当前本地位置为：

```text
Isaaclab_docker/Isaaclab_Parkour/parkour_isaaclab/envs/mdp/observations.py
```

日志中的容器路径为：

```text
/workspace/Isaaclab_Parkour/parkour_isaaclab/envs/mdp/observations.py
```

两者是否通过挂载对应，尚未在本次操作中核实。如果容器使用镜像内的另一份代码，本地修改不会自动生效；应在容器中确认两个读取入口都包含 `.clone().contiguous()`。

使用相同任务、环境数和训练配置，从兼容 checkpoint 启动，检查观测和损失是否正常，并对比速度、显存。先用同步模式定位，再关闭同步进行正常负载验证。

本次原日志记录运行时间约 2 小时 14 分钟。几分钟的正常运行不足以验证稳定性；应覆盖相近或更长的运行时间，必要时重复运行。单次通过原报错迭代也不能证明问题永远消失，因为恢复训练后的轨迹可能不同。

## 8. 下次反馈问题时可以填写这份记录

```text
任务和完整启动命令：
GPU / 驱动：
Isaac Sim / Isaac Lab / torch / torchvision / torch CUDA：
环境数量 / 深度图分辨率：
是否已确认运行的是修改后的文件：
checkpoint 实际加载路径：
本轮唯一修改项：
CUDA_LAUNCH_BLOCKING 是否开启：
运行时长 / 失败迭代：
第一条错误及其前后的完整日志：
输入 shape / dtype / device / stride / NaN / Inf 数量：
改动前后的 steps/s 和显存占用：
```
