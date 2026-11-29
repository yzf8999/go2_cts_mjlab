# Go2 CTS MJLab

在 [mjlab](https://github.com/mujocolab/mjlab) 中训练 Unitree Go2 的 **CTS（Concurrent Teacher-Student）** 策略。项目将 Legged Gym 中的 CTS 和 MoECTS 移植到 MuJoCo Warp，并提供本地策略回放和独立 MuJoCo Sim2Sim。

## 参考源码

- [ak1raljl/CTS_go2](https://github.com/ak1raljl/CTS_go2) 提供原始 CTS 和 MoECTS 实现，以及观测、奖励、地形和课程的参考配置。
- [ak1raljl/go2_mjlab](https://github.com/ak1raljl/go2_mjlab) 提供 Go2 的 mjlab 工程基础，包括机器人配置、任务注册和训练入口。
- [MuJoCo Menagerie 的 Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) 提供 Go2 网格。版权和许可见 [Go2 素材许可](src/assets/robots/unitree_go2/LICENSE)。

## 环境配置

使用带桌面会话的 Linux 和 Python 3.11。MuJoCo 桌面窗口依赖系统的 OpenGL 和 GLFW。正式训练使用 NVIDIA GPU，驱动需支持所安装的 PyTorch 和 Warp。CPU 可用于短训练验证及本地回放。

在源码目录中执行以下命令。

```bash
conda create -n go2_cts_mjlab python=3.11 -y
conda activate go2_cts_mjlab
python -m pip install -e .
python scripts/list_envs.py --keyword go2_cts_mjlab
```

应看到任务 `go2_cts_mjlab`。主要版本为 mjlab 1.2.0、MuJoCo 和 MuJoCo Warp 3.5.0、Warp 1.12、ONNX Runtime 1.27.0，依赖清单见 [setup.py](setup.py)。如需选择特定 CUDA 版本的 PyTorch，按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装与驱动相配的版本。可用以下命令检查 PyTorch 是否识别 CUDA。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Ubuntu 缺少系统 OpenGL 或 GLFW 库时，可安装 `libgl1` 和 `libglfw3`。打开仿真窗口的命令在本机桌面终端执行。

## 本地训练

先用 CPU 跑两轮，确认任务能启动并生成 checkpoint。

```bash
python scripts/train.py go2_cts_mjlab \
  --gpu-ids None --env.scene.num-envs 8 \
  --agent.max-iterations 2 --agent.run-name smoke
```

本地单 GPU 训练示例使用 512 个并行环境，可以按显存增加。`--gpu-ids '[0]'` 指第一张可见显卡。

```bash
python scripts/train.py go2_cts_mjlab \
  --gpu-ids '[0]' --env.scene.num-envs 512 --agent.run-name local_cts
```

默认使用 8 专家的 MoE 学生编码器。训练普通 MLP 版本时追加 `--agent.moe False`。日志和 `model_*.pt` 写入 `logs/rsl_rl/go2_cts/<时间戳>_<run-name>/`。回放使用你在本地训练生成的 checkpoint。

续训时将下面的运行目录名和 checkpoint 名替换成实际值，网络结构参数沿用原训练配置。

```bash
python scripts/train.py go2_cts_mjlab \
  --gpu-ids '[0]' --env.scene.num-envs 512 \
  --agent.resume True --agent.load-run 'RUN_DIRECTORY_NAME' \
  --agent.load-checkpoint 'model_2000.pt' --agent.max-iterations 2000
```

`--agent.max-iterations` 指这次启动要训练的轮数。续训会恢复模型、两套优化器、迭代计数和命令课程。训练标量可选用本地 TensorBoard 查看。

```bash
tensorboard --logdir logs/rsl_rl/go2_cts --host 127.0.0.1 --port 8003
```

## 本地 Play

把 `CHECKPOINT` 设为实际文件。运行后直接打开 **MuJoCo 桌面窗口**，并在 checkpoint 同目录导出 `policy.onnx`。

```bash
CHECKPOINT='logs/rsl_rl/go2_cts/RUN_DIRECTORY_NAME/model_2.pt'
python scripts/play_cts.py go2_cts_mjlab \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --device cpu --command 0.6,0.0,0.0
```

`--command` 依次指定前向速度、侧向速度和偏航角速度。要手动控制，把 `--command` 换成 `--keyboard` 并选中键盘控制窗口。`W/S` 前后，`A/D` 左右横移，`Q/E` 转向。播放会自动识别 plain CTS 和 MoECTS。

仅验证推理和导出时，可以用 `--headless-steps` 执行指定步数。

```bash
python scripts/play_cts.py go2_cts_mjlab \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --device cpu --command 0.6,0.0,0.0 --headless-steps 200
```

## 本地原生 MuJoCo Sim2Sim

先用上面的 Play 命令生成 ONNX。将 ONNX、Go2 网格和地形打包后，在独立的 MuJoCo 桌面窗口中执行学生策略。`--output` 指一个新的输出目录。

```bash
python scripts/export_cts_sim2sim.py \
  --policy "$(dirname "$CHECKPOINT")/policy.onnx" \
  --output logs/sim2sim/go2 --terrain-level 3

python scripts/sim2sim_cts.py --bundle logs/sim2sim/go2 \
  --terrain obstacles --command 0.6 0 0
```

导出时可选 0–9 级地形。可用 `--terrain` 选择 `obstacles`、`stairs_up`、`stairs_down`、`slope_up`、`slope_down`、`rough_slope`、`wave` 或 `flat`。省略 `--terrain-level` 会生成平地包。Sim2Sim 用原生 MuJoCo 在 CPU 上进行物理仿真，ONNX Runtime 计算动作。回放时可在 MuJoCo 窗口内用鼠标调整视角。

要做固定步数的终端评测，添加 `--steps`。下例在障碍地形上运行 1000 个策略步并打印速度误差、直立占比和位移。

```bash
python scripts/sim2sim_cts.py --bundle logs/sim2sim/go2 \
  --terrain obstacles --command 0.6 0 0 --steps 1000
```

## 实现与验证

- 每轮训练由教师和学生共同采样。默认教师占 75%，学生占 25%。教师使用 263 维特权观测，学生使用 5 帧、每帧 45 维的本体观测。共享 actor 和 critic 由 PPO 更新，学生编码器进行潜变量蒸馏，MoE 增加负载均衡损失。
- ONNX 输入为 `observation_history [1, 5, 45]`，历史从旧到新排列。输出为 `actions [1, 12]`。独立 Sim2Sim 在复位时清零历史，以 50 Hz 推理并以 200 Hz 更新显式 PD 力矩。
- 训练地形有 10 个等级。机器人使用 187 点高度扫描，课程根据回合内走过的距离调整难度。训练完整回合为 1252 步，评估姿态和步态时一起查看 `Metrics/` 中的直立、机身触地和速度误差。
- mjlab 侧使用 MuJoCo 高度场和盒体。摩擦按参考 PhysX 实测的材料平均规则映射，关节力矩先裁剪再乘逐电机强度。PhysX 的 restitution 随机化保留为跨引擎差异。物理状态越限会让训练退出并写入 `physics_fault_step_*.pt`。

| 位置 | 内容 |
| --- | --- |
| `src/tasks/cts/config/go2/` | CTS 任务注册、环境和训练参数 |
| `src/tasks/cts/mdp/` | 观测、奖励、命令与地形课程 |
| `src/tasks/cts/rl/` | CTS 和 MoECTS 更新、rollout、checkpoint 和 ONNX 导出 |
| `scripts/play_cts.py` | mjlab 本地 Play 和学生策略导出 |
| `scripts/export_cts_sim2sim.py` | 原生 MuJoCo 场景与 ONNX 打包 |
| `scripts/sim2sim_cts.py` | 独立 MuJoCo 本地回放和定步长评测 |

CPU 回归检查可直接运行。

```bash
python test/validate_cts.py
python test/validate_cts_contacts.py
python test/validate_cts_terrains.py
python test/validate_cts_lifecycle.py
```

对照原版 CTS 时，需要另行克隆参考仓库。若 `CTS_go2` 与本项目目录同级，执行以下命令比较 plain CTS 和 MoECTS 的动作、GAE、损失及一次参数更新。

```bash
python test/validate_cts_reference.py --reference-root ../CTS_go2/rsl_rl/rsl_rl
```

## 其他任务

源码也保留 Go2 的 `Unitree-Go2-Flat`、`Unitree-Go2-Rough`、`Unitree-Go2-PIE` 和 `Unitree-Go2-PIE-Parkour` 任务。PIE 的观测和评测见 [PIE 说明](src/tasks/pie/README.md)。动作回放脚本的 `--motion-file` 使用本地准备的动作数据。
