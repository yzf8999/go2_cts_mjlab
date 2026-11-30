# Go2 CTS MJLab

在 mjlab 中训练 Unitree Go2 的 **CTS（Concurrent Teacher-Student）** 策略，并在本地 MuJoCo 桌面窗口里运行 Play 和 Sim2Sim。项目将 Legged Gym 中的 CTS 和 MoECTS 移植到 MuJoCo Warp。[mjlab](https://github.com/mujocolab/mjlab)

## 1. 下载源码并配置环境

以下命令以 **Ubuntu 桌面和 Bash** 为例，需要已安装 Conda。请在同一个终端里按顺序执行，后续命令会使用前面设置的变量。

```bash
sudo apt update
sudo apt install -y git libgl1 libglfw3

git clone https://github.com/yzf8999/go2_cts_mjlab.git
cd go2_cts_mjlab

conda create -n go2_cts_mjlab python=3.11 -y
conda activate go2_cts_mjlab

python -m pip install -e .
python scripts/list_envs.py --keyword go2_cts_mjlab
```

如果已经下载并解压源码，安装系统依赖后进入包含 `setup.py` 的目录，从 `conda create` 继续。安装完成后，任务列表应显示 `go2_cts_mjlab`。

## 2. 训练并生成权重

示例使用 512 个并行环境，训练 2000 轮。可按需要修改环境数和训练轮数。

```bash
RUN_NAME=local_cts
python scripts/train.py go2_cts_mjlab \
  --env.scene.num-envs 512 \
  --agent.max-iterations 2000 --agent.run-name "$RUN_NAME"
```

日志和权重写入 `logs/rsl_rl/go2_cts/<时间戳>_<训练名>/`。默认学生使用 8 专家的 MoE 编码器。训练普通 CTS 时，在训练命令末尾追加 `--agent.moe False`。

## 3. 本地 Play 并导出 ONNX

在训练用的终端里，按 `RUN_NAME` 找到最近一次同名训练中编号最大的权重。已有 CTS 权重时，也可以直接把 `CHECKPOINT` 设为该文件的实际路径。

```bash
CHECKPOINT="$(find logs/rsl_rl/go2_cts -maxdepth 2 -type f \
  -path "*_${RUN_NAME}/model_*.pt" | sort -V | tail -n 1)"
ls -lh "$CHECKPOINT"
```

确认上面列出的文件后，运行 Play。命令会打开 **MuJoCo 桌面窗口**，同时在权重所在目录导出 `policy.onnx`。

```bash
python scripts/play_cts.py go2_cts_mjlab \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --command 0.6,0.0,0.0
```

`--command` 依次设置前向速度、侧向速度和偏航角速度，单位为 `m/s`、`m/s` 和 `rad/s`。手动控制时把 `--command 0.6,0.0,0.0` 换成 `--keyboard`，选中键盘控制窗口后用 `W/S` 前后、`A/D` 横移、`Q/E` 转向。

## 4. 本地 MuJoCo Sim2Sim

关闭 Play 窗口后，在同一个终端执行。先把 ONNX、机器人模型和三级地形导出到新目录，再打开独立的 **原生 MuJoCo 桌面窗口**。

```bash
ONNX_POLICY="$(dirname "$CHECKPOINT")/policy.onnx"
BUNDLE="logs/sim2sim/go2_$(date +%Y%m%d_%H%M%S)"

python scripts/export_cts_sim2sim.py \
  --policy "$ONNX_POLICY" --output "$BUNDLE" --terrain-level 3

python scripts/sim2sim_cts.py --bundle "$BUNDLE" \
  --terrain obstacles --command 0.6 0 0
```

导出时用 `--terrain-level` 选择 0–9 级地形，省略该参数时生成平地包。运行时用 `--terrain` 选择 `obstacles`、`stairs_up`、`stairs_down`、`slope_up`、`slope_down`、`rough_slope`、`wave` 或 `flat`。使用平地包时选择 `--terrain flat`。MuJoCo 计算物理，ONNX Runtime 计算动作。

## 其他运行命令

### 从断点续训

用第 3 步选出的训练权重续训。下面的示例再训练 2000 轮。环境数沿用原训练配置，普通 CTS 继续使用 `--agent.moe False`。

```bash
python scripts/train.py go2_cts_mjlab \
  --env.scene.num-envs 512 \
  --agent.resume True --agent.run-name "$RUN_NAME" \
  --agent.load-run "$(basename "$(dirname "$CHECKPOINT")")" \
  --agent.load-checkpoint "$(basename "$CHECKPOINT")" \
  --agent.max-iterations 2000
```

续训会恢复模型、两套优化器、迭代计数和命令课程。

### 查看训练曲线

在项目目录里启动 TensorBoard，浏览器访问 `http://127.0.0.1:8003`。

```bash
tensorboard --logdir logs/rsl_rl/go2_cts --host 127.0.0.1 --port 8003
```

### 无窗口验证

Play 加 `--headless-steps` 可在终端验证推理并导出 ONNX。

```bash
python scripts/play_cts.py go2_cts_mjlab \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --command 0.6,0.0,0.0 --headless-steps 200
```

Sim2Sim 加 `--steps` 可在终端评测。下面在第 4 步导出的障碍地形上运行 1000 个策略步，打印速度误差、直立占比和位移。

```bash
python scripts/sim2sim_cts.py --bundle "$BUNDLE" \
  --terrain obstacles --command 0.6 0 0 --steps 1000
```

## 参考源码

- 原始 CTS 和 MoECTS 实现，以及观测、奖励、地形和课程配置。[ak1raljl/CTS_go2](https://github.com/ak1raljl/CTS_go2)
- Go2 在 mjlab 中的工程基础，包括机器人配置、任务注册和训练入口。[ak1raljl/go2_mjlab](https://github.com/ak1raljl/go2_mjlab)
- Go2 网格来自 MuJoCo Menagerie。[Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) · [Go2 素材许可](src/assets/robots/unitree_go2/LICENSE)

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

运行回归检查。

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
