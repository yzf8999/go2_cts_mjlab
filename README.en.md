# Go2 CTS MJLab

[![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-57606a?style=for-the-badge)](./README.md)
[![English](https://img.shields.io/badge/English-0969da?style=for-the-badge)](./README.en.md)

Go2 CTS MJLab trains **CTS (Concurrent Teacher-Student)** and **MoECTS** policies for the Unitree Go2 in mjlab. It supports local MuJoCo desktop playback, ONNX export, and standalone MuJoCo Sim2Sim. [mjlab](https://github.com/mujocolab/mjlab)

## 1. Clone and set up the environment

Use Bash on an Ubuntu desktop with Conda installed. Run these steps in the same terminal so the shell variables carry over to later commands.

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

If you have already downloaded and extracted the source, install the system dependencies above, open the directory containing `setup.py`, and continue from `conda create`. After installation, the task list should include `go2_cts_mjlab`.

## 2. Train and save a checkpoint

This example runs 512 environments in parallel for 100,000 training iterations. Adjust the environment count and iteration count for your run.

```bash
RUN_NAME=local_cts
python scripts/train.py go2_cts_mjlab \
  --env.scene.num-envs 512 \
  --agent.max-iterations 100000 --agent.run-name "$RUN_NAME"
```

Training writes logs and checkpoints to `logs/rsl_rl/go2_cts/<timestamp>_<run-name>/`. By default, the student uses a mixture-of-experts (MoE) encoder with eight experts. To train plain CTS, add `--agent.moe False` to the training command.

## 3. Play locally and export to ONNX

In the training terminal, use `RUN_NAME` to select the checkpoint with the highest iteration number from the latest run with that name. If you already have a CTS checkpoint, you can set `CHECKPOINT` to its path directly.

```bash
CHECKPOINT="$(find logs/rsl_rl/go2_cts -maxdepth 2 -type f \
  -path "*_${RUN_NAME}/model_*.pt" | sort -V | tail -n 1)"
ls -lh "$CHECKPOINT"
```

Check the file shown above, then run Play. It opens a **MuJoCo desktop window** and exports `policy.onnx` to the checkpoint directory.

```bash
python scripts/play_cts.py go2_cts_mjlab \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --command 0.6,0.0,0.0
```

`--command` sets forward speed, lateral speed, and yaw rate in `m/s`, `m/s`, and `rad/s`, respectively. For manual control, replace `--command 0.6,0.0,0.0` with `--keyboard` and select the keyboard control window. Use `W/S` to move forward and backward, `A/D` to move sideways, and `Q/E` to turn.

## 4. Run MuJoCo Sim2Sim locally

Close the Play window and run the following commands in the same terminal. Export the ONNX policy, robot model, and level-3 terrain to a new directory, then open a standalone **native MuJoCo desktop window**.

```bash
ONNX_POLICY="$(dirname "$CHECKPOINT")/policy.onnx"
BUNDLE="logs/sim2sim/go2_$(date +%Y%m%d_%H%M%S)"

python scripts/export_cts_sim2sim.py \
  --policy "$ONNX_POLICY" --output "$BUNDLE" --terrain-level 3

python scripts/sim2sim_cts.py --bundle "$BUNDLE" \
  --terrain obstacles --command 0.6 0 0
```

Set `--terrain-level` to a level from 0 to 9 when exporting. Omit it to export a flat-ground bundle. At runtime, use `--terrain` to select `obstacles`, `stairs_up`, `stairs_down`, `slope_up`, `slope_down`, `rough_slope`, `wave`, or `flat`. Use `--terrain flat` with a flat-ground bundle. MuJoCo simulates the physics, and ONNX Runtime computes the policy actions.

## Additional commands

### Resume training

Resume from the checkpoint selected in step 3. This example trains for another 100,000 iterations. Use the environment count from the original training run and include `--agent.moe False` when resuming plain CTS.

```bash
python scripts/train.py go2_cts_mjlab \
  --env.scene.num-envs 512 \
  --agent.resume True --agent.run-name "$RUN_NAME" \
  --agent.load-run "$(basename "$(dirname "$CHECKPOINT")")" \
  --agent.load-checkpoint "$(basename "$CHECKPOINT")" \
  --agent.max-iterations 100000
```

Resuming restores the model, both optimizers, the iteration counter, and the command curriculum.

### View training curves

Start TensorBoard from the project directory and open `http://127.0.0.1:8003` in a browser on the same computer.

```bash
tensorboard --logdir logs/rsl_rl/go2_cts --host 127.0.0.1 --port 8003
```

### Headless verification

Add `--headless-steps` to run Play from the terminal and export the policy to ONNX.

```bash
python scripts/play_cts.py go2_cts_mjlab \
  --checkpoint-file "$CHECKPOINT" --num-envs 1 \
  --command 0.6,0.0,0.0 --headless-steps 200
```

Add `--steps` to evaluate Sim2Sim from the terminal. The following command runs 1,000 policy steps on the obstacle terrain exported in step 4 and reports velocity error, time spent upright, and displacement.

```bash
python scripts/sim2sim_cts.py --bundle "$BUNDLE" \
  --terrain obstacles --command 0.6 0 0 --steps 1000
```

## Reference projects

- CTS, MoECTS, and Go2 task configurations. [ak1raljl/CTS_go2](https://github.com/ak1raljl/CTS_go2)
- Go2 training environments and robot configuration for mjlab. [ak1raljl/go2_mjlab](https://github.com/ak1raljl/go2_mjlab)
- Go2 meshes from MuJoCo Menagerie. [Unitree Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) · [Go2 asset license](src/assets/robots/unitree_go2/LICENSE)

## Implementation and verification

- The teacher and student both collect rollouts each training iteration. The default split is 75% teacher and 25% student. The teacher uses 263-dimensional privileged observations. The student uses a history of five frames, with 45 observation values per frame. PPO updates the shared actor and critic. Latent distillation trains the student encoder, and MoE adds a load-balancing loss.
- The ONNX input is `observation_history [1, 5, 45]`, with frames ordered from oldest to newest. The output is `actions [1, 12]`. Standalone Sim2Sim clears the history on reset, runs inference at 50 Hz, and computes explicit PD torques at 200 Hz.
- Training uses 10 terrain levels and a 187-point height scan. The curriculum adjusts difficulty based on distance traveled within an episode. A full episode lasts 1,252 steps. Use the upright, base contact, and velocity error metrics under `Metrics/` to evaluate posture and gait.
- The terrain consists of MuJoCo heightfields and boxes. Ground contact friction is the average of the robot and ground material coefficients. Joint torques are clipped and then multiplied by each motor's strength factor. Training stops and writes `physics_fault_step_*.pt` if the physics state goes out of bounds.

| Path | Contents |
| --- | --- |
| `src/tasks/cts/config/go2/` | CTS task registration, environment configuration, and training parameters |
| `src/tasks/cts/mdp/` | Observations, rewards, commands, and terrain curriculum |
| `src/tasks/cts/rl/` | CTS and MoECTS updates, rollouts, checkpoints, and ONNX export |
| `scripts/play_cts.py` | Local playback in mjlab and student policy export |
| `scripts/export_cts_sim2sim.py` | Bundle a native MuJoCo scene with the ONNX policy |
| `scripts/sim2sim_cts.py` | Standalone MuJoCo playback and fixed-step evaluation |

Run the regression checks.

```bash
python test/validate_cts.py
python test/validate_cts_contacts.py
python test/validate_cts_terrains.py
python test/validate_cts_lifecycle.py
```

## Other tasks

The project also provides `Unitree-Go2-Flat`, `Unitree-Go2-Rough`, `Unitree-Go2-PIE`, and `Unitree-Go2-PIE-Parkour`. See the PIE documentation for observations and evaluation. The motion playback script takes a local motion file through `--motion-file`. [PIE documentation](src/tasks/pie/README.md)
