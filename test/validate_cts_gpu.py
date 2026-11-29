"""Independent GPU training/replay check; never writes to project training logs.

Run with a free GPU:
CUDA_VISIBLE_DEVICES=1 python test/validate_cts_gpu.py
"""

import argparse
import contextlib
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "disable")

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from mjlab.rl import RslRlVecEnvWrapper
from src.tasks.cts.config.go2.env_cfgs import unitree_go2_cts_env_cfg
from src.tasks.cts.config.go2.rl_cfg import unitree_go2_cts_runner_cfg
from src.tasks.cts.mdp import events
from src.tasks.cts.mdp.observations import base_height
from src.tasks.cts.mdp.state import reference_step_dt
from src.tasks.cts.rl.runner import CtsOnPolicyRunner

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--output", type=Path,
                    default=Path(tempfile.gettempdir()) / "cts_gpu_validation.json")
args = parser.parse_args()
torch.set_num_threads(1)
torch.manual_seed(91)
cfg = unitree_go2_cts_env_cfg()
cfg.scene.num_envs = 128
cfg.seed = 91
agent = asdict(unitree_go2_cts_runner_cfg())
agent["seed"] = 91
results = {}
with tempfile.TemporaryDirectory(prefix="cts_fixed_gpu_") as directory:
  # Keep the production network, rewards, 5 epochs and 4 minibatches.
  with contextlib.redirect_stdout(io.StringIO()):
    raw = cfg.class_type(cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent["clip_actions"])
    runner = CtsOnPolicyRunner(env, agent, directory, device="cuda:0")
  print("GPU environment ready: 128 envs, full 10x20 terrain, default MoECTS", flush=True)
  with open(Path(directory) / "training.txt", "w") as log, contextlib.redirect_stdout(log):
    runner.learn(60, init_at_random_ep_len=False)
  runner.writer.flush()
  a = EventAccumulator(directory, size_guidance={"scalars": 0})
  a.Reload()
  for key in a.Tags()["scalars"]:
    assert all(math.isfinite(x.value) for x in a.Scalars(key)), key
  for who in ("teacher", "student"):
    key = "Train/mean_" + who + "_episode_length"
    assert all(x.value == 1252. for x in a.Scalars(key)), (key, a.Scalars(key))
    results[who + "_episode_length"] = a.Scalars(key)[-1].value
  assert all(x.value == 1. for x in a.Scalars("Termination/time_out_fraction"))
  assert all(x.value == 1. for x in a.Scalars("Metrics/finite_state_fraction"))
  for key in ("Metrics/base_contact_fraction", "Metrics/upright_fraction"):
    assert all(0. <= x.value <= 1. for x in a.Scalars(key)), key
  for optimizer in (runner.alg.optimizer1, runner.alg.optimizer2):
    for state in optimizer.state.values():
      for value in state.values():
        if isinstance(value, torch.Tensor):
          assert torch.isfinite(value).all().item()
  assert all(torch.isfinite(p).all().item() for p in runner.model.parameters())
  assert raw.common_step_counter == 60 * 24
  results.update(training_updates=60, training_env_steps=60*24*128,
                 training_scalar_count=len(a.Tags()["scalars"]),
                 all_training_scalars_finite=True, optimizer_states_finite=True,
                 epochs=agent["algorithm"]["num_learning_epochs"],
                 minibatches=agent["algorithm"]["num_mini_batches"])
  print("PASS: 60 updates crossed real full timeouts; losses, model and optimizers finite", flush=True)
  if args.checkpoint:
    runner.load(str(args.checkpoint), load_cfg={"optimizer": False}, map_location="cuda:0")
    terrain = raw.scene.terrain
    # Exercise every difficulty row, including higher rows than the initial
    # curriculum allows. Suppress the old episode's curriculum once at reset.
    terrain.terrain_levels.copy_(torch.arange(128, device="cuda:0") % 10)
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    with torch.inference_mode(), patch.object(raw.curriculum_manager, "compute"):
      obs = env.reset()[0]["actor"]
    policy = runner.get_inference_policy(device="cuda:0")
    expected_pushes, bad_pushes = [0], [0]
    original_push = events.push_robots
    push_period = math.ceil(4.0 / reference_step_dt(raw))
    def checked_push(env, ids, *args, **kwargs):
      if len(ids):
        expected_pushes[0] += len(ids)
        bad_pushes[0] += int((env.episode_length_buf[ids] % push_period != 0).sum().item())
      return original_push(env, ids, *args, **kwargs)
    samples, max_height = 0, -float("inf")
    with torch.inference_mode(), patch.object(events, "push_robots", side_effect=checked_push):
      for step in range(1500):
        obs_dict, rewards, dones, extras = env.step(policy(obs))
        obs = obs_dict["actor"]
        policy.reset(dones)
        assert all(torch.isfinite(value).all().item() for value in obs_dict.values())
        assert torch.isfinite(rewards).all().item()
        assert torch.isfinite(raw.scene["terrain_scan"].data).all().item()
        max_height = max(max_height, base_height(raw).max().item())
        samples += 128
        if (step+1) % 300 == 0:
          print("replay", step+1, "steps; height table queries finite", flush=True)
    assert bad_pushes[0] == 0
    results.update(checkpoint=str(args.checkpoint), replay_samples=samples,
                   replay_rows=list(range(10)), replay_all_height_queries_finite=True,
                   replay_max_base_height=max_height, replay_push_env_count=expected_pushes[0],
                   replay_pushes_off_schedule=bad_pushes[0], replay_all_observations_finite=True)
  runner.writer.close()
  env.close()
args.output.write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2), flush=True)
