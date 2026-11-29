"""Training runner for the CTS teacher-student algorithm.

Ported from the reference ``OnPolicyRunnerCTS`` and adapted to the mjlab
``RslRlVecEnvWrapper`` interface:

- 24-step rollouts with teacher/student environment splitting
  (75% / 25% by environment index, ``i % 4 == 0`` are students).
- Teacher encoder, critic and actor share one optimizer; the student encoder
  has its own optimizer (latent distillation + MoE load balancing).
- Checkpoints persist model, both optimizers, iteration, and the environment
  step counter; inference and ONNX export use the student encoder.
"""

from __future__ import annotations

import copy
import os
import statistics
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import get_base_metadata

from src.tasks.cts.rl.algorithm import CTS, MoECTS
from src.tasks.cts.rl.models import ActorCriticCTS, ActorCriticMoECTS
from src.tasks.cts.mdp.state import TERRAIN_TYPE_NAMES, terrain_type_ids

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

NUM_OBS = 45
NUM_CRITIC_OBS = 263
NUM_ACTIONS = 12


class CtsInferencePolicy(nn.Module):
  """Student inference policy with an internal observation history buffer.

  Input is the current 45-dim observation; the policy maintains a
  ``(num_envs, history_length, 45)`` frame-major buffer (oldest to newest) and
  feeds it through the student encoder plus actor.
  """

  def __init__(self, model: ActorCriticCTS | ActorCriticMoECTS):
    super().__init__()
    self.is_moe = isinstance(model, ActorCriticMoECTS)
    self.encoder = (
      model.student_moe_encoder if self.is_moe else model.student_encoder
    )
    self.actor = model.actor
    self.history_length = model.history_length
    self._history: torch.Tensor | None = None

  def reset(self, dones: torch.Tensor | None = None) -> None:
    if self._history is not None:
      if dones is None:
        self._history.zero_()
      else:
        self._history[dones > 0] = 0.0

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    num_envs, num_obs = obs.shape
    if (
      self._history is None
      or self._history.shape[0] != num_envs
      or self._history.device != obs.device
    ):
      self._history = torch.zeros(
        (num_envs, self.history_length, num_obs),
        device=obs.device,
        dtype=obs.dtype,
      )
    self._history = torch.cat(
      [self._history[:, 1:], obs.unsqueeze(1)], dim=1
    )
    encoded = self.encoder(self._history.flatten(1))
    latent = encoded[0] if self.is_moe else encoded
    return self.actor(torch.cat([latent, obs], dim=1))


class CtsOnnxPolicy(nn.Module):
  """Stateless ONNX export policy taking the full observation history.

  Input ``(num_envs, history_length, 45)`` frame-major, oldest frame first;
  the newest frame doubles as the current observation for the actor input.
  """

  def __init__(self, model: ActorCriticCTS | ActorCriticMoECTS):
    super().__init__()
    self.is_moe = isinstance(model, ActorCriticMoECTS)
    self.encoder = (
      model.student_moe_encoder if self.is_moe else model.student_encoder
    )
    self.actor = model.actor

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    encoded = self.encoder(history.flatten(1))
    latent = encoded[0] if self.is_moe else encoded
    return self.actor(torch.cat([latent, history[:, -1]], dim=1))


class CtsOnPolicyRunner:
  """CTS training runner compatible with the mjlab train/play scripts."""

  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
      raise ValueError("CTS currently requires a single GPU: --gpu-ids '[0]'.")
    self.cfg = train_cfg
    self.device = device
    self.env = env
    self.log_dir = log_dir
    if log_dir is not None:
      self.env.unwrapped.physics_fault_dir = Path(log_dir)
    self.num_steps_per_env = train_cfg["num_steps_per_env"]
    self.save_interval = train_cfg["save_interval"]
    command_term = self.env.unwrapped.command_manager.get_term("twist")
    command_term.cfg.num_steps_per_env = self.num_steps_per_env
    self.env.unwrapped.cts_num_steps_per_env = self.num_steps_per_env

    history_length = train_cfg["history_length"]
    policy_cfg = dict(train_cfg["policy"])
    moe = bool(train_cfg.get("moe", True))
    num_envs = self.env.num_envs

    if moe:
      # This field belongs to the plain student variant and is included in
      # the shared dataclass so CLI overrides remain discoverable.  Do not
      # pass it through to the MoE constructor.
      policy_cfg.pop("plain_student_encoder_hidden_dims", None)
      model = ActorCriticMoECTS(
        NUM_OBS,
        NUM_CRITIC_OBS,
        NUM_ACTIONS,
        num_envs,
        history_length,
        **policy_cfg,
      )
    else:
      plain_cfg = dict(policy_cfg)
      plain_cfg["student_encoder_hidden_dims"] = list(
        policy_cfg["plain_student_encoder_hidden_dims"]
      )
      plain_cfg.pop("plain_student_encoder_hidden_dims", None)
      # MoE-only architecture metadata has no meaning for the plain MLP.
      plain_cfg.pop("expert_num", None)
      model = ActorCriticCTS(
        NUM_OBS,
        NUM_CRITIC_OBS,
        NUM_ACTIONS,
        num_envs,
        history_length,
        **plain_cfg,
      )
    self.model = model.to(self.device)

    alg_cfg = dict(train_cfg["algorithm"])
    alg_cls = MoECTS if moe else CTS
    self.alg: CTS | MoECTS = alg_cls(
      model, num_envs, history_length, device=self.device, **alg_cfg
    )
    self.alg.init_storage(
      num_envs,
      self.num_steps_per_env,
      [NUM_OBS],
      [NUM_CRITIC_OBS],
      [NUM_ACTIONS],
    )

    self.history = torch.zeros(
      (num_envs, history_length, NUM_OBS), device=self.device
    )

    self.writer: SummaryWriter | None = None
    self.tot_timesteps = 0
    self.tot_time = 0.0
    self.current_learning_iteration = 0
    self.start_learning_iteration = 0

    self.env.reset()
    obs_dict = self.env.get_observations()
    self.obs = obs_dict["actor"].to(self.device)
    self.privileged_obs = obs_dict["critic"].to(self.device)

    if self.log_dir is not None:
      Path(self.log_dir).mkdir(parents=True, exist_ok=True)

  # --- Training --------------------------------------------------------------

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    if self.log_dir is not None and self.writer is None:
      self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

    if init_at_random_ep_len:
      max_len = int(self.env.max_episode_length)
      self.env.episode_length_buf = torch.randint(
        0, max_len, (self.env.num_envs,), device=self.device
      )

    # The reference Legged Gym runner inserts the reset observation into the
    # history before the first action.  Refresh it here as well so a resumed
    # ``learn()`` call starts from the wrapper's current observation.
    obs_dict = self.env.get_observations()
    self.obs = obs_dict["actor"].to(self.device)
    self.privileged_obs = obs_dict["critic"].to(self.device)
    self.history = torch.cat(
      [self.history[:, 1:], self.obs.unsqueeze(1)], dim=1
    )

    self.alg.train_mode()
    teacher_rewbuffer: deque[float] = deque(maxlen=100)
    student_rewbuffer: deque[float] = deque(maxlen=100)
    teacher_lenbuffer: deque[float] = deque(maxlen=100)
    student_lenbuffer: deque[float] = deque(maxlen=100)
    ep_infos: list[dict] = []
    cur_reward_sum = torch.zeros(
      self.env.num_envs, dtype=torch.float, device=self.device
    )
    cur_episode_length = torch.zeros(
      self.env.num_envs, dtype=torch.float, device=self.device
    )

    teacher_env_idxs = self.alg.teacher_env_idxs
    student_env_idxs = self.alg.student_env_idxs
    start_learning_iteration = self.current_learning_iteration
    self.start_learning_iteration = start_learning_iteration
    self._learning_start_time = self.tot_time
    tot_iter = start_learning_iteration + num_learning_iterations

    for it in range(start_learning_iteration, tot_iter):
      start = time.time()
      with torch.inference_mode():
        for _ in range(self.num_steps_per_env):
          actions = self.alg.act(
            self.obs, self.privileged_obs, self.history.flatten(1)
          )
          obs_dict, rewards, dones, extras = self.env.step(
            actions.to(self.env.device)
          )
          self.obs = obs_dict["actor"].to(self.device)
          self.privileged_obs = obs_dict["critic"].to(self.device)
          rewards = rewards.to(self.device)
          dones = dones.to(self.device)
          self.history[dones > 0] = 0.0
          self.history = torch.cat(
            [self.history[:, 1:], self.obs.unsqueeze(1)], dim=1
          )
          self.alg.process_env_step(rewards, dones, extras)

          if self.log_dir is not None:
            cur_reward_sum += rewards
            cur_episode_length += 1
            new_ids = (dones > 0).nonzero(as_tuple=False).flatten()
            if new_ids.numel() > 0:
              log_extra = extras.get("log") if isinstance(extras, dict) else None
              if log_extra:
                ep_infos.append({
                  **{key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                     for key, value in log_extra.items()},
                  "_episode_count": new_ids.numel(),
                })
              teacher_ids = new_ids[
                torch.isin(new_ids, teacher_env_idxs)
              ]
              student_ids = new_ids[
                torch.isin(new_ids, student_env_idxs)
              ]
              teacher_rewbuffer.extend(
                cur_reward_sum[teacher_ids].cpu().tolist()
              )
              teacher_lenbuffer.extend(
                cur_episode_length[teacher_ids].cpu().tolist()
              )
              student_rewbuffer.extend(
                cur_reward_sum[student_ids].cpu().tolist()
              )
              student_lenbuffer.extend(
                cur_episode_length[student_ids].cpu().tolist()
              )
              cur_reward_sum[new_ids] = 0
              cur_episode_length[new_ids] = 0

      collection_time = time.time() - start
      start = time.time()
      self.alg.compute_returns(
        self.privileged_obs, self.history.flatten(1)
      )
      loss_dict = self.alg.update()
      learn_time = time.time() - start
      self.current_learning_iteration = it + 1
      self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
      self.tot_time += collection_time + learn_time

      if self.log_dir is not None and self.writer is not None:
        self._log(
          it,
          tot_iter,
          collection_time,
          learn_time,
          loss_dict,
          ep_infos,
          teacher_rewbuffer,
          student_rewbuffer,
          teacher_lenbuffer,
          student_lenbuffer,
        )
      ep_infos.clear()

      if (
        self.log_dir is not None
        and self.current_learning_iteration % self.save_interval == 0
      ):
        self.save(os.path.join(
          self.log_dir, f"model_{self.current_learning_iteration}.pt"
        ))

    if self.log_dir is not None:
      self.save(
        os.path.join(
          self.log_dir, f"model_{self.current_learning_iteration}.pt"
        )
      )
    if self.writer is not None:
      self.writer.flush()

  def _log(
    self,
    it: int,
    tot_iter: int,
    collection_time: float,
    learn_time: float,
    loss_dict: dict[str, float],
    ep_infos: list[dict],
    teacher_rewbuffer: deque[float],
    student_rewbuffer: deque[float],
    teacher_lenbuffer: deque[float],
    student_lenbuffer: deque[float],
  ) -> None:
    """Log iteration statistics to tensorboard and the terminal.

    Mirrors ``OnPolicyRunnerCTS.log`` from the go2_cts reference: same
    tensorboard tag names (including ``/time`` variants and the ``Terrain/``
    group) and the same framed terminal report with all episode metrics.
    """
    assert self.writer is not None
    iteration_time = collection_time + learn_time
    mean_std = self.model.std.mean().item()
    fps = int(self.num_steps_per_env * self.env.num_envs / iteration_time)

    # Episode metrics (mean over the episodes finished this iteration).
    ep_string = ""
    for terrain_key, terrain_value in self._terrain_level_stats():
      self.writer.add_scalar(f"Terrain/{terrain_key}", terrain_value, it)
      ep_string += (
        f"{f'Mean episode {terrain_key}:':>35} {terrain_value:.4f}\n"
      )
    if ep_infos:
      episode_count = sum(info["_episode_count"] for info in ep_infos)
      self.writer.add_scalar("Train/completed_episodes", episode_count, it)
      for key in sorted(set().union(*(info.keys() for info in ep_infos)) - {"_episode_count"}):
        values = []
        weights = []
        for info in ep_infos:
          if key not in info:
            continue
          value = info[key]
          if isinstance(value, torch.Tensor):
            if value.numel() != 1:
              continue
            value = value.item()
          if isinstance(value, (int, float)):
            values.append(float(value))
            weights.append(info["_episode_count"])
        if not values:
          continue
        if key.startswith("Episode_Termination/"):
          # mjlab's raw value is a count among that step's reset envs.
          # Report a fraction among completed episodes, rather than a
          # misleading average of counts that can exceed one.
          tag = f"Termination/{key.rsplit('/', 1)[-1]}_fraction"
          value = sum(values) / sum(weights)
          self.writer.add_scalar(tag, value, it)
          ep_string += f"{tag + ':':>35} {value:.6g}\n"
          continue
        value = sum(v * n for v, n in zip(values, weights)) / sum(weights)
        # Mirror the go2_cts reference naming: mjlab reports
        # "Episode_Reward/<name>", the reference uses "rew_<name>".
        tag_key = (
          f"rew_{key.rsplit('/', 1)[-1]}"
          if key.startswith("Episode_Reward/")
          else key
        )
        if key.startswith("Episode_Metrics/"):
          self.writer.add_scalar(f"Metrics/{key.split('/', 1)[1]}", value, it)
        elif "terrain" in key:
          self.writer.add_scalar(f"Terrain/{key}", value, it)
        else:
          self.writer.add_scalar(f"Episode/{tag_key}", value, it)
        ep_string += f"{f'Mean episode {tag_key}:':>35} {value:.6g}\n"

    # Losses.
    self.writer.add_scalar(
      "Loss/value_function", loss_dict.get("value_function", 0.0), it
    )
    self.writer.add_scalar(
      "Loss/surrogate", loss_dict.get("surrogate", 0.0), it
    )
    self.writer.add_scalar(
      "Loss/entropy", loss_dict.get("entropy", 0.0), it
    )
    self.writer.add_scalar("Loss/latent", loss_dict.get("latent", 0.0), it)
    if isinstance(self.alg, MoECTS):
      self.writer.add_scalar(
        "Loss/load_balance", loss_dict.get("load_balance", 0.0), it
      )
    self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, it)
    self.writer.add_scalar("Policy/mean_noise_std", mean_std, it)
    self.writer.add_scalar("Perf/total_fps", fps, it)
    self.writer.add_scalar("Perf/collection time", collection_time, it)
    self.writer.add_scalar("Perf/learning_time", learn_time, it)
    if teacher_rewbuffer:
      self.writer.add_scalar(
        "Train/mean_teacher_reward", statistics.mean(teacher_rewbuffer), it
      )
      self.writer.add_scalar(
        "Train/mean_teacher_episode_length",
        statistics.mean(teacher_lenbuffer),
        it,
      )
      self.writer.add_scalar(
        "Train/mean_teacher_reward/time",
        statistics.mean(teacher_rewbuffer),
        self.tot_time,
      )
      self.writer.add_scalar(
        "Train/mean_teacher_episode_length/time",
        statistics.mean(teacher_lenbuffer),
        self.tot_time,
      )
    if student_rewbuffer:
      self.writer.add_scalar(
        "Train/mean_student_reward", statistics.mean(student_rewbuffer), it
      )
      self.writer.add_scalar(
        "Train/mean_student_episode_length",
        statistics.mean(student_lenbuffer),
        it,
      )
      self.writer.add_scalar(
        "Train/mean_student_reward/time",
        statistics.mean(student_rewbuffer),
        self.tot_time,
      )
      self.writer.add_scalar(
        "Train/mean_student_episode_length/time",
        statistics.mean(student_lenbuffer),
        self.tot_time,
      )

    # Terminal report, formatted like the go2_cts reference.
    width = 80
    pad = 35
    elapsed_iters = self.current_learning_iteration - self.start_learning_iteration
    eta = (
      (self.tot_time - getattr(self, "_learning_start_time", 0.0))
      / elapsed_iters * max(tot_iter - self.current_learning_iteration, 0)
      if elapsed_iters > 0
      else 0.0
    )
    header = (
      f" \033[1m Learning iteration "
      f"{self.current_learning_iteration}/{tot_iter} \033[0m "
    )
    log_string = (
      f"{'#' * width}\n"
      f"{header.center(width, ' ')}\n\n"
      f"{'Computation:':>{pad}} {fps:.0f} steps/s "
      f"(collection: {collection_time:.3f}s, learning {learn_time:.3f}s)\n"
      f"{'Value function loss:':>{pad}} {loss_dict.get('value_function', 0.0):.4f}\n"
      f"{'Surrogate loss:':>{pad}} {loss_dict.get('surrogate', 0.0):.4f}\n"
      f"{'Entropy loss:':>{pad}} {loss_dict.get('entropy', 0.0):.4f}\n"
      f"{'Latent loss:':>{pad}} {loss_dict.get('latent', 0.0):.6g}\n"
    )
    if isinstance(self.alg, MoECTS):
      log_string += (
        f"{'Load balance loss:':>{pad}} {loss_dict.get('load_balance', 0.0):.6g}\n"
      )
    log_string += f"{'Mean action noise std:':>{pad}} {mean_std:.2f}\n"
    if teacher_rewbuffer:
      log_string += (
        f"{'Mean teacher reward:':>{pad}} {statistics.mean(teacher_rewbuffer):.2f}\n"
        f"{'Mean teacher episode length:':>{pad}} {statistics.mean(teacher_lenbuffer):.2f}\n"
      )
    if student_rewbuffer:
      log_string += (
        f"{'Mean student reward:':>{pad}} {statistics.mean(student_rewbuffer):.2f}\n"
        f"{'Mean student episode length:':>{pad}} {statistics.mean(student_lenbuffer):.2f}\n"
      )
    log_string += ep_string
    log_string += (
      f"{'-' * width}\n"
      f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
      f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
      f"{'Total time:':>{pad}} {self.tot_time:.2f}s\n"
      f"{'ETA:':>{pad}} {eta:.1f}s\n"
    )
    print(log_string)

  def _terrain_level_stats(self) -> list[tuple[str, float]]:
    """Mean terrain level per sub-terrain type, like the go2_cts reference.

    Returns ``[("terrain_level_all", mean), ("terrain_level_<name>", mean),
    ...]`` for the current environment assignment.
    """
    env = self.env.unwrapped
    terrain = env.scene.terrain
    if terrain is None or not hasattr(terrain, "terrain_levels"):
      return []
    levels = terrain.terrain_levels.float()
    stats: list[tuple[str, float]] = [
      ("terrain_level_all", levels.mean().item())
    ]
    terrain_cfg = env.cfg.scene.terrain
    if terrain_cfg is None or terrain_cfg.terrain_generator is None:
      return stats
    type_ids = terrain_type_ids(env)
    if type_ids is None:
      return stats
    for type_id, name in enumerate(TERRAIN_TYPE_NAMES):
      mask = type_ids == type_id
      if mask.any():
        stats.append(
          (f"terrain_level_{name}", levels[mask].mean().item())
        )
    return stats

  # --- Checkpointing ----------------------------------------------------------

  def save(self, path: str, infos=None) -> None:
    env = self.env.unwrapped
    env_state = {
      "common_step_counter": env.common_step_counter,
      "command_curriculum": env.command_manager.get_term(
        "twist"
      ).curriculum_state_dict(),
    }
    infos = {**(infos or {}), "env_state": env_state}
    torch.save(
      {
        "model_state_dict": self.model.state_dict(),
        "optimizer1_state_dict": self.alg.optimizer1.state_dict(),
        "optimizer2_state_dict": self.alg.optimizer2.state_dict(),
        "iter": self.current_learning_iteration,
        "runner_cfg": copy.deepcopy(self.cfg),
        "total_timesteps": self.tot_timesteps,
        "total_time": self.tot_time,
        "infos": infos,
      },
      path,
    )

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    options = {"model": True, "optimizer": True, "iteration": True}
    options.update(load_cfg or {})
    loaded_dict = torch.load(
      path, map_location=map_location, weights_only=False
    )
    if options["model"]:
      self.model.load_state_dict(loaded_dict["model_state_dict"], strict=strict)
    if options["optimizer"] and "optimizer1_state_dict" in loaded_dict:
      self.alg.optimizer1.load_state_dict(loaded_dict["optimizer1_state_dict"])
      self.alg.learning_rate = self.alg.optimizer1.param_groups[0]["lr"]
    if options["optimizer"] and "optimizer2_state_dict" in loaded_dict:
      self.alg.optimizer2.load_state_dict(loaded_dict["optimizer2_state_dict"])
    infos = loaded_dict.get("infos") or {}
    if options["iteration"]:
      self.current_learning_iteration = loaded_dict["iter"]
      self.tot_timesteps = loaded_dict.get("total_timesteps", 0)
      self.tot_time = loaded_dict.get("total_time", 0.0)
      if "env_state" in infos:
        env = self.env.unwrapped
        env_state = infos["env_state"]
        env.common_step_counter = env_state["common_step_counter"]
        if "command_curriculum" in env_state:
          command = env.command_manager.get_term("twist")
          command.load_curriculum_state_dict(env_state["command_curriculum"])
          # The wrapper's initial reset used the default command ranges.
          # Apply restored ranges to the first observations as well.
          command.reset(None)
          env.obs_buf = env.observation_manager.compute(update_history=True)
    return infos

  # --- Inference / deployment -------------------------------------------------

  def get_inference_policy(self, device: str | None = None) -> CtsInferencePolicy:
    self.model.eval()
    policy = CtsInferencePolicy(self.model)
    if device is not None:
      policy = policy.to(device)
    return policy

  def export_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    os.makedirs(path, exist_ok=True)
    # Export a deep copy: CtsOnnxPolicy shares the encoder/actor modules with
    # the training model, so moving it to CPU in-place would also move the
    # inference policy and break subsequent playback on GPU.
    onnx_model = CtsOnnxPolicy(copy.deepcopy(self.model)).to("cpu").eval()
    dummy_history = torch.zeros(
      (1, self.model.history_length, NUM_OBS), device="cpu"
    )
    torch.onnx.export(
      onnx_model,
      dummy_history,
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=["observation_history"],
      output_names=["actions"],
      dynamic_axes={},
      dynamo=False,
    )

  def get_policy_metadata(self, run_path: str = "local") -> dict:
    env: ManagerBasedRlEnv = self.env.unwrapped
    metadata = get_base_metadata(env, run_path)
    metadata.update(
      {
        "policy_type": "cts",
        "student_encoder": (
          "moe" if isinstance(self.model, ActorCriticMoECTS) else "mlp"
        ),
        "history_length": str(self.model.history_length),
        "observation_history_layout": "frame-major",
        "observation_history_order": "oldest-to-newest",
        "policy_inputs": (
          f"observation_history [1, {self.model.history_length}, {NUM_OBS}]"
        ),
        "policy_outputs": "actions [1, 12]",
        "policy_dt_s": str(env.step_dt),
        "observation_noise": (
          "uniform_angular_velocity_0.05_gravity_0.05_dof_pos_0.01_"
          "dof_vel_0.075_actions_0.0"
        ),
        "latent_policy_mode": "mean",
      }
    )
    return metadata

  def add_git_repo_to_log(self, repo_file_path: str) -> None:
    """Compatibility stub; CTS logs with the local tensorboard writer."""
    del repo_file_path
