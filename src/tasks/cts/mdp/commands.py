"""CTS velocity command term.

1:1 port of the command logic from the leggedgym CTS reference
(``go2_cts.py`` / ``go2_cts_config.py``): dynamic resampling with a
distance-based lower bound, limit-velocity commands, a zero-command
curriculum, per-terrain command ranges and a command-range curriculum.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from src.tasks.cts.mdp.state import curriculum_scale, reference_step_dt, terrain_type_ids

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


#: Environment steps per PPO iteration. Keep in sync with the runner config.
NUM_STEPS_PER_ENV = 24


def _sample_disjoint_intervals(
  env_ids: torch.Tensor,
  limit_bound: torch.Tensor,
  cfg_min: torch.Tensor,
  cfg_max: torch.Tensor,
) -> torch.Tensor:
  """Sample uniformly from [cfg_min, -limit_bound] U [limit_bound, cfg_max]."""
  width_neg = torch.nn.functional.relu(-limit_bound - cfg_min)
  width_pos = torch.nn.functional.relu(cfg_max - limit_bound)
  total_width = width_neg + width_pos + 1e-6
  u = torch.rand(len(env_ids), device=env_ids.device) * total_width
  samples = torch.where(
    u < width_neg,
    cfg_min + u,
    cfg_max - width_pos + (u - width_neg),
  )
  return samples


@dataclass(kw_only=True)
class CtsCommandCfg(CommandTermCfg):
  """Configuration for the CTS velocity command term.

  ``resampling_time_range`` is kept from :class:`CommandTermCfg` but is not
  used: the CTS term drives its own resampling timer to stay 1:1 with the
  reference implementation.
  """

  resampling_time: float = 5.0
  """Seconds between command resamples."""

  terrain_length: float = 8.0
  """Length of one terrain patch (m)."""

  ranges: dict[str, list[float]] | None = None
  """Initial command ranges: lin_vel_x, lin_vel_y, ang_vel_yaw."""

  num_steps_per_env: int = NUM_STEPS_PER_ENV
  """Environment steps per PPO iteration; drives curriculum updates."""

  dynamic_resample_commands: bool = True
  """Sample commands above a distance-derived lower bound."""

  limit_vel_prob: float = 0.2
  """Probability of sampling a limit-velocity command."""

  limit_vel_invert_when_continuous: bool = True
  """Invert the previous limit command instead of resampling it."""

  limit_vel: dict[str, list[int]] | None = None
  """Options {-1, 0, 1} per command axis for limit commands."""

  zero_command_curriculum: dict[str, float] | None = None
  """{'start_iter', 'end_iter', 'start_value', 'end_value'} curriculum for the
  probability of zero commands."""

  limit_ang_vel_at_zero_command_prob: float = 0.2
  """Probability of adding a limit yaw command to a zero command."""

  command_range_curriculum: list[dict] | None = None
  """Command range updates at specific training iterations."""

  terrain_max_command_ranges: list[dict] | None = None
  """Per terrain type maximum command ranges (ordered by terrain type id)."""

  def build(self, env: ManagerBasedRlEnv) -> "CtsCommandTerm":
    return CtsCommandTerm(self, env)


class CtsCommandTerm(CommandTerm):
  """CTS velocity commands: [lin_vel_x, lin_vel_y, ang_vel_yaw]."""

  cfg: CtsCommandCfg

  def __init__(self, cfg: CtsCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene["robot"]
    self.dt = reference_step_dt(env)
    self.resampling_steps = cfg.resampling_time / self.dt

    self.commands = torch.zeros(self.num_envs, 3, device=self.device)
    self.commands_resampling_step = torch.zeros(
      self.num_envs, device=self.device
    )
    self.commands_xy_accumulation = torch.zeros(
      self.num_envs, 2, device=self.device
    )
    self.last_is_limit_vel = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )

    # Command ranges: shared tensors expanded per environment.
    self.command_ranges: dict[str, list[float]] = {
      key: list(cfg.ranges[key])
      for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
    }
    self.max_lin_vel = self._compute_max_lin_vel()
    self._init_env_command_ranges()

    # Command range curriculum (sorted descending by iteration).
    self.command_range_curriculum = sorted(
      list(cfg.command_range_curriculum or ()),
      key=lambda entry: entry["iter"],
      reverse=True,
    )
    self.command_range_start: dict[str, list[float]] | None = None

    self.zero_command_proba = 0.0
    self.limit_vel_comb = torch.tensor(
      list(product(*(cfg.limit_vel[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")))),
      device=self.device,
    )

    # Shared environment bookkeeping for the terrain curriculum.
    if not hasattr(env, "cts_max_move_distance"):
      env.cts_max_move_distance = torch.zeros(
        self.num_envs, device=self.device
      )
    if not hasattr(env, "cts_zero_command_proba"):
      env.cts_zero_command_proba = 0.0
    if not hasattr(env, "cts_num_steps_per_env"):
      env.cts_num_steps_per_env = cfg.num_steps_per_env

  def _compute_max_lin_vel(self) -> float:
    ranges = self.command_ranges
    return max(
      abs(ranges["lin_vel_x"][0]),
      abs(ranges["lin_vel_x"][1]),
      abs(ranges["lin_vel_y"][0]),
      abs(ranges["lin_vel_y"][1]),
    )

  def _init_env_command_ranges(self) -> None:
    """Per-environment command ranges, clamped by terrain type."""
    self.env_command_ranges = {
      key: torch.tensor(self.command_ranges[key], device=self.device)
      .repeat(self.num_envs, 1)
      for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
    }
    self._update_env_command_ranges()

  def _terrain_type_ids(self) -> torch.Tensor | None:
    return terrain_type_ids(self._env)

  def _update_env_command_ranges(self) -> None:
    """Clamp per-environment command ranges to the terrain type limits."""
    type_ids = self._terrain_type_ids()
    terrain_ranges = self.cfg.terrain_max_command_ranges
    if type_ids is None or terrain_ranges is None:
      for axis, (lower, upper) in self.command_ranges.items():
        self.env_command_ranges[axis][:, 0] = lower
        self.env_command_ranges[axis][:, 1] = upper
      return
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
      current = torch.tensor(self.command_ranges[key], device=self.device)
      for type_id in range(len(terrain_ranges)):
        entry = terrain_ranges[type_id]
        if entry is None:
          continue
        terrain_lo, terrain_hi = entry[key]
        env_ids = (type_ids == type_id).nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
          continue
        self.env_command_ranges[key][env_ids, 0] = max(terrain_lo, current[0].item())
        self.env_command_ranges[key][env_ids, 1] = min(terrain_hi, current[1].item())

  def _update_command_ranges(self) -> None:
    """Linearly interpolate command ranges towards the active target."""
    if not self.command_range_curriculum:
      return
    current_iter = self._env.common_step_counter // self.cfg.num_steps_per_env
    entry = self.command_range_curriculum[-1]
    if current_iter < entry["iter"]:
      return
    duration = entry.get("duration", 0)
    progress = (
      1.0
      if duration <= 0
      else min(1.0, (current_iter - entry["iter"]) / float(duration))
    )
    if self.command_range_start is None:
      self.command_range_start = {
        key: list(self.command_ranges[key])
        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
      }
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
      start = self.command_range_start[key]
      self.command_ranges[key] = [
        start[0] + (entry[key][0] - start[0]) * progress,
        start[1] + (entry[key][1] - start[1]) * progress,
      ]
    self.max_lin_vel = self._compute_max_lin_vel()
    self._update_env_command_ranges()
    if progress >= 1.0:
      self.command_range_curriculum.pop()
      self.command_range_start = None
      print(
        f"Command range reached target at iter {current_iter}: "
        f"{self.command_ranges}"
      )

  def _get_curriculum_scale(self, config: dict[str, float]) -> float:
    current_iter = self._env.common_step_counter // self.cfg.num_steps_per_env
    return curriculum_scale(config, current_iter)

  def _resample_command(
    self, env_ids: torch.Tensor, *, episode_length: torch.Tensor | None = None
  ) -> None:
    """Port of ``go2_cts._resample_commands``."""
    if len(env_ids) == 0:
      return
    if episode_length is None:
      episode_length = self._env.episode_length_buf[env_ids]
    remaining_dist = torch.clip(
      0.625 * self.cfg.terrain_length
      - torch.norm(self.commands_xy_accumulation[env_ids], dim=1)
      * self.cfg.resampling_time,
      min=0.0,
    )
    self.commands_resampling_step[env_ids] = self.resampling_steps

    if self.cfg.dynamic_resample_commands:
      episode_remaining = (
        self._env.max_episode_length - episode_length + 1e-9
      )
      vel_low_bound = torch.clip(
        remaining_dist / (episode_remaining * self.dt), min=0.0
      )
      self.commands[env_ids, 0] = _sample_disjoint_intervals(
        env_ids,
        vel_low_bound,
        self.env_command_ranges["lin_vel_x"][env_ids, 0],
        self.env_command_ranges["lin_vel_x"][env_ids, 1],
      )
      self.commands[env_ids, 1] = _sample_disjoint_intervals(
        env_ids,
        vel_low_bound,
        self.env_command_ranges["lin_vel_y"][env_ids, 0],
        self.env_command_ranges["lin_vel_y"][env_ids, 1],
      )
      r = torch.rand(len(env_ids), device=self.device)
      lower = self.env_command_ranges["ang_vel_yaw"][env_ids, 0]
      upper = self.env_command_ranges["ang_vel_yaw"][env_ids, 1]
      self.commands[env_ids, 2] = (upper - lower) * r + lower
    else:
      for index, key in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
        r = torch.rand(len(env_ids), device=self.device)
        lower = self.env_command_ranges[key][env_ids, 0]
        upper = self.env_command_ranges[key][env_ids, 1]
        self.commands[env_ids, index] = (upper - lower) * r + lower
      # Set small commands to zero.
      self.commands[env_ids, :2] *= (
        torch.norm(self.commands[env_ids, :2], dim=1) > 0.2
      ).unsqueeze(1)

    rand_prob = torch.rand(len(env_ids), device=self.device)
    min_prob, max_prob = 0.0, 0.0

    # Limit-velocity commands.
    if self.cfg.limit_vel_prob > 0.0:
      max_prob += self.cfg.limit_vel_prob
      lim_mask = (rand_prob >= min_prob) & (rand_prob < max_prob)
      lim_env_ids = env_ids[lim_mask]
      if len(lim_env_ids) > 0:
        change_env_ids = lim_env_ids
        if self.cfg.limit_vel_invert_when_continuous:
          was_limited = self.last_is_limit_vel[lim_env_ids]
          invert_ids = lim_env_ids[was_limited]
          self.commands[invert_ids, 0] *= -1.0
          self.commands[invert_ids, 1] *= -1.0
          self.commands[invert_ids, 2] *= -1.0
          change_env_ids = lim_env_ids[~was_limited]
        vel_idx = torch.randint(
          0, self.limit_vel_comb.shape[0], (len(change_env_ids),), device=self.device
        )
        lin_x = torch.where(
          self.limit_vel_comb[vel_idx, 0] == -1,
          self.env_command_ranges["lin_vel_x"][change_env_ids, 0],
          self.env_command_ranges["lin_vel_x"][change_env_ids, 1],
        )
        lin_x[self.limit_vel_comb[vel_idx, 0] == 0] = 0.0
        lin_y = torch.where(
          self.limit_vel_comb[vel_idx, 1] == -1,
          self.env_command_ranges["lin_vel_y"][change_env_ids, 0],
          self.env_command_ranges["lin_vel_y"][change_env_ids, 1],
        )
        lin_y[self.limit_vel_comb[vel_idx, 1] == 0] = 0.0
        ang_z = torch.where(
          self.limit_vel_comb[vel_idx, 2] == -1,
          self.env_command_ranges["ang_vel_yaw"][change_env_ids, 0],
          self.env_command_ranges["ang_vel_yaw"][change_env_ids, 1],
        )
        ang_z[self.limit_vel_comb[vel_idx, 2] == 0] = 0.0
        self.commands[change_env_ids, 0] = lin_x
        self.commands[change_env_ids, 1] = lin_y
        self.commands[change_env_ids, 2] = ang_z
        self.last_is_limit_vel[env_ids] = False
        self.last_is_limit_vel[lim_env_ids] = True
      else:
        self.last_is_limit_vel[env_ids] = False
      min_prob += self.cfg.limit_vel_prob

    # Zero commands.
    if self.cfg.zero_command_curriculum is not None:
      self.zero_command_proba = self._get_curriculum_scale(
        self.cfg.zero_command_curriculum
      )
      self._env.cts_zero_command_proba = self.zero_command_proba
    if self.zero_command_proba > 0.0:
      max_prob += self.zero_command_proba
      next_resampling_step = torch.clip(
        self._env.max_episode_length
        - episode_length
        - (remaining_dist / (0.8 * self.max_lin_vel * self.dt + 1e-9)),
        min=0.0,
        max=self.resampling_steps,
      )
      zero_mask = (rand_prob >= min_prob) & (rand_prob < max_prob) & (
        next_resampling_step > 0.0
      )
      zero_env_ids = env_ids[zero_mask]
      if len(zero_env_ids) > 0:
        self.commands[zero_env_ids, :2] = 0.0
        self.commands_resampling_step[zero_env_ids] = next_resampling_step[zero_mask]
        if self.cfg.limit_ang_vel_at_zero_command_prob > 0.0:
          ang_rand = torch.rand(len(zero_env_ids), device=self.device)
          add_ang_mask = ang_rand < self.cfg.limit_ang_vel_at_zero_command_prob
          add_ang_env_ids = zero_env_ids[add_ang_mask]
          if len(add_ang_env_ids) > 0:
            direction_rand = torch.rand(len(add_ang_env_ids), device=self.device)
            self.commands[add_ang_env_ids, 2] = torch.where(
              direction_rand < 0.5,
              self.env_command_ranges["ang_vel_yaw"][add_ang_env_ids, 0],
              self.env_command_ranges["ang_vel_yaw"][add_ang_env_ids, 1],
            )
      min_prob += self.zero_command_proba

    self.commands_xy_accumulation[env_ids] += self.commands[env_ids, :2]

  # --- CommandTerm interface -------------------------------------------------

  @property
  def command(self) -> torch.Tensor:
    return self.commands

  def _update_metrics(self) -> None:
    return None

  def curriculum_state_dict(self) -> dict:
    """Persist curriculum progress independently of the number of envs."""
    return copy.deepcopy({
      "command_ranges": self.command_ranges,
      "command_range_curriculum": self.command_range_curriculum,
      "command_range_start": self.command_range_start,
      "zero_command_proba": self.zero_command_proba,
    })

  def load_curriculum_state_dict(self, state: dict) -> None:
    for key, value in copy.deepcopy(state).items():
      setattr(self, key, value)
    self.max_lin_vel = self._compute_max_lin_vel()
    self._update_env_command_ranges()
    self._env.cts_zero_command_proba = self.zero_command_proba

  def _update_command(self) -> None:
    return None

  def reset(self, env_ids: torch.Tensor | None) -> dict[str, float]:
    """Reset episode command state for the given environments."""
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    if len(env_ids) == 0:
      return {}
    self.commands_resampling_step[env_ids] = self.resampling_steps
    self.commands_xy_accumulation[env_ids] = 0.0
    # mjlab clears the episode clock AFTER command_manager.reset(). CTS
    # samples the first command AFTER clearing it. Pass the new episode's
    # age explicitly without changing the terminal state other managers use.
    self._resample_command(
      env_ids, episode_length=torch.zeros_like(self._env.episode_length_buf[env_ids])
    )
    return {}

  def compute(self, dt: float) -> None:
    """Per-step command update (mirrors the reference post-physics hook)."""
    del dt  # Fixed-step environment; the reference counts steps, not time.
    if self._env.common_step_counter % self.cfg.num_steps_per_env == 0:
      self._update_command_ranges()
    self.commands_resampling_step -= 1.0
    resample_env_ids = (
      (self.commands_resampling_step <= 0.0)
      & (self._env.episode_length_buf < self._env.max_episode_length - 1)
    ).nonzero(as_tuple=False).flatten()
    if len(resample_env_ids) > 0:
      self._resample_command(resample_env_ids)

    # Track the furthest travelled distance for the terrain curriculum.
    terrain = self._env.scene.terrain
    if terrain is not None and terrain.env_origins is not None:
      distance = torch.norm(
        self.robot.data.root_link_pos_w[:, :2] - terrain.env_origins[:, :2],
        dim=1,
      )
      self._env.cts_max_move_distance = torch.maximum(
        self._env.cts_max_move_distance, distance
      )
