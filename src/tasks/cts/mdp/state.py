"""Shared CTS state helpers used by several manager terms."""

from __future__ import annotations

from ctypes import c_float
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

TERRAIN_TYPE_NAMES = (
  "wave", "slope", "rough_slope", "stairs_up", "stairs_down", "obstacles", "flat",
)


def reference_step_dt(env: "ManagerBasedRlEnv") -> float:
  """Isaac Gym stores SimParams.dt as float32 before Python counts steps."""
  return c_float(env.physics_dt).value * env.cfg.decimation


def terrain_type_ids(env: "ManagerBasedRlEnv") -> torch.Tensor | None:
  """Terrain type id (sub-terrain index) per environment.

  Mirrors mjlab's deterministic column allocation: columns are assigned to
  sub-terrains via the cumulative proportions of the terrain generator.
  """
  terrain = env.scene.terrain
  if terrain is None:
    return None
  if not hasattr(terrain, "terrain_types"):
    # Plane terrain (no generator columns); leave command ranges unclamped.
    return None
  generator = env.cfg.scene.terrain.terrain_generator
  if generator is None or not generator.curriculum:
    return None
  proportions = [
    sub_cfg.proportion for sub_cfg in generator.sub_terrains.values()
  ]
  total = sum(proportions) or 1.0
  normalized = torch.tensor(proportions, dtype=torch.float64) / total
  cumsum = torch.cumsum(normalized, dim=0)
  normalized_positions = torch.arange(generator.num_cols) / generator.num_cols + 0.001
  type_per_column = (
    (normalized_positions[:, None] < cumsum[None, :])
    .to(torch.int64)
    .argmax(dim=1)
  )
  # Split positive/negative slope generators share the reference's type id.
  logical_ids = torch.tensor([
    TERRAIN_TYPE_NAMES.index("slope" if name in ("slope_up", "slope_down") else name)
    for name in generator.sub_terrains
  ])
  return logical_ids[type_per_column].to(env.device)[terrain.terrain_types]


def curriculum_scale(config: dict[str, float], current_iter: int) -> float:
  """Linearly interpolate a curriculum value at the given iteration."""
  percentage = (current_iter - config["start_iter"]) / (
    config["end_iter"] - config["start_iter"]
  )
  percentage = max(min(percentage, 1.0), 0.0)
  return (1.0 - percentage) * config["start_value"] + percentage * config["end_value"]


def current_iteration(env: "ManagerBasedRlEnv") -> int:
  """Current PPO iteration, from the shared environment step counter."""
  return env.common_step_counter // env.cts_num_steps_per_env
