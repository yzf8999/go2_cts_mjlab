"""CTS terrain curriculum (game-inspired level moves)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from mjlab.managers.curriculum_manager import CurriculumTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class terrain_levels:
  """Move environments up or down the terrain difficulty ladder on reset."""

  def __init__(self, cfg: CurriculumTermCfg, env: "ManagerBasedRlEnv"):
    del cfg
    self.terrain = env.scene.terrain

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    terrain_length: float = 8.0,
    resampling_time: float = 5.0,
  ) -> dict[str, Any]:
    if (
      env.common_step_counter == 0
      or self.terrain is None
      or not hasattr(self.terrain, "terrain_levels")
    ):
      return {"terrain_levels": 0.0}
    distance = env.cts_max_move_distance[env_ids]
    move_up = distance > terrain_length / 2
    command_term = env.command_manager.get_term(command_name)
    accumulation = command_term.commands_xy_accumulation[env_ids]
    move_down = (
      distance
      < torch.norm(accumulation, dim=1)
      * (resampling_time * (1.0 - env.cts_zero_command_proba))
      * 0.5
    ) * ~move_up
    self.terrain.update_env_origins(env_ids, move_up, move_down)
    env.cts_max_move_distance[env_ids] = 0.0
    return {
      "terrain_levels": float(self.terrain.terrain_levels[env_ids].float().mean())
    }
