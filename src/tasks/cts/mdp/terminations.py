"""CTS termination terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def time_out(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """The reference Go2CTS uses strict >, and only this term resets episodes."""
  return env.episode_length_buf > env.max_episode_length


def base_contact(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
  """Diagnose base contact above 1 N; the reference does not reset on falls."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  return (torch.linalg.vector_norm(sensor.data.force, dim=-1) > 1.0).any(dim=-1)
