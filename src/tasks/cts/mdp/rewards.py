"""CTS reward terms, ported 1:1 from the leggedgym reference."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor

from src.tasks.cts.mdp.observations import (
  _foot_contact_forces, base_height, joint_torques,
)
from src.tasks.cts.mdp.state import curriculum_scale, current_iteration, terrain_type_ids

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


TRACKING_SIGMA = 0.25
BASE_HEIGHT_TARGET = 0.38
MAX_CONTACT_FORCE = 147.0
MIN_LEGS_DISTANCE = 0.1

# Maximum tracking sigma per mjlab sub-terrain, in ``sub_terrains`` dict
# order (wave, slope, rough slope, stairs up, stairs down, obstacles, flat).
TERRAIN_MAX_SIGMAS = (5 / 12, 1 / 4, 1 / 4, 1 / 2, 1 / 2, 3 / 4, 1 / 4)

_HIP_JOINT_INDEX = [0, 3, 6, 9]


def _robot(env: "ManagerBasedRlEnv") -> Entity:
  return env.scene["robot"]


def _command(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  return env.command_manager.get_command(command_name)


def _ensure_reward_buffers(env: "ManagerBasedRlEnv") -> None:
  if hasattr(env, "cts_feet_air_time"):
    return
  env.cts_feet_air_time = torch.zeros(env.num_envs, 4, device=env.device)
  env.cts_last_contacts = torch.zeros(
    env.num_envs, 4, dtype=torch.bool, device=env.device
  )


def _foot_contact(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).float()  # (N, 4)


def _dynamic_sigma(
  env: "ManagerBasedRlEnv",
  target_vel_abs: torch.Tensor,
  v_min: float,
  v_max: float,
) -> torch.Tensor:
  """Velocity- and terrain-dependent tracking sigma."""
  default = TRACKING_SIGMA
  type_ids = terrain_type_ids(env)
  sigma = torch.full_like(target_vel_abs, default)
  if type_ids is None:
    return sigma
  target_sigmas = torch.tensor(
    TERRAIN_MAX_SIGMAS, device=env.device
  )[type_ids]
  mask = (target_vel_abs >= v_min) & (target_vel_abs < v_max)
  if mask.any():
    ratio = (target_vel_abs[mask] - v_min) / (v_max - v_min)
    sigma[mask] = default + ratio * (target_sigmas[mask] - default)
  mask = target_vel_abs >= v_max
  if mask.any():
    sigma[mask] = target_sigmas[mask]
  levels = env.scene.terrain.terrain_levels
  level_scale = torch.clamp(
    torch.exp((levels.float() + 1.0) / 10.0) - 1.0, max=1.0
  )
  sigma = default + level_scale * (sigma - default)
  return sigma


# --- Reward terms -----------------------------------------------------------


def tracking_lin_vel(
  env: "ManagerBasedRlEnv",
  command_name: str = "twist",
  dynamic_sigma: dict | None = None,
) -> torch.Tensor:
  robot = _robot(env)
  command = _command(env, command_name)
  if dynamic_sigma is None:
    sigma_x = torch.full((env.num_envs,), TRACKING_SIGMA, device=env.device)
    sigma_y = sigma_x
  else:
    sigma_x = _dynamic_sigma(
      env,
      torch.abs(command[:, 0]),
      dynamic_sigma["min_lin_vel"],
      dynamic_sigma["max_lin_vel"],
    )
    sigma_y = _dynamic_sigma(
      env,
      torch.abs(command[:, 1]),
      dynamic_sigma["min_lin_vel"],
      dynamic_sigma["max_lin_vel"],
    )
  error_sq = torch.square(command[:, :2] - robot.data.root_com_lin_vel_b[:, :2])
  scaled_error = error_sq[:, 0] / sigma_x + error_sq[:, 1] / sigma_y
  return torch.exp(-scaled_error)


def tracking_ang_vel(
  env: "ManagerBasedRlEnv",
  command_name: str = "twist",
  dynamic_sigma: dict | None = None,
) -> torch.Tensor:
  robot = _robot(env)
  command = _command(env, command_name)
  if dynamic_sigma is None:
    sigma = torch.full((env.num_envs,), TRACKING_SIGMA, device=env.device)
  else:
    sigma = _dynamic_sigma(
      env,
      torch.abs(command[:, 2]),
      dynamic_sigma["min_ang_vel"],
      dynamic_sigma["max_ang_vel"],
    )
  error_sq = torch.square(command[:, 2] - robot.data.root_link_ang_vel_b[:, 2])
  return torch.exp(-error_sq / sigma)


def lin_vel_z(
  env: "ManagerBasedRlEnv",
  curriculum: dict[str, float] | None = None,
) -> torch.Tensor:
  robot = _robot(env)
  raw = torch.square(robot.data.root_com_lin_vel_b[:, 2])
  if curriculum is None:
    return raw
  return raw * curriculum_scale(curriculum, current_iteration(env))


def ang_vel_xy(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = _robot(env)
  return torch.sum(torch.square(robot.data.root_link_ang_vel_b[:, :2]), dim=1)


def torques(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return torch.sum(torch.square(_robot(env).data.actuator_force), dim=1)


def dof_acc(env: "ManagerBasedRlEnv") -> torch.Tensor:
  # The reference uses the policy-step finite difference, not the final
  # physics substep's instantaneous joint acceleration.
  acceleration = (env.cts_last_dof_vel - _robot(env).data.joint_vel) / env.step_dt
  return torch.sum(torch.square(acceleration), dim=1)


def dof_power(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = _robot(env)
  power = joint_torques(env) * robot.data.joint_vel
  return torch.sum(torch.abs(power), dim=1)


def correct_base_height(
  env: "ManagerBasedRlEnv",
  height_sensor: str = "terrain_scan",
  curriculum: dict[str, float] | None = None,
) -> torch.Tensor:
  raw = torch.square(base_height(env, height_sensor) - BASE_HEIGHT_TARGET)
  if curriculum is None:
    return raw
  return raw * curriculum_scale(curriculum, current_iteration(env))


def feet_air_time(
  env: "ManagerBasedRlEnv",
  command_name: str = "twist",
  foot_contact_sensor: str = "feet_ground_contact",
) -> torch.Tensor:
  _ensure_reward_buffers(env)
  contact = _foot_contact_forces(env, foot_contact_sensor)[..., 2] > 1.0
  contact_filt = torch.logical_or(contact, env.cts_last_contacts)
  env.cts_last_contacts[:] = contact
  first_contact = (env.cts_feet_air_time > 0.0) * contact_filt
  env.cts_feet_air_time += env.step_dt
  reward = torch.sum((env.cts_feet_air_time - 0.5) * first_contact, dim=1)
  reward *= (
    torch.norm(_command(env, command_name)[:, :2], dim=1) > 0.1
  )
  env.cts_feet_air_time *= ~contact_filt
  return reward


def collision(
  env: "ManagerBasedRlEnv", contact_sensor: str = "thigh_calf_contact"
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[contact_sensor]
  assert sensor.data.force is not None
  # The sensor sums the contacts on each thigh or calf body. The foot is
  # a separate fixed body, so its support force is excluded.
  return (torch.linalg.vector_norm(sensor.data.force, dim=-1) > 0.1).sum(dim=1).float()


def action_rate(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return torch.sum(
    torch.square(env.action_manager.prev_action - env.action_manager.action), dim=1
  )


def action_smoothness(env: "ManagerBasedRlEnv") -> torch.Tensor:
  actions = env.action_manager.action
  return torch.sum(
    (
      actions - 2 * env.action_manager.prev_action
      + env.action_manager.prev_prev_action
    ).pow(2),
    dim=1,
  )


def dof_pos_limits(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = _robot(env)
  dof_pos = robot.data.joint_pos
  limits = robot.data.soft_joint_pos_limits  # (N, 12, 2)
  out_of_limits = -(dof_pos - limits[..., 0]).clip(max=0.0)
  out_of_limits += (dof_pos - limits[..., 1]).clip(min=0.0)
  return torch.sum(out_of_limits, dim=1)


def feet_regulation(
  env: "ManagerBasedRlEnv", height_sensor: str = "terrain_scan"
) -> torch.Tensor:
  robot = _robot(env)
  height = base_height(env, height_sensor)
  feet_pos = robot.data.site_pos_w[:, env.cts_foot_site_ids]
  feet_xy_vel = robot.data.site_lin_vel_w[:, env.cts_foot_site_ids, :2]
  base_pos = robot.data.root_link_pos_w.unsqueeze(1)
  delta_feet = feet_pos - base_pos
  feet2base_height = (
    delta_feet * robot.data.projected_gravity_b.unsqueeze(1)
  ).sum(-1)
  feet_height = torch.clamp(
    height.unsqueeze(1) - feet2base_height, min=0.0
  )
  reward = (
    feet_xy_vel.pow(2).sum(-1)
    * torch.exp(-feet_height / (0.025 * BASE_HEIGHT_TARGET))
  ).sum(-1)
  return reward


def hip_to_default(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = _robot(env)
  hip_pos = robot.data.joint_pos[:, _HIP_JOINT_INDEX]
  default_hip_pos = robot.data.default_joint_pos[:, _HIP_JOINT_INDEX]
  return torch.sum(torch.abs(hip_pos - default_hip_pos), dim=1)
