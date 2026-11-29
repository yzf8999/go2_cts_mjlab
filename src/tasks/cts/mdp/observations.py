"""CTS observations: 45-dim proprioception and 263-dim privileged state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


# Observation scales (1:1 with the reference normalization config).
LIN_VEL_SCALE = 2.0
ANG_VEL_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
HEIGHT_SCALE = 2.5

# Per-term additive noise scales (noise level 1.0).
_ACTOR_NOISE = torch.tensor(
  [0.05] * 3      # base angular velocity
  + [0.05] * 3    # projected gravity
  + [0.0] * 3     # commands
  + [0.01] * 12   # dof positions
  + [0.075] * 12  # dof velocities
  + [0.0] * 12,   # actions
)

# Base-height scan mask: points within +-0.2 m (x) and +-0.15 m (y) of the
# 17 x 11 grid (x from -0.8 to 0.8, y from -0.5 to 0.5 at 0.1 m resolution).
_SCAN_X, _SCAN_Y = torch.meshgrid(
  torch.arange(-8, 9) / 10, torch.arange(-5, 6) / 10, indexing="ij"
)
_BASE_HEIGHT_SCAN_MASK = (
  (_SCAN_X.abs() <= 0.2) & (_SCAN_Y.abs() <= 0.15)
).flatten().float()


def _get_robot(env: "ManagerBasedRlEnv") -> Entity:
  return env.scene["robot"]


def _ensure_buffers(env: "ManagerBasedRlEnv") -> None:
  """Lazily attach the CTS per-step bookkeeping buffers to the environment."""
  if hasattr(env, "cts_last_dof_vel"):
    return
  num_envs, num_actions = env.num_envs, env.action_manager.total_action_dim
  env.cts_last_dof_vel = torch.zeros(
    num_envs, num_actions, device=env.device
  )


def _torque_limits(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Nominal effort limits in the policy's joint order."""
  if hasattr(env, "cts_torque_limits"):
    return env.cts_torque_limits
  asset = _get_robot(env)
  limits = torch.zeros(env.action_manager.total_action_dim, device=env.device)
  for actuator in asset.actuators:
    limits[actuator.target_ids] = float(actuator.cfg.effort_limit)
  env.cts_torque_limits = limits
  return limits


def joint_torques(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Map hip/thigh/calf actuator groups back to FL/FR/RL/RR joint order."""
  asset = _get_robot(env)
  if not hasattr(env, "cts_joint_ctrl_ids"):
    indices = torch.empty(asset.num_joints, dtype=torch.long, device=env.device)
    for actuator in asset.actuators:
      indices[actuator.target_ids] = actuator.ctrl_ids
    env.cts_joint_ctrl_ids = indices
  return asset.data.actuator_force[:, env.cts_joint_ctrl_ids]


def _foot_contact_forces(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
  """Ground reaction on robot feet, in world coordinates."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  # mjSENS_CONTACT reports the force from primary (foot) to secondary
  # (terrain). Legged Gym exposes the opposite, terrain-on-foot force.
  return -force  # (num_envs, num_feet, 3), global frame.


def _height_scan(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
  return env.scene[sensor_name].data


def cts_actor_obs(
  env: "ManagerBasedRlEnv",
  command_name: str = "twist",
  add_noise: bool = True,
) -> torch.Tensor:
  """45-dim student observation, exactly matching the reference layout."""
  _ensure_buffers(env)
  robot = _get_robot(env)
  command = env.command_manager.get_command(command_name)

  obs = torch.cat(
    (
      robot.data.root_link_ang_vel_b * ANG_VEL_SCALE,
      robot.data.projected_gravity_b,
      command * torch.tensor(
        (LIN_VEL_SCALE, LIN_VEL_SCALE, ANG_VEL_SCALE),
        device=env.device,
      ),
      (robot.data.joint_pos - robot.data.default_joint_pos) * DOF_POS_SCALE,
      robot.data.joint_vel * DOF_VEL_SCALE,
      env.action_manager.action,
    ),
    dim=-1,
  )
  if add_noise:
    noise_vec = _ACTOR_NOISE.to(env.device)
    obs = obs + (2 * torch.rand_like(obs) - 1) * noise_vec

  return obs.clamp(-100.0, 100.0)


def cts_privileged_obs(
  env: "ManagerBasedRlEnv",
  command_name: str = "twist",
  foot_contact_sensor: str = "feet_ground_contact",
  height_sensor: str = "terrain_scan",
) -> torch.Tensor:
  """263-dim privileged observation for the teacher and critic."""
  _ensure_buffers(env)
  robot = _get_robot(env)
  command = env.command_manager.get_command(command_name)

  dof_vel = robot.data.joint_vel
  heights = torch.clip(
    _height_scan(env, height_sensor) - 0.5, min=-1.0, max=1.0
  ) * HEIGHT_SCALE
  privileged = torch.cat(
    (
      robot.data.root_com_lin_vel_b * LIN_VEL_SCALE,
      robot.data.root_link_ang_vel_b * ANG_VEL_SCALE,
      robot.data.projected_gravity_b,
      command * torch.tensor(
        (LIN_VEL_SCALE, LIN_VEL_SCALE, ANG_VEL_SCALE),
        device=env.device,
      ),
      (robot.data.joint_pos - robot.data.default_joint_pos) * DOF_POS_SCALE,
      dof_vel * DOF_VEL_SCALE,
      env.action_manager.action,
      torch.norm(
        _foot_contact_forces(env, foot_contact_sensor), dim=-1
      )
      * 1e-3,
      joint_torques(env) / _torque_limits(env),
      (env.cts_last_dof_vel - dof_vel) / env.step_dt * 1e-4,
      heights,
    ),
    dim=-1,
  )
  return privileged.clamp(-100.0, 100.0)


def base_height(
  env: "ManagerBasedRlEnv", height_sensor: str = "terrain_scan"
) -> torch.Tensor:
  """Base height above the terrain, estimated from the scan points."""
  mask = _BASE_HEIGHT_SCAN_MASK.to(env.device)
  scan = _height_scan(env, height_sensor)
  return (scan * mask.unsqueeze(0)).sum(dim=1) / mask.sum()
