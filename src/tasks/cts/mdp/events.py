"""CTS reset and domain-randomization events."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from src.tasks.cts.actuator import CtsPdActuator
from src.tasks.cts.mdp.state import reference_step_dt

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _root_com_offset_w(env, asset, env_ids, quat_w):
  local = env.sim.model.body_ipos[:, asset.indexing.root_body_id]
  return quat_apply(quat_w, local.expand(env.num_envs, -1)[env_ids])


@requires_model_fields("geom_friction")
def ground_contact_friction(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  robot_friction_range: tuple[float, float],
  terrain_friction: float,
) -> None:
  """Sample the reference robot materials and assign effective pair friction."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  bucket_ids = torch.randint(64, (len(env_ids),), device=env.device)
  buckets = torch.empty(64, device=env.device).uniform_(*robot_friction_range)
  # PhysX averages its two materials. The MuJoCo robot geoms have higher
  # priority than the ground and carry the final contact coefficient.
  pair_friction = (buckets[bucket_ids] + terrain_friction) * .5
  robot = env.scene[asset_cfg.name]
  geom_ids = robot.indexing.geom_ids[asset_cfg.geom_ids]
  env.sim.model.geom_friction[env_ids[:, None], geom_ids, 0] = pair_friction[:, None]


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def body_mass_with_inertia(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  ranges: dict[int, tuple[float, float]],
  asset_cfg: SceneEntityCfg,
  operation: str,
  shared_random: bool = False,
) -> None:
  """Keep fixed-shape density changes consistent with recomputeInertia.

  The reference rebuilds inertia after changing mass. mjlab's body_mass DR
  leaves it unchanged; scale principal moments by the same mass ratio here.
  Defaults are used on each call so repeated startup/application cannot
  accumulate randomization.
  """
  asset = env.scene[asset_cfg.name]
  body_ids = asset.indexing.body_ids[asset_cfg.body_ids]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=body_ids.dtype)
  else:
    env_ids = env_ids.to(device=env.device, dtype=body_ids.dtype)
  default_mass = env.sim.get_default_field("body_mass")[body_ids]
  default_inertia = env.sim.get_default_field("body_inertia")[body_ids]
  lo, hi = ranges[0]
  samples = torch.empty(
    (len(env_ids), 1 if shared_random else len(body_ids)), device=env.device
  ).uniform_(lo, hi)
  if operation == "add":
    mass = default_mass + samples
  elif operation == "scale":
    mass = default_mass * samples
  else:
    raise ValueError("CTS mass randomization supports add or scale.")
  if (default_mass <= 0).any() or (mass <= 0).any():
    raise ValueError("CTS mass randomization requires positive body masses.")
  env_grid, body_grid = torch.meshgrid(env_ids, body_ids, indexing="ij")
  env.sim.model.body_mass[env_grid, body_grid] = mass
  env.sim.model.body_inertia[env_grid, body_grid] = (
    default_inertia * (mass / default_mass).unsqueeze(-1)
  )


class reset_robot:
  """Reset root and joints like the leggedgym CTS environment.

  Root: terrain origin +- 1 m in xy, random yaw, velocities uniform in
  [-0.5, 0.5]. Joints: default pose scaled by U(0.5, 1.5), zero velocity.
  """

  def __init__(self, cfg: EventTermCfg, env: "ManagerBasedRlEnv"):
    del cfg
    self._env: "ManagerBasedRlEnv" = env
    self.asset: Entity = env.scene["robot"]

  def __call__(self, env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
    del env
    if env_ids is None:
      env_ids = torch.arange(self._env.num_envs, device=self._env.device)
    if len(env_ids) == 0:
      return
    device = self._env.device
    num = len(env_ids)

    root_state = self.asset.data.default_root_state[env_ids].clone()
    terrain = self._env.scene.terrain
    if terrain is not None and terrain.env_origins is not None:
      root_state[:, :3] += terrain.env_origins[env_ids]
    root_state[:, :2] += torch.rand((num, 2), device=device) * 2.0 - 1.0
    # Random yaw orientation.
    yaw = torch.rand((num,), device=device) * 2 * torch.pi - torch.pi
    root_state[:, 3] = torch.cos(yaw * 0.5)  # wxyz quaternion (z rotation)
    root_state[:, 6] = torch.sin(yaw * 0.5)
    root_state[:, 4] = 0.0
    root_state[:, 5] = 0.0
    root_state[:, 7:13] = torch.rand((num, 6), device=device) - 0.5
    # PhysX reports linear velocity at the COM and pose at the link origin.
    com_offset_w = _root_com_offset_w(self._env, self.asset, env_ids, root_state[:, 3:7])
    root_state[:, 7:10] -= torch.cross(root_state[:, 10:13], com_offset_w, dim=-1)
    self.asset.write_root_state_to_sim(root_state, env_ids=env_ids)

    joint_pos = self.asset.data.default_joint_pos[env_ids] * (
      torch.rand((num, self.asset.num_joints), device=device) + 0.5
    )
    joint_vel = torch.zeros_like(joint_pos)
    self.asset.write_joint_state_to_sim(
      joint_pos, joint_vel, env_ids=env_ids
    )


def reset_buffers(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
  """Zero the per-step CTS buffers for reset environments."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  if hasattr(env, "cts_last_dof_vel"):
    env.cts_last_dof_vel[env_ids] = 0.0
  if hasattr(env, "cts_feet_air_time"):
    env.cts_feet_air_time[env_ids] = 0.0
    env.cts_last_contacts[env_ids] = False


def motor_strength(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  strength_range: tuple[float, float] = (0.8, 1.2),
) -> None:
  """Scale the clipped PD torque independently for each motor on reset."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  for actuator in env.scene["robot"].actuators:
    if not isinstance(actuator, CtsPdActuator):
      raise TypeError("CTS motor strength requires CtsPdActuator.")
    strength = actuator.motor_strength
    strength[env_ids] = torch.empty_like(strength[env_ids]).uniform_(
      *strength_range
    )


def push_robots(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  max_push_vel_xy: float = 0.4,
  max_push_ang_vel: float = 0.6,
) -> None:
  """Overwrite base linear-xy and angular velocity, like the reference push."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  asset: Entity = env.scene["robot"]
  # After a timeout, qvel contains the fresh reset velocity. cvel still
  # describes the terminal frame until the next forward pass.
  qpos = env.sim.data.qpos[env_ids[:, None], asset.indexing.free_joint_q_adr]
  qvel = env.sim.data.qvel[env_ids[:, None], asset.indexing.free_joint_v_adr]
  quat_w = qpos[:, 3:7]
  com_offset_w = _root_com_offset_w(env, asset, env_ids, quat_w)
  old_omega = quat_apply(quat_w, qvel[:, 3:6])
  com_vz = qvel[:, 2] + torch.cross(old_omega, com_offset_w, dim=-1)[:, 2]
  lin = torch.empty_like(qvel[:, :3])
  lin[:, :2].uniform_(-max_push_vel_xy, max_push_vel_xy)
  lin[:, 2] = com_vz
  omega = torch.empty_like(qvel[:, 3:6]).uniform_(-max_push_ang_vel, max_push_ang_vel)
  vel_w = torch.cat((lin - torch.cross(omega, com_offset_w, dim=-1), omega), dim=-1)
  asset.write_root_link_velocity_to_sim(vel_w, env_ids=env_ids)


def push_robots_on_schedule(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  interval_s: float = 4.0,
  max_push_vel_xy: float = 0.4,
  max_push_ang_vel: float = 0.6,
) -> None:
  """Reference schedule: per-episode integer steps, including reset step 0."""
  interval_steps = math.ceil(interval_s / reference_step_dt(env))
  if interval_steps < 1:
    raise ValueError("CTS push interval must be positive.")
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  selected = env_ids[env.episode_length_buf[env_ids] % interval_steps == 0]
  push_robots(env, selected, max_push_vel_xy, max_push_ang_vel)
