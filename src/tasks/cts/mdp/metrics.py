"""Physical diagnostics, independent of reward weights and reset rules."""

import torch

from src.tasks.cts.mdp.observations import base_height


def linear_velocity_error(env):
  command = env.command_manager.get_command("twist")
  velocity = env.scene["robot"].data.root_com_lin_vel_b
  return torch.linalg.vector_norm(command[:, :2] - velocity[:, :2], dim=-1)


def yaw_velocity_error(env):
  command = env.command_manager.get_command("twist")
  return (command[:, 2] - env.scene["robot"].data.root_link_ang_vel_b[:, 2]).abs()


def upright(env):
  return (env.scene["robot"].data.projected_gravity_b[:, 2] < -0.7).float()


def finite_state(env):
  data = env.scene["robot"].data
  return (
    torch.isfinite(data.root_link_pos_w).all(dim=1)
    & torch.isfinite(data.root_link_quat_w).all(dim=1)
    & torch.isfinite(data.root_com_vel_w).all(dim=1)
    & torch.isfinite(data.joint_pos).all(dim=1)
    & torch.isfinite(data.joint_vel).all(dim=1)
  ).float()
