"""Teacher-student actor-critic models for CTS.

Ported from the CTS reference rsl_rl modules: ``ActorCriticMoECTS`` and the
plain ``ActorCriticCTS``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from src.tasks.cts.rl.utils import L2Norm, MLP, SimNorm, StudentMoEEncoder


class ActorCriticMoECTS(nn.Module):
  is_recurrent = False

  def __init__(
    self,
    num_obs: int,
    num_critic_obs: int,
    num_actions: int,
    num_envs: int,
    history_length: int,
    actor_hidden_dims: list[int] | None = None,
    critic_hidden_dims: list[int] | None = None,
    teacher_encoder_hidden_dims: list[int] | None = None,
    student_encoder_hidden_dims: list[int] | None = None,
    expert_num: int = 8,
    activation: str = "elu",
    init_noise_std: float = 1.0,
    latent_dim: int = 32,
    norm_type: str = "l2norm",
    **kwargs,
  ):
    if kwargs:
      print(
        "ActorCriticMoECTS got unexpected arguments, which will be ignored: "
        + str(list(kwargs.keys()))
      )
    assert norm_type in ("l2norm", "simnorm")
    super().__init__()
    actor_hidden_dims = actor_hidden_dims or [512, 256, 128]
    critic_hidden_dims = critic_hidden_dims or [512, 256, 128]
    teacher_encoder_hidden_dims = teacher_encoder_hidden_dims or [512, 256]
    student_encoder_hidden_dims = student_encoder_hidden_dims or [512, 256, 256]
    self.num_actions = num_actions
    self.history_length = history_length

    mlp_input_dim_t = num_critic_obs
    mlp_input_dim_s = num_obs * history_length
    mlp_input_dim_a = latent_dim + num_obs
    mlp_input_dim_c = latent_dim + num_critic_obs

    # History buffer for inference.
    self.register_buffer(
      "history",
      torch.zeros((num_envs, history_length, num_obs)),
      persistent=False,
    )

    self.teacher_encoder = nn.Sequential(
      MLP(
        [mlp_input_dim_t, *teacher_encoder_hidden_dims, latent_dim],
        activation=activation,
      ),
      L2Norm() if norm_type == "l2norm" else SimNorm(),
    )

    self.student_moe_encoder = StudentMoEEncoder(
      expert_num=expert_num,
      input_dim=mlp_input_dim_s,
      hidden_dims=student_encoder_hidden_dims,
      output_dim=latent_dim,
      activation=activation,
      norm_type=norm_type,
    )

    self.actor = MLP(
      [mlp_input_dim_a, *actor_hidden_dims, num_actions], activation=activation
    )
    self.critic = MLP(
      [mlp_input_dim_c, *critic_hidden_dims, 1], activation=activation
    )

    print(f"Actor MLP: {self.actor}")
    print(f"Critic MLP: {self.critic}")
    print(f"Teacher Encoder: {self.teacher_encoder}")
    print(f"Student MoE Encoder: {self.student_moe_encoder}")

    self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
    self.distribution = None

  def reset(self, dones: torch.Tensor | None = None) -> None:
    if dones is not None:
      self.history[dones > 0] = 0.0

  @property
  def action_mean(self) -> torch.Tensor:
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    return self.distribution.entropy().sum(dim=-1)

  def update_distribution(self, latent_and_obs: torch.Tensor) -> None:
    mean = self.actor(latent_and_obs)
    self.distribution = Normal(mean, mean * 0.0 + self.std, validate_args=False)

  def act(
    self,
    obs: torch.Tensor,
    privileged_obs: torch.Tensor,
    history: torch.Tensor,
    is_teacher: bool,
    **kwargs,
  ) -> torch.Tensor:
    del kwargs
    if is_teacher:
      latent = self.teacher_encoder(privileged_obs)
    else:
      with torch.no_grad():
        latent, _ = self.student_moe_encoder(history)
    x = torch.cat([latent, obs], dim=1)
    self.update_distribution(x)
    return self.distribution.sample()

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    return self.distribution.log_prob(actions).sum(dim=-1)

  def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
    self.history = torch.cat(
      [self.history[:, 1:], obs.unsqueeze(1)], dim=1
    )
    latent, _ = self.student_moe_encoder(self.history.flatten(1))
    x = torch.cat([latent, obs], dim=1)
    return self.actor(x)

  def evaluate(
    self,
    privileged_obs: torch.Tensor,
    history: torch.Tensor,
    is_teacher: bool,
    **kwargs,
  ) -> torch.Tensor:
    del kwargs
    if is_teacher:
      latent = self.teacher_encoder(privileged_obs)
    else:
      latent, _ = self.student_moe_encoder(history)
    x = torch.cat([latent.detach(), privileged_obs], dim=1)
    return self.critic(x)


class ActorCriticCTS(nn.Module):
  """Plain CTS variant: a single student MLP encoder instead of the MoE."""

  is_recurrent = False

  def __init__(
    self,
    num_obs: int,
    num_critic_obs: int,
    num_actions: int,
    num_envs: int,
    history_length: int,
    actor_hidden_dims: list[int] | None = None,
    critic_hidden_dims: list[int] | None = None,
    teacher_encoder_hidden_dims: list[int] | None = None,
    student_encoder_hidden_dims: list[int] | None = None,
    activation: str = "elu",
    init_noise_std: float = 1.0,
    latent_dim: int = 32,
    norm_type: str = "l2norm",
    **kwargs,
  ):
    if kwargs:
      print(
        "ActorCriticCTS got unexpected arguments, which will be ignored: "
        + str(list(kwargs.keys()))
      )
    assert norm_type in ("l2norm", "simnorm")
    super().__init__()
    actor_hidden_dims = actor_hidden_dims or [512, 256, 128]
    critic_hidden_dims = critic_hidden_dims or [512, 256, 128]
    teacher_encoder_hidden_dims = teacher_encoder_hidden_dims or [512, 256]
    student_encoder_hidden_dims = student_encoder_hidden_dims or [512, 256]
    self.num_actions = num_actions
    self.history_length = history_length

    mlp_input_dim_t = num_critic_obs
    mlp_input_dim_s = num_obs * history_length
    mlp_input_dim_a = latent_dim + num_obs
    mlp_input_dim_c = latent_dim + num_critic_obs

    self.register_buffer(
      "history",
      torch.zeros((num_envs, history_length, num_obs)),
      persistent=False,
    )

    self.teacher_encoder = nn.Sequential(
      MLP(
        [mlp_input_dim_t, *teacher_encoder_hidden_dims, latent_dim],
        activation=activation,
      ),
      L2Norm() if norm_type == "l2norm" else SimNorm(),
    )
    self.student_encoder = nn.Sequential(
      MLP(
        [mlp_input_dim_s, *student_encoder_hidden_dims, latent_dim],
        activation=activation,
      ),
      L2Norm() if norm_type == "l2norm" else SimNorm(),
    )

    self.actor = MLP(
      [mlp_input_dim_a, *actor_hidden_dims, num_actions], activation=activation
    )
    self.critic = MLP(
      [mlp_input_dim_c, *critic_hidden_dims, 1], activation=activation
    )

    print(f"Actor MLP: {self.actor}")
    print(f"Critic MLP: {self.critic}")
    print(f"Teacher Encoder MLP: {self.teacher_encoder}")
    print(f"Student Encoder MLP: {self.student_encoder}")

    self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
    self.distribution = None

  def reset(self, dones: torch.Tensor | None = None) -> None:
    if dones is not None:
      self.history[dones > 0] = 0.0

  @property
  def action_mean(self) -> torch.Tensor:
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    return self.distribution.entropy().sum(dim=-1)

  def update_distribution(self, latent_and_obs: torch.Tensor) -> None:
    mean = self.actor(latent_and_obs)
    self.distribution = Normal(mean, mean * 0.0 + self.std, validate_args=False)

  def act(
    self,
    obs: torch.Tensor,
    privileged_obs: torch.Tensor,
    history: torch.Tensor,
    is_teacher: bool,
    **kwargs,
  ) -> torch.Tensor:
    del kwargs
    if is_teacher:
      latent = self.teacher_encoder(privileged_obs)
    else:
      latent = self.student_encoder(history).detach()
    x = torch.cat([latent, obs], dim=1)
    self.update_distribution(x)
    return self.distribution.sample()

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    return self.distribution.log_prob(actions).sum(dim=-1)

  def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
    self.history = torch.cat(
      [self.history[:, 1:], obs.unsqueeze(1)], dim=1
    )
    latent = self.student_encoder(self.history.flatten(1))
    x = torch.cat([latent, obs], dim=1)
    return self.actor(x)

  def evaluate(
    self,
    privileged_obs: torch.Tensor,
    history: torch.Tensor,
    is_teacher: bool,
    **kwargs,
  ) -> torch.Tensor:
    del kwargs
    if is_teacher:
      latent = self.teacher_encoder(privileged_obs)
    else:
      latent = self.student_encoder(history)
    x = torch.cat([latent.detach(), privileged_obs], dim=1)
    return self.critic(x)
