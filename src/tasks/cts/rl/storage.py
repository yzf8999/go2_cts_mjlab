"""Rollout storage for CTS with teacher/student-aware mini-batching.

Ported from the reference ``RolloutStorageCTS``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class CtsTransition:
  observations: torch.Tensor | None = None
  privileged_observations: torch.Tensor | None = None
  actions: torch.Tensor | None = None
  rewards: torch.Tensor | None = None
  dones: torch.Tensor | None = None
  values: torch.Tensor | None = None
  actions_log_prob: torch.Tensor | None = None
  action_mean: torch.Tensor | None = None
  action_sigma: torch.Tensor | None = None
  history: torch.Tensor | None = None

  def clear(self) -> None:
    self.observations = None
    self.privileged_observations = None
    self.actions = None
    self.rewards = None
    self.dones = None
    self.values = None
    self.actions_log_prob = None
    self.action_mean = None
    self.action_sigma = None
    self.history = None


class RolloutStorageCTS:
  def __init__(
    self,
    num_envs: int,
    teacher_num_envs: int,
    history_length: int,
    num_transitions_per_env: int,
    obs_shape: list[int],
    privileged_obs_shape: list[int],
    actions_shape: list[int],
    device: str = "cpu",
  ):
    self.device = device
    self.obs_shape = obs_shape
    self.privileged_obs_shape = privileged_obs_shape
    self.actions_shape = actions_shape
    self.teacher_num_envs = teacher_num_envs
    self.student_num_envs = num_envs - teacher_num_envs
    self.history_length = history_length
    self.num_envs = num_envs
    self.num_transitions_per_env = num_transitions_per_env

    self.observations = torch.zeros(
      num_transitions_per_env, num_envs, *obs_shape, device=device
    )
    if privileged_obs_shape[0] is not None:
      self.privileged_observations = torch.zeros(
        num_transitions_per_env, num_envs, *privileged_obs_shape, device=device
      )
    else:
      self.privileged_observations = None
    self.rewards = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=device
    )
    self.actions = torch.zeros(
      num_transitions_per_env, num_envs, *actions_shape, device=device
    )
    self.dones = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=device
    ).byte()
    self.history = torch.zeros(
      num_transitions_per_env,
      num_envs,
      history_length * obs_shape[0],
      device=device,
    )

    self.actions_log_prob = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=device
    )
    self.values = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=device
    )
    self.returns = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=device
    )
    self.advantages = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=device
    )
    self.mu = torch.zeros(
      num_transitions_per_env, num_envs, *actions_shape, device=device
    )
    self.sigma = torch.zeros(
      num_transitions_per_env, num_envs, *actions_shape, device=device
    )

    self.step = 0

  def add_transitions(self, transition: CtsTransition) -> None:
    if self.step >= self.num_transitions_per_env:
      raise AssertionError("Rollout buffer overflow")
    self.observations[self.step].copy_(transition.observations)
    if self.privileged_observations is not None:
      self.privileged_observations[self.step].copy_(
        transition.privileged_observations
      )
    self.actions[self.step].copy_(transition.actions)
    self.history[self.step].copy_(transition.history)
    self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
    self.dones[self.step].copy_(transition.dones.view(-1, 1))
    self.values[self.step].copy_(transition.values)
    self.actions_log_prob[self.step].copy_(
      transition.actions_log_prob.view(-1, 1)
    )
    self.mu[self.step].copy_(transition.action_mean)
    self.sigma[self.step].copy_(transition.action_sigma)
    self.step += 1

  def clear(self) -> None:
    self.step = 0

  def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
    advantage = 0
    for step in reversed(range(self.num_transitions_per_env)):
      if step == self.num_transitions_per_env - 1:
        next_values = last_values
      else:
        next_values = self.values[step + 1]
      next_is_not_terminal = 1.0 - self.dones[step].float()
      delta = (
        self.rewards[step]
        + next_is_not_terminal * gamma * next_values
        - self.values[step]
      )
      advantage = delta + next_is_not_terminal * gamma * lam * advantage
      self.returns[step] = advantage + self.values[step]

    self.advantages = self.returns - self.values
    self.advantages = (self.advantages - self.advantages.mean()) / (
      self.advantages.std(unbiased=self.advantages.numel() > 1) + 1e-8
    )

  def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
    teacher_samples_num = self.teacher_num_envs * self.num_transitions_per_env
    student_samples_num = self.student_num_envs * self.num_transitions_per_env
    teacher_mini_batch_size = teacher_samples_num // num_mini_batches
    student_mini_batch_size = student_samples_num // num_mini_batches
    if teacher_mini_batch_size == 0 or (
      student_samples_num > 0 and student_mini_batch_size == 0
    ):
      raise ValueError(
        "CTS needs at least one sample from each active branch per minibatch; "
        "reduce num_mini_batches or increase num_envs/num_steps_per_env."
      )
    teacher_indices = torch.randperm(
      teacher_samples_num, requires_grad=False, device=self.device
    )
    student_indices = teacher_samples_num + torch.randperm(
      student_samples_num, requires_grad=False, device=self.device
    )

    obs_dims = list(range(2, self.observations.dim()))
    observations = self.observations.permute(1, 0, *obs_dims).flatten(0, 1)
    if self.privileged_observations is not None:
      critic_dims = list(range(2, self.privileged_observations.dim()))
      critic_observations = self.privileged_observations.permute(
        1, 0, *critic_dims
      ).flatten(0, 1)
    else:
      critic_observations = observations
    action_dims = list(range(2, self.actions.dim()))
    actions = self.actions.permute(1, 0, *action_dims).flatten(0, 1)
    old_mu = self.mu.permute(1, 0, *action_dims).flatten(0, 1)
    old_sigma = self.sigma.permute(1, 0, *action_dims).flatten(0, 1)
    hist_dims = list(range(2, self.history.dim()))
    history = self.history.permute(1, 0, *hist_dims).flatten(0, 1)
    values = self.values.permute(1, 0, 2).flatten(0, 1)
    returns = self.returns.permute(1, 0, 2).flatten(0, 1)
    old_actions_log_prob = self.actions_log_prob.permute(1, 0, 2).flatten(0, 1)
    advantages = self.advantages.permute(1, 0, 2).flatten(0, 1)

    def get_teacher_student_samples(data: torch.Tensor, slice_: tuple):
      (i1, i2), (j1, j2) = slice_
      return torch.cat(
        [data[teacher_indices[i1:i2]], data[student_indices[j1:j2]]], 0
      ).detach()

    for _ in range(num_epochs):
      for i in range(num_mini_batches):
        slice_ = (
          (i * teacher_mini_batch_size, (i + 1) * teacher_mini_batch_size),
          (i * student_mini_batch_size, (i + 1) * student_mini_batch_size),
        )
        obs_batch = get_teacher_student_samples(observations, slice_)
        critic_obs_batch = get_teacher_student_samples(
          critic_observations, slice_
        )
        actions_batch = get_teacher_student_samples(actions, slice_)
        target_values_batch = get_teacher_student_samples(values, slice_)
        returns_batch = get_teacher_student_samples(returns, slice_)
        old_log_prob_batch = get_teacher_student_samples(
          old_actions_log_prob, slice_
        )
        advantages_batch = get_teacher_student_samples(advantages, slice_)
        old_mu_batch = get_teacher_student_samples(old_mu, slice_)
        old_sigma_batch = get_teacher_student_samples(old_sigma, slice_)
        history_batch = get_teacher_student_samples(history, slice_)
        yield (
          obs_batch,
          critic_obs_batch,
          actions_batch,
          history_batch,
          target_values_batch,
          advantages_batch,
          returns_batch,
          old_log_prob_batch,
          old_mu_batch,
          old_sigma_batch,
        )
