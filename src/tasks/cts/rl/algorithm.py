"""CTS and MoECTS training algorithms.

Ported from the CTS reference rsl_rl algorithms (``algorithms/cts.py`` and
``algorithms/moe_cts.py``). The teacher and student branches share the actor,
critic and teacher encoder; a second optimizer trains the student encoder via
latent distillation (and MoE load balancing for the MoE variant).
"""

from __future__ import annotations

import itertools

import torch
import torch.nn as nn
import torch.optim as optim

from src.tasks.cts.rl.models import ActorCriticCTS, ActorCriticMoECTS
from src.tasks.cts.rl.storage import CtsTransition, RolloutStorageCTS


class CTS:
  model: ActorCriticCTS | ActorCriticMoECTS

  def __init__(
    self,
    model: ActorCriticCTS | ActorCriticMoECTS,
    num_envs: int,
    history_length: int,
    num_learning_epochs: int = 1,
    num_mini_batches: int = 1,
    clip_param: float = 0.2,
    gamma: float = 0.998,
    lam: float = 0.95,
    value_loss_coef: float = 1.0,
    entropy_coef: float = 0.0,
    load_balance_coef: float = 0.01,
    learning_rate: float = 1e-3,
    student_encoder_learning_rate: float = 1e-3,
    max_grad_norm: float = 1.0,
    use_clipped_value_loss: bool = True,
    schedule: str = "fixed",
    desired_kl: float = 0.01,
    teacher_env_ratio: float = 0.75,
    device: str = "cpu",
    **kwargs,
  ):
    del kwargs
    self.device = device
    self.desired_kl = desired_kl
    self.schedule = schedule
    self.learning_rate = learning_rate
    self.history_length = history_length

    self.model = model
    self.model.to(self.device)
    self.storage: RolloutStorageCTS | None = None
    params1 = [
      {"params": self.model.teacher_encoder.parameters()},
      {"params": self.model.critic.parameters()},
      {"params": self.model.actor.parameters()},
      {"params": self.model.std},
    ]
    self.optimizer1 = optim.Adam(params1, lr=learning_rate)
    if isinstance(self.model, ActorCriticMoECTS):
      student_params = self.model.student_moe_encoder.parameters()
    else:
      student_params = self.model.student_encoder.parameters()
    self.optimizer2 = optim.Adam(
      student_params, lr=student_encoder_learning_rate
    )
    self.transition = CtsTransition()

    self.clip_param = clip_param
    self.num_learning_epochs = num_learning_epochs
    self.num_mini_batches = num_mini_batches
    self.value_loss_coef = value_loss_coef
    self.entropy_coef = entropy_coef
    self.load_balance_coef = load_balance_coef
    self.gamma = gamma
    self.lam = lam
    self.max_grad_norm = max_grad_norm
    self.use_clipped_value_loss = use_clipped_value_loss
    if num_envs < 1:
      raise ValueError(f"CTS requires at least one environment, got {num_envs}.")
    if not 0.0 < teacher_env_ratio <= 1.0:
      raise ValueError(
        "teacher_env_ratio must be in (0, 1], "
        f"got {teacher_env_ratio}."
      )

    # Keep the reference layout for the default 75/25 split: every fourth
    # environment is a student.  The explicit small-environment branch also
    # makes play with ``--num-envs 1`` valid (teacher-only rollouts).
    if teacher_env_ratio == 0.75:
      if num_envs == 1:
        student_indices = []
      else:
        student_indices = list(range(0, num_envs, 4))
    else:
      student_count = int(round(num_envs * (1.0 - teacher_env_ratio)))
      student_count = min(max(student_count, 0), max(num_envs - 1, 0))
      if student_count == 0:
        student_indices = []
      else:
        stride = max(1, num_envs // student_count)
        student_indices = list(range(0, num_envs, stride))[:student_count]

    student_set = set(student_indices)
    teacher_indices = [i for i in range(num_envs) if i not in student_set]
    self.teacher_num_envs = len(teacher_indices)
    self.student_num_envs = len(student_indices)
    self.teacher_env_idxs = torch.tensor(
      teacher_indices, dtype=torch.long, device=self.device
    )
    self.student_env_idxs = torch.tensor(
      student_indices, dtype=torch.long, device=self.device
    )
    assert len(self.teacher_env_idxs) == self.teacher_num_envs
    assert len(self.student_env_idxs) == self.student_num_envs

  def init_storage(
    self,
    num_envs: int,
    num_transitions_per_env: int,
    actor_obs_shape: list[int],
    critic_obs_shape: list[int],
    action_shape: list[int],
  ) -> None:
    self.storage = RolloutStorageCTS(
      num_envs,
      self.teacher_num_envs,
      self.history_length,
      num_transitions_per_env,
      actor_obs_shape,
      critic_obs_shape,
      action_shape,
      self.device,
    )

  def test_mode(self) -> None:
    self.model.eval()

  def train_mode(self) -> None:
    self.model.train()

  def act(
    self,
    obs: torch.Tensor,
    privileged_obs: torch.Tensor,
    history: torch.Tensor,
  ) -> torch.Tensor:
    history = history.clone()

    def get_results(obs, privileged_obs, history, is_teacher):
      actions = self.model.act(
        obs, privileged_obs, history, is_teacher
      ).detach()
      return (
        actions,
        self.model.evaluate(privileged_obs, history, is_teacher).detach(),
        self.model.get_actions_log_prob(actions).detach(),
        self.model.action_mean.detach(),
        self.model.action_std.detach(),
      )

    ti, si = self.teacher_env_idxs, self.student_env_idxs
    teacher_results = get_results(obs[ti], privileged_obs[ti], history[ti], True)
    student_results = get_results(obs[si], privileged_obs[si], history[si], False)
    results = [
      torch.cat([x1, x2], dim=0)
      for x1, x2 in zip(teacher_results, student_results, strict=False)
    ]
    self.transition.actions = results[0]
    self.transition.values = results[1]
    self.transition.actions_log_prob = results[2]
    self.transition.action_mean = results[3]
    self.transition.action_sigma = results[4]
    self.transition.history = torch.cat([history[ti], history[si]], dim=0)
    self.transition.observations = torch.cat([obs[ti], obs[si]], dim=0)
    self.transition.privileged_observations = torch.cat(
      [privileged_obs[ti], privileged_obs[si]], dim=0
    )

    real_actions = torch.zeros_like(self.transition.actions)
    real_actions[ti] = self.transition.actions[: self.teacher_num_envs]
    real_actions[si] = self.transition.actions[self.teacher_num_envs :]
    return real_actions

  def process_env_step(
    self, rewards: torch.Tensor, dones: torch.Tensor, infos: dict
  ) -> None:
    if self.storage is None:
      raise RuntimeError("process_env_step() called before init_storage().")
    ti, si = self.teacher_env_idxs, self.student_env_idxs
    rewards = rewards.clone()
    self.transition.rewards = torch.cat([rewards[ti], rewards[si]], dim=0)
    self.transition.dones = torch.cat([dones[ti], dones[si]], dim=0)
    # Bootstrapping on time outs
    if infos is not None and "time_outs" in infos:
      time_outs = torch.cat(
        [infos["time_outs"][ti], infos["time_outs"][si]], dim=0
      )
      self.transition.rewards += self.gamma * torch.squeeze(
        self.transition.values * time_outs.unsqueeze(1).to(self.device), 1
      )
    # Record the transition
    self.storage.add_transitions(self.transition)
    self.transition.clear()
    self.model.reset(dones)

  def compute_returns(
    self, privileged_obs: torch.Tensor, history: torch.Tensor
  ) -> None:
    if self.storage is None:
      raise RuntimeError("compute_returns() called before init_storage().")
    ti, si = self.teacher_env_idxs, self.student_env_idxs
    teacher_values = self.model.evaluate(
      privileged_obs[ti], history[ti], True
    ).detach()
    student_values = self.model.evaluate(
      privileged_obs[si], history[si], False
    ).detach()
    # Transitions are stored teacher-first, student-last, rather than in
    # simulator environment order. Bootstrap values must use that same order.
    last_values = torch.cat([teacher_values, student_values], dim=0)
    self.storage.compute_returns(last_values, self.gamma, self.lam)

  def _student_latent_loss(
    self, history_batch: torch.Tensor, privileged_obs_batch: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(self.model, ActorCriticMoECTS):
      student_latent, gating_weights = self.model.student_moe_encoder(
        history_batch
      )
    else:
      student_latent = self.model.student_encoder(history_batch)
      gating_weights = None
    with torch.no_grad():
      teacher_latent = self.model.teacher_encoder(privileged_obs_batch)
    latent_loss = (teacher_latent - student_latent).pow(2).mean()
    return latent_loss, gating_weights

  def update(self) -> dict[str, float]:
    if self.storage is None:
      raise RuntimeError("update() called before init_storage().")
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy_loss = 0.0
    mean_latent_loss = 0.0
    mean_load_balance_loss = 0.0
    data = list(
      self.storage.mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )
    )
    teacher_samples = (
      self.teacher_num_envs
      * self.storage.num_transitions_per_env
      // self.num_mini_batches
    )
    student_samples = (
      self.student_num_envs
      * self.storage.num_transitions_per_env
      // self.num_mini_batches
    )
    for sample in data:
      (
        obs_batch,
        privileged_obs_batch,
        actions_batch,
        history_batch,
        target_values_batch,
        advantages_batch,
        returns_batch,
        old_actions_log_prob_batch,
        old_mu_batch,
        old_sigma_batch,
      ) = sample

      def get_results(start, end, is_teacher):
        self.model.act(
          obs_batch[start:end],
          privileged_obs_batch[start:end],
          history_batch[start:end],
          is_teacher,
        )
        actions_log_prob = self.model.get_actions_log_prob(
          actions_batch[start:end]
        )
        value = self.model.evaluate(
          privileged_obs_batch[start:end],
          history_batch[start:end],
          is_teacher,
        )
        mu = self.model.action_mean
        sigma = self.model.action_std
        entropy = self.model.entropy
        return actions_log_prob, value, mu, sigma, entropy

      teacher_results = get_results(0, teacher_samples, True)
      if student_samples > 0:
        student_results = get_results(
          teacher_samples, teacher_samples + student_samples, False
        )
        results = [
          torch.cat([x1, x2], dim=0)
          for x1, x2 in zip(teacher_results, student_results, strict=False)
        ]
      else:
        # A one-environment or teacher-only run is useful for smoke checks
        # and playback setup.  There is no student PPO loss in that case.
        results = list(teacher_results)
      actions_log_prob_batch = results[0]
      value_batch = results[1]
      mu_batch = results[2]
      sigma_batch = results[3]
      entropy_batch = results[4]

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = torch.sum(
            torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
            + (
              torch.square(old_sigma_batch)
              + torch.square(old_mu_batch - mu_batch)
            )
            / (2.0 * torch.square(sigma_batch))
            - 0.5,
            axis=-1,
          )
          kl_mean = torch.mean(kl)
          if kl_mean > self.desired_kl * 2.0:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
          elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          for param_group in self.optimizer1.param_groups:
            param_group["lr"] = self.learning_rate

      ratio = torch.exp(
        actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
      )
      surrogate = -torch.squeeze(advantages_batch) * ratio
      surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_losses = torch.max(surrogate, surrogate_clipped)
      teacher_surrogate_loss = surrogate_losses[:teacher_samples].mean()
      student_surrogate_loss = (
        surrogate_losses[teacher_samples:].mean()
        if student_samples > 0
        else torch.zeros((), device=self.device)
      )
      surrogate_loss = teacher_surrogate_loss + student_surrogate_loss

      if self.use_clipped_value_loss:
        value_clipped = target_values_batch + (
          value_batch - target_values_batch
        ).clamp(-self.clip_param, self.clip_param)
        value_losses = (value_batch - returns_batch).pow(2)
        value_losses_clipped = (value_clipped - returns_batch).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (returns_batch - value_batch).pow(2).mean()

      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy_batch.mean()
      )

      self.optimizer1.zero_grad()
      loss.backward()
      params_to_clip = itertools.chain.from_iterable(
        group["params"] for group in self.optimizer1.param_groups
      )
      nn.utils.clip_grad_norm_(params_to_clip, self.max_grad_norm)
      self.optimizer1.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy_loss += entropy_batch.mean().item()

    if student_samples == 0:
      self.storage.clear()
      num_updates = self.num_learning_epochs * self.num_mini_batches
      return {
        "value_function": mean_value_loss / num_updates,
        "surrogate": mean_surrogate_loss / num_updates,
        "entropy": mean_entropy_loss / num_updates,
        "latent": 0.0,
        "load_balance": 0.0,
      }

    for sample in data:
      (
        obs_batch,
        privileged_obs_batch,
        actions_batch,
        history_batch,
        target_values_batch,
        advantages_batch,
        returns_batch,
        old_actions_log_prob_batch,
        old_mu_batch,
        old_sigma_batch,
      ) = sample
      del (
        obs_batch,
        actions_batch,
        target_values_batch,
        advantages_batch,
        returns_batch,
        old_actions_log_prob_batch,
        old_mu_batch,
        old_sigma_batch,
      )
      latent_loss, gating_weights = self._student_latent_loss(
        history_batch[teacher_samples:],
        privileged_obs_batch[teacher_samples:],
      )
      student_loss = latent_loss
      if gating_weights is not None:
        mean_usage = torch.mean(gating_weights, dim=0)
        target_usage = torch.full_like(
          mean_usage, 1.0 / gating_weights.shape[1]
        )
        load_balance_loss = torch.mean((mean_usage - target_usage).pow(2))
        student_loss = latent_loss + self.load_balance_coef * load_balance_loss
      else:
        load_balance_loss = torch.zeros((), device=self.device)

      self.optimizer2.zero_grad()
      student_loss.backward()
      nn.utils.clip_grad_norm_(
        self.model.student_moe_encoder.parameters()
        if isinstance(self.model, ActorCriticMoECTS)
        else self.model.student_encoder.parameters(),
        self.max_grad_norm,
      )
      self.optimizer2.step()

      mean_latent_loss += latent_loss.item()
      mean_load_balance_loss += load_balance_loss.item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    self.storage.clear()
    return {
      "value_function": mean_value_loss / num_updates,
      "surrogate": mean_surrogate_loss / num_updates,
      "entropy": mean_entropy_loss / num_updates,
      "latent": mean_latent_loss / num_updates,
      "load_balance": mean_load_balance_loss / num_updates,
    }


class MoECTS(CTS):
  """MoE variant; identical update loop, with gating-based load balancing."""
