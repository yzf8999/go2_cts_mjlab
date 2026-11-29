"""Network building blocks for the CTS teacher-student models.

Ported from the CTS reference rsl_rl modules (``modules/utils.py``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_activation(act_name: str) -> nn.Module:
  if act_name == "elu":
    return nn.ELU()
  if act_name == "selu":
    return nn.SELU()
  if act_name == "relu":
    return nn.ReLU()
  if act_name == "crelu":
    return nn.ReLU()
  if act_name == "lrelu":
    return nn.LeakyReLU()
  if act_name == "tanh":
    return nn.Tanh()
  if act_name == "sigmoid":
    return nn.Sigmoid()
  raise ValueError(f"Invalid activation function: {act_name}")


class L2Norm(nn.Module):
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2.0, dim=-1)


class SimNorm(nn.Module):
  """Simplicial normalization (arxiv.org/abs/2204.00616)."""

  def __init__(self, dim: int = 8):
    super().__init__()
    self.dim = dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.view(*shape[:-1], -1, self.dim)
    x = F.softmax(x, dim=-1)
    return x.view(shape)


class MLP(nn.Module):
  def __init__(
    self,
    dims: list[int],
    activation: str = "elu",
    last_activation: bool = False,
  ):
    super().__init__()
    act = get_activation(activation)
    layers: list[nn.Module] = []
    for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
      layers.append(nn.Linear(in_dim, out_dim))
      if index < len(dims) - 2 or last_activation:
        layers.append(act)
    self.network = nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.network(x)


class Experts(nn.Module):
  def __init__(
    self,
    expert_num: int,
    input_dim: int,
    backbone_hidden_dims: list[int],
    expert_hidden_dim: int,
    output_dim: int,
    activation: str = "elu",
  ):
    super().__init__()
    self.expert_num = expert_num
    self.output_dim = output_dim
    self.backbone = MLP(
      [input_dim, *backbone_hidden_dims, expert_num * expert_hidden_dim],
      activation,
      last_activation=True,
    )
    self.experts = nn.Conv1d(
      in_channels=expert_num * expert_hidden_dim,
      out_channels=expert_num * output_dim,
      kernel_size=1,
      groups=expert_num,
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    shared_features = self.backbone(x).unsqueeze(-1)
    expert_outs = self.experts(shared_features).squeeze(-1)
    return expert_outs.reshape(-1, self.expert_num, self.output_dim)


class MoE(nn.Module):
  def __init__(
    self,
    expert_num: int,
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation: str = "elu",
  ):
    super().__init__()
    self.experts = Experts(
      expert_num=expert_num,
      input_dim=input_dim,
      backbone_hidden_dims=hidden_dims[:-1],
      expert_hidden_dim=hidden_dims[-1],
      output_dim=output_dim,
      activation=activation,
    )
    self.gating_network = nn.Sequential(
      MLP([input_dim, *hidden_dims[:-1], expert_num], activation),
      nn.Softmax(dim=-1),
    )

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weights = self.gating_network(x)
    expert_outs = self.experts(x)
    output = torch.sum(weights.unsqueeze(-1) * expert_outs, dim=1)
    return output, weights


class StudentMoEEncoder(nn.Module):
  def __init__(
    self,
    expert_num: int,
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation: str = "elu",
    norm_type: str = "l2norm",
  ):
    super().__init__()
    assert norm_type in ("l2norm", "simnorm")
    self.norm_layer = L2Norm() if norm_type == "l2norm" else SimNorm()
    self.moe = MoE(
      expert_num=expert_num,
      input_dim=input_dim,
      hidden_dims=hidden_dims,
      output_dim=output_dim,
      activation=activation,
    )

  def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    latent, weights = self.moe(obs)
    latent = self.norm_layer(latent)
    return latent, weights
