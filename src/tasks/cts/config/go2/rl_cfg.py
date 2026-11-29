"""RL configuration for the Unitree Go2 CTS task.

Mirrors ``Go2CfgCTS`` from the leggedgym reference: MoE student encoder by
default, plain CTS student encoder available by setting ``moe=False``.
"""

from dataclasses import dataclass, field

from mjlab.rl import RslRlBaseRunnerCfg


@dataclass
class CtsPolicyCfg:
  """Teacher/student network architecture (1:1 with the reference)."""

  init_noise_std: float = 1.0
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
  teacher_encoder_hidden_dims: tuple[int, ...] = (512, 256)
  student_encoder_hidden_dims: tuple[int, ...] = (512, 256, 256)
  plain_student_encoder_hidden_dims: tuple[int, ...] = (512, 256, 256)
  activation: str = "elu"
  latent_dim: int = 32
  norm_type: str = "l2norm"
  expert_num: int = 8


@dataclass
class CtsAlgorithmCfg:
  """CTS/MoECTS training hyperparameters (1:1 with the reference)."""

  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  entropy_coef: float = 0.01
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 1.0e-3
  student_encoder_learning_rate: float = 1e-3
  schedule: str = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  desired_kl: float = 0.01
  max_grad_norm: float = 1.0
  teacher_env_ratio: float = 0.75
  load_balance_coef: float = 0.01


@dataclass(kw_only=True)
class CtsRlCfg(RslRlBaseRunnerCfg):
  """Runner-level CTS configuration consumed by ``CtsOnPolicyRunner``."""

  history_length: int = 5
  """History frames fed to the student encoder."""

  moe: bool = True
  """Use the MoE student encoder (True) or the plain student MLP (False)."""

  policy: CtsPolicyCfg = field(default_factory=CtsPolicyCfg)
  algorithm: CtsAlgorithmCfg = field(default_factory=CtsAlgorithmCfg)


def unitree_go2_cts_runner_cfg() -> CtsRlCfg:
  """Create the RL runner configuration for Unitree Go2 CTS."""
  return CtsRlCfg(
    seed=0,
    num_steps_per_env=24,
    max_iterations=120000,
    save_interval=2000,
    experiment_name="go2_cts",
    run_name="",
    logger="tensorboard",
    upload_model=False,
    resume=False,
    load_run=".*",
    load_checkpoint="model_.*.pt",
    clip_actions=100.0,
    history_length=5,
    moe=True,
    policy=CtsPolicyCfg(),
    algorithm=CtsAlgorithmCfg(),
  )
