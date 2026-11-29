# ruff: noqa: E402
"""Play the Unitree Go2 CTS student policy and export it to ONNX.

Usage examples::

    python scripts/play_cts.py go2_cts_mjlab --checkpoint-file logs/rsl_rl/go2_cts/<run>/model_1000.pt --keyboard
    python scripts/play_cts.py go2_cts_mjlab --checkpoint-file <path>.pt --command 1.0,0.0,0.0 --headless-steps 200
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

# Prefer this repository over other editable installations of the src package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mjlab
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from scripts.go2_browser import BrowserCommandController, COMMAND_LIMITS
from scripts.play import FixedCommandController, KeyboardController


@dataclass(frozen=True)
class PlayConfig:
  """Configuration for Go2 CTS policy playback."""

  checkpoint_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: tyro.conf.FlagConversionOff[bool] = False
  video_length: int = 400
  video_height: int | None = None
  video_width: int | None = None
  viewer: Literal["auto", "native", "viser"] = "native"
  keyboard: bool = False
  """Use keyboard velocity commands (W/S=vx, A/D=vy, Q/E=yaw)."""
  browser_control: bool = False
  """Use velocity sliders in the Viser browser viewer."""
  no_terminations: tyro.conf.FlagConversionOff[bool] = False
  headless_steps: int = 0
  moe: bool | None = None
  """Student encoder type; inferred from the checkpoint when omitted."""
  command: str | None = None
  """Override random commands with a fixed vx/vy/yaw command,
  e.g. ``--command 0.5,0.0,0.0`` or ``--command "(0.5, 0.0, 0.0)"``."""


class CtsPlayEnv:
  """Adapter feeding fresh observations and optional velocity commands to viewers."""

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    controller: BrowserCommandController | KeyboardController | FixedCommandController | None,
    policy: Any,
  ):
    self._env = env
    self._controller = controller
    self._policy = policy
    self._command_term = env.unwrapped.command_manager.get_term("twist")

  @property
  def num_envs(self) -> int:
    return self._env.num_envs

  @property
  def device(self) -> torch.device:
    return self._env.device

  @property
  def cfg(self) -> Any:
    return self._env.cfg

  @property
  def unwrapped(self) -> Any:
    return self._env.unwrapped

  def _update_command(self) -> None:
    if self._controller is None:
      return
    command = torch.as_tensor(
      self._controller.read(),
      device=self._command_term.commands.device,
      dtype=self._command_term.commands.dtype,
    )
    self._command_term.commands.copy_(command.unsqueeze(0).expand_as(self._command_term.commands))
    # Freeze environment resampling while the controller supplies commands.
    self._command_term.commands_resampling_step.fill_(1e9)
    self._command_term.commands_xy_accumulation.zero_()
    self._command_term.last_is_limit_vel.fill_(False)

  def get_observations(self) -> torch.Tensor:
    self._update_command()
    # Invalidate the cached observation so the new command takes effect.
    manager = self._env.unwrapped.observation_manager
    manager._obs_buffer = None
    obs_dict = manager.compute(update_history=False)
    return obs_dict["actor"]

  def step(self, actions: torch.Tensor) -> tuple[Any, ...]:
    result = self._env.step(actions)
    reset_fn = getattr(self._policy, "reset", None)
    if reset_fn is not None:
      reset_fn(result[2])
    return result

  def reset(self) -> tuple[Any, dict]:
    result = self._env.reset()
    reset_fn = getattr(self._policy, "reset", None)
    if reset_fn is not None:
      reset_fn()
    return result

  def close(self) -> None:
    self._env.close()

  def __getattr__(self, name: str) -> Any:
    return getattr(self._env, name)


def run_play(task_id: str, cfg: PlayConfig) -> None:
  if cfg.checkpoint_file is None:
    raise ValueError("Playback requires --checkpoint-file.")
  checkpoint_path = Path(cfg.checkpoint_file).expanduser().resolve()
  if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

  resolved_viewer = _resolve_viewer(cfg.viewer)
  command_modes = (cfg.keyboard, cfg.command is not None, cfg.browser_control)
  if sum(command_modes) > 1:
    raise ValueError("Choose one of --keyboard, --command, or --browser-control.")
  if cfg.browser_control and (resolved_viewer != "viser" or cfg.headless_steps > 0):
    raise ValueError("--browser-control requires interactive playback with --viewer viser.")

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = load_env_cfg(task_id, play=True)
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
  agent_cfg = checkpoint.get("runner_cfg") or asdict(load_rl_cfg(task_id))
  if cfg.moe is None:
    cfg_moe = _infer_checkpoint_moe(checkpoint)
  else:
    cfg_moe = cfg.moe
  agent_cfg["moe"] = cfg_moe
  del checkpoint
  print(f"[INFO] Using {'MoE' if cfg_moe else 'plain'} CTS student encoder")

  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO] Terminations disabled")
  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  if not any(command_modes):
    print("[INFO] Using environment random velocity commands")

  render_mode = "rgb_array" if cfg.video else None
  env_cls = getattr(env_cfg, "class_type", ManagerBasedRlEnv)
  env: Any = env_cls(cfg=env_cfg, device=device, render_mode=render_mode)

  log_dir = checkpoint_path.parent
  if cfg.video:
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg["clip_actions"])
  runner_cls = load_runner_cls(task_id)
  runner = runner_cls(vec_env, agent_cfg, device=device)
  runner.load(
    str(checkpoint_path), load_cfg={"optimizer": False}, map_location=device
  )
  policy = runner.get_inference_policy(device=device)

  onnx_path = log_dir / "policy.onnx"
  runner.export_policy_to_onnx(str(log_dir), filename="policy.onnx")
  if hasattr(runner, "get_policy_metadata"):
    metadata = runner.get_policy_metadata(str(log_dir))
    attach_metadata_to_onnx(str(onnx_path), metadata)
  print(f"[INFO] Exported ONNX policy to {onnx_path}")

  controller: BrowserCommandController | KeyboardController | FixedCommandController | None
  if cfg.browser_control:
    controller = BrowserCommandController()
  elif cfg.keyboard:
    controller = KeyboardController(COMMAND_LIMITS)
  elif cfg.command is not None:
    controller = FixedCommandController(_parse_command(cfg.command))
  else:
    controller = None
  play_env = CtsPlayEnv(vec_env, controller, policy)

  try:
    if cfg.headless_steps > 0:
      with torch.inference_mode():
        for _ in range(cfg.headless_steps):
          actions = policy(play_env.get_observations())
          if not torch.isfinite(actions).all():
            raise RuntimeError("Policy produced non-finite actions.")
          play_env.step(actions)
      print(f"[INFO] Completed {cfg.headless_steps} headless steps")
    elif resolved_viewer == "native":
      NativeMujocoViewer(play_env, policy).run()
    else:
      server = controller.server if isinstance(controller, BrowserCommandController) else None
      ViserPlayViewer(play_env, policy, viser_server=server).run()
  finally:
    if controller is not None:
      controller.close()
    play_env.close()


def _parse_command(command: str) -> tuple[float, float, float]:
  raw = command.strip().strip("()[]")
  parts = [part for part in raw.replace(",", " ").split() if part]
  if len(parts) != 3:
    raise ValueError(
      f"Command must contain 3 numbers (vx, vy, yaw), got: {command!r}"
    )
  return tuple(float(part) for part in parts)  # type: ignore[return-value]


def _infer_checkpoint_moe(checkpoint: dict) -> bool:
  """Infer the student encoder variant from a CTS checkpoint state dict."""
  state_dict = checkpoint.get("model_state_dict", {})
  has_moe = any(
    key.startswith("student_moe_encoder.") for key in state_dict
  )
  has_plain = any(key.startswith("student_encoder.") for key in state_dict)
  if has_moe == has_plain:
    raise ValueError(
      "Could not infer CTS student encoder from checkpoint; pass "
      "--moe True or --moe False explicitly."
    )
  return has_moe


def _resolve_viewer(viewer: Literal["auto", "native", "viser"]) -> str:
  if viewer != "auto":
    return viewer
  headless = not (os.environ.get("DISPLAY") or os.environ.get("MUJOCO_GL"))
  return "viser" if headless else "native"


def main() -> None:
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=tuple(
      flag
      for flag in mjlab.TYRO_FLAGS
      if flag is not tyro.conf.FlagConversionOff
    ),
  )
  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
