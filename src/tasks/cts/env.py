"""CTS environment state that advances once per policy step."""

import math
from dataclasses import dataclass
from pathlib import Path
import tempfile

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

from src.tasks.cts.mdp.observations import _ensure_buffers
from src.tasks.cts.mdp.state import reference_step_dt
from src.tasks.cts.robot import JOINT_NAMES, LEGS


@dataclass(kw_only=True)
class CtsEnvCfg(ManagerBasedRlEnvCfg):
  check_physics: bool = True

  @property
  def class_type(self):
    return CtsEnv


class CtsEnv(ManagerBasedRlEnv):
  physics_fault_dir: Path | None = None

  def load_managers(self):
    robot = self.scene["robot"]
    if robot.joint_names != JOINT_NAMES:
      raise ValueError("CTS observations and actions require FL/FR/RL/RR joint order.")
    self.cts_foot_site_ids, foot_sites = robot.find_sites(LEGS, preserve_order=True)
    if tuple(foot_sites) != LEGS:
      raise ValueError("CTS requires FL/FR/RL/RR foot sites.")
    terrain = self.scene.terrain
    if terrain is not None:
      generator = terrain.cfg.terrain_generator
      if generator is not None and generator.curriculum:
        # Legged Gym cycles through rows by environment index. The initial
        # teacher/student assignment depends on these same indices.
        count = terrain.max_terrain_level
        initial_level = terrain.cfg.max_init_terrain_level
        if initial_level is not None:
          count = min(count, initial_level + 1)
        terrain.terrain_levels.copy_(torch.arange(self.num_envs, device=self.device) % count)
        terrain.env_origins.copy_(
          terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        )
    super().load_managers()

  def _check_physics(self, before: dict[str, torch.Tensor]) -> None:
    data = self.sim.data
    floor = self.scene["terrain_scan"].floor_z
    # The reference asset's velocity limits are 1000. The underlay should
    # keep even an overturned robot from integrating one metre below it.
    invalid = (
      ~torch.isfinite(data.qpos).all(dim=1)
      | ~(data.qvel.abs() <= 1000.).all(dim=1)
      | ~torch.isfinite(data.qacc).all(dim=1)
      | (data.qpos[:, 2] < floor - 1.)
    )
    self._raise_on_invalid(invalid, before, "physics")

  def _raise_on_invalid(self, invalid, before, stage):
    if not invalid.any():
      return
    ids = invalid.nonzero(as_tuple=False).flatten()[:8]
    data = self.sim.data
    robot = self.scene["robot"]
    terrain = self.scene.terrain
    snapshot = {
      "phase": stage,
      "policy_step": self.common_step_counter,
      "physics_step": self._sim_step_counter,
      "invalid_count": int(invalid.sum()),
      "env_ids": ids.cpu(),
      "episode_step": self.episode_length_buf[ids].cpu(),
      "commands": self.command_manager.get_command("twist")[ids].cpu(),
      "episode_origin": self.scene.env_origins[ids].cpu(),
      "before_step": {k: v[ids].cpu() for k, v in before.items()},
      "state": {
        name: getattr(data, name)[ids].cpu()
        for name in ("qpos", "qvel", "qacc", "qacc_warmstart", "ctrl")
      },
      "model_fields": {
        name: getattr(self.sim.model, name).expand(
          self.num_envs, *getattr(self.sim.model, name).shape[1:]
        )[ids].cpu()
        for name in ("body_mass", "body_inertia", "body_ipos", "geom_friction")
      },
      "robot_actuators": [
        {name: getattr(actuator, name)[ids].cpu() for name in ("stiffness", "damping", "motor_strength")}
        for actuator in robot.actuators
      ],
    }
    if hasattr(terrain, "terrain_levels"):
      snapshot["terrain_levels"] = terrain.terrain_levels[ids].cpu()
      snapshot["terrain_columns"] = terrain.terrain_types[ids].cpu()
    contact_count = int(data.nacon.item())
    worlds = data.contact.worldid[:contact_count]
    rows = torch.isin(worlds, ids).nonzero(as_tuple=False).flatten()
    snapshot["contacts"] = {
      "world_ids": worlds[rows].cpu(),
      "geom_ids": data.contact.geom[rows].cpu(),
      "distance": data.contact.dist[rows].cpu(),
      "geom_names": [self.sim.mj_model.geom(i).name for i in range(self.sim.mj_model.ngeom)],
    }
    directory = self.physics_fault_dir or Path(tempfile.mkdtemp(prefix="cts_fault_"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"physics_fault_step_{self._sim_step_counter}.pt"
    torch.save(snapshot, path)
    raise RuntimeError(f"CTS invalid {stage} at physics step {self._sim_step_counter}; snapshot: {path}")

  @property
  def max_episode_length(self) -> int:
    return math.ceil(self.max_episode_length_s / reference_step_dt(self))

  def step(self, action):
    # Observations can be recomputed by viewers and wrappers. Capture the
    # previous policy-step velocity here so those reads cannot change it.
    _ensure_buffers(self)
    self.cts_last_dof_vel.copy_(self.scene["robot"].data.joint_vel)
    self.action_manager.process_action(action.to(self.device))
    if self.cfg.check_physics:
      before = {
        "qpos": self.sim.data.qpos.clone(),
        "qvel": self.sim.data.qvel.clone(),
        "action": self.action_manager.action.clone(),
      }
    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()
      if self.cfg.check_physics:
        self._check_physics(before)
      self.scene.update(dt=self.physics_dt)

    self.episode_length_buf += 1
    self.common_step_counter += 1
    # CTS updates commands and terrain measurements before reward/reset,
    # unlike the generic mjlab environment. This also gives the curriculum
    # the terminal step's actual travel distance.
    self.sim.forward()
    self.sim.sense()
    self.command_manager.compute(dt=self.step_dt)
    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    if self.cfg.check_physics:
      self._raise_on_invalid(~torch.isfinite(self.reward_buf), before, "reward")
    self.metrics_manager.compute()

    reset_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
    if reset_ids.numel():
      self._reset_idx(reset_ids)
      # Reset writes qpos/qvel directly. Applying actuators here would
      # replace the final substep's torques for *all* worlds before logging
      # the next privileged observation, even though no physics ran.
    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)
    self.sim.forward()
    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    if self.cfg.check_physics:
      invalid_obs = ~torch.isfinite(self.obs_buf["actor"]).all(dim=-1)
      invalid_obs |= ~torch.isfinite(self.obs_buf["critic"]).all(dim=-1)
      self._raise_on_invalid(invalid_obs, before, "observation")
    return (
      self.obs_buf, self.reward_buf, self.reset_terminated,
      self.reset_time_outs, self.extras,
    )
