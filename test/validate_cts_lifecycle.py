"""Regression checks for CTS reset commands, height queries, pushes and mass DR.

Run: python test/validate_cts_lifecycle.py
Uses independent CPU environments and writes no training logs.
"""

import contextlib
import io
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import torch
from mjlab.terrains import TerrainEntityCfg

from src.tasks.cts.config.go2.env_cfgs import unitree_go2_cts_env_cfg
from src.tasks.cts.mdp import events
from src.tasks.cts.mdp.observations import _height_scan, base_height, cts_privileged_obs
from src.tasks.cts.mdp.rewards import correct_base_height
from src.tasks.cts.mdp.state import reference_step_dt


def set_pose(env, z, xy=None):
  robot = env.scene["robot"]
  state = robot.data.default_root_state.clone()
  state[:, :3] += env.scene.terrain.env_origins
  if xy is not None:
    state[:, :2] = torch.as_tensor(xy)
  state[:, 2] = z
  state[:, 3:7] = torch.tensor([1., 0., 0., 0.])
  state[:, 7:] = 0.
  robot.write_root_state_to_sim(state)
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.scene["terrain_scan"].update(dt=0.)


class CtsLifecycleChecks(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg = unitree_go2_cts_env_cfg()
    cfg.scene.num_envs = 64
    cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane", env_spacing=3.)
    cfg.curriculum = {}
    cfg.events = {k: cfg.events[k] for k in (
      "base_mass", "link_mass", "reset_robot", "reset_cts_buffers", "push_robots",
    )}
    cfg.commands["twist"].limit_vel_prob = 0.
    cfg.commands["twist"].zero_command_curriculum = None
    cfg.seed = 19
    with contextlib.redirect_stdout(io.StringIO()):
      cls.env = cfg.class_type(cfg, device="cpu")

  @classmethod
  def tearDownClass(cls):
    cls.env.close()
    torch.set_num_threads(cls.previous_threads)

  def setUp(self):
    self.env.command_manager.get_term("twist").zero_command_proba = 0.
    self.env.reset()

  def test_automatic_timeout_samples_same_commands_as_new_episode(self):
    env = self.env
    term = env.command_manager.get_term("twist")
    sample = term._resample_command
    def seeded_sample(ids, **kwargs):
      torch.manual_seed(61)
      return sample(ids, **kwargs)
    with patch.object(term, "_resample_command", side_effect=seeded_sample):
      env.reset()
      fresh = term.commands.clone()
      env.episode_length_buf.fill_(env.max_episode_length)
      _, _, terminated, truncated, extras = env.step(torch.zeros(64, 12))
    self.assertTrue(truncated.all().item())
    self.assertFalse(terminated.any().item())
    torch.testing.assert_close(term.commands, fresh, rtol=0., atol=0.)
    self.assertEqual(env.max_episode_length + 1, 1252)
    bound = 5. / (env.max_episode_length * reference_step_dt(env))
    self.assertTrue((term.commands[:, :2].abs() >= bound - 1e-6).all().item())
    self.assertEqual(extras["log"]["Episode_Metrics/finite_state_fraction"], 1.)

  def test_partial_timeout_preserves_other_env_commands_and_clock(self):
    env = self.env
    term = env.command_manager.get_term("twist")
    before = term.commands.clone()
    env.episode_length_buf[:32] = env.max_episode_length
    env.episode_length_buf[32:] = 41
    _, _, _, truncated, _ = env.step(torch.zeros(64, 12))
    self.assertTrue(truncated[:32].all().item())
    self.assertFalse(truncated[32:].any().item())
    self.assertTrue((env.episode_length_buf[:32] == 0).all().item())
    self.assertTrue((env.episode_length_buf[32:] == 42).all().item())
    bound = 5. / (env.max_episode_length * reference_step_dt(env))
    self.assertTrue((term.commands[:32, :2].abs() >= bound - 1e-6).all().item())
    torch.testing.assert_close(term.commands[32:], before[32:], rtol=0., atol=0.)

  def test_zero_command_is_eligible_after_timeout_reset(self):
    env = self.env
    term = env.command_manager.get_term("twist")
    term.zero_command_proba = 1.
    env.episode_length_buf.fill_(env.max_episode_length)
    env.step(torch.zeros(64, 12))
    torch.testing.assert_close(term.commands[:, :2], torch.zeros(64, 2))
    self.assertTrue((term.commands_resampling_step == 250).all().item())

  def test_restored_course_ranges_apply_on_a_plane(self):
    term = self.env.command_manager.get_term("twist")
    self.addCleanup(term.load_curriculum_state_dict, term.curriculum_state_dict())
    state = term.curriculum_state_dict()
    state["command_ranges"]["lin_vel_x"] = [-1.0, 1.0]
    term.load_curriculum_state_dict(state)
    torch.testing.assert_close(
      term.env_command_ranges["lin_vel_x"], torch.tensor([-1.0, 1.0]).expand(64, 2)
    )

  def test_plane_height_and_privileged_obs_below_and_above_surface(self):
    env = self.env
    for z in (-.1, .42, 12.):
      with self.subTest(z=z):
        set_pose(env, z)
        torch.testing.assert_close(base_height(env), torch.full((64,), z))
        torch.testing.assert_close(_height_scan(env, "terrain_scan"), torch.full((64, 187), z))
        expected = torch.full((64, 187), z - .5).clamp(-1., 1.) * 2.5
        torch.testing.assert_close(cts_privileged_obs(env)[:, -187:], expected)
        torch.testing.assert_close(correct_base_height(env), torch.full((64,), (z - .38)**2))

  def test_push_events_use_exact_per_episode_steps(self):
    env = self.env
    calls = []
    def record_push(env, ids, *args, **kwargs):
      if len(ids):
        calls.append((env.episode_length_buf[ids].clone(), ids.clone()))
    env.episode_length_buf.zero_()
    with patch.object(events, "push_robots", side_effect=record_push):
      for age in range(451):
        env.episode_length_buf.fill_(age)
        env.event_manager.apply(mode="step", dt=env.step_dt)
    self.assertEqual([ages[0].item() for ages, _ in calls], [0, 201, 402])
    self.assertTrue(all(len(ids) == 64 for _, ids in calls))
    env.episode_length_buf.copy_(torch.arange(64) + 180)
    with patch.object(events, "push_robots", side_effect=record_push):
      env.event_manager.apply(mode="step", dt=env.step_dt)
    self.assertEqual(calls[-1][1].tolist(), [21])

  def test_actual_timeout_pushes_only_reset_envs_at_step_zero(self):
    env = self.env
    env.episode_length_buf[:32] = env.max_episode_length
    env.episode_length_buf[32:] = 30
    with patch.object(events, "push_robots") as push:
      env.step(torch.zeros(64, 12))
    self.assertEqual(push.call_count, 1)
    ids = push.call_args.args[1]
    self.assertEqual(ids.tolist(), list(range(32)))
    self.assertTrue((env.episode_length_buf[ids] == 0).all().item())

  def test_push_uses_new_reset_com_velocity_on_timeout(self):
    env = self.env
    robot = env.scene["robot"]
    free_vel = robot.indexing.free_joint_v_adr
    env.sim.data.qvel[0, free_vel[2]] = -20.
    env.sim.forward()
    env.episode_length_buf[0] = env.max_episode_length
    original = events.push_robots
    before = []

    def record_and_push(env, ids, *args, **kwargs):
      if ids.numel():
        # Reset is yaw-only, so the cross product has the same Z in the
        # body and world frames. Use raw qvel as the independent reference.
        vel = env.sim.data.qvel[ids[:, None], free_vel]
        com = env.sim.model.body_ipos[0, robot.indexing.root_body_id]
        vz = vel[:, 2] + vel[:, 3] * com[1] - vel[:, 4] * com[0]
        before.append(vz.clone())
      original(env, ids, *args, **kwargs)

    with patch.object(events, "push_robots", side_effect=record_and_push):
      env.step(torch.zeros(64, 12))
    self.assertEqual(len(before), 1)
    self.assertTrue((before[0].abs() <= .5).all().item())
    torch.testing.assert_close(robot.data.root_com_lin_vel_w[:1, 2], before[0])

  def test_invalid_finite_physics_is_captured_before_reward(self):
    env = self.env
    original_step = env.sim.step

    def inject_excessive_velocity():
      original_step()
      env.sim.data.qvel[0, 2] = 5000.

    with TemporaryDirectory() as directory:
      env.physics_fault_dir = Path(directory)
      try:
        with patch.object(env.sim, "step", side_effect=inject_excessive_velocity), \
             patch.object(env.reward_manager, "compute", wraps=env.reward_manager.compute) as reward:
          with self.assertRaisesRegex(RuntimeError, "CTS invalid physics"):
            env.step(torch.zeros(64, 12))
        reward.assert_not_called()
        snapshot_path, = Path(directory).glob("physics_fault_step_*.pt")
        snapshot = torch.load(snapshot_path, weights_only=True)
        self.assertEqual(snapshot["env_ids"].tolist(), [0])
        self.assertEqual(snapshot["state"]["qvel"][0, 2].item(), 5000.)
        self.assertLess(snapshot["before_step"]["qvel"][0, 2].abs().item(), 1.)
      finally:
        env.physics_fault_dir = None

  def test_startup_mass_and_inertia_have_same_ratio(self):
    env = self.env
    for name in ("base_mass", "link_mass"):
      term = env.event_manager.get_term_cfg(name)
      ids = env.scene["robot"].indexing.body_ids[term.params["asset_cfg"].body_ids]
      ratio = env.sim.model.body_mass[:, ids] / env.sim.get_default_field("body_mass")[ids]
      iratio = env.sim.model.body_inertia[:, ids] / env.sim.get_default_field("body_inertia")[ids]
      torch.testing.assert_close(iratio, ratio.unsqueeze(-1).expand_as(iratio))
      if name == "link_mass":
        self.assertTrue(((ratio >= .9) & (ratio <= 1.1)).all().item())

  def test_mass_randomization_uses_defaults_and_respects_selected_envs(self):
    env = self.env
    params = dict(env.event_manager.get_term_cfg("base_mass").params)
    params["ranges"] = {0: (.5, .5)}
    before = env.sim.model.body_mass.clone()
    ids = torch.tensor([1, 7])
    for _ in range(2):
      events.body_mass_with_inertia(env, ids, **params)
    body_ids = env.scene["robot"].indexing.body_ids[params["asset_cfg"].body_ids]
    torch.testing.assert_close(
      env.sim.model.body_mass[ids[:, None], body_ids],
      (env.sim.get_default_field("body_mass")[body_ids] + .5).expand(2, -1),
    )
    unchanged = torch.tensor([i for i in range(64) if i not in (1, 7)])
    torch.testing.assert_close(env.sim.model.body_mass[unchanged], before[unchanged])


class CtsTerrainHeightChecks(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg = unitree_go2_cts_env_cfg()
    cfg.scene.num_envs = 2
    cfg.scene.terrain.terrain_generator = replace(
      cfg.scene.terrain.terrain_generator, num_rows=2, num_cols=1, border_width=2.,
      sub_terrains={"stairs_up": cfg.scene.terrain.terrain_generator.sub_terrains["stairs_up"]},
    )
    cfg.scene.terrain.max_init_terrain_level = 1
    cfg.events = {k: cfg.events[k] for k in ("reset_robot", "reset_cts_buffers")}
    cfg.curriculum = {}
    cfg.seed = 6
    with contextlib.redirect_stdout(io.StringIO()):
      cls.env = cfg.class_type(cfg, device="cpu")
      cls.env.reset()

  @classmethod
  def tearDownClass(cls):
    cls.env.close()
    torch.set_num_threads(cls.previous_threads)

  def test_initial_terrain_rows_and_origins_match_the_reference(self):
    terrain = self.env.scene.terrain
    torch.testing.assert_close(terrain.terrain_levels, torch.tensor([0, 1]))
    torch.testing.assert_close(terrain.env_origins, terrain.terrain_origins[:, 0])

  def test_stair_heights_match_ground_cells_independent_of_robot_z(self):
    env = self.env
    # Both heights query the same terrain, including surfaces ABOVE the base.
    xy = env.scene.terrain.env_origins[:, :2].clone()
    xy[:, 0] += 1.93
    xy[:, 1] += .047
    scan = env.scene["terrain_scan"]
    self.assertTrue(torch.isfinite(scan.data).all().item())
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Compare the whole scan with the CTS three-neighbour lookup using
    # independent native rays near the generated surface's lattice nodes.
    offsets = np.stack(np.meshgrid(np.arange(-8, 9) * .1, np.arange(-5, 6) * .1, indexing="ij"), -1)
    points = xy.numpy()[:, None, :] + offsets.reshape(187, 2)
    grid_origin = scan._origin_xy.numpy()
    grid = grid_origin + .1 * np.floor((points - grid_origin) / .1)
    ground = np.empty((2, 187), dtype=np.float32)
    for world in range(2):
      for ray in range(187):
        heights = []
        for offset in ((0., 0.), (.1, 0.), (0., .1)):
          px, py = grid[world, ray] + offset
          # At an exact box seam, the intended top is the maximum of the
          # two incident surfaces.
          top = -np.inf
          for dx, dy in ((1e-6, 1e-6), (1e-6, -1e-6), (-1e-6, 1e-6), (-1e-6, -1e-6)):
            distance = mujoco.mj_ray(
              model, data, np.array([px + dx, py + dy, 20.]), np.array([0., 0., -1.]),
              np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), 1, -1,
              np.array([-1], dtype=np.int32),
            )
            self.assertGreaterEqual(distance, 0.)
            top = max(top, 20. - distance)
          heights.append(top)
        ground[world, ray] = min(heights)
    for z in (-3., 4.):
      set_pose(env, z, xy)
      torch.testing.assert_close(scan.data, z - torch.from_numpy(ground), atol=2e-5, rtol=1e-5)

  def test_outside_finite_map_clamps_to_boundary_surface(self):
    env = self.env
    set_pose(env, .42, [[1000., 1000.], [-1000., -1000.]])
    scan = env.scene["terrain_scan"]
    torch.testing.assert_close(scan.data, torch.full((2, 187), .42))


if __name__ == "__main__":
  unittest.main(verbosity=2)
