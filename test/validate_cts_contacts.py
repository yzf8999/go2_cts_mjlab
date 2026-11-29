"""Check CTS foot support, leg collisions and force signs in real simulation.

Run with: python test/validate_cts_contacts.py
Uses two CPU environments and does not write training logs.
"""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from mjlab.terrains import TerrainEntityCfg

from src.tasks.cts.config.go2.env_cfgs import unitree_go2_cts_env_cfg
from src.tasks.cts.mdp.events import ground_contact_friction
from src.tasks.cts.mdp.observations import _foot_contact_forces
from src.tasks.cts.mdp.rewards import collision, feet_air_time
from src.tasks.cts.mdp.terminations import base_contact


class CtsContactChecks(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg = unitree_go2_cts_env_cfg()
    cfg.scene.num_envs = 2
    cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane", env_spacing=3.0)
    cfg.curriculum = {}
    cfg.events = {key: cfg.events[key] for key in (
      "geom_friction", "reset_robot", "reset_cts_buffers",
    )}
    cfg.events["geom_friction"].params["robot_friction_range"] = (1.0, 1.0)
    # Reference CTS is timeout-only: physical falls must remain observable.
    cfg.seed = 0
    with contextlib.redirect_stdout(io.StringIO()):
      cls.env = cfg.class_type(cfg, device="cpu")
    cls.robot = cls.env.scene["robot"]
    cls.actions = torch.zeros(2, 12)

  @classmethod
  def tearDownClass(cls):
    cls.env.close()
    torch.set_num_threads(cls.previous_threads)

  def setUp(self):
    self.env.reset()
    self.set_pose()

  def set_pose(self, height=0.42, roll=0.0):
    state = self.robot.data.default_root_state.clone()
    state[:, :3] += self.env.scene.terrain.env_origins
    state[:, 2] = height
    state[:, 3:7] = torch.tensor([
      torch.cos(torch.tensor(roll / 2)), torch.sin(torch.tensor(roll / 2)), 0., 0.,
    ])
    state[:, 7:] = 0
    self.robot.write_root_state_to_sim(state)
    self.robot.write_joint_state_to_sim(
      self.robot.data.default_joint_pos.clone(), torch.zeros_like(self.robot.data.joint_vel)
    )
    self.env.scene.write_data_to_sim()
    self.env.sim.forward()
    self.env.sim.sense()

  def settle(self):
    for _ in range(25):
      self.env.step(self.actions)

  def test_normal_foot_support_is_not_leg_collision(self):
    self.settle()
    feet = self.env.scene["feet_ground_contact"].data
    self.assertTrue((feet.found > 0).all().item())
    self.assertFalse(base_contact(self.env, "base_ground_contact").any().item())
    torch.testing.assert_close(collision(self.env), torch.zeros(2))

  def test_support_force_and_airtime_use_terrain_on_foot_sign(self):
    self.settle()
    reaction = _foot_contact_forces(self.env, "feet_ground_contact")
    self.assertTrue((reaction[..., 2] > 1.0).all().item())
    self.env.cts_feet_air_time.fill_(0.6)
    self.env.cts_last_contacts.zero_()
    self.env.command_manager.get_term("twist").commands[:, 0] = 0.5
    first_landing_reward = feet_air_time(self.env)
    self.assertTrue((first_landing_reward > 0).all().item())
    torch.testing.assert_close(self.env.cts_feet_air_time, torch.zeros(2, 4))
    torch.testing.assert_close(feet_air_time(self.env), torch.zeros(2))

  def test_actual_leg_and_base_contact_are_still_detected(self):
    # Place the side of the leg in the plane so the test does not depend on
    # the exact tumble trajectory after changing the rigid-body collision shapes.
    self.set_pose(height=0.035, roll=torch.pi / 2)
    self.assertTrue((collision(self.env) > 0).any().item())
    # Upside down, the legs cannot prevent the base from reaching the plane.
    self.set_pose(height=0.12, roll=torch.pi)
    saw_base_contact = False
    for _ in range(20):
      self.env.step(self.actions)
      saw_base_contact |= base_contact(self.env, "base_ground_contact").any().item()
    self.assertTrue(saw_base_contact)

  def test_candidate_contact_below_force_threshold_is_not_terminal(self):
    force = torch.zeros(1, 1, 3)
    env = SimpleNamespace(scene={
      "base": SimpleNamespace(data=SimpleNamespace(force=force)),
    })
    self.assertFalse(base_contact(env, "base").item())
    force[..., 2] = -2.0
    self.assertTrue(base_contact(env, "base").item())

  def test_reference_fall_is_diagnostic_and_only_timeout_resets(self):
    self.set_pose(height=0.12, roll=torch.pi)
    saw_contact = False
    for _ in range(20):
      _, _, terminated, truncated, _ = self.env.step(self.actions)
      saw_contact |= base_contact(self.env, "base_ground_contact").any().item()
      self.assertFalse(terminated.any().item())
      self.assertFalse(truncated.any().item())
    self.assertTrue(saw_contact)
    self.env.episode_length_buf.fill_(self.env.max_episode_length - 1)
    self.assertFalse(self.env.step(self.actions)[3].any().item())
    self.assertTrue(self.env.step(self.actions)[3].all().item())
    self.assertTrue((self.env.episode_length_buf == 0).all().item())

  def test_commands_are_updated_before_rewards(self):
    order = []
    command_manager, reward_manager = self.env.command_manager, self.env.reward_manager
    original_command, original_reward = command_manager.compute, reward_manager.compute
    def command_compute(dt):
      order.append("command")
      return original_command(dt)
    def reward_compute(dt):
      order.append("reward")
      return original_reward(dt)
    command_manager.compute, reward_manager.compute = command_compute, reward_compute
    try:
      self.env.step(self.actions)
    finally:
      command_manager.compute, reward_manager.compute = original_command, original_reward
    self.assertEqual(order, ["command", "reward"])

  def test_collision_counts_penetrating_bodies_above_the_force_threshold(self):
    self.assertEqual(self.env.scene["thigh_calf_contact"].data.force.shape, (2, 8, 3))
    forces = torch.zeros(1, 8, 3)
    forces[0, 1, 2] = 2.0
    forces[0, 3, 2] = 0.09
    env = SimpleNamespace(num_envs=1, scene={
      "thigh_calf_contact": SimpleNamespace(data=SimpleNamespace(force=forces)),
    })
    torch.testing.assert_close(collision(env), torch.ones(1))
    forces[0, 0, 2] = 2.0
    torch.testing.assert_close(collision(env), torch.full((1,), 2.0))

  def test_actual_foot_and_thigh_contact_use_the_physx_material_average(self):
    env = self.env
    original = env.sim.model.geom_friction.clone()
    self.addCleanup(env.sim.model.geom_friction.copy_, original)
    params = dict(env.event_manager.get_term_cfg("geom_friction").params)
    params["robot_friction_range"] = (.2, .2)
    ground_contact_friction(env, torch.tensor([0]), **params)

    def check_contacts(suffix):
      contacts = env.sim.data.contact
      count = int(env.sim.data.nacon.item())
      names = [env.sim.mj_model.geom(i).name for i in range(env.sim.mj_model.ngeom)]
      indices = [i for i, pair in enumerate(contacts.geom[:count])
                 if any(names[int(g)].endswith(suffix) for g in pair)]
      worlds = contacts.worldid[indices]
      self.assertEqual(set(worlds.tolist()), {0, 1})
      expected = torch.tensor([.6, 1.])[worlds.long()]
      torch.testing.assert_close(contacts.friction[indices, 0], expected)

    self.set_pose(height=.28)
    check_contacts("_foot_collision")
    self.set_pose(height=.034, roll=torch.pi / 2)
    check_contacts("_thigh_collision")

  def test_native_model_keeps_reference_foot_and_calf_inertia_separate(self):
    model = self.env.sim.mj_model
    for leg in ("FL", "FR", "RL", "RR"):
      foot = model.body(f"robot/{leg}_foot")
      calf = model.body(f"robot/{leg}_calf")
      self.assertAlmostEqual(foot.mass.item(), .04)
      self.assertAlmostEqual(calf.mass.item(), .154)
      self.assertAlmostEqual(calf.inertia.sum().item(), .0022129)
      self.assertEqual(foot.parentid.item(), calf.id)
      torch.testing.assert_close(torch.from_numpy(foot.ipos), torch.zeros(3, dtype=torch.float64))
    for head in ("Head_upper", "Head_lower"):
      body = model.body(f"robot/{head}")
      self.assertAlmostEqual(body.mass.item(), .001)
      torch.testing.assert_close(torch.from_numpy(body.ipos), torch.zeros(3, dtype=torch.float64))


if __name__ == "__main__":
  unittest.main(verbosity=2)
