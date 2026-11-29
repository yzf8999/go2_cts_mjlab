"""CTS algorithm, observation layout and ONNX regression checks.

Run with: python test/validate_cts.py
"""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnxruntime as ort
import torch
from mjlab.actuator.actuator import ActuatorCmd

from src.tasks.cts.actuator import CtsPdActuator
from src.tasks.cts.config.go2.env_cfgs import unitree_go2_cts_env_cfg
from src.tasks.cts.mdp.commands import CtsCommandTerm
from src.tasks.cts.mdp.observations import _BASE_HEIGHT_SCAN_MASK, joint_torques
from src.tasks.cts.rl.algorithm import CTS
from src.tasks.cts.rl.models import ActorCriticCTS, ActorCriticMoECTS
from src.tasks.cts.rl.runner import CtsInferencePolicy, CtsOnnxPolicy, CtsOnPolicyRunner
from src.tasks.cts.rl.utils import MLP


def make_model(moe: bool):
  cls = ActorCriticMoECTS if moe else ActorCriticCTS
  kwargs = {"expert_num": 2} if moe else {}
  with contextlib.redirect_stdout(io.StringIO()):
    return cls(
      45, 263, 12, 4, 5,
      actor_hidden_dims=[24, 16],
      critic_hidden_dims=[24, 16],
      teacher_encoder_hidden_dims=[24, 16],
      student_encoder_hidden_dims=[24, 16],
      latent_dim=8,
      **kwargs,
    )


class CtsRegressionChecks(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)

  def test_repeated_output_width_does_not_remove_hidden_activation(self):
    model = MLP([3, 2, 2])
    self.assertIsInstance(model.network[1], torch.nn.ELU)
    self.assertEqual(len(model.network), 3)

  def test_episode_logs_weight_counts_and_report_termination_fraction(self):
    scalars = {}
    runner = object.__new__(CtsOnPolicyRunner)
    runner.writer = SimpleNamespace(add_scalar=lambda key, value, step: scalars.update({key: value}))
    runner.env = SimpleNamespace(num_envs=4)
    runner.model = make_model(False)
    runner.alg = SimpleNamespace(learning_rate=.001)
    runner.num_steps_per_env = 2
    runner.current_learning_iteration = 1
    runner.start_learning_iteration = 0
    runner.tot_time = 1.
    runner.tot_timesteps = 8
    runner._terrain_level_stats = lambda: []
    episodes = [
      {"_episode_count": 1, "Episode_Reward/tracking": 1., "Episode_Termination/time_out": 1,
       "Episode_Metrics/upright_fraction": .2},
      {"_episode_count": 3, "Episode_Reward/tracking": 5., "Episode_Termination/time_out": 3,
       "Episode_Metrics/upright_fraction": 1.},
    ]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      runner._log(0, 1, .5, .5, {}, episodes, deque(), deque(), deque(), deque())
    self.assertEqual(scalars["Episode/rew_tracking"], 4.)
    self.assertEqual(scalars["Termination/time_out_fraction"], 1.)
    self.assertAlmostEqual(scalars["Metrics/upright_fraction"], .8)
    self.assertEqual(scalars["Train/completed_episodes"], 4)
    self.assertIn("ETA: 0.0s", output.getvalue())
    runner.tot_time = 5001.
    runner._learning_start_time = 5000.
    runner.start_learning_iteration = 2000
    runner.current_learning_iteration = 2001
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      runner._log(2000, 2010, .5, .5, {}, [], deque(), deque(), deque(), deque())
    self.assertIn("ETA: 9.0s", output.getvalue())

  def test_bootstrap_and_timeouts_use_storage_order(self):
    alg = CTS(make_model(False), 4, 5, gamma=1.0, lam=1.0)
    alg.init_storage(4, 1, [45], [263], [12])
    obs = torch.zeros(4, 45)
    privileged = torch.arange(1.0, 5.0).view(4, 1).repeat(1, 263)
    history = torch.zeros(4, 225)
    alg.model.evaluate = lambda p, h, teacher: p[:, :1]
    with torch.inference_mode():
      alg.act(obs, privileged, history)
      alg.process_env_step(
        torch.tensor([10., 20., 30., 40.]), torch.ones(4),
        {"time_outs": torch.tensor([True, False, True, False])},
      )
      # Storage order is envs [1, 2, 3, 0].
      torch.testing.assert_close(
        alg.storage.rewards[0, :, 0], torch.tensor([20., 33., 40., 11.])
      )
      alg.storage.rewards.zero_()
      alg.storage.dones.zero_()
      alg.storage.values.zero_()
      alg.compute_returns(privileged, history)
      torch.testing.assert_close(
        alg.storage.returns[0, :, 0], torch.tensor([2., 3., 4., 1.])
      )

  def test_both_variants_update_teacher_and_student(self):
    for moe in (False, True):
      with self.subTest(moe=moe):
        model = make_model(moe)
        student = model.student_moe_encoder if moe else model.student_encoder
        teacher_before = torch.cat([p.detach().flatten() for p in model.teacher_encoder.parameters()])
        student_before = torch.cat([p.detach().flatten() for p in student.parameters()])
        alg = CTS(model, 4, 5, num_learning_epochs=1, num_mini_batches=1)
        alg.init_storage(4, 2, [45], [263], [12])
        with torch.inference_mode():
          for _ in range(2):
            alg.act(torch.randn(4, 45), torch.randn(4, 263), torch.randn(4, 225))
            alg.process_env_step(torch.randn(4), torch.zeros(4), {})
          alg.compute_returns(torch.randn(4, 263), torch.randn(4, 225))
        losses = alg.update()
        self.assertTrue(all(math.isfinite(v) for v in losses.values()))
        self.assertGreater(losses["latent"], 0)
        teacher_after = torch.cat([p.detach().flatten() for p in model.teacher_encoder.parameters()])
        student_after = torch.cat([p.detach().flatten() for p in student.parameters()])
        self.assertFalse(torch.equal(teacher_before, teacher_after))
        self.assertFalse(torch.equal(student_before, student_after))
        self.assertEqual(alg.storage.step, 0)

  def test_base_height_mask_covers_reference_center_rectangle(self):
    self.assertEqual(_BASE_HEIGHT_SCAN_MASK.sum().item(), 15)
    expected = torch.zeros((17, 11))
    expected[6:11, 4:7] = 1.
    torch.testing.assert_close(_BASE_HEIGHT_SCAN_MASK, expected.flatten())

  def test_command_curriculum_resumes_mid_ramp(self):
    cfg = unitree_go2_cts_env_cfg().commands["twist"]
    term = object.__new__(CtsCommandTerm)
    term.cfg = cfg
    term.command_ranges = {key: list(value) for key, value in cfg.ranges.items()}
    term.command_range_curriculum = sorted(
      cfg.command_range_curriculum, key=lambda item: item["iter"], reverse=True
    )
    term.command_range_start = None
    term.zero_command_proba = 0.1
    term._env = SimpleNamespace(
      common_step_counter=22500 * 24,
      scene=SimpleNamespace(terrain=None), num_envs=1, device="cpu",
    )
    term._init_env_command_ranges()
    term._update_command_ranges()
    self.assertEqual(term.command_ranges["lin_vel_x"], [-.75, .75])
    saved = term.curriculum_state_dict()
    resumed = object.__new__(CtsCommandTerm)
    resumed.cfg = cfg
    resumed._env = term._env
    resumed.command_ranges = cfg.ranges
    resumed._init_env_command_ranges()
    resumed.load_curriculum_state_dict(saved)
    resumed._env.common_step_counter = 25000 * 24
    with contextlib.redirect_stdout(io.StringIO()):
      resumed._update_command_ranges()
    self.assertEqual(resumed.command_ranges["lin_vel_x"], [-1., 1.])
    self.assertEqual(len(resumed.command_range_curriculum), 1)
    # The saved snapshot and the original command term remain independent.
    self.assertEqual(term.command_ranges["lin_vel_x"], [-.75, .75])

  def test_torques_follow_joint_order(self):
    actuators = [
      SimpleNamespace(target_ids=torch.tensor([0, 3]), ctrl_ids=torch.tensor([0, 1])),
      SimpleNamespace(target_ids=torch.tensor([1, 4]), ctrl_ids=torch.tensor([2, 3])),
      SimpleNamespace(target_ids=torch.tensor([2, 5]), ctrl_ids=torch.tensor([4, 5])),
    ]
    robot = SimpleNamespace(
      num_joints=6, actuators=actuators,
      data=SimpleNamespace(actuator_force=torch.arange(6.).view(1, 6)),
    )
    env = SimpleNamespace(scene={"robot": robot}, device="cpu")
    torch.testing.assert_close(joint_torques(env), torch.tensor([[0., 2., 4., 1., 3., 5.]]))

  def test_strength_multiplies_after_torque_clipping(self):
    actuator = object.__new__(CtsPdActuator)
    actuator.stiffness = torch.tensor([[20.]])
    actuator.damping = torch.tensor([[.5]])
    actuator.force_limit = torch.tensor([[10.]])
    actuator.motor_strength = torch.tensor([[1.2]])
    zero = torch.zeros(1, 1)
    cmd = ActuatorCmd(torch.ones(1, 1), zero, zero, zero, zero)
    torch.testing.assert_close(actuator.compute(cmd), torch.tensor([[12.]]))

  def test_multistep_student_and_onnx_parity_with_reset(self):
    for moe in (False, True):
      with self.subTest(moe=moe), tempfile.TemporaryDirectory() as directory:
        model = make_model(moe).eval()
        runner = object.__new__(CtsOnPolicyRunner)
        runner.model = model
        runner.export_policy_to_onnx(directory)
        session = ort.InferenceSession(
          str(Path(directory) / "policy.onnx"), providers=["CPUExecutionProvider"]
        )
        policy = CtsInferencePolicy(model)
        stateless = CtsOnnxPolicy(model)
        history = torch.zeros(1, 5, 45)
        with torch.inference_mode():
          for step in range(7):
            if step == 3:
              policy.reset(torch.ones(1))
              history.zero_()
            obs = torch.randn(1, 45)
            history = torch.cat([history[:, 1:], obs.unsqueeze(1)], 1)
            actions = policy(obs)
            torch.testing.assert_close(actions, stateless(history))
            exported = session.run(None, {"observation_history": history.numpy()})[0]
            np.testing.assert_allclose(exported, actions.numpy(), rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
  unittest.main(verbosity=2)
