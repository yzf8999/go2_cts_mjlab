"""Validate CTS terrain semantics using MuJoCo rays and logical type ids."""

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import torch

from src.tasks.cts.config.go2.env_cfgs import CTS_TERRAINS_CFG
from src.tasks.cts.mdp.state import terrain_type_ids


def build(name, difficulty=.5, roughness=None):
  cfg = copy.deepcopy(CTS_TERRAINS_CFG.sub_terrains[name])
  cfg.size = CTS_TERRAINS_CFG.size
  if roughness is not None:
    cfg = replace(cfg, roughness=roughness)
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  output = cfg.function(difficulty, spec, np.random.default_rng(41))
  return spec, output


def surface(output):
  geometry = output.geometries[0]
  field = geometry.hfield
  return np.asarray(field.userdata).reshape(field.nrow, field.ncol) * field.size[2] + geometry.geom.pos[2]


class CtsTerrainChecks(unittest.TestCase):
  def test_stairs_are_named_by_travel_from_center(self):
    for name, direction in (("stairs_up", 1), ("stairs_down", -1)):
      with self.subTest(name=name):
        spec, output = build(name)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        def height(x):
          z = 10.
          distance = mujoco.mj_ray(
            model, data, np.array([x, 4., z]), np.array([0., 0., -1.]),
            None, 1, -1, np.array([-1], dtype=np.int32),
          )
          self.assertGreater(distance, 0)
          return z - distance
        center, outside = height(4.), height(6.)
        self.assertGreater(direction * (outside - center), .04)
        self.assertAlmostEqual(center, output.origin[2], places=5)
        # At difficulty .5 the Isaac generator quantizes .165 m to 33
        # units and places exactly nine steps on each side of the centre.
        self.assertAlmostEqual(center, -direction * 9 * .165, places=5)
        self.assertAlmostEqual(height(.15), 0., places=5)
        self.assertAlmostEqual(height(8.25), 0., places=5)

  def test_both_slope_directions_exist(self):
    _, up = build("slope_up")
    _, down = build("slope_down")
    self.assertLess(up.origin[2], 0)
    self.assertGreater(down.origin[2], 0)

  def test_wave_and_rough_slope_have_five_cm_noise(self):
    for name in ("wave", "rough_slope"):
      with self.subTest(name=name):
        _, plain = build(name, roughness=False)
        _, rough = build(name, roughness=True)
        noise = surface(rough) - surface(plain)
        self.assertGreater(noise.std(), .005)
        self.assertLessEqual(np.abs(noise).max(), .050001)

  def test_level_is_not_randomly_shifted_within_row(self):
    _, first = build("rough_slope", difficulty=.001)
    _, second = build("rough_slope", difficulty=.099)
    np.testing.assert_array_equal(surface(first), surface(second))

  def test_split_slopes_share_reference_type_id(self):
    env = SimpleNamespace(
      scene=SimpleNamespace(terrain=SimpleNamespace(terrain_types=torch.arange(20))),
      cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(
        terrain_generator=CTS_TERRAINS_CFG,
      ))), device="cpu",
    )
    expected = torch.tensor([0] + [1]*4 + [2] + [3]*5 + [4]*2 + [5]*4 + [6]*3)
    torch.testing.assert_close(terrain_type_ids(env), expected)


if __name__ == "__main__":
  unittest.main(verbosity=2)
