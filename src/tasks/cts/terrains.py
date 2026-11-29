"""mjlab terrain adapters preserving CTS levels and surface roughness."""

from dataclasses import dataclass, replace
import math

import mujoco
import numpy as np
from scipy.ndimage import zoom
from mjlab.terrains import (
  BoxFlatTerrainCfg, BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg,
  HfDiscreteObstaclesTerrainCfg, HfPyramidSlopedTerrainCfg, HfWaveTerrainCfg,
)
from mjlab.terrains.terrain_generator import TerrainGeometry


CTS_PATCH_SIZE = 8.0
CTS_TILE_SPACING = 0.5


def _add_roughness(output, rng, size):
  """Add +/-5 cm noise sampled at 20 cm and quantized to 5 mm."""
  geometry = output.geometries[0]
  field, geom = geometry.hfield, geometry.geom
  shape = (field.nrow, field.ncol)
  heights = np.asarray(field.userdata).reshape(shape) * field.size[2] + geom.pos[2]
  coarse_shape = (round(size[1] / .2), round(size[0] / .2))
  coarse = rng.integers(-10, 11, size=coarse_shape) * .005
  noise = zoom(coarse, (shape[0] / coarse_shape[0], shape[1] / coarse_shape[1]), order=1)
  heights += np.rint(noise / .005) * .005
  low, high = float(heights.min()), float(heights.max())
  height_range = max(high - low, .005)
  field.size[2] = height_range
  field.size[3] = max(field.size[3], .1)
  field.userdata = ((heights - low) / height_range).flatten().astype(np.float32).tolist()
  geom.pos[2] = low
  # Source spawns at the highest point in the central 2 m square.
  cy, cx = shape[0] // 2, shape[1] // 2
  ry, rx = round(shape[0] / size[1]), round(shape[1] / size[0])
  output.origin[2] = heights[cy-ry:cy+ry, cx-rx:cx+rx].max()
  return output


@dataclass(kw_only=True)
class _CtsTile:
  tile_spacing: float = CTS_TILE_SPACING
  roughness = False

  def function(self, difficulty, spec, rng):
    # The source uses row / 10. mjlab otherwise jitters every patch's level.
    difficulty = math.floor(difficulty * 10 + 1e-8) / 10
    sx, sy = self.size
    gap = self.tile_spacing
    patch = replace(self, size=(sx - gap, sy - gap))
    output = patch._make_patch(difficulty, spec, rng)
    if patch.roughness:
      _add_roughness(output, rng, patch.size)
    if gap > 0:
      # Legged Gym leaves a flat 0.5 m strip between the 8 m patches.
      body = spec.body("terrain")
      for width, length, cx, cy in (
        (gap, sy, sx - gap / 2, sy / 2),
        (sx - gap, gap, (sx - gap) / 2, sy - gap / 2),
      ):
        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(width / 2, length / 2, 0.1), pos=(cx, cy, -0.1),
          rgba=(0.42, 0.42, 0.42, 1.0),
        )
        output.geometries.append(TerrainGeometry(geom=geom))
    return output

  def _make_patch(self, difficulty, spec, rng):
    return super().function(difficulty, spec, rng)


class _CtsStairs:
  def _make_patch(self, difficulty, spec, rng):
    minimum, maximum = self.step_height_range
    step = int((minimum + difficulty * (maximum - minimum)) / .005) * .005
    # The reference adds the next ring while the remaining width is still
    # larger than the platform. Its outer ring is at height zero.
    span = min(self.size) - 2 * self.border_width
    count = max(0, math.ceil((span - self.platform_width) / (2 * self.step_width)))
    patch = replace(
      self, step_height_range=(step, step),
      platform_width=span - 2 * count * self.step_width - 1e-6,
    )
    output = super(_CtsTile, patch).function(difficulty, spec, rng)
    shift = step if isinstance(self, BoxInvertedPyramidStairsTerrainCfg) else -step
    for geometry in output.geometries:
      geometry.geom.pos[2] += shift
    output.origin[2] += shift
    return output


@dataclass(kw_only=True)
class CtsWaveTerrainCfg(_CtsTile, HfWaveTerrainCfg):
  roughness: bool = True


@dataclass(kw_only=True)
class CtsSlopeTerrainCfg(_CtsTile, HfPyramidSlopedTerrainCfg):
  roughness: bool = False


@dataclass(kw_only=True)
class CtsStairsTerrainCfg(_CtsStairs, _CtsTile, BoxPyramidStairsTerrainCfg):
  pass


@dataclass(kw_only=True)
class CtsInvertedStairsTerrainCfg(_CtsStairs, _CtsTile, BoxInvertedPyramidStairsTerrainCfg):
  pass


@dataclass(kw_only=True)
class CtsObstaclesTerrainCfg(_CtsTile, HfDiscreteObstaclesTerrainCfg):
  pass


@dataclass(kw_only=True)
class CtsFlatTerrainCfg(_CtsTile, BoxFlatTerrainCfg):
  pass
