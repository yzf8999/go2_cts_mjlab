"""CTS terrain measurements from a static XY height table."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.sensor import Sensor, SensorCfg


@dataclass
class CtsTerrainScanCfg(SensorCfg):
  size: tuple[float, float] = (1.6, 1.0)
  resolution: float = 0.1

  def build(self) -> "CtsTerrainScan":
    return CtsTerrainScan(self)


def _heightfield_surface(model, geom_id, x, y, position, half_size):
  field = model.geom_dataid[geom_id]
  rows, cols = model.hfield_nrow[field], model.hfield_ncol[field]
  start = model.hfield_adr[field]
  samples = model.hfield_data[start : start + rows * cols].reshape(rows, cols)

  u = np.clip((x - position[0] + half_size[0]) / (2 * half_size[0]), 0, 1) * (cols - 1)
  v = np.clip((y - position[1] + half_size[1]) / (2 * half_size[1]), 0, 1) * (rows - 1)
  col = np.minimum(u.astype(int), cols - 2)
  row = np.minimum(v.astype(int), rows - 2)
  dx, dy = (u - col)[:, None], (v - row)[None, :]
  a = samples[row[None, :], col[:, None]]
  b = samples[row[None, :], col[:, None] + 1]
  c = samples[row[None, :] + 1, col[:, None]]
  d = samples[row[None, :] + 1, col[:, None] + 1]
  # MuJoCo splits each cell along its lower-left to upper-right diagonal.
  height = np.where(
    dx >= dy,
    a + dx * (b - a) + dy * (d - b),
    a + dy * (c - a) + dx * (d - c),
  )
  return position[2] + model.hfield_size[field, 2] * height


class CtsTerrainScan(Sensor[torch.Tensor]):
  """Query base-relative heights in the reference x-major order.

  The terrain is static. Sample the compiled MuJoCo surfaces once, then use
  the reference's clamped, three-neighbour height lookup on the device.
  """

  def __init__(self, cfg: CtsTerrainScanCfg):
    super().__init__()
    self.cfg = cfg

  def edit_spec(self, scene_spec, entities):
    self._robot = entities["robot"]
    terrain = scene_spec.body("terrain")
    if terrain is None or not terrain.geoms:
      raise ValueError("CTS requires a plane or a generated terrain.")
    if any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in terrain.geoms):
      return

    # Keep a physical surface below tile seams and outside the finite map.
    # It sits entirely below the authored terrain, including the stair wells.
    surface_minima = [
      g.pos[2] + g.size[2] if g.type == mujoco.mjtGeom.mjGEOM_BOX else g.pos[2]
      for g in terrain.geoms
    ]
    terrain.add_geom(
      name="cts_underlay",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=(0.0, 0.0, 0.01),
      pos=(0.0, 0.0, min(surface_minima) - 0.25),
      rgba=(0.35, 0.35, 0.35, 0.0),
    )

  def initialize(self, mj_model, model, data, device):
    del model
    self._data = data
    self._root_qpos_ids = self._robot.indexing.free_joint_q_adr
    nx, ny = (round(width / self.cfg.resolution) + 1 for width in self.cfg.size)
    grid_x, grid_y = torch.meshgrid(
      torch.linspace(-self.cfg.size[0] / 2, self.cfg.size[0] / 2, nx, device=device),
      torch.linspace(-self.cfg.size[1] / 2, self.cfg.size[1] / 2, ny, device=device),
      indexing="ij",
    )
    self._offsets = torch.stack((grid_x.flatten(), grid_y.flatten()), dim=-1)
    self._build_height_table(mj_model, device)

  def _build_height_table(self, model, device):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    terrain_id = model.body("terrain").id
    boxes, fields, floors = [], [], []
    for geom_id in np.flatnonzero(model.geom_bodyid == terrain_id):
      kind = model.geom_type[geom_id]
      pos = data.geom_xpos[geom_id]
      if not np.allclose(data.geom_xmat[geom_id], np.eye(3).flatten()):
        raise ValueError("CTS height table requires axis-aligned terrain geometry.")
      if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        floors.append(float(pos[2]))
      elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        half_size = model.geom_size[geom_id, :2]
        boxes.append((geom_id, pos, half_size))
      elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
        half_size = model.hfield_size[model.geom_dataid[geom_id], :2]
        fields.append((geom_id, pos, half_size))
      else:
        raise ValueError("CTS height table supports plane, box and heightfield terrain.")

    self.floor_z = max(floors)
    surfaces = boxes + fields
    self._heights = None
    self.height_min = self.height_max = self.floor_z
    if not surfaces:
      return

    cell = self.cfg.resolution
    lower = np.ceil((np.min([p[:2] - s for _, p, s in surfaces], axis=0) - 1e-7) / cell)
    upper = np.floor((np.max([p[:2] + s for _, p, s in surfaces], axis=0) + 1e-7) / cell)
    x, y = (np.arange(lo, hi + 1) * cell for lo, hi in zip(lower, upper, strict=True))
    heights = np.full((len(x), len(y)), self.floor_z, dtype=np.float32)
    for geom_id, pos, half_size in surfaces:
      # Include coincident box edges despite floating-point rounding.
      xmin, ymin = pos[:2] - half_size - 1e-7
      xmax, ymax = pos[:2] + half_size + 1e-7
      ix = slice(np.searchsorted(x, xmin), np.searchsorted(x, xmax, side="right"))
      iy = slice(np.searchsorted(y, ymin), np.searchsorted(y, ymax, side="right"))
      if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_HFIELD:
        top = _heightfield_surface(model, geom_id, x[ix], y[iy], pos, half_size)
      else:
        top = pos[2] + model.geom_size[geom_id, 2]
      np.maximum(heights[ix, iy], top, out=heights[ix, iy])
    self.height_min = float(heights.min())
    self.height_max = float(heights.max())
    self._origin_xy = torch.as_tensor(lower * cell, dtype=torch.float32, device=device)
    self._last_cell = torch.tensor([len(x) - 2, len(y) - 2], device=device)
    self._heights = torch.from_numpy(heights).to(device=device)

  def ground_height(self, xy: torch.Tensor) -> torch.Tensor:
    if self._heights is None:
      return torch.full_like(xy[..., 0], self.floor_z)
    # Clamp before converting to integers so large finite positions do not
    # overflow. The last valid cell has neighbours in both +X and +Y.
    indices = ((xy - self._origin_xy) / self.cfg.resolution).clamp_min_(0.)
    ix, iy = torch.minimum(indices, self._last_cell).long().unbind(-1)
    return torch.minimum(
      self._heights[ix, iy],
      torch.minimum(self._heights[ix + 1, iy], self._heights[ix, iy + 1]),
    )

  def _compute_data(self) -> torch.Tensor:
    root = self._data.qpos[:, self._root_qpos_ids]
    w, z = root[:, 3], root[:, 6]
    # Same yaw-only quaternion projection as Legged Gym. For a zero
    # projection (an exactly overturned base) the scan stays world-aligned.
    norm_sq = (w.square() + z.square()).clamp_min(1e-12)
    c = (1. - 2. * z.square() / norm_sq)[:, None]
    s = (2. * w * z / norm_sq)[:, None]
    x, y = self._offsets.unbind(-1)
    xy = torch.stack((c * x - s * y, s * x + c * y), dim=-1) + root[:, None, :2]
    return root[:, 2:3] - self.ground_height(xy)
