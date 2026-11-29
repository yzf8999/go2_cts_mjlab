"""Go2 asset adjustments specific to the Legged Gym CTS task."""

import math

import mujoco
import numpy as np

from src.assets.robots.unitree_go2.go2_constants import get_spec


LEGS = ("FL", "FR", "RL", "RR")
JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
FOOT_BODIES = tuple(f"{leg}_foot" for leg in LEGS)
PENALIZED_BODIES = tuple(f"{leg}_{part}" for leg in LEGS for part in ("thigh", "calf"))


def _attach_collision_link(spec, parent, name, position, mass, geom, offset=(0., 0., 0.)):
  """Move a welded collision onto the corresponding reference rigid body."""
  # The link offset is relative to the parent. Its COM is at its own origin.
  body = parent.add_body(
    name=name, pos=position, mass=mass, ipos=(0., 0., 0.),
    iquat=(1., 0., 0., 0.), inertia=(9.6e-6,) * 3,
    explicitinertial=True,
  )
  body.add_geom(
    name=geom.name, type=geom.type, size=geom.size, pos=offset,
    quat=geom.quat, group=geom.group, rgba=geom.rgba,
  )
  spec.delete(geom)
  return body


def get_cts_go2_spec() -> mujoco.MjSpec:
  spec = get_spec()
  # Isaac's URDF import requests capsules for cylinder collision shapes.
  for geom in spec.geoms:
    if geom.name.endswith("_collision") and geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
      geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE

  # Isaac retains the URDF head and foot links as separate fixed bodies.
  # Match their inertias and apply mass randomization to each independently.
  base = spec.body("base_link")
  head = _attach_collision_link(
    spec, base, "Head_upper", (.285, 0., .01), .001, spec.geom("base2_collision"),
  )
  _attach_collision_link(
    spec, head, "Head_lower", (.008, 0., -.07), .001, spec.geom("base3_collision"),
  )
  for leg in LEGS:
    calf = spec.body(f"{leg}_calf")
    side = 1 if leg.endswith("L") else -1
    calf.mass = .154
    calf.ipos = (.00548, -.000975 * side, -.115)
    calf.inertia[:] = 0.
    calf.iquat[:] = np.nan
    calf.fullinertia = (.00108, .0011, 3.29e-5, 3.4e-7 * side, 1.72e-5, 8.28e-6 * side)
    site = spec.site(leg)
    foot = _attach_collision_link(
      spec, calf, f"{leg}_foot", site.pos, .04,
      spec.geom(f"{leg}_foot_collision"), offset=(-.002, 0., 0.),
    )
    foot.add_site(name=leg, type=site.type, size=site.size, group=site.group, rgba=site.rgba)
    spec.delete(site)

    # The shared MJCF also omits the smallest of three calf collisions.
    lower = spec.geom(f"{leg}_calf2_collision")
    offset = np.empty(3)
    mujoco.mju_rotVecQuat(offset, np.array([-0.01, 0., -0.04]), lower.quat)
    calf.add_geom(
      name=f"{leg}_calf3_collision",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      pos=lower.pos + offset,
      quat=(math.cos(0.53 / 2), 0., math.sin(0.53 / 2), 0.),
      size=(0.0155, 0.015, 0.),
      group=3,
    )
  return spec
