"""Export the nominal CTS Go2 scene and policy for a native MuJoCo runtime."""

from __future__ import annotations

import argparse
import io
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import onnx
from mjlab.scene import Scene
from mjlab.terrains import TerrainEntityCfg

from src.tasks.cts.config.go2.env_cfgs import unitree_go2_cts_env_cfg
from src.tasks.cts.config.go2.rl_cfg import unitree_go2_cts_runner_cfg
from src.tasks.cts.sensors import CtsTerrainScanCfg


TERRAIN_ORDER = (
  "obstacles", "stairs_up", "stairs_down", "slope_up", "slope_down",
  "rough_slope", "wave", "flat",
)


def _add_terrain_spawns(scene: Scene) -> None:
  assert scene.terrain is not None and scene.terrain.terrain_origins is not None
  origins = scene.terrain.terrain_origins[0].numpy()
  initial_key = scene.spec.keys[0]
  nominal_pose = np.array(initial_key.qpos)
  for name, origin in zip(TERRAIN_ORDER, origins, strict=True):
    pose = nominal_pose.copy()
    pose[:3] += origin
    scene.spec.add_key(name=f"terrain/{name}", qpos=pose.tolist())
    if name == TERRAIN_ORDER[0]:
      initial_key.qpos = pose.tolist()


def _save_terrain_textures(spec: mujoco.MjSpec) -> None:
  """Serialize the generated height colors as portable PNG assets."""
  from PIL import Image

  assets = dict(spec.assets)
  for index, texture in enumerate(spec.textures):
    if not texture.data:
      continue
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[texture.nchannel]
    image = Image.frombytes(mode, (texture.width, texture.height), texture.data)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    texture.file = f"assets/cts_terrain_{index}.png"
    texture.data = b""
    assets[texture.file] = buffer.getvalue()
  spec.assets = assets


def export_bundle(policy_path: Path, output_dir: Path, terrain_level: int | None = None) -> None:
  policy = onnx.load(policy_path)
  metadata = {entry.key: entry.value for entry in policy.metadata_props}
  if metadata.get("policy_type") != "cts":
    raise ValueError("Expected a CTS ONNX policy exported by play_cts.py.")
  if output_dir.exists():
    raise FileExistsError(output_dir)

  cfg = unitree_go2_cts_env_cfg()
  terrain = TerrainEntityCfg(terrain_type="plane")
  sensors = ()
  if terrain_level is not None:
    if terrain_level not in range(10):
      raise ValueError("CTS terrain levels range from 0 to 9.")
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    source = cfg.scene.terrain.terrain_generator
    difficulty = terrain_level / 10.0
    terrain = replace(
      cfg.scene.terrain,
      terrain_generator=replace(
        source,
        seed=0,
        num_rows=1,
        num_cols=len(TERRAIN_ORDER),
        border_width=4.0,
        difficulty_range=(difficulty, difficulty),
        sub_terrains={name: replace(source.sub_terrains[name], proportion=1.0) for name in TERRAIN_ORDER},
      ),
    )
    # Reuse CTS's collision underlay below the generated terrain and its seams.
    sensors = (CtsTerrainScanCfg(name="terrain_scan"),)
  scene = Scene(
    replace(cfg.scene, num_envs=1, sensors=sensors, terrain=terrain),
    device="cpu",
  )
  cfg.sim.mujoco.apply(SimpleNamespace(opt=scene.spec.option))
  if terrain_level is not None:
    _add_terrain_spawns(scene)
    _save_terrain_textures(scene.spec)

  robot = scene.entities["robot"]
  joint_names = metadata["joint_names"].split(",")
  if joint_names != list(robot.joint_names):
    raise ValueError("The policy and the CTS robot use different joint orders.")

  model = scene.compile()
  addresses = [model.joint(f"robot/{name}").qposadr[0] for name in joint_names]
  default_pose = np.fromstring(metadata["default_joint_pos"], sep=",")
  if default_pose.shape != (len(joint_names),) or not np.allclose(
    model.key("init_state").qpos[addresses], default_pose
  ):
    raise ValueError("The policy and the scene use different default joint poses.")

  policy_dt = float(metadata["policy_dt_s"])
  if not np.isclose(policy_dt, model.opt.timestep * cfg.decimation):
    raise ValueError("The policy and the scene use different control periods.")
  if not np.isclose(float(metadata["action_scale"]), cfg.actions["joint_pos"].scale):
    raise ValueError("The policy and the scene use different action scales.")

  # Motor gains in MJCF are unity because CTS computes PD outside MuJoCo.
  actuator_cfgs = {
    name: actuator.cfg
    for actuator in robot.actuators
    for name in actuator.target_names
  }
  for key, field in (
    ("joint_stiffness", "stiffness"),
    ("joint_damping", "damping"),
    ("joint_effort_limit", "effort_limit"),
  ):
    metadata[key] = ",".join(str(getattr(actuator_cfgs[name], field)) for name in joint_names)
  metadata.update(
    physics_dt_s=str(model.opt.timestep),
    decimation=str(cfg.decimation),
    clip_actions=str(unitree_go2_cts_runner_cfg().clip_actions),
  )
  onnx.helper.set_model_props(policy, metadata)

  output_dir.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(prefix=".cts-sim2sim-", dir=output_dir.parent) as temporary:
    bundle = Path(temporary) / "bundle"
    scene.write(bundle)
    reloaded = mujoco.MjModel.from_xml_path(str(bundle / "scene.xml"))
    if model.nhfield and not np.allclose(model.hfield_data, reloaded.hfield_data, atol=1e-6):
      raise ValueError("Terrain height data changed during MJCF export.")
    onnx.save(policy, bundle / "policy.onnx")
    bundle.rename(output_dir)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True, help="CTS policy.onnx")
  parser.add_argument("--output", type=Path, required=True, help="New bundle directory")
  parser.add_argument("--terrain-level", type=int, metavar="0–9", help="Export selectable rough terrain at this CTS level")
  args = parser.parse_args()
  export_bundle(args.policy, args.output, args.terrain_level)
  print(f"Exported the native MuJoCo scene and CTS policy to {args.output}")
