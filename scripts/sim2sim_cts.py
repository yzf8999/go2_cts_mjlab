"""Run the CTS Go2 policy in native MuJoCo with ONNX Runtime."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from threading import Event

import mujoco
import numpy as np
import onnxruntime as ort


NUM_OBS = 45
NUM_JOINTS = 12
COMMAND_SCALE = np.array([2.0, 2.0, 0.25])
ORBIT_DISTANCE_RANGE = (0.45, 12.0)


def _joint_vector(metadata: dict[str, str], key: str) -> np.ndarray:
  data = np.array([float(value) for value in metadata[key].split(",")])
  if data.shape != (NUM_JOINTS,) or not np.isfinite(data).all():
    raise ValueError(f"Expected {NUM_JOINTS} finite {key} values.")
  return data


class CtsSimulation:
  """One Go2 in a standalone MuJoCo scene."""

  def __init__(self, bundle: Path) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(bundle / "scene.xml"))
    self.data = mujoco.MjData(self.model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    self.policy = ort.InferenceSession(
      str(bundle / "policy.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    metadata = self.policy.get_modelmeta().custom_metadata_map
    if (
      metadata.get("policy_type") != "cts"
      or metadata.get("observation_history_layout") != "frame-major"
      or metadata.get("observation_history_order") != "oldest-to-newest"
    ):
      raise ValueError("Expected the CTS ONNX observation history contract.")
    inputs, outputs = self.policy.get_inputs(), self.policy.get_outputs()
    history_length = int(metadata["history_length"])
    if (
      history_length < 1
      or [(item.name, item.shape, item.type) for item in inputs]
      != [("observation_history", [1, history_length, NUM_OBS], "tensor(float)")]
      or [(item.name, item.shape, item.type) for item in outputs]
      != [("actions", [1, NUM_JOINTS], "tensor(float)")]
    ):
      raise ValueError("Unexpected CTS ONNX input or output shape.")

    self.history = np.zeros((1, history_length, NUM_OBS), dtype=np.float32)
    self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    self.control_dt = float(metadata["policy_dt_s"])
    self.decimation = int(metadata["decimation"])
    if self.decimation < 1 or not math.isclose(
      self.control_dt, self.model.opt.timestep * self.decimation, abs_tol=1e-9
    ):
      raise ValueError("Policy period and MuJoCo timestep do not match.")
    self.action_scale = float(metadata["action_scale"])
    self.action_clip = float(metadata["clip_actions"])
    self.default_pose = _joint_vector(metadata, "default_joint_pos")
    self.kp = _joint_vector(metadata, "joint_stiffness")
    self.kd = _joint_vector(metadata, "joint_damping")
    self.effort_limit = _joint_vector(metadata, "joint_effort_limit")
    if not np.all(self.effort_limit > 0) or not 0 < self.action_clip < math.inf:
      raise ValueError("The action and effort limits must be positive and finite.")

    joint_names = metadata["joint_names"].split(",")
    if len(set(joint_names)) != NUM_JOINTS or len(joint_names) != NUM_JOINTS:
      raise ValueError("Expected 12 distinct Go2 joints in the policy metadata.")
    joints = [self.model.joint(f"robot/{name}") for name in joint_names]
    self.qpos_ids = np.array([joint.qposadr[0] for joint in joints])
    self.qvel_ids = np.array([joint.dofadr[0] for joint in joints])
    self.ctrl_ids = np.array([
      self.model.actuator(f"robot/{name}").id for name in joint_names
    ])
    if (
      not np.array_equal(self.model.actuator_trnid[self.ctrl_ids, 0], [joint.id for joint in joints])
      or not np.allclose(self.model.actuator_gear[self.ctrl_ids, 0], 1.0)
      or not np.allclose(self.model.actuator_gainprm[self.ctrl_ids, 0], 1.0)
      or np.any(self.model.actuator_biastype[self.ctrl_ids] != mujoco.mjtBias.mjBIAS_NONE)
      or np.any(self.model.actuator_ctrllimited[self.ctrl_ids])
      or np.any(self.model.actuator_forcelimited[self.ctrl_ids])
    ):
      raise ValueError("The CTS scene requires one unity-gear torque motor per joint.")

    self.base_body_id = self.model.body("robot/base_link").id
    self.base_dof_adr = self.model.joint("robot/floating_base_joint").dofadr[0]
    self.terrain_keys: dict[str, int] = {}
    for key in range(self.model.nkey):
      name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_KEY, key)
      if name is not None and name.startswith("terrain/"):
        self.terrain_keys[name.removeprefix("terrain/")] = key
    if not self.terrain_keys:
      self.terrain_keys["flat"] = self.model.key("init_state").id
    self.terrain = next(iter(self.terrain_keys))
    spawn_poses = self.model.key_qpos[list(self.terrain_keys.values())]
    if not np.allclose(spawn_poses[:, self.qpos_ids], self.default_pose):
      raise ValueError("The reset keyframe and the policy use different joint poses.")
    self.reset()

  def reset(self, terrain: str | None = None) -> None:
    terrain = self.terrain if terrain is None else terrain
    mujoco.mj_resetDataKeyframe(self.model, self.data, self.terrain_keys[terrain])
    self.terrain = terrain
    self.data.ctrl.fill(0.0)
    self.history.fill(0.0)
    self.last_action.fill(0.0)
    mujoco.mj_forward(self.model, self.data)

  @property
  def base_rotation(self) -> np.ndarray:
    return self.data.xmat[self.base_body_id].reshape(3, 3)

  def observation(self, command: np.ndarray) -> np.ndarray:
    rotation = self.base_rotation
    observation = np.concatenate((
      (rotation.T @ self.data.cvel[self.base_body_id, :3]) * 0.25,
      -rotation[2],
      command * COMMAND_SCALE,
      self.data.qpos[self.qpos_ids] - self.default_pose,
      self.data.qvel[self.qvel_ids] * 0.05,
      self.last_action,
    ))
    return np.clip(observation, -100.0, 100.0).astype(np.float32)

  def step(self, command: np.ndarray) -> None:
    self.history[:, :-1] = self.history[:, 1:]
    self.history[:, -1] = self.observation(command)
    action, = self.policy.run(["actions"], {"observation_history": self.history})
    if not np.isfinite(action).all():
      raise RuntimeError("The CTS policy produced a non-finite action.")
    self.last_action[:] = np.clip(action[0], -self.action_clip, self.action_clip)
    target = self.default_pose + self.action_scale * self.last_action

    for _ in range(self.decimation):
      effort = self.kp * (target - self.data.qpos[self.qpos_ids])
      effort -= self.kd * self.data.qvel[self.qvel_ids]
      self.data.ctrl[self.ctrl_ids] = np.clip(effort, -self.effort_limit, self.effort_limit)
      previous_time = self.data.time
      mujoco.mj_step(self.model, self.data)
      if (
        self.data.time <= previous_time
        or not np.isfinite(self.data.qpos).all()
        or not (np.abs(self.data.qvel) <= 1000.0).all()
        or not np.isfinite(self.data.qacc).all()
      ):
        raise RuntimeError(f"Invalid MuJoCo state at t={previous_time:.3f} s.")

    mujoco.mj_forward(self.model, self.data)

  def body_velocity(self) -> np.ndarray:
    omega = self.data.cvel[self.base_body_id, :3]
    com_offset = self.data.xipos[self.base_body_id] - self.data.xpos[self.base_body_id]
    velocity = self.data.qvel[self.base_dof_adr : self.base_dof_adr + 3]
    linear = self.base_rotation.T @ (velocity + np.cross(omega, com_offset))
    yaw = self.base_rotation[:, 2] @ omega
    return np.array([linear[0], linear[1], yaw])


def run_headless(simulation: CtsSimulation, command: np.ndarray, steps: int) -> None:
  velocities = np.empty((steps, 3))
  upright = np.empty(steps, dtype=bool)
  start = simulation.data.xpos[simulation.base_body_id, :2].copy()
  for index in range(steps):
    simulation.step(command)
    velocities[index] = simulation.body_velocity()
    upright[index] = simulation.base_rotation[2, 2] > 0.7
  # Use the final 80 percent when summarizing tracking to omit start-up.
  steady = velocities[steps // 5 :]
  print(json.dumps({
    "model": "native MuJoCo",
    "terrain": simulation.terrain,
    "sim_time_s": round(simulation.data.time, 6),
    "command": command.tolist(),
    "mean_body_velocity": steady.mean(axis=0).tolist(),
    "mean_xy_error_mps": float(np.linalg.norm(steady[:, :2] - command[:2], axis=1).mean()),
    "mean_yaw_error_radps": float(np.abs(steady[:, 2] - command[2]).mean()),
    "upright_fraction": float(upright.mean()),
    "world_displacement_xy_m": (simulation.data.xpos[simulation.base_body_id, :2] - start).tolist(),
  }, indent=2))


def _set_camera(camera: mujoco.MjvCamera, simulation: CtsSimulation) -> None:
  camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  camera.trackbodyid = simulation.base_body_id
  camera.distance = 1.8
  camera.azimuth = 135.0
  camera.elevation = -25.0


def _set_browser_camera(
  camera: mujoco.MjvCamera,
  base_position: np.ndarray,
  eye: np.ndarray,
  target: np.ndarray,
) -> bool:
  """Apply a browser orbit in a frame centered on the robot."""
  forward = target - eye
  dx, dy, dz = forward
  distance = math.hypot(dx, dy, dz)
  if not math.isfinite(distance) or distance == 0.0 or not np.isfinite(target).all():
    return False
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.lookat[:] = base_position + target
  camera.distance = float(np.clip(distance, *ORBIT_DISTANCE_RANGE))
  camera.azimuth = math.degrees(math.atan2(dy, dx))
  elevation = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
  camera.elevation = float(np.clip(elevation, -89.9, 89.9))
  return True


def run_native_viewer(simulation: CtsSimulation, command: np.ndarray) -> None:
  from mujoco import viewer

  with viewer.launch_passive(simulation.model, simulation.data) as window:
    with window.lock():
      _set_camera(window.cam, simulation)
    while window.is_running():
      start = time.monotonic()
      with window.lock():
        simulation.step(command)
      window.sync()
      time.sleep(max(0.0, simulation.control_dt - (time.monotonic() - start)))


def run_browser(simulation: CtsSimulation, port: int) -> None:
  from go2_browser import BrowserCommandController

  camera = mujoco.MjvCamera()
  _set_camera(camera, simulation)
  if len(simulation.terrain_keys) > 1:
    # Start behind the robot and show the surrounding terrain.
    camera.distance, camera.azimuth, camera.elevation = 3.8, 35.0, -32.0
  azimuth = math.radians(camera.azimuth)
  elevation = math.radians(camera.elevation)
  initial_eye = -camera.distance * np.array([
    math.cos(azimuth) * math.cos(elevation),
    math.sin(azimuth) * math.cos(elevation),
    math.sin(elevation),
  ])
  initial_target = np.zeros(3)
  reset_requested = Event()
  with mujoco.Renderer(simulation.model, width=640, height=400) as renderer:
    controller = BrowserCommandController(label="Go2 CTS · Native MuJoCo", port=port)
    try:
      server = controller.server
      server.scene.set_up_direction("+z")
      server.scene.world_axes.visible = False
      server.initial_camera.position = initial_eye
      server.initial_camera.look_at = initial_target
      server.initial_camera.fov = math.radians(simulation.model.vis.global_.fovy)

      @server.on_client_connect
      async def configure_camera(client) -> None:
        client.camera.min_orbit_distance, client.camera.max_orbit_distance = ORBIT_DISTANCE_RANGE

      terrain_dropdown = None
      terrain_labels = {name.replace("_", " ").capitalize(): name for name in simulation.terrain_keys}
      if len(terrain_labels) > 1:
        terrain_dropdown = server.gui.add_dropdown(
          "Terrain", options=tuple(terrain_labels),
          initial_value=simulation.terrain.replace("_", " ").capitalize(),
        )

        @terrain_dropdown.on_update
        def select_terrain(_) -> None:
          reset_requested.set()

      reset_button = server.gui.add_button("Reset Environment")
      server.gui.add_markdown("Drag to orbit. Scroll to zoom.")
      motion = server.gui.add_markdown("")

      @reset_button.on_click
      def reset(_) -> None:
        reset_requested.set()

      next_step = time.monotonic()
      next_frame = 0.0
      while True:
        if reset_requested.is_set():
          reset_requested.clear()
          terrain = terrain_labels[terrain_dropdown.value] if terrain_dropdown is not None else None
          simulation.reset(terrain)
        simulation.step(controller.read())
        now = time.monotonic()
        if now >= next_frame:
          views = [
            (client.scene, client.camera.position, client.camera.look_at)
            for client in server.get_clients().values()
          ]
          if not views and next_frame == 0.0:
            views.append((server.scene, initial_eye, initial_target))
          if views:
            base_position = simulation.data.xpos[simulation.base_body_id]
            for scene, eye, target in views:
              if _set_browser_camera(camera, base_position, eye, target):
                renderer.update_scene(simulation.data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                scene.set_background_image(renderer.render(), format="jpeg", jpeg_quality=82)
            vx, vy, yaw = simulation.body_velocity()
            motion.content = f"Measured velocity · {vx:.2f}, {vy:.2f} m/s · {yaw:.2f} rad/s"
            next_frame = time.monotonic() + 1.0 / 12.0
        next_step = max(next_step + simulation.control_dt, now - 0.1)
        time.sleep(max(0.0, next_step - time.monotonic()))
    finally:
      controller.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bundle", type=Path, required=True)
  parser.add_argument("--viewer", choices=("headless", "native", "viser"),
                      help="Defaults to the native MuJoCo window unless --steps is given")
  parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "YAW"))
  parser.add_argument("--steps", type=int, help="Number of policy steps for headless evaluation")
  parser.add_argument("--port", type=int, default=8081, help="Viser server port")
  parser.add_argument("--terrain", help="Initial terrain, e.g. obstacles, stairs_up, or flat")
  args = parser.parse_args()
  if args.steps is not None and args.steps < 1:
    parser.error("--steps must be positive")
  viewer = args.viewer or ("headless" if args.steps is not None else "native")
  if viewer == "viser" and args.command is not None:
    parser.error("Set commands with the Go2 Control sliders in the browser.")
  command = np.array(args.command if args.command is not None else [0.0, 0.0, 0.0])
  if not np.isfinite(command).all():
    parser.error("--command must contain finite values")

  simulation = CtsSimulation(args.bundle)
  if args.terrain is not None:
    if args.terrain not in simulation.terrain_keys:
      parser.error(f"Available terrains: {', '.join(simulation.terrain_keys)}")
    simulation.reset(args.terrain)
  if viewer == "headless":
    run_headless(simulation, command, args.steps if args.steps is not None else 1000)
  elif viewer == "native":
    run_native_viewer(simulation, command)
  else:
    run_browser(simulation, args.port)


if __name__ == "__main__":
  try:
    main()
  except KeyboardInterrupt:
    pass
