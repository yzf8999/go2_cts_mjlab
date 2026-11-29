"""Unitree Go2 CTS environment configurations.

Port of the leggedgym CTS environment (``go2_cts.py`` /
``go2_cts_config.py``) with reference lifecycle and MuJoCo terrain adapters:

- 8192 environments on a 10 x 20 curriculum terrain grid (7 sub-terrain
  types with the reference proportions; stepping stones / gap are 0).
- 45-dim proprioception and 263-dim privileged observation
  (187 height points from a 1.6 m x 1.0 m static height grid at 0.1 m).
- Full CTS command logic (dynamic resampling, limit velocities, zero-command
  curriculum, command-range curriculum, per-terrain command limits).
- Reference reward set, dynamic tracking sigma and terrain curriculum.
  Engine-specific contact/terrain/DR differences are documented in README.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from mjlab.entity import EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import (
  TerrainEntityCfg,
  TerrainGeneratorCfg,
)
from mjlab.viewer import ViewerConfig

from src.assets.robots import get_go2_robot_cfg
from src.tasks.cts.actuator import CtsPdActuatorCfg
from src.tasks.cts.env import CtsEnvCfg
from src.tasks.cts.robot import FOOT_BODIES, PENALIZED_BODIES, get_cts_go2_spec
from src.tasks.cts.sensors import CtsTerrainScanCfg
from src.tasks.cts.terrains import (
  CTS_PATCH_SIZE, CTS_TILE_SPACING, CtsFlatTerrainCfg,
  CtsWaveTerrainCfg, CtsSlopeTerrainCfg, CtsStairsTerrainCfg,
  CtsInvertedStairsTerrainCfg, CtsObstaclesTerrainCfg,
)
from src.tasks.cts.mdp import curriculums, events as cts_events
from src.tasks.cts.mdp import rewards as cts_rewards
from src.tasks.cts.mdp import metrics as cts_metrics
from src.tasks.cts.mdp.commands import CtsCommandCfg
from src.tasks.cts.mdp.observations import cts_actor_obs, cts_privileged_obs
from src.tasks.cts.mdp.terminations import base_contact, time_out


# Reference command limits per sub-terrain, in ``sub_terrains`` dict order
# (wave, slope, rough slope, stairs up, stairs down, obstacles, flat).
_TERRAIN_MAX_COMMAND_RANGES = [
  {"lin_vel_x": [-1.5, 1.5], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
  {"lin_vel_x": [-1.5, 1.5], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
  {"lin_vel_x": [-1.5, 1.5], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
  {"lin_vel_x": [-1.0, 1.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
  {"lin_vel_x": [-1.0, 1.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
  {"lin_vel_x": [-1.0, 1.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
  {"lin_vel_x": [-2.0, 2.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-2.0, 2.0]},
]

#: Terrain grid mirroring the reference: 8 m patches, 25 m border,
#: 10 rows x 20 cols and the reference sub-terrain proportions. Sub-terrain
#: dict order defines the terrain type ids used by commands/rewards/state.
CTS_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(CTS_PATCH_SIZE + CTS_TILE_SPACING,) * 2,
  border_width=25.0,
  num_rows=10,
  num_cols=20,
  curriculum=True,
  sub_terrains={
    "wave": CtsWaveTerrainCfg(
      proportion=0.05,
      amplitude_range=(0.1, 0.3),
      num_waves=5,
      border_width=0.0,
    ),
    "slope_up": CtsSlopeTerrainCfg(
      proportion=0.10,
      inverted=True,
      slope_range=(0.1, 0.62),
      platform_width=3.0,
      border_width=0.0,
    ),
    "slope_down": CtsSlopeTerrainCfg(
      proportion=0.10,
      slope_range=(0.1, 0.62),
      platform_width=3.0,
      border_width=0.0,
    ),
    "rough_slope": CtsSlopeTerrainCfg(
      proportion=0.05,
      roughness=True,
      slope_range=(0.1, 0.62),
      platform_width=3.0,
      border_width=0.0,
    ),
    # Robots spawn at the center. Walking out of a well means climbing up;
    # walking out of a pyramid means descending, as in the source CTS map.
    "stairs_up": CtsInvertedStairsTerrainCfg(
      proportion=0.25,
      step_height_range=(0.05, 0.28),
      step_width=0.3,  # source int(0.31 / 0.1) * 0.1
      platform_width=3.0,
      border_width=0.0,
    ),
    "stairs_down": CtsStairsTerrainCfg(
      proportion=0.10,
      step_height_range=(0.05, 0.28),
      step_width=0.3,
      platform_width=3.0,
      border_width=0.0,
    ),
    "obstacles": CtsObstaclesTerrainCfg(
      proportion=0.20,
      obstacle_width_range=(1.0, 2.0),
      obstacle_height_range=(0.05, 0.30),
      num_obstacles=20,
      platform_width=3.0,
      border_width=0.0,
    ),
    "flat": CtsFlatTerrainCfg(proportion=0.15),
  },
)


def _get_cts_go2_robot_cfg():
  """Go2 with the reference default pose, P gains and torque limits."""
  cfg = get_go2_robot_cfg()
  cfg.spec_fn = get_cts_go2_spec
  cfg.collisions = (replace(cfg.collisions[0], priority=1, condim=3, friction=(1.,)),)
  cfg.init_state = cfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.42),
    joint_pos={
      "FL_hip_joint": 0.1,
      "RL_hip_joint": 0.1,
      "FR_hip_joint": -0.1,
      "RR_hip_joint": -0.1,
      "FL_thigh_joint": 0.8,
      "RL_thigh_joint": 1.0,
      "FR_thigh_joint": 0.8,
      "RR_thigh_joint": 1.0,
      ".*_calf_joint": -1.5,
    },
    joint_vel={".*": 0.0},
  )
  cfg.articulation = EntityArticulationInfoCfg(
    actuators=(
      CtsPdActuatorCfg(
        target_names_expr=(".*hip_.*",),
        stiffness=20.0,
        damping=0.5,
        effort_limit=23.7,
        armature=0.0,
      ),
      CtsPdActuatorCfg(
        target_names_expr=(".*thigh_.*",),
        stiffness=20.0,
        damping=0.5,
        effort_limit=23.7,
        armature=0.0,
      ),
      CtsPdActuatorCfg(
        target_names_expr=(".*calf_.*",),
        stiffness=20.0,
        damping=0.5,
        effort_limit=35.55,
        armature=0.0,
      ),
    ),
    soft_joint_pos_limit_factor=0.9,
  )
  return cfg


def unitree_go2_cts_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Unitree Go2 CTS environment configuration."""
  ##
  # Sensors
  ##

  terrain_scan = CtsTerrainScanCfg(
    name="terrain_scan",
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="body", pattern=FOOT_BODIES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  thigh_calf_cfg = ContactSensorCfg(
    name="thigh_calf_contact",
    primary=ContactMatch(mode="body", pattern=PENALIZED_BODIES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  base_ground_cfg = ContactSensorCfg(
    name="base_ground_contact",
    primary=ContactMatch(mode="body", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )

  ##
  # Observations
  ##

  actor_terms = {
    "cts_proprio": ObservationTermCfg(func=cts_actor_obs, params={}),
  }
  critic_terms = {
    "cts_privileged": ObservationTermCfg(func=cts_privileged_obs, params={}),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=False,  # CTS adds its own observation noise.
      history_length=1,
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
      flatten_history_dim=True,
    ),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.25,
      use_default_offset=True,
    )
  }

  ##
  # Commands
  ##

  commands: dict[str, CommandTermCfg] = {
    "twist": CtsCommandCfg(
      resampling_time_range=(5.0, 5.0),
      resampling_time=5.0,
      terrain_length=8.0,
      ranges={
        "lin_vel_x": [-0.5, 0.5],
        "lin_vel_y": [-0.5, 0.5],
        "ang_vel_yaw": [-1.0, 1.0],
      },
      num_steps_per_env=24,
      dynamic_resample_commands=True,
      limit_vel_prob=0.2,
      limit_vel_invert_when_continuous=True,
      limit_vel={
        "lin_vel_x": [-1, 1],
        "lin_vel_y": [-1, 1],
        "ang_vel_yaw": [-1, 0, 1],
      },
      zero_command_curriculum={
        "start_iter": 0,
        "end_iter": 1500,
        "start_value": 0.0,
        "end_value": 0.1,
      },
      limit_ang_vel_at_zero_command_prob=0.2,
      command_range_curriculum=[
        {
          "iter": 20000,
          "duration": 5000,
          "lin_vel_x": [-1.0, 1.0],
          "lin_vel_y": [-1.0, 1.0],
          "ang_vel_yaw": [-1.5, 1.5],
        },
        {
          "iter": 50000,
          "duration": 10000,
          "lin_vel_x": [-2.0, 2.0],
          "lin_vel_y": [-1.0, 1.0],
          "ang_vel_yaw": [-2.0, 2.0],
        },
      ],
      terrain_max_command_ranges=_TERRAIN_MAX_COMMAND_RANGES,
    )
  }

  ##
  # Events (domain randomization)
  ##

  event_cfgs = {
    # Randomized once at robot creation, like the reference.
    "geom_friction": EventTermCfg(
      mode="startup",
      func=cts_events.ground_contact_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=".*_collision"),
        "robot_friction_range": (0., 2.),
        "terrain_friction": 1.,
      },
    ),
    "base_mass": EventTermCfg(
      mode="startup",
      func=cts_events.body_mass_with_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "operation": "add",
        "ranges": {0: (-1.0, 1.0)},
        "shared_random": False,
      },
    ),
    "link_mass": EventTermCfg(
      mode="startup",
      func=cts_events.body_mass_with_inertia,
      params={
        # The reference scales every articulated link after the base.  Keep
        # the base on its independently sampled additive-mass path above.
        "asset_cfg": SceneEntityCfg(
          "robot",
          body_names=("FL_.*", "FR_.*", "RL_.*", "RR_.*", "Head_.*"),
        ),
        "operation": "scale",
        "ranges": {0: (0.9, 1.1)},
        "shared_random": False,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
        "operation": "add",
        "ranges": {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)},
      },
    ),
    # Randomized on every episode reset, like the reference.
    "pd_gains": EventTermCfg(
      mode="reset",
      func=dr.pd_gains,
      params={
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
        "asset_cfg": SceneEntityCfg("robot"),
        "operation": "scale",
      },
    ),
    "motor_zero_offset": EventTermCfg(
      mode="reset",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.035, 0.035),
      },
    ),
    "motor_strength": EventTermCfg(
      mode="reset",
      func=cts_events.motor_strength,
      params={"strength_range": (0.8, 1.2)},
    ),
    "reset_robot": EventTermCfg(
      mode="reset",
      func=cts_events.reset_robot,
    ),
    "reset_cts_buffers": EventTermCfg(
      mode="reset",
      func=cts_events.reset_buffers,
    ),
    "push_robots": EventTermCfg(
      mode="step",
      func=cts_events.push_robots_on_schedule,
      params={"interval_s": 4.0, "max_push_vel_xy": 0.4, "max_push_ang_vel": 0.6},
    ),
  }

  ##
  # Rewards
  ##

  dynamic_sigma = {
    "min_lin_vel": 0.5,
    "max_lin_vel": 1.5,
    "min_ang_vel": 1.0,
    "max_ang_vel": 2.0,
  }

  rewards = {
    "tracking_lin_vel": RewardTermCfg(
      func=cts_rewards.tracking_lin_vel,
      weight=1.0,
      params={"command_name": "twist", "dynamic_sigma": dynamic_sigma},
    ),
    "tracking_ang_vel": RewardTermCfg(
      func=cts_rewards.tracking_ang_vel,
      weight=0.5,
      params={"command_name": "twist", "dynamic_sigma": dynamic_sigma},
    ),
    "lin_vel_z": RewardTermCfg(
      func=cts_rewards.lin_vel_z,
      weight=-2.0,
      params={
        "curriculum": {
          "start_iter": 0,
          "end_iter": 1500,
          "start_value": 1.0,
          "end_value": 0.0,
        }
      },
    ),
    "ang_vel_xy": RewardTermCfg(func=cts_rewards.ang_vel_xy, weight=-0.05),
    "torques": RewardTermCfg(func=cts_rewards.torques, weight=-1e-4),
    "dof_acc": RewardTermCfg(func=cts_rewards.dof_acc, weight=-2.5e-7),
    "dof_power": RewardTermCfg(func=cts_rewards.dof_power, weight=-2e-5),
    "correct_base_height": RewardTermCfg(
      func=cts_rewards.correct_base_height,
      weight=-1.0,
      params={
        "height_sensor": "terrain_scan",
        "curriculum": {
          "start_iter": 0,
          "end_iter": 5000,
          "start_value": 1.0,
          "end_value": 10.0,
        },
      },
    ),
    "feet_air_time": RewardTermCfg(
      func=cts_rewards.feet_air_time,
      weight=1.0,
      params={"command_name": "twist", "foot_contact_sensor": "feet_ground_contact"},
    ),
    "collision": RewardTermCfg(
      func=cts_rewards.collision,
      weight=-1.0,
      params={"contact_sensor": "thigh_calf_contact"},
    ),
    "action_rate": RewardTermCfg(func=cts_rewards.action_rate, weight=-0.01),
    "action_smoothness": RewardTermCfg(
      func=cts_rewards.action_smoothness, weight=-0.01
    ),
    "dof_pos_limits": RewardTermCfg(func=cts_rewards.dof_pos_limits, weight=-2.0),
    "feet_regulation": RewardTermCfg(
      func=cts_rewards.feet_regulation,
      weight=-0.05,
      params={"height_sensor": "terrain_scan"},
    ),
    "hip_to_default": RewardTermCfg(func=cts_rewards.hip_to_default, weight=-0.05),
  }

  ##
  # Terminations
  ##

  terminations = {
    # Go2CTS.check_termination() in the reference only checks timeouts.
    # A configured terminate_after_contacts_on field is not actually used.
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
  }

  ##
  # Curriculum (terrain levels, CTS style)
  ##

  curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=curriculums.terrain_levels,
      params={
        "command_name": "twist",
        "terrain_length": 8.0,
        "resampling_time": 5.0,
      },
    ),
  }

  ##
  # Assemble
  ##

  cfg = CtsEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=deepcopy(CTS_TERRAINS_CFG),
        max_init_terrain_level=5,
      ),
      sensors=(terrain_scan, feet_ground_cfg, thigh_calf_cfg, base_ground_cfg),
      entities={"robot": _get_cts_go2_robot_cfg()},
      num_envs=8192,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=event_cfgs,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics={
      "base_contact_fraction": MetricsTermCfg(
        func=base_contact, params={"sensor_name": "base_ground_contact"}
      ),
      "upright_fraction": MetricsTermCfg(func=cts_metrics.upright),
      "finite_state_fraction": MetricsTermCfg(func=cts_metrics.finite_state),
      "linear_velocity_error_mps": MetricsTermCfg(func=cts_metrics.linear_velocity_error),
      "yaw_velocity_error_radps": MetricsTermCfg(func=cts_metrics.yaw_velocity_error),
      "base_height_m": MetricsTermCfg(func=cts_metrics.base_height),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=1.5,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=96,
      njmax=1800,
      contact_sensor_maxmatch=512,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=500,
      ),
    ),
    decimation=4,
    episode_length_s=25.0,
    # Reference multiplies every reward scale by dt (0.02 s) before summing;
    # keeping rewards un-scaled inflates them 50x and distorts PPO training.
    scale_rewards_by_dt=True,
  )

  ##
  # Play mode overrides
  ##

  if play:
    cfg.scene.num_envs = 64
    cfg.episode_length_s = int(1e9)
    cfg.curriculum = {}
    cfg.events.pop("push_robots", None)
    # Terrain origins must be randomized before ``reset_robot`` consumes
    # them.  Manager reset terms run in insertion order.
    cfg.events = {
      "randomize_terrain": EventTermCfg(
        func=envs_mdp.randomize_terrain,
        mode="reset",
        params={},
      ),
      **cfg.events,
    }
    if cfg.scene.terrain is not None:
      assert cfg.scene.terrain.terrain_generator is not None
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.num_cols = 5
      cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg
