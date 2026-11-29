"""Register the Unitree Go2 CTS task."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.cts.rl.runner import CtsOnPolicyRunner

from .env_cfgs import unitree_go2_cts_env_cfg
from .rl_cfg import unitree_go2_cts_runner_cfg


register_mjlab_task(
  task_id="go2_cts_mjlab",
  env_cfg=unitree_go2_cts_env_cfg(),
  play_env_cfg=unitree_go2_cts_env_cfg(play=True),
  rl_cfg=unitree_go2_cts_runner_cfg(),
  runner_cls=CtsOnPolicyRunner,
)
