"""Explicit PD with the CTS reference's post-clipping motor strength."""

from dataclasses import dataclass

import torch
from mjlab.actuator import IdealPdActuator, IdealPdActuatorCfg


@dataclass(kw_only=True)
class CtsPdActuatorCfg(IdealPdActuatorCfg):
  def build(self, entity, target_ids, target_names):
    return CtsPdActuator(self, entity, target_ids, target_names)


class CtsPdActuator(IdealPdActuator):
  def edit_spec(self, spec, target_names):
    super().edit_spec(spec, target_names)
    for actuator in self._mjs_actuators:
      # compute() clips the nominal PD torque before multiplying by motor
      # strength, as in Go2CTS.step(). Avoid a second MuJoCo-side clamp.
      actuator.ctrllimited = False
      actuator.forcelimited = False

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self.motor_strength = torch.ones_like(self.force_limit)

  def compute(self, cmd):
    return super().compute(cmd) * self.motor_strength
