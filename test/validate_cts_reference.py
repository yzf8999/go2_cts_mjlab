"""Compare both CTS variants directly with the supplied Legged Gym source.

Run: python test/validate_cts_reference.py --reference-root /path/to/rsl_rl/rsl_rl
Reference code is loaded directly and is not copied into this repository.
"""
import argparse
import contextlib
from dataclasses import asdict
import io
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.tasks.cts.config.go2.rl_cfg import unitree_go2_cts_runner_cfg
from src.tasks.cts.rl.algorithm import CTS, MoECTS
from src.tasks.cts.rl.models import ActorCriticCTS, ActorCriticMoECTS

parser = argparse.ArgumentParser()
parser.add_argument("--reference-root", type=Path, required=True,
                    help="Path to rsl_rl/rsl_rl in a checkout of CTS_go2")
root = parser.parse_args().reference_root
package = types.ModuleType("cts_ref")
package.__path__ = []
sys.modules["cts_ref"] = package


def load(name, path, replacements=()):
  module = types.ModuleType("cts_ref." + name)
  module.__file__ = str(path)
  sys.modules[module.__name__] = module
  source = path.read_text()
  for old, new in replacements:
    source = source.replace(old, new)
  exec(compile(source, str(path), "exec"), module.__dict__)
  return module


load("utils", root / "modules/utils.py")
moe_model = load("model", root / "modules/actor_critic_moe_cts.py", [
  ("from rsl_rl.modules.utils import", "from cts_ref.utils import"),
])
# The original plain model hardcodes its unused inference history to CUDA.
# Put that history on CPU for this numerical test; all learning code is intact.
plain_model = load("plain_model", root / "modules/actor_critic_cts.py", [
  ("device='cuda'", "device='cpu'"),
])
load("storage", root / "storage/rollout_storage_cts.py")
cts = load("cts", root / "algorithms/cts.py", [
  ("from rsl_rl.modules import ActorCriticCTS", "from cts_ref.plain_model import ActorCriticCTS"),
  ("from rsl_rl.storage import", "from cts_ref.storage import"),
])
moe = load("moe", root / "algorithms/moe_cts.py", [
  ("from rsl_rl.modules import", "from cts_ref.model import"),
  ("from rsl_rl.storage import", "from cts_ref.storage import"),
  ("from rsl_rl.algorithms.cts import", "from cts_ref.cts import"),
])


def compare(is_moe):
  label = "MoECTS" if is_moe else "plain CTS"
  torch.manual_seed(71)
  cfg = asdict(unitree_go2_cts_runner_cfg())
  arch = cfg["policy"]
  plain_dims = arch.pop("plain_student_encoder_hidden_dims")
  if not is_moe:
    arch["student_encoder_hidden_dims"] = plain_dims
    arch.pop("expert_num")
  arch = {k: list(v) if isinstance(v, tuple) else v for k, v in arch.items()}
  port_model = ActorCriticMoECTS if is_moe else ActorCriticCTS
  ref_model = moe_model.ActorCriticMoECTS if is_moe else plain_model.ActorCriticCTS
  with contextlib.redirect_stdout(io.StringIO()):
    a = port_model(45, 263, 12, 8, 5, **arch)
    b = ref_model(45, 263, 12, 8, 5, **arch)
  # Plain Sequential layers have different state_dict names, but the same
  # component/parameter order. Validate shapes and copy each parameter.
  pairs = list(zip(a.named_parameters(), b.named_parameters(), strict=True))
  with torch.no_grad():
    for (name, p), (ref_name, q) in pairs:
      assert name.split(".")[0] == ref_name.split(".")[0]
      assert p.shape == q.shape, (name, p.shape, ref_name, q.shape)
      q.copy_(p)
  kw = cfg["algorithm"]
  if not is_moe:
    kw.pop("load_balance_coef")
  x = (MoECTS if is_moe else CTS)(a, 8, 5, **kw)
  y = (moe.MoECTS if is_moe else cts.CTS)(b, 8, 5, **kw)
  x.init_storage(8, 8, [45], [263], [12])
  y.init_storage(8, 8, [45], [263], [12])
  for step in range(8):
    obs = torch.randn(8, 45)
    priv = torch.randn(8, 263)
    hist = torch.randn(8, 225)
    rewards = torch.randn(8)
    dones = torch.arange(8) == step % 8
    timeouts = dones & (torch.arange(8) % 2 == 0)
    torch.manual_seed(100 + step)
    with torch.inference_mode():
      aa = x.act(obs, priv, hist)
    torch.manual_seed(100 + step)
    with torch.inference_mode():
      bb = y.act(obs, priv, hist)
    assert torch.equal(aa, bb), label + " action mismatch"
    x.process_env_step(rewards, dones, {"time_outs": timeouts})
    y.process_env_step(rewards, dones, {"time_outs": timeouts})
  priv, hist = torch.randn(8, 263), torch.randn(8, 225)
  with torch.inference_mode():
    x.compute_returns(priv, hist)
    y.compute_returns(priv, hist)
  assert torch.equal(x.storage.returns, y.storage.returns)
  assert torch.equal(x.storage.advantages, y.storage.advantages)
  torch.manual_seed(555)
  losses = x.update()
  torch.manual_seed(555)
  reference_losses = y.update()
  compared_losses = dict(losses)
  if not is_moe:
    assert compared_losses.pop("load_balance") == 0.
  assert tuple(compared_losses.values()) == reference_losses, (losses, reference_losses)
  maxdiff = max((p - q).abs().max().item() for (_, p), (_, q) in pairs)
  assert maxdiff == 0., (label, maxdiff)
  assert x.learning_rate == y.learning_rate
  print(label, "losses", losses)
  print("PASS:", label, "actions, GAE, losses, updated parameters and adaptive LR match exactly; maxdiff", maxdiff)


torch.set_num_threads(1)
compare(True)
compare(False)
