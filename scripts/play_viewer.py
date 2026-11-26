"""Open a live interactive viewer (browser) for a locally-saved SuperMimic checkpoint.

This is the offline-friendly twin of `src/supermimic/scripts/play.py`, which
requires a W&B run path (`wandb.Api().run(...)`) and therefore cannot be used
with `WANDB_MODE=offline` training runs. Everything else mirrors play.py:

    logs/SuperMimic-GenCoord-G1/<timestamp>/{world_model.pt,actor.pt}

Usage (run from the supermimic project dir so `uv run` sees the venv):
  cd ~/supermimic_ws/supermimic
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/play_viewer.py \
      --log-dir logs/SuperMimic-GenCoord-G1/<timestamp> \
      --motion-file ~/supermimic_ws/motions/webster.npz \
      --viewer viser --port 8080

Then open the printed http://localhost:8080 URL in a browser.
`--viewer native` opens a desktop MuJoCo window instead (needs DISPLAY).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import check_representation_matches
from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.scripts.viewers import (
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
  create_wm_vis_model,
)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--task", default="SuperMimic-GenCoord-G1")
  p.add_argument("--log-dir", required=True)
  p.add_argument("--motion-file", default=None)
  p.add_argument("--viewer", choices=["auto", "native", "viser"], default="viser")
  p.add_argument("--port", type=int, default=8080)
  p.add_argument("--sampling", choices=["start", "external", "uniform"],
                 default="start",
                 help="start = always begin at clip frame 0 (clean demo)")
  p.add_argument("--no-noise", action="store_true",
                 help="disable observation corruption")
  p.add_argument("--num-steps-rollout", type=int, default=1000000)
  p.add_argument("--device", default=None)
  args = p.parse_args()

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  log_dir = Path(os.path.expanduser(args.log_dir))

  print(f"[INFO] Loading env: {args.task} on {device}")
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  motion_names: list[str] = []
  if args.motion_file is not None:
    motion_path = os.path.expanduser(args.motion_file)
    command_term.motion_file = motion_path
    command_term.sampling_mode = args.sampling
  if args.no_noise:
    env_cfg.observations["actor"].enable_corruption = False
  if True:
    motion_names = [Path(motion_path).stem]
    print(f"[INFO] Local motion: {motion_path}")

  runner_cfg = SuperMimicRunnerCfg()
  runner_cfg.sampling_mode = (
    "return" if args.sampling == "external" else args.sampling
  )
  check_representation_matches(args.task, runner_cfg.representation)

  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  )

  wm = build_world_model(runner_cfg, env, device)
  representation = wm.representation
  dynamics = wm.dynamics

  wm_path = log_dir / "world_model.pt"
  actor_path = log_dir / "actor.pt"
  print(f"[INFO] world model: {wm_path}")
  wm.load_bundle(torch.load(wm_path, map_location=device))
  dynamics.eval()

  actor = build_actor(runner_cfg, wm, device)
  state = torch.load(actor_path, map_location=device)
  if isinstance(state, dict) and "model" in state:
    state = state["model"]
  actor.load_state_dict(state)
  actor.eval()

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)

  resolved = args.viewer
  if resolved == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved = "native" if has_display else "viser"
  print(f"[INFO] Starting viewer: {resolved}")

  if resolved == "native":
    SuperMimicNativeViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=args.num_steps_rollout,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task="motion",
    ).run()
  else:
    os.environ.setdefault("VISER_PORT", str(args.port))
    SuperMimicViserViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=args.num_steps_rollout,
      motion_names=motion_names,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task="motion",
    ).run()

  env.close()


if __name__ == "__main__":
  main()