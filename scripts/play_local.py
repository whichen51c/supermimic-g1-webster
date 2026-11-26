"""Roll out a locally-saved SuperMimic checkpoint in the sim and write an mp4.

`src/supermimic/scripts/play.py` requires a W&B run path (it calls
`wandb.Api().run(...)`), which cannot work for offline runs. This script does the
same thing straight from a log directory produced by training:

    logs/SuperMimic-GenCoord-G1/<timestamp>/{world_model.pt,actor.pt}

Usage:
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/play_local.py \
      --log-dir ~/supermimic_ws/supermimic/logs/SuperMimic-GenCoord-G1/<ts> \
      --motion-file ~/supermimic_ws/motions/webster.npz \
      --out ~/supermimic_ws/motions/webster_policy.mp4 \
      --steps 260
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mediapy as media
import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import check_representation_matches
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--task", default="SuperMimic-GenCoord-G1")
  p.add_argument("--log-dir", required=True)
  p.add_argument("--motion-file", required=True)
  p.add_argument("--out", default="policy.mp4")
  p.add_argument("--steps", type=int, default=260)
  p.add_argument("--sampling", choices=["start", "external", "uniform"],
                 default="start",
                 help="start = always begin at clip frame 0 (clean demo); "
                      "external = reset sampler picks the frame (what training uses)")
  p.add_argument("--no-noise", action="store_true",
                 help="disable observation corruption (clean, deterministic demo)")
  p.add_argument("--device", default=None)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--width", type=int, default=1280)
  p.add_argument("--ssaa", type=int, default=2,
                 help="supersampling factor: render ssaa x larger, then box-downsample")
  p.add_argument("--fps", type=int, default=0,
                 help="output fps; 0 = real time (50). Use 25 for 2x slow motion")
  p.add_argument("--qp", type=int, default=16,
                 help="ffmpeg quantizer: lower = sharper / bigger file (default 16)")
  p.add_argument("--distance", type=float, default=2.5)
  p.add_argument("--hydrate", choices=["none", "wm"], default="wm")
  args = p.parse_args()

  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  log_dir = Path(os.path.expanduser(args.log_dir))

  print(f"[INFO] Loading play env for {args.task}")
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.viewer.height = args.height * args.ssaa
  env_cfg.viewer.width = args.width * args.ssaa
  env_cfg.viewer.enable_shadows = True
  env_cfg.viewer.enable_reflections = True
  env_cfg.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
  env_cfg.commands["motion"].sampling_mode = args.sampling
  if args.no_noise:
    env_cfg.observations["actor"].enable_corruption = False

  runner_cfg = SuperMimicRunnerCfg()
  runner_cfg.sampling_mode = (
    "return" if args.sampling == "external" else args.sampling
  )
  check_representation_matches(args.task, runner_cfg.representation)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(env)

  runner = SuperMimicRunner(
    env=env,
    cfg=runner_cfg,
    task_id=args.task,
    registry_name=None,
    device=device,
  )

  wm_path = log_dir / "world_model.pt"
  actor_path = log_dir / "actor.pt"
  print(f"[INFO] Loading world model: {wm_path}")
  runner._wm.load_bundle(torch.load(wm_path, map_location=device))
  print(f"[INFO] Loading actor: {actor_path}")
  actor_state = torch.load(actor_path, map_location=device)
  if isinstance(actor_state, dict) and "model" in actor_state:
    actor_state = actor_state["model"]
  runner.policy_learner.actor.load_state_dict(actor_state)

  print("[INFO] Resetting environment")
  env.unwrapped.reset()

  fps = int(round(1.0 / env.unwrapped.step_dt))
  out_fps = args.fps if args.fps > 0 else fps
  s_ = max(1, args.ssaa)
  h, w = args.height, args.width
  out = Path(os.path.expanduser(args.out))
  print(f"[INFO] Rolling out {args.steps} steps at {fps} fps -> {w}x{h}, {out_fps} fps")

  def _down(frame):
    if s_ == 1:
      return frame
    hh, ww = frame.shape[0] // s_, frame.shape[1] // s_
    return (
      frame[: hh * s_, : ww * s_]
      .reshape(hh, s_, ww, s_, -1)
      .mean(axis=(1, 3))
      .astype(frame.dtype)
    )

  with media.VideoWriter(str(out), shape=(h, w), fps=out_fps, qp=args.qp) as writer:
    for i in range(args.steps):
      runner.step()
      writer.add_image(_down(env.unwrapped.render()))
      if (i + 1) % 25 == 0:
        print(f"  step {i + 1}/{args.steps}", flush=True)

  dur = args.steps / out_fps
  print(f"[INFO] Wrote {out} ({args.steps} frames, {out_fps} fps, {dur:.1f}s)")


if __name__ == "__main__":
  main()