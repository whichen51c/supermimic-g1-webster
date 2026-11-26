"""Render an inference video for a PPO-Sim checkpoint (same protocol as
`eval_compare.py`: clip starts at frame 0, no observation corruption, no action
sampling noise except the policy's own mean).

The camera, supersampling and encoder settings mirror `play_local.py`, so the
PPO video is directly comparable with `webster_policy_hd.mp4`.

Usage:
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/play_ppo.py \
      --ckpt ~/supermimic_ws/logs_ppo/g1_tracking/<run>/model_15500.pt \
      --motion-file ~/supermimic_ws/motions/webster.npz \
      --out ~/supermimic_ws/figs/ppo_policy_hd.mp4 --steps 200
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

from sm_env_patch import apply_supermimic_env_patch

import mediapy as media
import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", required=True)
  p.add_argument("--motion-file", required=True)
  p.add_argument("--out", default=str(Path.home() / "supermimic_ws" / "figs" / "ppo_policy.mp4"))
  p.add_argument("--steps", type=int, default=200)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--width", type=int, default=1280)
  p.add_argument("--ssaa", type=int, default=2)
  p.add_argument("--fps", type=int, default=0, help="0 = real time (50 fps)")
  p.add_argument("--qp", type=int, default=16, help="ffmpeg quantizer (lower = sharper)")
  p.add_argument("--actor-hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
  p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 128])
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()

  configure_torch_backends()
  device = args.device if torch.cuda.is_available() else "cpu"

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  cfg.viewer.height = args.height * args.ssaa
  cfg.viewer.width = args.width * args.ssaa
  cfg.viewer.enable_shadows = True
  cfg.viewer.enable_reflections = True
  cfg.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
  cfg.commands["motion"].sampling_mode = "start"
  cfg.observations["actor"].enable_corruption = False
  apply_supermimic_env_patch(cfg)

  agent_cfg = load_rl_cfg(TASK)
  agent_cfg.actor.hidden_dims = tuple(args.actor_hidden)
  agent_cfg.critic.hidden_dims = tuple(args.critic_hidden)

  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  print(f"[INFO] loading {args.ckpt}")
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), None, device)
  runner.load(os.path.expanduser(args.ckpt))
  policy = runner.get_inference_policy(device=device)

  obs = env.get_observations()
  fps = int(round(1.0 / env.unwrapped.step_dt))
  out_fps = args.fps if args.fps > 0 else fps
  s_ = max(1, args.ssaa)
  h, w = args.height, args.width
  out = Path(os.path.expanduser(args.out))
  out.parent.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] rolling out {args.steps} steps -> {w}x{h} @ {out_fps} fps -> {out}")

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
      with torch.inference_mode():
        act = policy(obs)
      obs, _, _, _ = env.step(act)
      writer.add_image(_down(env.unwrapped.render()))
      if (i + 1) % 25 == 0:
        print(f"  step {i + 1}/{args.steps}", flush=True)

  print(f"[INFO] wrote {out} ({args.steps} frames, {args.steps / out_fps:.1f}s)")


if __name__ == "__main__":
  main()