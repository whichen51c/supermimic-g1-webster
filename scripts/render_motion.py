"""Render an mjlab motion npz (root_pos_w/root_quat_w/joint_pos/fps) to an mp4.

Standalone replacement for `csv_to_npz --render`, which dies on the W&B registry
upload before it reaches the renderer. No wandb involved here.

Usage:
    MUJOCO_GL=egl uv run python render_motion.py ~/supermimic_ws/motions/webster.npz
"""

from __future__ import annotations

import argparse
import os

import torch
from tqdm import tqdm

from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("npz", help="Path to motion npz.")
  ap.add_argument("--out", default=None, help="Output mp4 (default: <npz>.mp4).")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--distance", type=float, default=2.0)
  ap.add_argument("--elevation", type=float, default=-5.0)
  ap.add_argument("--azimuth", type=float, default=20.0)
  ap.add_argument("--slow", type=float, default=1.0, help="Playback slow-down factor.")
  args = ap.parse_args()

  if args.device.startswith("cuda") and not torch.cuda.is_available():
    print("[warn] CUDA unavailable, falling back to CPU")
    args.device = "cpu"

  out = args.out or os.path.splitext(args.npz)[0] + ".mp4"

  import numpy as np

  d = np.load(args.npz)
  pos = torch.tensor(d["root_pos_w"], device=args.device, dtype=torch.float32)
  quat = torch.tensor(d["root_quat_w"], device=args.device, dtype=torch.float32)
  jpos = torch.tensor(d["joint_pos"], device=args.device, dtype=torch.float32)
  fps = float(d["fps"][0]) if "fps" in d else 50.0
  n = pos.shape[0]
  print(f"[info] {n} frames @ {fps} fps = {n / fps:.2f}s, joints={jpos.shape[1]}")

  env_cfg = unitree_g1_flat_tracking_env_cfg()
  scene = Scene(env_cfg.scene, device=args.device)
  sim = Simulation(
    num_envs=1, cfg=SimulationCfg(), model=scene.compile(), device=args.device
  )
  scene.initialize(sim.mj_model, sim.model, sim.data)

  viewer_cfg = ViewerConfig(
    height=args.height,
    width=args.width,
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    entity_name="robot",
    distance=args.distance,
    elevation=args.elevation,
    azimuth=args.azimuth,
  )
  renderer = OffscreenRenderer(model=sim.mj_model, cfg=viewer_cfg, scene=scene)
  renderer.initialize()

  robot = scene["robot"]
  frames = []
  with torch.no_grad():
    for i in tqdm(range(n), desc="rendering"):
      robot.write_root_link_pose_to_sim(
        torch.cat([pos[i : i + 1], quat[i : i + 1]], dim=1)
      )
      robot.write_joint_position_to_sim(jpos[i : i + 1])
      renderer.update(sim.data)
      frames.append(renderer.render())

  import mediapy as media

  media.write_video(out, frames, fps=max(1.0, fps / args.slow))
  print(f"[done] wrote {out}")


if __name__ == "__main__":
  main()