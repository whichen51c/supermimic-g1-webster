"""Roll out one episode and record the base (root-link) trajectory.

Used to compare the *invisible* part of the tracking score: a policy can flip
fine and still drift off the reference root path, which is exactly what the
`motion_global_root_pos` reward term measures.

Usage (from ~/supermimic_ws/mjlab_research):
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/trace_root.py \
      --kind ppo --ckpt <model.pt> --motion-file ~/supermimic_ws/motions/webster.npz \
      --out /tmp/trace_ppo.npz
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from eval_compare import build

import mjlab.tasks  # noqa: F401
from mjlab.utils.torch import configure_torch_backends


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--kind", choices=["supermimic", "ppo"], required=True)
  p.add_argument("--log-dir", default="")
  p.add_argument("--ckpt", default="")
  p.add_argument("--motion-file", required=True)
  p.add_argument("--out", default="")
  p.add_argument("--steps", type=int, default=0, help="0 = clip length")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--actor-hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
  p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 128])
  # build() reads num_envs from args
  p.add_argument("--num-envs", type=int, default=1)
  p.add_argument("--episodes", type=int, default=1)
  p.add_argument("--per-term", action="store_true")
  args = p.parse_args()

  configure_torch_backends()
  device = args.device if torch.cuda.is_available() else "cpu"
  env, obj, kind, cfg = build(args.kind, args, device)
  unwrapped = env.unwrapped
  motion_term = unwrapped.command_manager.get_term("motion")
  clip_len = int(motion_term.motion.time_step_total)
  n_steps = args.steps or clip_len
  robot = unwrapped.scene["robot"]

  ref_npz = np.load(os.path.expanduser(args.motion_file))
  ref_pos = ref_npz["root_pos_w"][:n_steps]
  ref_quat = ref_npz["root_quat_w"][:n_steps]

  obs = env.get_observations() if kind == "ppo" else None
  xs, ys, zs, quats = [], [], [], []
  for _ in range(n_steps):
    if kind == "supermimic":
      obj.step()
    else:
      with torch.no_grad():
        act = obj(obs)
      obs, _, _, _ = env.step(act)
    if bool(unwrapped.reset_buf.any()):
      break  # episode boundary (clip end / early termination): do not record the reset pose
    pos = robot.data.root_link_pos_w[0].cpu().numpy()
    quat = robot.data.root_link_quat_w[0].cpu().numpy()  # wxyz
    xs.append(pos[0]); ys.append(pos[1]); zs.append(pos[2]); quats.append(quat)

  dt = float(unwrapped.step_dt)
  ref_pos = ref_pos[: len(xs)]
  ref_quat = ref_quat[: len(xs)]
  n_steps = len(xs)
  out = {
    "t": np.arange(n_steps) * dt,
    "x": np.array(xs), "y": np.array(ys), "z": np.array(zs),
    "quat": np.array(quats),
    "ref_x": ref_pos[:, 0], "ref_y": ref_pos[:, 1], "ref_z": ref_pos[:, 2],
    "ref_quat": ref_quat,
  }
  dest = os.path.expanduser(args.out)
  np.savez(dest, **out)
  err = np.linalg.norm(np.stack([out["x"], out["y"], out["z"]], 1) - ref_pos[:, :3], axis=1)
  print(f"[INFO] {kind}: mean |root pos error| = {err.mean():.3f} m, "
        f"final = {err[-1]:.3f} m, ref travel x = {ref_pos[-1, 0] - ref_pos[0, 0]:.3f} m, "
        f"policy travel x = {out['x'][-1] - out['x'][0]:.3f} m")
  print(f"[INFO] wrote {dest}")


if __name__ == "__main__":
  main()