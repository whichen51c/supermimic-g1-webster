"""Compose N labelled rollouts into one grid video (horizontal by default).

Each input must be 1280x720 (or any size). Frames are labelled with PIL,
downscaled 2x with area averaging, then written at qp 16.

  UV_NO_SYNC=1 uv run python ~/supermimic_ws/motions/compose_grid.py \
      --video /tmp/ref_webster.mp4:reference \
      --video figs/sm_policy_parity.mp4:SuperMimic \
      --video figs/ppo_best_policy.mp4:PPO-Sim \
      --out figs/three_way.mp4
"""

import argparse
from pathlib import Path

import mediapy as media
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = [
  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
  for f in FONTS:
    if Path(f).exists():
      return ImageFont.truetype(f, size)
  return ImageFont.load_default()


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--video", action="append", required=True,
                 help="path[:label[:score]] — repeat for each panel")
  p.add_argument("--out", required=True)
  p.add_argument("--qp", type=int, default=16)
  p.add_argument("--fps", type=int, default=50)
  p.add_argument("--stretch", type=float, default=1.0,
                 help="playback slowdown factor (2.0 = half speed)")
  args = p.parse_args()

  specs, arrays = [], []
  for spec in args.video:
    parts = spec.split(":")
    path = Path(parts[0]).expanduser()
    label = parts[1] if len(parts) > 1 else path.stem
    score = parts[2] if len(parts) > 2 else ""
    specs.append((label, score))
    arrays.append(media.read_video(str(path)))

  n = min(len(a) for a in arrays)
  h, w = arrays[0].shape[1] // 2, arrays[0].shape[2] // 2
  f1, f2 = _font(34), _font(52)
  out = Path(args.out).expanduser()
  out.parent.mkdir(parents=True, exist_ok=True)
  fps = max(1, int(round(args.fps / args.stretch)))

  def panel(img: np.ndarray, label: str, score: str) -> np.ndarray:
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    d.text((24, 18), label, font=f1, fill=(255, 255, 255),
           stroke_width=3, stroke_fill=(0, 0, 0))
    if score:
      d.text((24, 58), score, font=f2, fill=(255, 255, 255),
             stroke_width=3, stroke_fill=(0, 0, 0))
    a = np.asarray(pil)
    return a.reshape(h, 2, w, 2, -1).mean(axis=(1, 3)).astype(np.uint8)

  with media.VideoWriter(str(out), shape=(h, w * len(arrays)), fps=fps,
                         qp=args.qp) as writer:
    for i in range(n):
      cols = [panel(arrays[k][i], *specs[k]) for k in range(len(arrays))]
      frame = np.concatenate(cols, axis=1)
      for k in range(1, len(cols)):
        frame[:, k * w - 1 : k * w + 1] = 40
      writer.add_image(frame)
  print(f"[INFO] wrote {out} ({n} frames, {n / fps:.2f}s, {w * len(arrays)}x{h})")


if __name__ == "__main__":
  main()