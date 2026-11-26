"""Stitch two 1280x720 rollouts into one labelled side-by-side video.

Both inputs must share fps and length (play_local.py / play_ppo.py emit
260 frames @ 50 fps at parity settings). Frames are read with mediapy, labelled
with PIL, downscaled 2x with area averaging and written at qp 16.
"""

import argparse
from pathlib import Path

import mediapy as media
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
  for f in FONT_CANDIDATES:
    if Path(f).exists():
      return ImageFont.truetype(f, size)
  return ImageFont.load_default()


def _label(img: np.ndarray, text: str, score: str) -> np.ndarray:
  pil = Image.fromarray(img)
  d = ImageDraw.Draw(pil)
  f1, f2 = _font(34), _font(52)
  for xy, s, f in (((24, 20), text, f1), ((24, 62), score, f2)):
    d.text(xy, s, font=f, fill=(255, 255, 255), stroke_width=3,
           stroke_fill=(0, 0, 0))
  return np.asarray(pil)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--left", required=True)
  p.add_argument("--left-label", default="SuperMimic")
  p.add_argument("--left-score", default="0.835")
  p.add_argument("--right", required=True)
  p.add_argument("--right-label", default="PPO-Sim")
  p.add_argument("--right-score", default="0.580")
  p.add_argument("--out", required=True)
  p.add_argument("--qp", type=int, default=16)
  args = p.parse_args()

  a = media.read_video(args.left)
  b = media.read_video(args.right)
  n = min(len(a), len(b))
  fps = 50
  h, w = a.shape[1] // 2, a.shape[2] // 2

  def _down(x: np.ndarray) -> np.ndarray:
    return x.reshape(h, 2, w, 2, -1).mean(axis=(1, 3)).astype(np.uint8)

  out = Path(args.out).expanduser()
  out.parent.mkdir(parents=True, exist_ok=True)
  with media.VideoWriter(str(out), shape=(h, 2 * w), fps=fps, qp=args.qp) as writer:
    for i in range(n):
      fa = _down(_label(a[i], args.left_label, args.left_score))
      fb = _down(_label(b[i], args.right_label, args.right_score))
      frame = np.concatenate([fa, fb], axis=1)
      frame[:, w - 1 : w + 1] = 40  # separator
      writer.add_image(frame)
  print(f"[INFO] wrote {out} ({n} frames, {n / fps:.2f}s, {2 * w}x{h})")


if __name__ == "__main__":
  main()