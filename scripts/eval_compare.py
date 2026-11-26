"""Evaluate a SuperMimic policy or a PPO policy on the same motion, same protocol.

Protocol follows the SuperMimic paper (Sec. 4): normalized return is the
undiscounted sum of per-step reward over the episode, divided by the largest
value that sum can take (full clip length x max per-step reward), so an episode
that terminates early scores low. A "failure" is an early termination.

Both policies are rolled out from the clip's first frame (`sampling start`),
with observation corruption disabled, and scored with mjlab's own reward manager
(the SuperMimic env inherits it), so the numbers are comparable across methods.

Usage:
  # SuperMimic
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/eval_compare.py \
      --kind supermimic --log-dir ~/supermimic_ws/supermimic/logs/SuperMimic-GenCoord-G1/<ts> \
      --motion-file ~/supermimic_ws/motions/webster.npz --episodes 20 --out /tmp/sm.json

  # PPO checkpoint
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/eval_compare.py \
      --kind ppo --ckpt ~/supermimic_ws/logs_ppo/g1_tracking/<ts>/model_1500.pt \
      --motion-file ~/supermimic_ws/motions/webster.npz --episodes 20 --out /tmp/ppo.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

PPO_TASK = "Mjlab-Tracking-Flat-Unitree-G1"
SM_TASK = "SuperMimic-GenCoord-G1"


def max_per_step(cfg) -> float:
  """Largest per-step reward the tracking reward can produce."""
  total = 0.0
  for term in cfg.rewards.values():
    w = float(term.weight)
    if w > 0:
      total += w
  return total


def build(kind: str, args, device: str):
  if kind == "supermimic":
    import supermimic.tasks  # noqa: F401
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg

    cfg = load_env_cfg(SM_TASK, play=True)
    cfg.scene.num_envs = args.num_envs
    cfg.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    cfg.commands["motion"].sampling_mode = "start"
    cfg.observations["actor"].enable_corruption = False
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env)
    runner_cfg = SuperMimicRunnerCfg()
    runner_cfg.sampling_mode = "start"
    runner = SuperMimicRunner(
      env=env, cfg=runner_cfg, task_id=SM_TASK, registry_name=None, device=device
    )
    log_dir = Path(os.path.expanduser(args.log_dir))
    runner._wm.load_bundle(torch.load(log_dir / "world_model.pt", map_location=device))
    state = torch.load(log_dir / "actor.pt", map_location=device)
    if isinstance(state, dict) and "model" in state:
      state = state["model"]
    runner.policy_learner.actor.load_state_dict(state)
    runner.policy_learner.actor.eval()
    env.unwrapped.reset()
    return env, runner, "supermimic", cfg

  cfg = load_env_cfg(PPO_TASK)
  cfg.scene.num_envs = args.num_envs
  cfg.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
  cfg.commands["motion"].sampling_mode = "start"
  from sm_env_patch import apply_supermimic_env_patch

  apply_supermimic_env_patch(cfg)
  agent_cfg = load_rl_cfg(PPO_TASK)
  agent_cfg.actor.hidden_dims = tuple(args.actor_hidden)
  agent_cfg.critic.hidden_dims = tuple(args.critic_hidden)
  env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), None, device)
  runner.load(os.path.expanduser(args.ckpt))
  policy = runner.get_inference_policy(device=device)
  return env, policy, "ppo", cfg


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--kind", choices=["supermimic", "ppo"], required=True)
  p.add_argument("--log-dir", default="", help="SuperMimic run dir (actor.pt, world_model.pt)")
  p.add_argument("--ckpt", default="", help="PPO checkpoint (model_XXX.pt)")
  p.add_argument("--motion-file", required=True)
  p.add_argument("--episodes", type=int, default=20)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--max-steps", type=int, default=0, help="0 = clip length")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--actor-hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
  p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 128])
  p.add_argument("--per-term", action="store_true",
                 help="also accumulate the per-term reward contributions")
  p.add_argument("--out", default="")
  args = p.parse_args()

  configure_torch_backends()
  device = args.device if torch.cuda.is_available() else "cpu"

  env, obj, kind, cfg = build(args.kind, args, device)
  unwrapped = env.unwrapped
  motion_term = unwrapped.command_manager.get_term("motion")
  clip_len = int(motion_term.motion.time_step_total)
  steps_cap = args.max_steps or clip_len
  step_dt = float(unwrapped.step_dt)
  denom = steps_cap * max_per_step(cfg) * step_dt
  print(f"[INFO] {kind}: envs={args.num_envs} clip_len={clip_len} step_dt={step_dt} "
        f"max_per_step={max_per_step(cfg):.3f} denom={denom:.2f}")

  n = args.num_envs
  ep_ret = torch.zeros(n, device=device)
  ep_len = torch.zeros(n, device=device)
  rets, lens, fails, anim = [], [], [], []
  rm = unwrapped.reward_manager
  term_names = list(rm._term_names)
  term_w = {n: float(rm._term_cfgs[i].weight) for i, n in enumerate(term_names)}
  term_acc = torch.zeros((n, len(term_names)), device=device)
  term_eps: list[dict[str, float]] = []
  done_count = 0

  obs = env.get_observations() if kind == "ppo" else None
  step = 0
  # Episodes end either by an early termination (a failure) or by the clip's
  # own ``motion_end`` truncation, and the env auto-resets both, so we simply
  # wait for the env's reset buffer instead of forcing a boundary ourselves.
  while done_count < args.episodes and step < steps_cap * args.episodes * 2:
    if kind == "supermimic":
      obj.step()
    else:
      with torch.no_grad():
        act = obj(obs)
      obs, _, _, _ = env.step(act)
    step += 1
    rew = unwrapped.reward_buf.clone()
    done = unwrapped.reset_buf.clone()
    terminated = unwrapped.reset_terminated.clone()
    ep_ret += rew
    ep_len += 1
    term_acc += rm._step_reward
    ids = done.nonzero(as_tuple=False).squeeze(-1)
    if ids.numel() == 0:
      continue
    for i in ids.tolist():
      if done_count >= args.episodes:
        break
      rets.append(float(ep_ret[i])); lens.append(float(ep_len[i]))
      fails.append(bool(terminated[i]))
      anim.append(float(motion_term.metrics["error_anchor_rot"][i]))
      term_eps.append({nm: float(term_acc[i, j]) for j, nm in enumerate(term_names)})
      done_count += 1
    ep_ret[ids] = 0.0
    ep_len[ids] = 0.0
    term_acc[ids] = 0.0

  norm = [r / denom for r in rets]
  result = {
    "kind": kind,
    "episodes": done_count,
    "normalized_return_mean": float(np.mean(norm)),
    "normalized_return_std": float(np.std(norm)),
    "raw_return_mean": float(np.mean(rets)),
    "episode_len_mean": float(np.mean(lens)),
    "failure_rate": float(np.mean(fails)),
    "anchor_rot_err_rad": float(np.mean(anim)),
    "denom": denom,
    "clip_len": clip_len,
    "returns": rets,
    "lengths": lens,
    "failures": fails,
  }
  if args.per_term and term_eps:
    terms = {nm: float(np.mean([e[nm] for e in term_eps]) * step_dt / denom)
             for nm in term_names}
    terms_max = {nm: float(clip_len * term_w[nm] * step_dt / denom) for nm in term_names}
    result["term_contrib"] = terms
    result["term_max_contrib"] = terms_max
    print(f"[TERMS] {kind}")
    for nm in term_names:
      frac = terms[nm] / terms_max[nm] if terms_max[nm] > 1e-9 else 0.0
      if term_w[nm] > 0:
        print(f"  {nm:26s} contrib={terms[nm]:7.4f}  of max {terms_max[nm]:6.4f}  "
              f"({frac * 100:5.1f}% of its ceiling)")
      else:
        print(f"  {nm:26s} contrib={terms[nm]:7.4f}  (penalty)")
  print(f"[RESULT] {kind}: norm_return={result['normalized_return_mean']:.4f} "
        f"+-{result['normalized_return_std']:.4f}  failure={result['failure_rate']:.2f}  "
        f"len={result['episode_len_mean']:.1f}/{clip_len}  "
        f"anchor_rot={result['anchor_rot_err_rad']:.4f} rad")
  if args.out:
    Path(os.path.expanduser(args.out)).write_text(json.dumps(result, indent=2))
    print(f"[INFO] wrote {args.out}")


if __name__ == "__main__":
  main()