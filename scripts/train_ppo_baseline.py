"""PPO-Sim baseline for the SuperMimic comparison (paper Fig. 4a protocol).

Trains mjlab's rsl-rl PPO on exactly the same motion, observation set, reward,
termination and domain randomization as our SuperMimic run, so the only
difference is *how the gradient is obtained*: sampled simulator rollouts (PPO)
vs backprop through the differentiable world model (SuperMimic).

Fairness knobs, taken from the SuperMimic env config (`tasks/env_cfgs.py`):
  * `joint_limit` reward weight is -2.0 (mjlab default is -10)
  * `self_collisions` reward is removed
  * actor / critic widths match what SuperMimic used

Usage:
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/train_ppo_baseline.py \
      --motion-file ~/supermimic_ws/motions/webster.npz \
      --num-envs 1024 --max-iterations 3000 --run-name ppo_webster
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from sm_env_patch import apply_supermimic_env_patch

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Tracking-Flat-Unitree-G1"


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--task", default=TASK)
  p.add_argument("--motion-file", required=True)
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--max-iterations", type=int, default=3000)
  p.add_argument("--save-interval", type=int, default=250)
  p.add_argument("--actor-hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
  p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 128])
  p.add_argument("--run-name", default="ppo_webster")
  p.add_argument("--log-root", default=str(Path.home() / "supermimic_ws" / "logs_ppo"))
  p.add_argument("--logger", default="tensorboard", choices=["tensorboard", "wandb"])
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()

  configure_torch_backends()
  device = args.device if torch.cuda.is_available() else "cpu"

  env_cfg = load_env_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.commands["motion"].motion_file = os.path.expanduser(args.motion_file)

  # --- fairness patch: inherit SuperMimic's env edits (see sm_env_patch.py) ---
  apply_supermimic_env_patch(env_cfg)

  agent_cfg = load_rl_cfg(args.task)
  agent_cfg.actor.hidden_dims = tuple(args.actor_hidden)
  agent_cfg.critic.hidden_dims = tuple(args.critic_hidden)
  agent_cfg.max_iterations = args.max_iterations
  agent_cfg.save_interval = args.save_interval
  agent_cfg.run_name = args.run_name
  agent_cfg.logger = args.logger

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  log_dir = (
    Path(args.log_root).expanduser()
    / agent_cfg.experiment_name
    / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{args.run_name}")
  )
  log_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] PPO baseline: task={args.task} envs={args.num_envs} -> {log_dir}")
  print(f"[INFO] motion={env_cfg.commands['motion'].motion_file}")
  print(f"[INFO] actor={tuple(args.actor_hidden)} critic={tuple(args.critic_hidden)}")
  print(f"[INFO] joint_limit.weight={env_cfg.rewards['joint_limit'].weight}, "
        f"self_collisions removed={'self_collisions' not in env_cfg.rewards}")

  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), str(log_dir), device)
  runner.learn(
    num_learning_iterations=args.max_iterations,
    init_at_random_ep_len=True,
  )
  env.close()
  print(f"[INFO] done, checkpoints in {log_dir}")


if __name__ == "__main__":
  main()