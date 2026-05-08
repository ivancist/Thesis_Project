"""
Entry point for MAPPO training.

Usage
-----
    python train.py [options]

Examples
    python train.py --n-envs 8 --device cuda
    python train.py --shared-weights False --n-envs 4 --run-name separate_test
    python train.py --resume checkpoints/step_500000.pt
"""
import argparse
import os
import torch
from training.driver import MAPPOConfig, MAPPODriver


def parse_args():
    p = argparse.ArgumentParser(description="Train MAPPO agents on TOM exploration")

    # ── architecture ──────────────────────────────────────────────────────────
    p.add_argument("--shared-weights", type=lambda x: x.lower() != "false",
                   default=True,
                   help="Share actor weights across agents (default: True)")

    # ── environment ───────────────────────────────────────────────────────────
    p.add_argument("--n-envs",    type=int, default=8,
                   help="Parallel environments (MAPPO rec 5: use large batch)")
    p.add_argument("--map-dir",   type=str, default="maps")
    p.add_argument("--no-communication", action="store_true",
                   help="Disable belief sharing between agents (train without comms)")

    # ── PPO hyper-parameters ──────────────────────────────────────────────────
    p.add_argument("--rollout-len",   type=int,   default=128)
    p.add_argument("--k-epochs",      type=int,   default=4)
    p.add_argument("--n-minibatches", type=int,   default=1,
                   help="Mini-batches per epoch (default: 1, MAPPO rec 3)")
    p.add_argument("--lr-actor",      type=float, default=3e-4)
    p.add_argument("--lr-critic",     type=float, default=1e-4)  # lowered from 3e-4 to stabilise critic
    p.add_argument("--gamma",         type=float, default=0.99)
    p.add_argument("--gae-lambda",    type=float, default=0.95)
    p.add_argument("--clip-eps",      type=float, default=0.2)
    p.add_argument("--entropy-coef",   type=float, default=0.05)  # initial α value
    p.add_argument("--entropy-target", type=float, default=0.5,
                   help="Target entropy for α auto-tuning (default 0.5 ≈ 24%% of log(8))")
    p.add_argument("--value-coef",    type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--total-steps",   type=int,   default=10_000_000)

    # ── logging / saving ──────────────────────────────────────────────────────
    p.add_argument("--run-name",      type=str,   default=None,
                   help="Sub-directory name under runs/ and checkpoints/ "
                        "(auto-generated from config if omitted)")
    p.add_argument("--log-interval",  type=int,   default=10)
    p.add_argument("--save-interval", type=int,   default=100)

    # ── memory / performance ──────────────────────────────────────────────────
    p.add_argument("--tbptt-steps", type=int,  default=16,
                   help="Truncated BPTT chunk length (default: 16)")
    p.add_argument("--no-amp",      action="store_true",
                   help="Disable mixed precision (AMP) even on CUDA")

    # ── device ────────────────────────────────────────────────────────────────
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    # ── resume ────────────────────────────────────────────────────────────────
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume from")

    return p.parse_args()


def main():
    args = parse_args()

    # Auto-generate run name from key settings if not provided
    if args.run_name is None:
        mode = "shared" if args.shared_weights else "separate"
        args.run_name = f"{mode}_n{args.n_envs}_T{args.rollout_len}"

    cfg = MAPPOConfig(
        shared_weights = args.shared_weights,
        n_envs         = args.n_envs,
        rollout_len    = args.rollout_len,
        k_epochs       = args.k_epochs,
        n_minibatches  = args.n_minibatches,
        lr_actor       = args.lr_actor,
        lr_critic      = args.lr_critic,
        gamma          = args.gamma,
        gae_lambda     = args.gae_lambda,
        clip_eps       = args.clip_eps,
        entropy_coef   = args.entropy_coef,
        entropy_target = args.entropy_target,
        value_coef     = args.value_coef,
        max_grad_norm  = args.max_grad_norm,
        total_steps    = args.total_steps,
        map_dir        = args.map_dir,
        save_dir       = os.path.join("checkpoints", args.run_name),
        log_dir        = os.path.join("runs", args.run_name),
        log_interval   = args.log_interval,
        save_interval  = args.save_interval,
        tbptt_steps    = args.tbptt_steps,
        use_amp           = not args.no_amp,
        device            = args.device,
        use_communication = not args.no_communication,
    )

    driver = MAPPODriver(cfg)

    if args.resume:
        driver.load(args.resume)

    driver.train()


if __name__ == "__main__":
    main()