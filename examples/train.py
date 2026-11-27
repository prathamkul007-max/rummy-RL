from __future__ import annotations

import argparse
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Rummy PPO agent (self-play)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--n-workers", type=int, default=None,
                   help="Worker processes for env stepping (default: min(n_envs, cpu_count, 64))")
    p.add_argument("--steps-per-env", type=int, default=256)
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--mini-batch", type=int, default=8192)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.08)
    p.add_argument("--vf-coef", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--policy-arch", type=str, default="conv", choices=["conv", "mlp", "oracle"],
                   help="conv (paper model), mlp (vanilla baseline), or oracle "
                        "(conv actor + belief head + privileged critic)")
    p.add_argument("--belief-coef", type=float, default=0.25,
                   help="Weight of the opponent-hand prediction loss (oracle arch only)")
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--selfplay-temp", type=float, default=0.5,
                   help="Temperature for self-play opponent sampling")
    p.add_argument("--selfplay-sync", type=int, default=50,
                   help="Sync opponent weights every N updates")
    p.add_argument("--selfplay-warmup", type=int, default=200,
                   help="Updates before self-play is added to PFSP pool")
    p.add_argument("--pfsp-update-interval", type=int, default=50,
                   help="Reassign workers to opponents every N updates")
    p.add_argument("--pfsp-random-frac", type=float, default=0.03,
                   help="Fixed floor weight for RandomAgent in PFSP pool (0 to disable)")
    p.add_argument("--pfsp-heuristic-wr", type=float, default=0.5,
                   help="Initial assumed win rate vs MinScore/MinScoreOpp agents. "
                        "Set higher (e.g. 0.9) to down-weight heuristics when resuming a strong model.")
    p.add_argument("--pfsp-selfplay-wr", type=float, default=None,
                   help="If set, add self-play to PFSP pool immediately with this initial win rate, "
                        "bypassing --selfplay-warmup. Use e.g. 0.5 when resuming a model that is "
                        "already stronger than the heuristic agents.")
    p.add_argument("--snapshot-interval", type=int, default=500,
                   help="Save a frozen self-play snapshot every N updates")
    p.add_argument("--snapshot-pool-size", type=int, default=5,
                   help="Maximum number of historical snapshots to keep")
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-games", type=int, default=100)
    p.add_argument("--run-name", type=str, default="rummy")
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--save-interval", type=int, default=200)
    p.add_argument("--no-curriculum", action="store_true",
                   help="Ablation: fixed MinScoreAgent+MinScoreOppAgent opponents, no self-play or PFSP")
    p.add_argument("--no-shaping", action="store_true",
                   help="Ablation: disable reward shaping (sparse ±1 terminal reward only)")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="rummy")
    p.add_argument("--wandb-resume-step", type=int, default=None,
                   help="Delete the old W&B run and start a fresh one, giving clean charts from "
                        "the resume point. Use when re-running from a checkpoint.")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--warmup-updates", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--log-every", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from meldmaster.rl.ppo import PPOConfig, train_ppo

    cfg = PPOConfig(
        n_envs=args.n_envs,
        n_workers=args.n_workers,
        steps_per_env=args.steps_per_env,
        total_updates=args.updates,
        ppo_epochs=args.ppo_epochs,
        mini_batch_size=args.mini_batch,
        clip_eps=args.clip_eps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        lr=args.lr,
        lr_end=args.lr_end,
        hidden_dim=args.hidden_dim,
        policy_arch=args.policy_arch,
        belief_coef=args.belief_coef,
        target_kl=args.target_kl if args.target_kl > 0 else None,
        selfplay_temperature=args.selfplay_temp,
        selfplay_sync_interval=args.selfplay_sync,
        selfplay_warmup_updates=args.selfplay_warmup,
        pfsp_update_interval=args.pfsp_update_interval,
        pfsp_random_frac=args.pfsp_random_frac,
        pfsp_heuristic_wr=args.pfsp_heuristic_wr,
        pfsp_selfplay_wr=args.pfsp_selfplay_wr,
        snapshot_interval=args.snapshot_interval,
        snapshot_pool_size=args.snapshot_pool_size,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        log_every=args.log_every,
        save_interval=args.save_interval,
        save_dir=args.save_dir,
        run_name=args.run_name,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_resume_step=args.wandb_resume_step,
        use_amp=not args.no_amp,
        warmup_updates=args.warmup_updates,
        seed=args.seed,
        no_curriculum=args.no_curriculum,
        no_shaping=args.no_shaping,
    )

    print("=" * 60)
    mode = "Fixed opponents (no-curriculum ablation)" if args.no_curriculum else "PFSP + Self-Play"
    if args.no_shaping:
        mode += " [NO SHAPING]"
    print(f"Rummy PPO Training — {mode}")
    print("=" * 60)
    batch = cfg.n_envs * cfg.steps_per_env
    print(f"  Envs: {cfg.n_envs}  Steps/env: {cfg.steps_per_env}  Batch: {batch:,}")
    print(f"  Updates: {cfg.total_updates:,}  Total steps: {batch * cfg.total_updates:,}")
    print(f"  Hidden: {cfg.hidden_dim}  Policy: {cfg.policy_arch}  LR: {cfg.lr} -> {cfg.lr_end}")
    print(f"  Seed: {cfg.seed}")
    print(f"  Self-play: temp={cfg.selfplay_temperature}, sync every {cfg.selfplay_sync_interval}")
    if args.resume:
        print(f"  Resume: {args.resume}")
    print("=" * 60)

    print("Warming up Numba JIT...", end=" ", flush=True)
    from meldmaster._numba_core import warmup
    warmup()
    print("done")

    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_arch = resume_checkpoint.get("config", {}).get("policy_arch")
        if resume_arch is not None and resume_arch != cfg.policy_arch:
            raise ValueError(
                f"Checkpoint policy_arch={resume_arch!r} does not match requested "
                f"--policy-arch={cfg.policy_arch!r}."
            )

    result = train_ppo(cfg, resume_checkpoint=resume_checkpoint)
    print(f"\nDone! Checkpoint: {result['checkpoint']}")


if __name__ == "__main__":
    main()
