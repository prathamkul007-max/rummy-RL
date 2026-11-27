"""Train the opponent-hand GAN and compare it with the policy's belief head.

Data = (observation, true opponent hand) pairs from the checkpoint's own play against the
same opponent mix PPO trains on, so both samplers are fit to the same distribution.

    PYTHONPATH=. uv run --group train python examples/train_hand_gan.py \
        --checkpoint checkpoints/oracle_final.pt --out checkpoints/hand_gan.pt
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from meldmaster.env import NUM_CARDS
from meldmaster.hand_gan import compare_samplers, train_gan
from meldmaster.rl.policy import build_policy
from meldmaster.rl.vec_env import VecRummyEnv


def collect(model, cfg: dict, n_states: int, n_envs: int, n_workers: int, seed: int):
    env = VecRummyEnv(n_envs=n_envs, n_workers=n_workers, base_seed=seed,
                      hidden_dim=cfg["hidden_dim"], policy_arch="oracle")
    env.set_mixed_opponent({"MinScoreAgent": 1 / 3, "MinScoreOppAgent": 1 / 3, "_SelfPlay": 1 / 3},
                           selfplay_model=model, temperature=0.5)
    obs_l, hand_l = [], []
    try:
        while sum(len(o) for o in obs_l) < n_states:
            obs, mask = env.get_obs()
            obs_l.append(obs.copy())
            hand_l.append(env.get_oracle()[:, :NUM_CARDS].copy())
            with torch.no_grad():
                logits = model.masked_logits(model.actor_forward(torch.from_numpy(obs)),
                                             torch.from_numpy(mask))
                act = torch.distributions.Categorical(logits=logits).sample().numpy()
            env.step(act)
    finally:
        env.close()
    return np.concatenate(obs_l)[:n_states], np.concatenate(hand_l)[:n_states]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="oracle-arch PPO checkpoint")
    p.add_argument("--out", default="checkpoints/hand_gan.pt")
    p.add_argument("--states", type=int, default=200_000)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--n-envs", type=int, default=96)
    p.add_argument("--n-workers", type=int, default=12)
    p.add_argument("--eval-states", type=int, default=5000)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    from meldmaster._numba_core import warmup
    warmup()
    torch.manual_seed(args.seed)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("policy_arch") != "oracle":
        raise ValueError("needs a checkpoint trained with --policy-arch oracle")
    model = build_policy("oracle", cfg["hidden_dim"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    obs, hands = collect(model, cfg, args.states + args.eval_states,
                         args.n_envs, args.n_workers, args.seed)
    tr_o, tr_h = obs[: args.states], hands[: args.states]
    te_o, te_h = obs[args.states:], hands[args.states:]
    print(f"[data] train={len(tr_o):,} eval={len(te_o):,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    G = train_gan(tr_o, tr_h, steps=args.steps, device=device).cpu()
    torch.save(G.state_dict(), args.out)
    print(f"[saved] {args.out}")

    with torch.no_grad():
        belief_logits = model.belief_forward(torch.from_numpy(te_o)).numpy()
    res = compare_samplers(te_o, te_h, belief_logits, G)
    print("\nsampler   hit(unknown cards)   diversity")
    for name, m in res.items():
        print(f"{name:8s}  {m['hit']:17.1%}   {m['diversity']:.3f}")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
