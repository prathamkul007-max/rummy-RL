from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from meldmaster.env import RummyEnv, NUM_CARDS, NUM_CHANNELS, OBS_DIM
from meldmaster.rl.policy import RummyConvPolicy, RummyPolicy

from _evaluator import AGENT_MAP


def _collect_probe_data(
    model: RummyConvPolicy,
    opponent_name: str,
    n_games: int,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_feats: list[np.ndarray] = []
    all_hands: list[np.ndarray] = []
    all_obs: list[np.ndarray] = []

    for g in tqdm(range(n_games), desc=f"Collecting vs {opponent_name}"):
        env = RummyEnv(seed=seed + g)
        env.reset()
        opp = AGENT_MAP[opponent_name]()
        opp.reset()

        model_is_p0 = g % 2 == 0
        model_id = "player_0" if model_is_p0 else "player_1"
        opp_id = "player_1" if model_is_p0 else "player_0"

        steps = 0
        while not all(env.terminations.values()) and steps < 500:
            agent = env.agent_selection
            obs_dict = env.observe(agent)

            if agent == model_id:
                obs_np = obs_dict["observation"].astype(np.float32)
                obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(device)
                mask_t = torch.from_numpy(
                    obs_dict["action_mask"].astype(np.int8)
                ).unsqueeze(0).to(device)

                with torch.no_grad():
                    trunk_feat = model._encode(obs_t)
                    logits = model.policy_head(trunk_feat)
                    logits = model.masked_logits(logits, mask_t)
                    action = int(logits.argmax(dim=-1).item())

                opp_hand = np.zeros(NUM_CARDS, dtype=np.float32)
                for ci in env._hands[opp_id]:
                    opp_hand[ci] = 1.0

                all_feats.append(trunk_feat.squeeze(0).cpu().numpy())
                all_hands.append(opp_hand)
                all_obs.append(obs_np)
            else:
                action = opp.act(obs_dict)

            env.step(action)
            steps += 1

    return (
        np.stack(all_feats),
        np.stack(all_hands),
        np.stack(all_obs),
    )


def _unseen_baseline_scores(observations: np.ndarray) -> np.ndarray:
    own_hand = observations[:, :NUM_CARDS]
    seen = observations[:, 6 * NUM_CARDS : 7 * NUM_CARDS]
    known = np.clip(own_hand + seen, 0, 1)
    unseen = 1.0 - known
    n_unseen = unseen.sum(axis=1, keepdims=True).clip(min=1)
    scores = unseen * (13.0 / n_unseen)
    return scores


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, NUM_CARDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _compute_metrics(
    scores: np.ndarray, targets: np.ndarray
) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score, average_precision_score

    n = scores.shape[0]
    top13_recall_vals = []
    for i in range(n):
        top13_idx = np.argsort(scores[i])[-13:]
        true_cards = np.where(targets[i] > 0.5)[0]
        if len(true_cards) > 0:
            overlap = len(set(top13_idx) & set(true_cards))
            top13_recall_vals.append(overlap / len(true_cards))

    s_flat = scores.ravel()
    t_flat = targets.ravel()

    return {
        "auc_roc": float(roc_auc_score(t_flat, s_flat)),
        "avg_precision": float(average_precision_score(t_flat, s_flat)),
        "top13_recall": float(np.mean(top13_recall_vals)) if top13_recall_vals else 0.0,
    }


def main() -> None:
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = RummyConvPolicy(hidden_dim=int(cfg.get("hidden_dim", 256)))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    hidden_dim = model.hidden_dim
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Trunk hidden_dim={hidden_dim}, device={device}\n")

    feats_list, hands_list, obs_list = [], [], []
    for opp_name in args.opponents:
        f, h, o = _collect_probe_data(
            model, opp_name, args.collect_games, args.seed, device
        )
        feats_list.append(f)
        hands_list.append(h)
        obs_list.append(o)
        print(f"  {opp_name}: {f.shape[0]} samples")

    feats_all = np.concatenate(feats_list)
    hands_all = np.concatenate(hands_list)
    obs_all = np.concatenate(obs_list)
    print(f"\nTotal samples: {feats_all.shape[0]}")

    n = feats_all.shape[0]
    perm = np.random.default_rng(args.seed).permutation(n)
    split = int(0.8 * n)
    train_idx, val_idx = perm[:split], perm[split:]

    feats_train = torch.from_numpy(feats_all[train_idx])
    hands_train = torch.from_numpy(hands_all[train_idx])
    feats_val = torch.from_numpy(feats_all[val_idx])
    hands_val = torch.from_numpy(hands_all[val_idx])
    obs_val = obs_all[val_idx]

    train_ds = TensorDataset(feats_train, hands_train)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    probe = LinearProbe(hidden_dim).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    print(f"\nTraining linear probe ({hidden_dim} -> 52) for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        probe.train()
        epoch_loss = 0.0
        for batch_feats, batch_hands in train_dl:
            batch_feats = batch_feats.to(device)
            batch_hands = batch_hands.to(device)
            logits = probe(batch_feats)
            loss = loss_fn(logits, batch_hands)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_feats.shape[0]
        epoch_loss /= len(train_ds)

        if epoch % 5 == 0 or epoch == 1:
            probe.eval()
            with torch.no_grad():
                val_logits = probe(feats_val.to(device))
                val_loss = loss_fn(val_logits, hands_val.to(device)).item()
            print(f"  epoch {epoch:3d}  train_loss={epoch_loss:.4f}  val_loss={val_loss:.4f}")

    probe.eval()
    with torch.no_grad():
        val_scores = torch.sigmoid(probe(feats_val.to(device))).cpu().numpy()

    hands_val_np = hands_val.numpy()

    print("\n" + "=" * 60)
    print("RESULTS (validation set)")
    print("=" * 60)

    probe_metrics = _compute_metrics(val_scores, hands_val_np)
    print(f"\n  Linear Probe:")
    print(f"    AUC-ROC:       {probe_metrics['auc_roc']:.4f}")
    print(f"    Avg Precision:  {probe_metrics['avg_precision']:.4f}")
    print(f"    Top-13 Recall:  {probe_metrics['top13_recall']:.4f}")

    unseen_scores = _unseen_baseline_scores(obs_val)
    unseen_metrics = _compute_metrics(unseen_scores, hands_val_np)
    print(f"\n  Unseen-Uniform Baseline:")
    print(f"    AUC-ROC:       {unseen_metrics['auc_roc']:.4f}")
    print(f"    Avg Precision:  {unseen_metrics['avg_precision']:.4f}")
    print(f"    Top-13 Recall:  {unseen_metrics['top13_recall']:.4f}")

    rng = np.random.default_rng(args.seed + 1)
    random_scores = rng.random(hands_val_np.shape).astype(np.float32)
    random_metrics = _compute_metrics(random_scores, hands_val_np)
    print(f"\n  Random Baseline:")
    print(f"    AUC-ROC:       {random_metrics['auc_roc']:.4f}")
    print(f"    Avg Precision:  {random_metrics['avg_precision']:.4f}")
    print(f"    Top-13 Recall:  {random_metrics['top13_recall']:.4f}")

    print("\n" + "=" * 60)
    improvement_auc = probe_metrics["auc_roc"] - unseen_metrics["auc_roc"]
    improvement_t13 = probe_metrics["top13_recall"] - unseen_metrics["top13_recall"]
    print(f"Probe vs Unseen-Uniform:")
    print(f"  AUC-ROC delta:      {improvement_auc:+.4f}")
    print(f"  Top-13 Recall delta: {improvement_t13:+.4f}")

    if improvement_auc > 0.02:
        print("\n  => Trunk has learned opponent info BEYOND what's in the raw observation.")
    elif improvement_auc > 0.005:
        print("\n  => Modest evidence of implicit opponent modeling.")
    else:
        print("\n  => Trunk does not encode significant opponent info beyond observation features.")

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "probe_state": probe.state_dict(),
            "hidden_dim": hidden_dim,
            "metrics": {
                "probe": probe_metrics,
                "unseen_uniform": unseen_metrics,
                "random": random_metrics,
            },
        }, out)
        print(f"\n[saved] {out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Opponent modeling probe on frozen RL trunk",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True, help="RL checkpoint path")
    p.add_argument(
        "--opponents", nargs="+",
        default=["MinDistOppAgent"],
        choices=list(AGENT_MAP.keys()),
        help="Opponents to play against during data collection",
    )
    p.add_argument("--collect-games", type=int, default=2000,
                   help="Games to play per opponent for data collection")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--epochs", type=int, default=20, help="Probe training epochs")
    p.add_argument("--batch-size", type=int, default=512, help="Probe batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Probe learning rate")
    p.add_argument("--save", type=str, default="", help="Save probe checkpoint path")
    return p.parse_args()


if __name__ == "__main__":
    main()
