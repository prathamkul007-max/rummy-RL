"""Conditional GAN that samples the opponent's hidden hand, as an alternative to the belief head.

Generator G(obs, z) -> 52 logits; the hand is the top-k unknown cards (k = 13 - known held
cards), so every sample is legal by construction. Diversity comes ONLY from z: if the
GAN mode-collapses, its samples stop varying, which `compare_samplers` measures.
Discrete outputs use a straight-through relaxation: hard multi-hot forward, sigmoid
around the k-th logit backward.
Discriminator D(obs, hand) -> real/fake, spectral-normalised, non-saturating loss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from meldmaster.env import HAND_SIZE, OBS_DIM
from meldmaster.search import complete_hidden, n_unknown_in_hand, pool_masks
from meldmaster.types import NUM_CARDS

Z_DIM = 64


def _hand_slots(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    held, unknown = pool_masks(obs)
    k = (HAND_SIZE - held.sum(-1)).clamp(min=1).minimum(unknown.sum(-1).clamp(min=1))
    return held, unknown, k


def topk_multi_hot(scores: torch.Tensor, unknown: torch.Tensor, k: torch.Tensor,
                   tau: float = 0.3) -> torch.Tensor:
    """Per-row top-k over unknown cards; straight-through gradient via relaxed threshold."""
    s = scores.masked_fill(~unknown, -1e4)
    thr = s.sort(-1, descending=True).values.gather(1, (k - 1).unsqueeze(1))
    hard = (s >= thr).float() * unknown
    soft = torch.sigmoid((s - thr) / tau) * unknown
    return hard + soft - soft.detach()


class HandGenerator(nn.Module):
    def __init__(self, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM + Z_DIM, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, NUM_CARDS),
        )

    def forward(self, obs: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Returns a full 52-dim opponent hand (known held cards + generated unknown ones)."""
        if z is None:
            z = torch.randn(obs.shape[0], Z_DIM, device=obs.device)
        held, unknown, k = _hand_slots(obs)
        logits = self.net(torch.cat([obs, z], -1))
        return held.float() + topk_multi_hot(logits, unknown, k)


class HandDiscriminator(nn.Module):
    def __init__(self, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(OBS_DIM + NUM_CARDS, hidden)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(hidden, hidden)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(hidden, 1)),
        )

    def forward(self, obs: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, hand], -1)).squeeze(-1)


def train_gan(obs: np.ndarray, hands: np.ndarray, steps: int = 5000, batch: int = 1024,
              device: str = "cpu", log_every: int = 500) -> HandGenerator:
    G, D = HandGenerator().to(device), HandDiscriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    obs_t = torch.from_numpy(obs).to(device)
    hand_t = torch.from_numpy(hands).float().to(device)
    n = len(obs_t)
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch,), device=device)
        o, real = obs_t[idx], hand_t[idx]

        fake = G(o)
        d_loss = (F.softplus(-D(o, real)) + F.softplus(D(o, fake.detach()))).mean()
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        g_loss = F.softplus(-D(o, G(o))).mean()
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        if step % log_every == 0:
            with torch.no_grad():
                _, unknown, k = _hand_slots(o)
                hit = ((fake.detach() > 0.5) & (real > 0.5) & unknown).sum(-1) / k
            print(f"[gan {step:05d}] d={d_loss.item():.3f} g={g_loss.item():.3f} "
                  f"hit_unknown={hit.float().mean().item():.1%}")
    return G.eval()


class GANSampler:
    """Hand sampler for BeliefSearchAgent backed by a trained HandGenerator."""

    def __init__(self, generator: HandGenerator) -> None:
        self.G = generator.eval()

    @torch.no_grad()
    def sample_many(self, obs, belief, rng, n):
        o = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).repeat(n, 1)
        z = torch.from_numpy(rng.standard_normal((n, Z_DIM)).astype(np.float32))
        hands = self.G(o, z).numpy() > 0.5
        _, unknown = pool_masks(obs)
        k = n_unknown_in_hand(obs)  # may be < G's k after re-pick resolution; trim at random
        return [complete_hidden(obs, rng.permutation(np.flatnonzero(h & unknown))[:k].tolist(), rng)
                for h in hands]


def load_gan_sampler(path: str) -> GANSampler:
    G = HandGenerator()
    G.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return GANSampler(G)


@torch.no_grad()
def compare_samplers(obs: np.ndarray, hands: np.ndarray, belief_logits: np.ndarray,
                     G: HandGenerator, n_samples: int = 16) -> dict[str, dict[str, float]]:
    """Sample-based metrics on the UNKNOWN part of the hand (held cards are free for all).

    hit:       mean fraction of sampled unknown cards that are really in the hand (higher = better)
    diversity: 1 - mean pairwise Jaccard between samples of one state (0 = collapsed)
    """
    o = torch.from_numpy(obs)
    real = torch.from_numpy(hands) > 0.5
    _, unknown, k = _hand_slots(o)
    B = len(o)

    def gumbel_topk(log_w: torch.Tensor) -> torch.Tensor:
        g = log_w + -torch.log(-torch.log(torch.rand_like(log_w).clamp(1e-9, 1 - 1e-9)))
        return topk_multi_hot(g, unknown, k) > 0.5

    samplers = {
        "uniform": lambda: gumbel_topk(torch.zeros(B, NUM_CARDS)),
        "belief": lambda: gumbel_topk(F.logsigmoid(torch.from_numpy(belief_logits))),
        "gan": lambda: (G(o) > 0.5) & unknown,
    }
    out = {}
    for name, draw in samplers.items():
        S = torch.stack([draw() for _ in range(n_samples)])           # (n, B, 52)
        hit = ((S & real).sum(-1) / k).float().mean().item()
        inter = (S.unsqueeze(0) & S.unsqueeze(1)).sum(-1).float()
        union = (S.unsqueeze(0) | S.unsqueeze(1)).sum(-1).float().clamp(min=1)
        off = ~torch.eye(n_samples, dtype=torch.bool).unsqueeze(-1).expand(-1, -1, B)
        out[name] = {"hit": hit, "diversity": 1 - (inter / union)[off].mean().item()}
    return out
