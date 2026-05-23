from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from meldmaster.env import NUM_ACTIONS, NUM_CHANNELS, NUM_CARDS, OBS_DIM, SCALAR_DIM

PolicyArch = Literal["conv", "mlp"]

_SEQ_FILTERS = 32
_SET_FILTERS = 32
_BRANCH_OUT = (_SEQ_FILTERS + _SET_FILTERS) * 13
_TRUNK_IN   = _BRANCH_OUT + SCALAR_DIM


class _SuitMaxPool(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.max(dim=2).values


class _RummyBasePolicy(nn.Module):
    @staticmethod
    def masked_logits(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        return logits.masked_fill(action_mask <= 0, -1e4)


class RummyConvPolicy(_RummyBasePolicy):

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.policy_arch: PolicyArch = "conv"

        self.seq_branch = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, _SEQ_FILTERS, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            _SuitMaxPool(),
            nn.Flatten(),
        )

        self.set_branch = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, _SET_FILTERS, kernel_size=(4, 1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        self.trunk = nn.Sequential(
            nn.Linear(_TRUNK_IN, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(hidden_dim, NUM_ACTIONS)
        self.value_head  = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        cards   = obs[:, : NUM_CHANNELS * NUM_CARDS].view(B, NUM_CHANNELS, 4, 13)
        scalars = obs[:, NUM_CHANNELS * NUM_CARDS:]
        seq_feat = self.seq_branch(cards)
        set_feat = self.set_branch(cards)
        return self.trunk(torch.cat([seq_feat, set_feat, scalars], dim=-1))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def actor_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self._encode(obs))

    def critic_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self._encode(obs)).squeeze(-1)


class RummyMLPPolicy(_RummyBasePolicy):

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.policy_arch: PolicyArch = "mlp"

        self.trunk = nn.Sequential(
            nn.Linear(OBS_DIM, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.policy_head = nn.Linear(hidden_dim, NUM_ACTIONS)
        self.value_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(obs)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def actor_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self._encode(obs))

    def critic_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self._encode(obs)).squeeze(-1)


def resolve_policy_arch(policy_arch: str | None) -> PolicyArch:
    arch = "conv" if policy_arch is None else policy_arch.lower()
    if arch == "conv":
        return "conv"
    if arch == "mlp":
        return "mlp"
    raise ValueError(f"Unsupported policy architecture '{policy_arch}'. Expected one of: conv, mlp.")


def build_policy(policy_arch: str = "conv", hidden_dim: int = 256) -> RummyConvPolicy | RummyMLPPolicy:
    arch = resolve_policy_arch(policy_arch)
    if arch == "conv":
        return RummyConvPolicy(hidden_dim=hidden_dim)
    return RummyMLPPolicy(hidden_dim=hidden_dim)


RummyPolicy = RummyConvPolicy

__all__ = [
    "PolicyArch",
    "RummyConvPolicy",
    "RummyMLPPolicy",
    "RummyPolicy",
    "build_policy",
    "resolve_policy_arch",
]
