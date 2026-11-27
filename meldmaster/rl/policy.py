from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from meldmaster.env import NUM_ACTIONS, NUM_CHANNELS, NUM_CARDS, OBS_DIM, ORACLE_DIM, SCALAR_DIM

PolicyArch = Literal["conv", "mlp", "oracle"]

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

    def forward(self, obs: torch.Tensor, oracle: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def actor_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self._encode(obs))

    def critic_forward(self, obs: torch.Tensor, oracle: torch.Tensor | None = None) -> torch.Tensor:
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

    def forward(self, obs: torch.Tensor, oracle: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._encode(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def actor_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self._encode(obs))

    def critic_forward(self, obs: torch.Tensor, oracle: torch.Tensor | None = None) -> torch.Tensor:
        return self.value_head(self._encode(obs)).squeeze(-1)


class _ConvEncoder(nn.Module):
    """Dual-branch (sequence / set) card encoder + MLP trunk, as in RummyConvPolicy."""

    def __init__(self, in_channels: int, extra_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.seq_branch = nn.Sequential(
            nn.Conv2d(in_channels, _SEQ_FILTERS, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(), _SuitMaxPool(), nn.Flatten(),
        )
        self.set_branch = nn.Sequential(
            nn.Conv2d(in_channels, _SET_FILTERS, kernel_size=(4, 1)), nn.ReLU(), nn.Flatten(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(_BRANCH_OUT + extra_dim, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2), nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
        )

    def forward(self, cards: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([self.seq_branch(cards), self.set_branch(cards), extra], dim=-1))


class RummyOraclePolicy(_RummyBasePolicy):
    """Perfect-training / imperfect-execution actor-critic (PerfectDou-style).

    Actor: sees only the player's observation; extra belief head predicts the
    opponent's hand (supervised, used as an auxiliary loss and for search).
    Critic: separate network that also sees the oracle vector (opponent hand + closed
    deck). It is only used during training and inside determinized search, where the
    hidden state is sampled, so execution never needs real hidden information.
    """

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.policy_arch: PolicyArch = "oracle"
        self.has_belief = True
        n_oracle_ch = ORACLE_DIM // NUM_CARDS
        self.actor_enc = _ConvEncoder(NUM_CHANNELS, SCALAR_DIM, hidden_dim)
        self.critic_enc = _ConvEncoder(NUM_CHANNELS + n_oracle_ch, SCALAR_DIM, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, NUM_ACTIONS)
        self.belief_head = nn.Linear(hidden_dim, NUM_CARDS)
        self.value_head = nn.Linear(hidden_dim, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.belief_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    @staticmethod
    def _split(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        return obs[:, : NUM_CHANNELS * NUM_CARDS].view(B, NUM_CHANNELS, 4, 13), obs[:, NUM_CHANNELS * NUM_CARDS:]

    def _actor_h(self, obs: torch.Tensor) -> torch.Tensor:
        cards, scalars = self._split(obs)
        return self.actor_enc(cards, scalars)

    def critic_forward(self, obs: torch.Tensor, oracle: torch.Tensor | None = None) -> torch.Tensor:
        if oracle is None:
            raise ValueError("RummyOraclePolicy critic needs the oracle vector")
        cards, scalars = self._split(obs)
        ocards = oracle.view(obs.shape[0], -1, 4, 13).to(cards.dtype)
        h = self.critic_enc(torch.cat([cards, ocards], dim=1), scalars)
        return self.value_head(h).squeeze(-1)

    def actor_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self._actor_h(obs))

    def belief_forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.belief_head(self._actor_h(obs))

    def forward_all(self, obs: torch.Tensor, oracle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._actor_h(obs)
        return self.policy_head(h), self.critic_forward(obs, oracle), self.belief_head(h)

    def forward(self, obs: torch.Tensor, oracle: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor_forward(obs), self.critic_forward(obs, oracle)


def resolve_policy_arch(policy_arch: str | None) -> PolicyArch:
    arch = "conv" if policy_arch is None else policy_arch.lower()
    if arch == "conv":
        return "conv"
    if arch in ("mlp", "oracle"):
        return arch
    raise ValueError(f"Unsupported policy architecture '{policy_arch}'. Expected one of: conv, mlp, oracle.")


def build_policy(policy_arch: str = "conv", hidden_dim: int = 256) -> nn.Module:
    arch = resolve_policy_arch(policy_arch)
    if arch == "conv":
        return RummyConvPolicy(hidden_dim=hidden_dim)
    if arch == "oracle":
        return RummyOraclePolicy(hidden_dim=hidden_dim)
    return RummyMLPPolicy(hidden_dim=hidden_dim)


RummyPolicy = RummyConvPolicy

__all__ = [
    "PolicyArch",
    "RummyConvPolicy",
    "RummyMLPPolicy",
    "RummyOraclePolicy",
    "RummyPolicy",
    "build_policy",
    "resolve_policy_arch",
]
