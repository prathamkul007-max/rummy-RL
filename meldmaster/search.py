"""Decision-time search over belief-sampled determinizations.

For each legal candidate (top-k by policy prior) and each of `n_det` sampled hidden
states (opponent hand drawn from the belief head, closed deck shuffled from the
remaining unseen cards), the game is rebuilt, the candidate is played, the opponent
replies with the greedy policy until it is our turn again, and the leaf is scored by
the oracle critic, which may look at the sampled hidden state. The same determinizations
are shared across candidates (common random numbers) to cut variance.

Q(a) = r(a) + gamma * V_oracle(s')   (r = deadwood shaping, matches critic training)
"""
from __future__ import annotations

import numpy as np
import torch

from meldmaster.env import (
    ACTION_DECLARE,
    HAND_SIZE,
    MAX_TURNS,
    NUM_CHANNELS,
    RummyEnv,
)
from meldmaster.hand_features import compute_meld_structure
from meldmaster.types import NUM_CARDS, NUM_RANKS

_S = NUM_CHANNELS * NUM_CARDS
_MAX_DECK = NUM_CARDS - 2 * HAND_SIZE - 2
ME, OPP = "player_0", "player_1"


def _ch(obs: np.ndarray, c: int) -> list[int]:
    return np.flatnonzero(obs[c * NUM_CARDS:(c + 1) * NUM_CARDS] > 0.5).tolist()


def pool_masks(obs):
    """(held, unknown) 52-card masks for numpy arrays or torch tensors, batched or not.

    held: cards the opponent picked from the open pile and still holds (known).
    unknown: never-seen cards; the opponent's other cards and the deck come from here.
    """
    def c(i):
        return obs[..., i * NUM_CARDS:(i + 1) * NUM_CARDS] > 0.5
    held = c(4) & ~c(3) & ~c(0) & ~c(1)
    return held, ~c(6) & ~held


def _deck_n(obs: np.ndarray) -> int:
    return int(round(obs[_S] * _MAX_DECK))


def resolved_held(obs: np.ndarray) -> np.ndarray:
    """pool_masks' held, plus re-picked cards (in both opp picks and opp discards).

    The obs sets can't show a re-pick, but card counting can: the unknown pool must
    hold exactly the deck plus the opponent's non-held cards, so any shortfall is the
    number of ambiguous cards the opponent still holds.
    """
    held, unknown = pool_masks(obs)
    short = HAND_SIZE - int(held.sum()) + _deck_n(obs) - int(unknown.sum())
    if short > 0:
        c = lambda i: obs[i * NUM_CARDS:(i + 1) * NUM_CARDS] > 0.5
        amb = np.flatnonzero(c(4) & c(3) & ~c(0) & ~c(1))
        held = held.copy()
        held[amb[:short]] = True
    return held


def complete_hidden(
    obs: np.ndarray, picked_unknown: list[int], rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Opponent hand = known held cards + `picked_unknown`; deck = shuffled remaining unknowns."""
    rest = np.setdiff1d(np.flatnonzero(pool_masks(obs)[1]), picked_unknown)
    rng.shuffle(rest)
    return np.flatnonzero(resolved_held(obs)).tolist() + list(picked_unknown), rest[:_deck_n(obs)].tolist()


def n_unknown_in_hand(obs: np.ndarray) -> int:
    held, unknown = resolved_held(obs), pool_masks(obs)[1]
    return min(max(HAND_SIZE - int(held.sum()), 0), int(unknown.sum()))


def sample_hidden(
    obs: np.ndarray, belief: np.ndarray, rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """Sample (opponent_hand, closed_deck) from the belief head's per-card marginals."""
    unknown = np.flatnonzero(pool_masks(obs)[1])
    # Gumbel top-k == weighted sampling without replacement from the belief.
    g = np.log(belief[unknown] + 1e-6) + rng.gumbel(size=len(unknown))
    picked = unknown[np.argsort(-g)[: n_unknown_in_hand(obs)]].tolist()
    return complete_hidden(obs, picked, rng)


class BeliefSampler:
    """Default hand sampler: independent marginals from the policy's belief head."""

    def sample_many(self, obs, belief, rng, n):
        return [sample_hidden(obs, belief, rng) for _ in range(n)]


def build_env(obs: np.ndarray, opp_hand: list[int], deck: list[int]) -> RummyEnv:
    """Rebuild the game from `obs` (we are player_0, to move) plus a sampled hidden state.

    ponytail: the open pile is rebuilt as just its top card and our own picks are
    unknown to the obs; both only affect plies deeper than this search looks.
    """
    env = RummyEnv(reward_shaping=True)  # reset() gives a fresh selector with player_0 to move
    wc = _ch(obs, 5)[0] % NUM_RANKS
    top = _ch(obs, 1)
    env._hands = {ME: _ch(obs, 0), OPP: list(opp_hand)}
    env._deck._cards = list(deck)
    env._wildcard_rank = wc
    env._open_pile = top
    env._my_discards = {ME: set(_ch(obs, 2)), OPP: set(_ch(obs, 3))}
    env._opponent_picks = {ME: set(), OPP: set(_ch(obs, 4))}
    public = set(top) | env._my_discards[ME] | env._my_discards[OPP] | env._opponent_picks[OPP]
    env._cards_seen = {ME: set(_ch(obs, 6)), OPP: public | set(opp_hand)}
    env._phase = {ME: "draw" if obs[_S + 2] < 0.5 else "discard", OPP: "draw"}
    env._turn_number = int(round(obs[_S + 1] * MAX_TURNS))
    env._meld_dw_cache = {
        a: compute_meld_structure(env._hands[a], wc)["meld_deadwood"] for a in env.agents
    }
    return env


class BeliefSearchAgent:
    """Wraps a trained `oracle`-arch policy; act(obs) matches the heuristic agents' API."""

    def __init__(self, model, n_det: int = 16, top_k: int = 4, gamma: float = 0.99, seed: int = 0,
                 hand_sampler=None) -> None:
        if not getattr(model, "has_belief", False):
            raise ValueError("BeliefSearchAgent needs a policy trained with --policy-arch oracle")
        self.model = model.eval()
        self.n_det, self.top_k, self.gamma = n_det, top_k, gamma
        self.rng = np.random.default_rng(seed)
        self.hand_sampler = hand_sampler or BeliefSampler()

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def act(self, observation: dict) -> int:
        obs = observation["observation"].astype(np.float32)
        mask = observation["action_mask"]
        if mask[ACTION_DECLARE]:
            return ACTION_DECLARE  # masked declares are always valid -> immediate win
        legal = np.flatnonzero(mask)
        obs_t = torch.from_numpy(obs).unsqueeze(0)
        logits = self.model.actor_forward(obs_t)[0].numpy()
        if len(legal) == 1:
            return int(legal[0])
        cands = legal[np.argsort(-logits[legal])][: self.top_k]
        belief = torch.sigmoid(self.model.belief_forward(obs_t))[0].numpy()

        # sims: [cand_idx, env, first_reward, q or None]
        sims: list[list] = []
        for opp_hand, deck in self.hand_sampler.sample_many(obs, belief, self.rng, self.n_det):
            for ci, a in enumerate(cands):
                env = build_env(obs, opp_hand, deck)
                if not env._action_mask(ME)[a]:
                    # ponytail: obs sets can't show an opponent re-picking a card, so a sampled
                    # deck can run 1 short near the end; drop that sim rather than guess.
                    continue
                env.step(int(a))
                r = env.rewards[ME]
                sims.append([ci, env, r, r if env._game_over else None])

        for _ in range(4):  # opponent: draw + discard (2 plies), small safety margin
            todo = [s for s in sims if s[3] is None and s[1].agent_selection == OPP]
            if not todo:
                break
            od = [s[1].observe(OPP) for s in todo]
            o = torch.from_numpy(np.stack([d["observation"] for d in od]))
            m = torch.from_numpy(np.stack([d["action_mask"] for d in od]))
            acts = self.model.masked_logits(self.model.actor_forward(o), m).argmax(-1).tolist()
            for s, a in zip(todo, acts):
                s[1].step(a)
                if s[1]._game_over:
                    s[3] = s[2] + self.gamma * s[1].rewards[ME]

        leaf = [s for s in sims if s[3] is None]
        if leaf:
            ld = [s[1].observe(ME) for s in leaf]
            o = torch.from_numpy(np.stack([d["observation"] for d in ld]))
            orc = torch.from_numpy(np.stack([d["oracle"] for d in ld]))
            v = self.model.critic_forward(o, orc).tolist()
            for s, val in zip(leaf, v):
                s[3] = s[2] + self.gamma * val

        q, n = np.zeros(len(cands)), np.zeros(len(cands))
        np.add.at(q, [s[0] for s in sims], [s[3] for s in sims])
        np.add.at(n, [s[0] for s in sims], 1)
        if not n.any():
            return int(cands[0])
        return int(cands[int(np.argmax(np.where(n > 0, q / np.maximum(n, 1), -np.inf)))])
