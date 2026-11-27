import numpy as np
import torch

from meldmaster.agents import RandomAgent
from meldmaster.env import NUM_CARDS, RummyEnv
from meldmaster.rl.policy import build_policy
from meldmaster.search import BeliefSearchAgent, build_env, sample_hidden


def _midgame(seed: int, plies: int) -> RummyEnv:
    env = RummyEnv(seed=seed)
    agent = RandomAgent(seed=seed)
    for _ in range(plies):
        if env._game_over:
            break
        env.step(agent.act(env.observe(env.agent_selection)))
    return env


def test_oracle_is_true_hidden_state():
    env = _midgame(0, 17)
    me = env.agent_selection
    orc = env.observe(me)["oracle"]
    assert set(np.flatnonzero(orc[:NUM_CARDS])) == set(env._hands[env._opponent(me)])
    assert set(np.flatnonzero(orc[NUM_CARDS:])) == set(env._deck._cards)


def test_rebuilt_env_reproduces_observation_and_sampling_is_consistent():
    for seed in range(20):
        env = _midgame(seed, 2 * seed + 1)
        if env._game_over:
            continue
        me = env.agent_selection
        o = env.observe(me)
        true_opp, true_deck = env._hands[env._opponent(me)], list(env._deck._cards)

        rebuilt = build_env(o["observation"], true_opp, true_deck).observe("player_0")
        # channels 7-9 + meld-count scalars depend on in-hand card ORDER (greedy meld pick
        # in compute_meld_structure); compare only the order-independent part.
        keep = np.r_[0:7 * NUM_CARDS, 10 * NUM_CARDS:10 * NUM_CARDS + 3]
        np.testing.assert_array_equal(rebuilt["observation"][keep], o["observation"][keep])
        np.testing.assert_array_equal(rebuilt["action_mask"], o["action_mask"])
        np.testing.assert_array_equal(rebuilt["oracle"], o["oracle"])

        opp, deck = sample_hidden(o["observation"], np.full(NUM_CARDS, 0.5), np.random.default_rng(seed))
        assert len(opp) == len(true_opp) and len(deck) == len(true_deck)
        # same hidden pool, except which re-picked card is held (unknowable from obs)
        ob = o["observation"]
        ambiguous = set(np.flatnonzero((ob[4 * NUM_CARDS:5 * NUM_CARDS] > 0.5) & (ob[3 * NUM_CARDS:4 * NUM_CARDS] > 0.5)))
        assert (set(opp) | set(deck)) ^ (set(true_opp) | set(true_deck)) <= ambiguous


def test_search_agent_plays_full_legal_game():
    torch.manual_seed(0)
    model = build_policy("oracle", hidden_dim=32)
    logits, value = model(torch.zeros(3, 527), torch.zeros(3, 104))
    assert logits.shape == (3, 55) and value.shape == (3,)
    assert model.belief_forward(torch.zeros(3, 527)).shape == (3, 52)

    search = BeliefSearchAgent(model, n_det=4, top_k=3)
    opp = RandomAgent(seed=1)
    env = RummyEnv(seed=3)
    while not env._game_over:
        a = env.agent_selection
        obs = env.observe(a)
        env.step(search.act(obs) if a == "player_0" else opp.act(obs))  # env raises on illegal


def test_gan_hands_are_legal_and_comparable():
    from meldmaster.hand_gan import GANSampler, HandGenerator, compare_samplers, train_gan
    from meldmaster.search import pool_masks

    obs, hands = [], []
    for seed in range(40):
        env = _midgame(seed, seed % 30 + 1)
        if env._game_over:
            continue
        o = env.observe(env.agent_selection)
        obs.append(o["observation"])
        hands.append(o["oracle"][:NUM_CARDS])
    obs, hands = np.stack(obs), np.stack(hands)

    G = train_gan(obs, hands, steps=3, batch=16, log_every=1000)
    fake = G(torch.from_numpy(obs)).detach().numpy() > 0.5
    held, unknown = pool_masks(obs)
    assert (fake.sum(-1) == 13).all()
    assert not (fake & ~(held | unknown)).any()  # never a card we can see elsewhere

    rng = np.random.default_rng(0)
    for opp, deck in GANSampler(G).sample_many(obs[0], None, rng, 4):
        assert len(opp) == 13 and not set(opp) & set(deck)

    res = compare_samplers(obs, hands, np.zeros_like(hands), G, n_samples=4)
    assert set(res) == {"uniform", "belief", "gan"}
    assert all(0 <= m["hit"] <= 1 and 0 <= m["diversity"] <= 1 for m in res.values())
