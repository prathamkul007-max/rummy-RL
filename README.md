# IRumAI

Reinforcement learning agent for two-player Indian Rummy.

**IRumAI** (Indian Rummy AI) is the first RL agent for 13-card Indian Rummy. It uses PPO with a dual-branch convolutional policy, meld-aware observation encoding, and deadwood-driven reward shaping to learn competitive play without any explicit search at inference time.

## Key results

| Opponent | IRumAI win rate |
|---|---|
| RandomAgent | 99.8% |
| MinScoreAgent | 66.9% |
| MinScoreOppAgent | 68.5% |
| MinDistAgent | 57.2% |
| MinDistScoreAgent | 55.7% |
| MinDistOppAgent | 53.9% |

Inference latency: **0.33 ms** per action on a single ARM Neoverse-V2 core (over 7,000× faster than search-based heuristics).

## Installation

```bash
git clone https://github.com/vdesmond/irumai.git
cd irumai
uv sync
```

For training (requires CUDA):

```bash
uv sync --group train
```

## Quick start

```python
from meldmaster.env import RummyEnv
from meldmaster.agents import RandomAgent, MinScoreOppAgent

env = RummyEnv(seed=42)
env.reset()

agents = {"player_0": MinScoreOppAgent(), "player_1": RandomAgent(seed=0)}

while not all(env.terminations.values()):
    agent = env.agent_selection
    obs = env.observe(agent)
    action = agents[agent].act(obs)
    env.step(action)

print(env.rewards)
```

## Training

```bash
# PPO training with BC warm-start and PFSP curriculum
PYTHONPATH=. uv run --group train python examples/train.py --n-envs 128 --updates 10000

# Resume from checkpoint
PYTHONPATH=. uv run --group train python examples/train.py --resume checkpoints/rummy_final.pt
```

## Evaluation

```bash
# Heuristic baseline tournament
PYTHONPATH=. uv run python examples/tournament.py

# Evaluate checkpoints against all baselines
PYTHONPATH=. uv run python examples/evaluate_baselines.py --games 1000 --csv evals/results.csv
```

## Project structure

```
meldmaster/
├── _numba_core.py      # JIT-compiled meld and deadwood algorithms
├── types.py            # Card, Suit, Rank, indexing
├── deck.py             # Deck creation and dealing
├── melds.py            # Meld validation and declaration checks
├── minscore.py         # Minimum deadwood (MinScore) computation
├── mindist.py          # Minimum edit distance (MinDist) computation
├── env.py              # PettingZoo AEC environment
├── hand_features.py    # Meld-aware observation channels
├── format.py           # Game recording format (.rummy / .rummyb)
├── recorder.py         # Automatic game recording wrapper
├── replay.py           # Game replay and verification
├── imitation.py        # Behaviour cloning data extraction
├── agents/             # Heuristic baseline agents
│   ├── random_agent.py
│   ├── minscore_agent.py
│   ├── minscoreopp_agent.py
│   ├── mindist_agent.py
│   ├── mindistscore_agent.py
│   ├── mindistopp_agent.py
│   └── obs_utils.py
└── rl/                 # RL policy and training
    ├── policy.py       # Dual-branch conv + MLP architectures
    ├── ppo.py           # PPO training loop with PFSP curriculum
    └── vec_env.py       # Vectorised environment for parallel rollout

examples/
├── train.py                # PPO training entrypoint
├── train_mlp_baseline.py  # MLP ablation entrypoint
├── train_bc.py             # Behaviour cloning from expert data
├── generate_bc_data.py    # Generate BC data from heuristic self-play
├── evaluate_baselines.py  # 6×6 heuristic tournament
├── evaluate_checkpoints.py# Checkpoint evaluation vs all baselines
├── opponent_probe.py       # Linear probe for opponent modelling
├── record_and_replay_games.py
└── tournament.py            # Quick round-robin
```

## Citation

```bibtex
@inproceedings{mohan2026irumai,
  title     = {{IRumAI}: Reinforcement Learning for {I}ndian Rummy},
  author    = {Mohan, Vignesh},
  booktitle = {IEEE Conference on Games},
  year      = {2026}
}
```