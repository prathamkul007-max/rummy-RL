# IRumAI

Reinforcement learning agent for two-player Indian Rummy.

**IRumAI** (Indian Rummy AI) is the first RL agent for 13-card Indian Rummy. It uses PPO with a dual-branch convolutional policy, meld-aware observation encoding, and deadwood-driven reward shaping to learn competitive play without any explicit search at inference time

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
# PPO training with BC warm-start
PYTHONPATH=. uv run --group train python examples/train.py --n-envs 128 --updates 10000

# resume from checkpoint
PYTHONPATH=. uv run --group train python examples/train.py --resume checkpoints/rummy_final.pt
```

## Oracle critic + belief head + search (`--policy-arch oracle`)

- **Oracle critic** (PerfectDou-style): the value net also sees the opponent hand and the closed deck during training; the actor never does.
- **Belief head**: the actor predicts the opponent's hand (BCE aux loss, `--belief-coef`).
- **Search at play time**: candidates (top-k by prior) x belief-sampled hidden states, opponent reply by policy, leaf scored by the oracle critic (`meldmaster/search.py`).
- **Hand GAN** (optional A/B): conditional GAN that samples opponent hands instead of the belief head (`meldmaster/hand_gan.py`).

```bash
PYTHONPATH=. uv run --group train python examples/train.py --policy-arch oracle --n-envs 128 --updates 10000 --run-name oracle
PYTHONPATH=. uv run --group train python examples/train_hand_gan.py --checkpoint checkpoints/oracle_final.pt   # prints belief vs GAN hit/diversity
cd examples && PYTHONPATH=.. uv run --group train python evaluate_checkpoints.py --checkpoints ../checkpoints/oracle_final.pt --search            # belief sampler
cd examples && PYTHONPATH=.. uv run --group train python evaluate_checkpoints.py --checkpoints ../checkpoints/oracle_final.pt --search --gan ../checkpoints/hand_gan.pt
PYTHONPATH=. uv run --group dev --group train pytest tests -q
```

## Evaluation

```bash
# heuristic baseline tournament
PYTHONPATH=. uv run python examples/tournament.py

# evaluate checkpoints against all baselines
PYTHONPATH=. uv run python examples/evaluate_baselines.py --games 1000 --csv evals/results.csv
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