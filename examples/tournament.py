import time

from meldmaster.agents import MinDistOppAgent, MinScoreAgent, RandomAgent
from meldmaster.env import RummyEnv


def play_game(env, agents_map):
    final_rewards = {}
    for name in env.agent_iter():
        if env.terminations.get(name, True) or env.truncations.get(name, True):
            env.step(None)
            continue
        obs = env.observe(name)
        action = agents_map[name].act(obs)
        env.step(action)
        if env._game_over and not final_rewards:
            final_rewards = dict(env.rewards)
    return final_rewards


def run_matchup(make_a, make_b, num_games=100):
    wins_a = wins_b = draws = 0
    declarations = 0

    for seed in range(num_games):
        env = RummyEnv(seed=seed)
        agents_map = {"player_0": make_a(), "player_1": make_b()}
        rewards = play_game(env, agents_map)

        r0 = rewards.get("player_0", 0.0)
        r1 = rewards.get("player_1", 0.0)
        if r0 > r1:
            wins_a += 1
            declarations += 1
        elif r1 > r0:
            wins_b += 1
            declarations += 1
        else:
            draws += 1

    return wins_a, wins_b, draws, declarations


def main():
    agents = {
        "Random": lambda: RandomAgent(seed=None),
        "MinScore": MinScoreAgent,
        "MinDistOpp": MinDistOppAgent,
    }
    names = list(agents.keys())
    num_games = 100

    print(f"Round-robin tournament: {num_games} games per matchup")
    print("=" * 60)

    results = {}
    total_start = time.time()

    for i, name_a in enumerate(names):
        for j, name_b in enumerate(names):
            if i >= j:
                continue
            t0 = time.time()
            wa, wb, d, decl = run_matchup(
                agents[name_a], agents[name_b], num_games=num_games,
            )
            elapsed = time.time() - t0
            results[(name_a, name_b)] = (wa, wb, d, decl)
            print(
                f"  {name_a:12s} vs {name_b:12s}: "
                f"{wa:3d}-{wb:3d}-{d:3d}  "
                f"(decl: {decl:3d})  "
                f"[{elapsed:.1f}s]"
            )

    total_elapsed = time.time() - total_start
    print("=" * 60)
    print(f"Total time: {total_elapsed:.1f}s")

    print("\nWin rates (row as player_0 vs column as player_1):")
    header = f"{'':>12s}" + "".join(f"{n:>12s}" for n in names)
    print(header)
    for name_a in names:
        row = f"{name_a:>12s}"
        for name_b in names:
            if name_a == name_b:
                row += f"{'---':>12s}"
            elif (name_a, name_b) in results:
                wa, wb, d, _ = results[(name_a, name_b)]
                total = wa + wb + d
                wr = wa / total if total > 0 else 0
                row += f"{wr:>11.0%} "
            elif (name_b, name_a) in results:
                wa, wb, d, _ = results[(name_b, name_a)]
                total = wa + wb + d
                wr = wb / total if total > 0 else 0
                row += f"{wr:>11.0%} "
            else:
                row += f"{'?':>12s}"
        print(row)


if __name__ == "__main__":
    main()
