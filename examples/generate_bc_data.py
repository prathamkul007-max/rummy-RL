import argparse
import multiprocessing as mp
import os
from pathlib import Path

from tqdm import tqdm

from meldmaster.agents.mindistopp_agent import MinDistOppAgent
from meldmaster.agents.minscore_agent import MinScoreAgent
from meldmaster.recorder import RecordingEnv, record_game
from meldmaster.format import save_games

AGENTS = {"mindistopp": MinDistOppAgent, "minscore": MinScoreAgent}


def _play_one(args):
    seed, agent_name = args
    env = RecordingEnv(seed=seed)
    agents = {"player_0": AGENTS[agent_name](), "player_1": AGENTS[agent_name]()}
    try:
        return record_game(env, agents, seed=seed)
    except Exception as e:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, default=Path("bc_data"))
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--agent", choices=AGENTS, default="mindistopp")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(32, max(1, os.cpu_count() or 1)),
        help="Parallel worker processes",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(exist_ok=True)

    existing = sorted(args.out_dir.glob("batch_*.rummyb"))
    if existing:
        last_idx = max(int(p.stem.split("_")[1]) for p in existing)
        first_batch_idx = last_idx + 1
    else:
        first_batch_idx = 0

    n_batches = (args.games + args.batch_size - 1) // args.batch_size
    total_saved = 0

    for i in range(n_batches):
        batch_idx = first_batch_idx + i
        seed_start = args.seed_start + batch_idx * args.batch_size
        batch_games = min(args.batch_size, args.games - i * args.batch_size)
        out_path = args.out_dir / f"batch_{batch_idx:04d}.rummyb"

        seeds = [(seed_start + j, args.agent) for j in range(batch_games)]
        histories = []

        with tqdm(total=batch_games, desc=f"Batch {i+1}/{n_batches} (idx {batch_idx:04d})", unit="game") as pbar:
            if args.workers == 1:
                for task in seeds:
                    result = _play_one(task)
                    if result is not None:
                        histories.append(result)
                    pbar.update(1)
            else:
                with mp.Pool(processes=args.workers) as pool:
                    for result in pool.imap_unordered(_play_one, seeds, chunksize=8):
                        if result is not None:
                            histories.append(result)
                        pbar.update(1)

        save_games(histories, out_path, format="binary")
        total_saved += len(histories)
        tqdm.write(f"Saved {len(histories)} games → {out_path}")

    print(f"\nDone. Total games saved: {total_saved}  in {args.out_dir}/")


if __name__ == "__main__":
    main()
