from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from meldmaster.env import RummyEnv
from meldmaster.rl.policy import build_policy, resolve_policy_arch

from _evaluator import AGENT_MAP, STAT_CSV_FIELDS, _BaseEvaluator, aggregate

CSV_FIELDS = ["checkpoint", "update", "opponent"] + STAT_CSV_FIELDS

_worker_model = None
_worker_search = None


def _init_worker(ckpt_path: str, search_cfg: dict | None = None) -> None:
    global _worker_model, _worker_search
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    hidden_dim = int(cfg.get("hidden_dim", 256))
    policy_arch = resolve_policy_arch(cfg.get("policy_arch"))
    _worker_model = build_policy(policy_arch=policy_arch, hidden_dim=hidden_dim)
    _worker_model.load_state_dict(ckpt["model_state"])
    _worker_model.eval()
    if search_cfg:
        from meldmaster.search import BeliefSearchAgent
        search_cfg = dict(search_cfg)
        gan_path = search_cfg.pop("gan_path", None)
        sampler = None
        if gan_path:
            from meldmaster.hand_gan import load_gan_sampler
            sampler = load_gan_sampler(gan_path)
        _worker_search = BeliefSearchAgent(_worker_model, seed=os.getpid(), hand_sampler=sampler, **search_cfg)


def _play_one_game(args: tuple) -> dict:
    opponent_name, game_idx, seed, max_steps, alternate = args
    model = _worker_model
    opp = AGENT_MAP[opponent_name]()
    env = RummyEnv(seed=seed)
    env.reset()
    opp.reset()

    model_is_p0 = (not alternate) or (game_idx % 2 == 0)
    model_id = "player_0" if model_is_p0 else "player_1"
    opp_id = "player_1" if model_is_p0 else "player_0"

    timing: dict[str, list[int]] = {"player_0": [], "player_1": []}

    steps = 0
    while not all(env.terminations.values()) and steps < max_steps:
        agent = env.agent_selection
        obs_dict = env.observe(agent)

        if agent == model_id:
            obs_t = torch.from_numpy(obs_dict["observation"].astype(np.float32)).unsqueeze(0)
            mask_t = torch.from_numpy(obs_dict["action_mask"].astype(np.int8)).unsqueeze(0)
            t0 = time.perf_counter_ns()
            if _worker_search is not None:
                action = _worker_search.act(obs_dict)
            else:
                with torch.no_grad():
                    logits = model.actor_forward(obs_t)
                    logits = model.masked_logits(logits, mask_t)
                    action = int(logits.argmax(dim=-1).item())
            t1 = time.perf_counter_ns()
        else:
            t0 = time.perf_counter_ns()
            action = opp.act(obs_dict)
            t1 = time.perf_counter_ns()

        timing[agent].append(t1 - t0)
        env.step(action)
        steps += 1

    timeout = not all(env.terminations.values())
    r = env.rewards.get(model_id, 0.0)

    return {
        "won": r > 0,
        "lost": r < 0,
        "draw": r == 0 and not timeout,
        "steps": steps,
        "timeout": timeout,
        "a_is_p0": model_is_p0,
        "a_step_times_ns": timing[model_id],
        "b_step_times_ns": timing[opp_id],
    }


class EvalCheckpoints(_BaseEvaluator):
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def run(self) -> list[dict]:
        args = self.args
        alternate = not args.no_alternate
        search_cfg = (
            {"n_det": args.search_dets, "top_k": args.search_topk, "gan_path": args.gan}
            if args.search else None
        )
        checkpoints = _expand_checkpoint_args(args.checkpoints)
        rows: list[dict] = []

        print(
            "checkpoint,update,opponent,games,win_rate,loss_rate,draw_rate,score_rate,score_ci95,"
            "avg_steps,timeout_rate,first_mover_win_rate,second_mover_win_rate,"
            "agent_act_mean_ms,agent_act_std_ms,opponent_act_mean_ms,opponent_act_std_ms"
        )

        for ckpt_path in checkpoints:
            ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            update = int(ckpt_meta.get("completed_updates", -1))
            del ckpt_meta

            with mp.Pool(
                processes=args.workers,
                initializer=_init_worker,
                initargs=(str(ckpt_path), search_cfg),
            ) as pool:
                for opp_idx, opp_name in enumerate(args.opponents):
                    tasks = [
                        (opp_name, g, args.seed + opp_idx * args.games + g, args.max_steps, alternate)
                        for g in range(args.games)
                    ]
                    desc = f"{ckpt_path.stem} vs {opp_name}"
                    game_results = self._run_matchup(
                        tasks, _play_one_game, pool, args.games, desc, args.workers, chunksize=4
                    )

                    agg = aggregate(game_results, args.games)
                    from _evaluator import score_ci95
                    row = {
                        "checkpoint": str(ckpt_path),
                        "update": update,
                        "opponent": opp_name,
                        "games": int(agg["games"]),
                        "win_rate": round(agg["win_rate"], 4),
                        "loss_rate": round(agg["loss_rate"], 4),
                        "draw_rate": round(agg["draw_rate"], 4),
                        "score_rate": round(agg["score_rate"], 4),
                        "score_ci95": round(score_ci95(agg["wins"], agg["draws"], int(agg["games"])), 6),
                        "avg_steps": round(agg["avg_steps"], 3),
                        "timeout_rate": round(agg["timeout_rate"], 4),
                        "first_mover_win_rate": round(agg["first_mover_win_rate"], 4),
                        "second_mover_win_rate": round(agg["second_mover_win_rate"], 4),
                        "first_mover_games": int(agg["first_mover_games"]),
                        "second_mover_games": int(agg["second_mover_games"]),
                        "agent_act_mean_ms": agg["agent_act_mean_ms"],
                        "agent_act_std_ms": agg["agent_act_std_ms"],
                        "opponent_act_mean_ms": agg["opponent_act_mean_ms"],
                        "opponent_act_std_ms": agg["opponent_act_std_ms"],
                    }
                    rows.append(row)
                    tqdm.write(
                        f"{row['checkpoint']},{row['update']},{row['opponent']},{row['games']},"
                        f"{row['win_rate']:.4f},{row['loss_rate']:.4f},{row['draw_rate']:.4f},"
                        f"{row['score_rate']:.4f},{row['score_ci95']:.4f},{row['avg_steps']:.2f},"
                        f"{row['timeout_rate']:.4f},{row['first_mover_win_rate']:.4f},"
                        f"{row['second_mover_win_rate']:.4f},"
                        f"{row['agent_act_mean_ms']:.4f},{row['agent_act_std_ms']:.4f},"
                        f"{row['opponent_act_mean_ms']:.4f},{row['opponent_act_std_ms']:.4f}"
                    )

        return rows


def _expand_checkpoint_args(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            p = Path(pattern)
            if p.exists():
                paths.append(p)
    uniq = sorted({p.resolve() for p in paths})
    if not uniq:
        raise FileNotFoundError("No checkpoints matched provided paths/patterns")
    return uniq


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate PPO checkpoints vs fixed opponents",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoints", nargs="+", required=True,
                   help="Checkpoint paths or glob patterns")
    p.add_argument(
        "--opponents", nargs="+",
        default=["RandomAgent", "MinScoreAgent", "MinScoreOppAgent",
                 "MinDistAgent", "MinDistScoreAgent", "MinDistOppAgent"],
        choices=list(AGENT_MAP.keys()),
        help="Opponents to evaluate against",
    )
    p.add_argument("--games", type=int, default=1000, help="Games per opponent")
    p.add_argument("--seed", type=int, default=9999, help="Base random seed")
    p.add_argument("--max-steps", type=int, default=500, help="Max steps per game")
    p.add_argument("--csv", type=str, default="", help="Optional CSV output path")
    p.add_argument("--json", type=str, default="", help="Optional JSON output path")
    p.add_argument("--no-alternate", action="store_true", default=False,
                   help="Model always goes first")
    p.add_argument("--search", action="store_true",
                   help="Play with belief-sampled determinized search (oracle-arch checkpoints)")
    p.add_argument("--search-dets", type=int, default=16, help="Sampled hidden states per decision")
    p.add_argument("--search-topk", type=int, default=4, help="Candidate actions searched (by policy prior)")
    p.add_argument("--gan", type=str, default="",
                   help="With --search: sample opponent hands from this hand-GAN instead of the belief head")
    p.add_argument("--workers", type=int, default=min(32, max(1, os.cpu_count() or 1)),
                   help="Parallel worker processes")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ev = EvalCheckpoints(args)
    rows = ev.run()

    if args.csv:
        ev.write_csv(args.csv, rows, CSV_FIELDS)

    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, indent=2))
        print(f"[saved] json: {out_json}")


if __name__ == "__main__":
    main()
