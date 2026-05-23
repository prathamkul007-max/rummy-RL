from pathlib import Path

from meldmaster.agents.minscore_agent import MinScoreAgent
from meldmaster.agents.random_agent import RandomAgent
from meldmaster.format import load_games, save_games
from meldmaster.recorder import RecordingEnv, record_game, record_multiple_games
from meldmaster.replay import replay_from_file, verify_game


def example_1_record_single_game():
    print("=" * 60)
    print("Example 1: Recording a single game")
    print("=" * 60)

    env = RecordingEnv(seed=42)
    agents = {
        "player_0": MinScoreAgent(),
        "player_1": RandomAgent(seed=1),
    }

    step = 0
    while not all(env.terminations.values()) and step < 500:
        agent = env.agent_selection
        obs = env.observe(agent)
        action = agents[agent].act(obs)
        env.step(action)
        step += 1

    history = env.get_history(
        p0_name="MinScoreAgent",
        p1_name="RandomAgent",
        event="Example Game 1",
        date="2026.02.12",
    )

    print(f"Game recorded: {history.num_turns()} turns, {history.num_actions()} actions")
    print(f"Winner: P{0 if history.result == 1.0 else 1 if history.result == -1.0 else 'Draw'}")
    print()

    return history


def example_2_save_and_load():
    print("=" * 60)
    print("Example 2: Saving and loading games")
    print("=" * 60)

    history = example_1_record_single_game()

    output_dir = Path("game_data")
    output_dir.mkdir(exist_ok=True)

    binary_path = output_dir / "game.rummyb"
    save_games([history], binary_path, format="binary")
    print(f"Saved binary: {binary_path} ({binary_path.stat().st_size} bytes)")

    text_path = output_dir / "game.rummy"
    save_games([history], text_path, format="text")
    print(f"Saved text: {text_path} ({text_path.stat().st_size} bytes)")

    both_path = output_dir / "game_both"
    save_games([history], both_path, format="both")
    print(f"Saved both formats with base name: {both_path}")

    loaded_binary = load_games(binary_path)
    loaded_text = load_games(text_path)

    print(f"\nLoaded {len(loaded_binary)} game(s) from binary")
    print(f"Loaded {len(loaded_text)} game(s) from text")
    print(f"Seeds match: {loaded_binary[0].seed == loaded_text[0].seed == history.seed}")
    print()


def example_3_replay_game():
    print("=" * 60)
    print("Example 3: Replaying a game")
    print("=" * 60)

    env = RecordingEnv(seed=999)
    agents = {
        "player_0": MinScoreAgent(),
        "player_1": RandomAgent(seed=99),
    }

    history = record_game(
        env,
        agents,
        seed=999,
        p0_name="MinScore",
        p1_name="Random",
        event="Replay Example",
    )

    output_dir = Path("game_data")
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "replay_example.rummyb"
    save_games([history], path)

    print(f"Game saved: {path}")

    is_valid, msg = verify_game(history)
    print(f"Game valid: {is_valid} - {msg}")

    print("\nReplaying game:")
    print("-" * 60)
    replay_env = replay_from_file(path, game_idx=0, verbose=True)

    print("-" * 60)
    print(f"Replay complete. Game ended with terminations: {replay_env.terminations}")
    print()


def example_4_batch_recording():
    print("=" * 60)
    print("Example 4: Batch recording multiple games")
    print("=" * 60)

    def make_agents():
        return {
            "player_0": MinScoreAgent(),
            "player_1": RandomAgent(),
        }

    histories = record_multiple_games(
        num_games=10,
        agent_factory=make_agents,
        seed_start=1000,
        event="Training Batch #{i}",
        verbose=True,
    )

    print(f"\nRecorded {len(histories)} games")

    output_dir = Path("game_data")
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "training_batch.rummyb"

    save_games(histories, path, format="binary")
    print(f"Saved to: {path} ({path.stat().st_size} bytes)")

    p0_wins = sum(1 for h in histories if h.result == 1.0)
    p1_wins = sum(1 for h in histories if h.result == -1.0)
    draws = sum(1 for h in histories if h.result == 0.0)

    print(f"\nStatistics:")
    print(f"  P0 wins: {p0_wins} ({p0_wins/len(histories)*100:.1f}%)")
    print(f"  P1 wins: {p1_wins} ({p1_wins/len(histories)*100:.1f}%)")
    print(f"  Draws: {draws} ({draws/len(histories)*100:.1f}%)")

    avg_turns = sum(h.num_turns() for h in histories) / len(histories)
    print(f"  Avg turns per game: {avg_turns:.1f}")
    print()

    loaded_games = load_games(path)
    print(f"Loaded {len(loaded_games)} games from file")

    single_game = load_games(path, game_idx=5)
    print(f"Loaded game #5: seed={single_game[0].seed}, result={single_game[0].result}")
    print()


def example_5_text_format_inspection():
    print("=" * 60)
    print("Example 5: Human-readable text format")
    print("=" * 60)

    env = RecordingEnv(seed=12345)
    agents = {
        "player_0": MinScoreAgent(),
        "player_1": MinScoreAgent(),
    }

    history = record_game(env, agents, seed=12345)

    output_dir = Path("game_data")
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "readable_game.rummy"

    save_games([history], path, format="text")

    print(f"Saved to: {path}\n")
    print("File contents:")
    print("-" * 60)
    print(path.read_text())
    print("-" * 60)
    print()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Rummy Game Recording and Replay Examples")
    print("=" * 60 + "\n")

    example_1_record_single_game()
    example_2_save_and_load()
    example_3_replay_game()
    example_4_batch_recording()
    example_5_text_format_inspection()

    print("=" * 60)
    print("All examples complete!")
    print("Check the 'game_data/' directory for saved game files.")
    print("=" * 60)
