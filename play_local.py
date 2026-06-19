"""
play_local.py – Run your agent against ARC-AGI-3 games locally.

Usage:
    python scripts/play_local.py                    # all public games
    python scripts/play_local.py --game ls20        # one game
    python scripts/play_local.py --max-steps 50     # limit steps
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.my_agent import MyAgent, MAX_STEPS

try:
    import arc_agi
    from arcengine import GameAction
except ImportError:
    print("❌ arc-agi not installed. Run: make setup")
    sys.exit(1)


def play_game(arcade, game_id: str, max_steps: int):
    env = arcade.make(game_id, render_mode="terminal")
    agent = MyAgent()

    frames = []
    latest_frame = env.reset()
    frames.append(latest_frame)

    print(f"\n{'='*50}")
    print(f"  Game: {game_id}  | Max steps: {max_steps}")
    print(f"{'='*50}")

    step = 0
    while not agent.is_done(frames, latest_frame) and step < max_steps:
        action = agent.choose_action(frames, latest_frame)
        latest_frame = env.step(action)
        frames.append(latest_frame)
        step += 1

    scorecard = arcade.get_scorecard()
    print(f"\n✅ Game {game_id} done in {step} steps")
    print(f"   Scorecard: {scorecard}")
    return scorecard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default=None, help="Game ID (e.g. ls20). Default: all games.")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    arcade = arc_agi.Arcade()

    if args.game:
        games = [args.game]
    else:
        available = arcade.list_games()
        games = [g["id"] for g in available]
        print(f"Found {len(games)} games: {games}")

    for gid in games:
        try:
            play_game(arcade, gid, args.max_steps)
        except Exception as e:
            print(f"⚠️  Error on {gid}: {e}")

    print("\n🏁 All games complete.")


if __name__ == "__main__":
    main()
