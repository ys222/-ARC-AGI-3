"""list_games.py – Print all available ARC-AGI-3 game IDs."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import arc_agi
except ImportError:
    print("❌ arc-agi not installed. Run: make setup")
    sys.exit(1)

arcade = arc_agi.Arcade()
games = arcade.list_games()
print(f"{'ID':<12} {'Title'}")
print("-" * 40)
for g in games:
    print(f"{g['id']:<12} {g.get('title', '')}")
print(f"\nTotal: {len(games)} games")
