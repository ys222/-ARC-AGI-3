"""
build_notebook.py – Packages agent/my_agent.py into a Kaggle submission notebook.

The generated notebook (notebooks/submission.ipynb):
1. Installs arc-agi from PyPI
2. Injects your agent code
3. Runs all games and writes submission.parquet

Run: python scripts/build_notebook.py
"""

import json
import os
import sys

AGENT_FILE   = os.path.join(os.path.dirname(__file__), "..", "agent", "my_agent.py")
NOTEBOOK_OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks", "submission.ipynb")
ACCELERATOR  = "t4"   # one of: cpu, t4, p100, rtx6000

os.makedirs(os.path.dirname(NOTEBOOK_OUT), exist_ok=True)

with open(AGENT_FILE) as f:
    agent_code = f.read()

cells = [
    # Cell 1: Install dependencies
    {
        "cell_type": "code",
        "source": [
            "import subprocess, sys\n",
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'arc-agi'])\n",
            "print('arc-agi installed')\n",
        ],
        "metadata": {},
        "outputs": [],
        "execution_count": None,
    },
    # Cell 2: Agent code
    {
        "cell_type": "code",
        "source": [agent_code],
        "metadata": {},
        "outputs": [],
        "execution_count": None,
    },
    # Cell 3: Competition runner
    {
        "cell_type": "code",
        "source": [
            "import arc_agi, os\n",
            "from arcengine import GameAction\n",
            "\n",
            "# Load secrets from Kaggle environment\n",
            "ARC_KEY = os.environ.get('ARC_API_KEY', '')\n",
            "if ARC_KEY:\n",
            "    os.environ['ARC_API_KEY'] = ARC_KEY\n",
            "\n",
            "arcade = arc_agi.Arcade()\n",
            "games = [g['id'] for g in arcade.list_games()]\n",
            "print(f'Running {len(games)} games: {games}')\n",
            "\n",
            "for game_id in games:\n",
            "    try:\n",
            "        env = arcade.make(game_id)\n",
            "        agent = MyAgent()\n",
            "        frames = []\n",
            "        latest_frame = env.reset()\n",
            "        frames.append(latest_frame)\n",
            "        step = 0\n",
            "        while not agent.is_done(frames, latest_frame) and step < 200:\n",
            "            action = agent.choose_action(frames, latest_frame)\n",
            "            latest_frame = env.step(action)\n",
            "            frames.append(latest_frame)\n",
            "            step += 1\n",
            "        print(f'[{game_id}] Done in {step} steps')\n",
            "    except Exception as e:\n",
            "        print(f'[{game_id}] Error: {e}')\n",
            "\n",
            "print('Generating submission...')\n",
            "# The SDK auto-generates submission.parquet once all games run\n",
            "print('Done! Submit submission.parquet from the Output tab.')\n",
        ],
        "metadata": {},
        "outputs": [],
        "execution_count": None,
    },
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
        "accelerator": ACCELERATOR,
        "kaggle": {
            "accelerator": ACCELERATOR,
            "dataSources": [],
            "dockerImageVersionId": 30919,
            "isGpuEnabled": ACCELERATOR != "cpu",
            "isInternetEnabled": False,
            "language": "python",
            "sourceType": "notebook",
        },
    },
    "cells": cells,
}

with open(NOTEBOOK_OUT, "w") as f:
    json.dump(notebook, f, indent=2)

print(f"✅ Notebook written to {NOTEBOOK_OUT}")
print(f"   Accelerator: {ACCELERATOR}")
print("   Next: python scripts/kaggle_submit.py")
