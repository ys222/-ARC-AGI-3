# ARC-AGI-3 Kaggle Starter - Makefile
# Usage:
#   make setup          - one-time install
#   make play-local     - test agent on all public games
#   make play-local GAME=ls20 - test on one game
#   make verify-local   - quick 30-second smoke test
#   make submit         - push to Kaggle
#   make status         - check Kaggle run status

PYTHON := python3.12
VENV   := .venv
PIP    := $(VENV)/bin/pip
PY     := $(VENV)/bin/python

.PHONY: setup play-local verify-local submit status clean list-games

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install arc-agi kaggle
	@echo "✅ Setup complete. Edit agent/my_agent.py, then run: make play-local"

play-local:
ifdef GAME
	$(PY) scripts/play_local.py --game $(GAME)
else
	$(PY) scripts/play_local.py
endif

verify-local:
	$(PY) scripts/play_local.py --game ls20 --max-steps 30
	$(PY) scripts/play_local.py --game ft09 --max-steps 30

list-games:
	$(PY) scripts/list_games.py

submit:
	$(PY) scripts/build_notebook.py
	$(PY) scripts/kaggle_submit.py

status:
	$(PY) scripts/kaggle_status.py

clean:
	rm -rf $(VENV) environment_files/ notebooks/submission.ipynb __pycache__
