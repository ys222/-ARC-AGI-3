# ARC-AGI-3 Competitive Agent
### Orchestrator–Subagent Architecture with Memory Compression

> Targeting the **ARC Prize 2026 – ARC-AGI-3** Kaggle competition.
> Built for Kaggle free-tier (T4 GPU). Milestone prizes: $25K (1st), $10K (2nd), $2.5K (3rd).

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                     MyAgent (main loop)                  │
│                                                          │
│  Phase 1: Exploration (steps 0–12)                       │
│     └─ HeuristicPolicy: systematic ACTION1–5 sweep       │
│                                                          │
│  Phase 2: Orchestration (every 8 steps via LLM)          │
│     └─ Orchestrator (claude-sonnet-4-6)                  │
│          ├─ Reads delta-compressed frame history          │
│          ├─ Updates WorldModel hypothesis                 │
│          └─ Produces 10-step action plan                  │
│                                                          │
│  Phase 3: Execution                                       │
│     └─ Subagent (claude-sonnet-4-6)                      │
│          ├─ Reads current frame + plan                    │
│          └─ Selects single best action                    │
│                                                          │
│  Fallback: HeuristicPolicy (ε-greedy reward exploitation) │
└──────────────────────────────────────────────────────────┘
```

### Key Design Choices

| Choice | Rationale |
|---|---|
| **Orchestrator–Subagent split** | Keeps context small; proven approach by Symbolica AI (solved all 3 public envs) |
| **Delta-compressed memory** | Removes redundant frames; only state *changes* are sent to LLM |
| **Exploration-first** | Builds action→effect map before engaging expensive LLM calls |
| **Heuristic fallback** | Guarantees non-zero score even without API key |
| **No model weights** | Works on Kaggle free-tier; uses API-based inference |

---

## Quick Start

### Prerequisites
- Python 3.12 (required by `arc-agi`)
- Kaggle account with competition rules accepted
- (Optional but recommended) Anthropic API key

### Setup

```bash
# 1. Clone / download this repository
cd arc_agi3_agent

# 2. One-time install
make setup

# 3. (Optional) Set your API keys as environment variables
export ANTHROPIC_API_KEY="sk-ant-..."    # for LLM-powered reasoning
export ARC_API_KEY="your-arc-key"       # from docs.arcprize.org/api-keys

# 4. Test locally
make verify-local          # 30-second smoke test
make play-local            # run all public games

# 5. Submit to Kaggle
#    First: edit notebooks/kernel-metadata.json → replace REPLACE_WITH_YOUR_USERNAME
make submit
make status                # monitor run
```

### Kaggle Secrets Setup

In Kaggle → your notebook → Add-ons → Secrets:
- `ANTHROPIC_API_KEY` → your Anthropic key
- `ARC_API_KEY` → your ARC API key

The agent reads these automatically via `os.environ`.

---

## File Structure

```
arc_agi3_agent/
├── agent/
│   └── my_agent.py          ★ The only file you need to modify
├── scripts/
│   ├── play_local.py        Run agent locally
│   ├── build_notebook.py    Package for Kaggle
│   ├── kaggle_submit.py     Push to Kaggle
│   ├── kaggle_status.py     Check run status
│   └── list_games.py        List available games
├── notebooks/
│   ├── kernel-metadata.json (edit: add your username)
│   └── submission.ipynb     (auto-generated, don't edit)
├── Makefile
├── requirements.txt
└── README.md
```

---

## Tuning the Agent

All hyperparameters are at the top of `agent/my_agent.py`:

```python
EXPLORE_STEPS     = 12    # steps of random exploration before LLM
MAX_MEMORY_FRAMES = 20    # rolling frame buffer size
MAX_LLM_CALLS     = 60    # per-game LLM call budget
MAX_STEPS         = 200   # hard step ceiling
HEURISTIC_FALLBACK = True # use heuristic if LLM unavailable
```

### Tips to Improve Score

1. **Lower `EXPLORE_STEPS`** if your LLM is fast; higher if API is slow.
2. **Increase `MAX_LLM_CALLS`** if you have budget; reduce for cheaper runs.
3. **Tune `_replan_every`** (default 8): lower = more frequent replanning.
4. **Add domain knowledge** to `ORCHESTRATOR_SYSTEM` for specific games.
5. **Add vision**: send base64-encoded screenshots if available via SDK.

---

## Paper Track Writeup Guide

If submitting to the **ARC Prize 2026 Paper Track** (≤1,500 words):

### Suggested Structure

1. **Title**: "Orchestrator–Subagent Agents for ARC-AGI-3 with Memory Compression"
2. **Accuracy** (criterion 1): Report your leaderboard score + submission ID
3. **Universality** (criterion 2): Explain why orchestrator–subagent generalises
4. **Theory** (criterion 3): Why delta-compression + LLM reasoning works
5. **Novelty** (criterion 4): Compare to prior ARC work (brute-force DSL, fine-tuned transformers)
6. **Completeness** (criterion 5): Include all hyperparameters, ablation results
7. **Progress** (criterion 6): What future teams can build on top of this

### Key Claims to Support

- Exploration before LLM engagement prevents wasted API calls
- World model compression avoids context overflow (critical for long-horizon games)
- The approach is model-agnostic (works with any OpenAI-compatible API)
- Open-source release required for prize eligibility

---

## Compliance Checklist

- [ ] Accepted Kaggle competition rules
- [ ] `notebooks/kernel-metadata.json` updated with your username
- [ ] API keys set as Kaggle Secrets (not hardcoded)
- [ ] Solution open-sourced before milestone deadlines (required for prize)
- [ ] Submission ID noted for paper track cross-reference

---

## References

- [ARC-AGI-3 Docs](https://docs.arcprize.org)
- [ARC-AGI-3 Technical Report](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)
- [Kaggle Competition](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- [ARC Prize 2025 Winning Writeups](https://www.kaggle.com/competitions/arc-prize-2025/discussion)
- Symbolica AI Arcgentica (orchestrator–subagent inspiration): ARC-AGI-3 Technical Report §4
