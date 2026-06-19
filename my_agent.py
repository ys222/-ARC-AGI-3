"""
ARC-AGI-3 Competitive Agent
============================
Architecture: Orchestrator–Subagent with Memory Compression
- Orchestrator: Maintains a compressed world model and high-level plan
- Subagent: Executes low-level actions based on orchestrator directives
- Memory: Rolling episodic buffer with delta-compression to stay within context limits

Strategy:
1. Exploration phase: systematic grid traversal to build a world model
2. Hypothesis phase: LLM infers the goal and mechanics from observations
3. Execution phase: LLM plans and executes a goal-directed action sequence
4. Adaptation: re-plans on unexpected state changes

Designed for Kaggle T4/free-tier (no huge model weights needed).
Uses the Anthropic Claude API (claude-sonnet-4-6) via HTTP requests,
which works fine in Kaggle internet-OFF mode when substituted with
any OpenAI-compatible endpoint, OR falls back to a heuristic agent.
"""

from __future__ import annotations

import json
import os
import re
import time
import random
import hashlib
from collections import deque
from typing import Any

# ARC-AGI-3 SDK types
try:
    from arc_agi import Agent
    from arcengine import GameAction
except ImportError:
    # Stub for local development outside the SDK
    class Agent:  # type: ignore
        pass
    class GameAction:  # type: ignore
        ACTION1 = "ACTION1"; ACTION2 = "ACTION2"; ACTION3 = "ACTION3"
        ACTION4 = "ACTION4"; ACTION5 = "ACTION5"; ACTION6 = "ACTION6"
        RESET   = "RESET"
        _all = [ACTION1, ACTION2, ACTION3, ACTION4, ACTION5, ACTION6]
        @classmethod
        def from_name(cls, name):
            return getattr(cls, name)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Set ARC_API_KEY as a Kaggle secret (Secrets → add → name: ARC_API_KEY)
ARC_API_KEY = os.environ.get("ARC_API_KEY", "")

# Set ANTHROPIC_API_KEY as a Kaggle secret for LLM inference
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Number of random exploration steps before engaging LLM
EXPLORE_STEPS = 12

# Max frames kept in rolling episodic memory
MAX_MEMORY_FRAMES = 20

# Max LLM calls per game (to stay within rate limits and time budget)
MAX_LLM_CALLS = 60

# Max steps per game (safety ceiling)
MAX_STEPS = 200

# If True, agent falls back to heuristic when LLM is unavailable
HEURISTIC_FALLBACK = True

# ---------------------------------------------------------------------------
# Utility: frame serialisation & delta compression
# ---------------------------------------------------------------------------

def frame_to_text(frame: Any) -> str:
    """Convert a raw game frame to a compact text representation."""
    if frame is None:
        return "<no frame>"
    # The SDK frame is typically a dict or object with a render/text field
    if hasattr(frame, "text"):
        return frame.text
    if hasattr(frame, "render"):
        r = frame.render
        return r if isinstance(r, str) else json.dumps(r)
    if isinstance(frame, dict):
        return json.dumps(frame, default=str)
    return str(frame)


def compute_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:8]


def delta_compress(frames: list[str]) -> str:
    """
    Reduce a list of frame strings to a compact diff-style summary.
    Identical consecutive frames are collapsed; changed frames are kept.
    """
    if not frames:
        return "<empty>"
    compressed = [frames[0]]
    for prev, curr in zip(frames, frames[1:]):
        if curr != prev:
            compressed.append(curr)
    # If very long, keep first 3 and last 3
    if len(compressed) > 8:
        compressed = compressed[:3] + ["... (skipped) ..."] + compressed[-3:]
    return "\n---\n".join(compressed)


# ---------------------------------------------------------------------------
# LLM client (thin wrapper around Anthropic messages API)
# ---------------------------------------------------------------------------

def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 256) -> str:
    """
    Call Anthropic claude-sonnet-4-6 and return the text response.
    Returns empty string on any error (triggers heuristic fallback).
    """
    if not ANTHROPIC_API_KEY:
        return ""
    try:
        import urllib.request
        payload = json.dumps({
            "model": "claude-sonnet-4-6",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}]
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        return data["content"][0]["text"].strip()
    except Exception as e:
        print(f"[LLM error] {e}")
        return ""


# ---------------------------------------------------------------------------
# World model (maintained by orchestrator)
# ---------------------------------------------------------------------------

class WorldModel:
    """Lightweight structured world model updated after each observation."""

    def __init__(self):
        self.hypothesis: str = "Unknown"          # inferred goal / mechanic
        self.known_actions: dict[str, str] = {}   # action → observed effect
        self.reward_history: list[float] = []
        self.visited_states: set[str] = set()
        self.plan: list[str] = []                 # high-level action sequence
        self.step: int = 0

    def update(self, action: str, prev_frame: str, curr_frame: str, reward: float):
        self.step += 1
        self.reward_history.append(reward)
        state_hash = compute_hash(curr_frame)
        self.visited_states.add(state_hash)
        if action and prev_frame != curr_frame:
            effect = f"state changed (hash {state_hash})"
            self.known_actions[action] = effect

    def summary(self) -> str:
        recent_rewards = self.reward_history[-10:]
        total = sum(self.reward_history)
        trend = "improving" if len(recent_rewards) > 1 and recent_rewards[-1] > recent_rewards[0] else "flat/declining"
        return (
            f"Step: {self.step}\n"
            f"Hypothesis: {self.hypothesis}\n"
            f"Reward trend: {trend} | Total: {total:.2f}\n"
            f"Known effects: {json.dumps(self.known_actions, indent=2)}\n"
            f"Remaining plan: {self.plan[:5]}"
        )


# ---------------------------------------------------------------------------
# Orchestrator: high-level planning
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM = """You are an expert AI game-playing orchestrator.
You observe game states and build a compact world model.
Your job: infer the game's goal and mechanics, then produce a prioritised plan.

Rules:
- Games use no natural language; only visual/symbolic state.
- Valid actions: ACTION1 ACTION2 ACTION3 ACTION4 ACTION5 ACTION6 RESET
- ACTION7 = undo (use sparingly).
- You must output ONLY valid JSON in this exact schema:
{
  "hypothesis": "<one sentence description of goal/mechanic>",
  "plan": ["ACTION1", "ACTION2", ...]   // up to 10 steps
}
No extra text. No markdown. Pure JSON only.
"""

def orchestrate(world_model: WorldModel, compressed_history: str) -> dict:
    """Ask the LLM to update the world model hypothesis and produce a plan."""
    user_prompt = (
        f"Current world model:\n{world_model.summary()}\n\n"
        f"Recent game history (compressed):\n{compressed_history}\n\n"
        "Update the hypothesis and return a new action plan."
    )
    raw = call_llm(ORCHESTRATOR_SYSTEM, user_prompt, max_tokens=400)
    if not raw:
        return {}
    # Strip any accidental markdown fences
    raw = re.sub(r"```[a-z]*", "", raw).strip().strip("`")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try extracting JSON fragment
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {}


# ---------------------------------------------------------------------------
# Subagent: low-level action selection
# ---------------------------------------------------------------------------

SUBAGENT_SYSTEM = """You are a precise game-playing subagent.
Given the current game state and the orchestrator's directive, choose the single best next action.
Output EXACTLY one token: one of ACTION1 ACTION2 ACTION3 ACTION4 ACTION5 ACTION6 RESET
No explanation. No punctuation. Just the action name.
"""

def subagent_choose(directive: str, current_frame: str, plan: list[str]) -> str:
    """Ask LLM to pick the next immediate action."""
    plan_str = " → ".join(plan[:5]) if plan else "No plan yet"
    user_prompt = (
        f"Directive: {directive}\n"
        f"Plan: {plan_str}\n\n"
        f"Current game state:\n{current_frame}\n\n"
        "Choose your action:"
    )
    raw = call_llm(SUBAGENT_SYSTEM, user_prompt, max_tokens=16)
    if not raw:
        return ""
    m = re.search(r"(RESET|ACTION[1-6])", raw)
    return m.group(0) if m else ""


# ---------------------------------------------------------------------------
# Heuristic fallback (no LLM required)
# ---------------------------------------------------------------------------

class HeuristicPolicy:
    """
    Rule-based exploration policy.
    Phase 1: Systematic action sweep (ACTION1-4 = directional in most games).
    Phase 2: Count rewards per action; exploit the best-rewarding action.
    Phase 3: If stuck (no reward for N steps), try random action.
    """

    def __init__(self):
        self.action_rewards: dict[str, float] = {
            "ACTION1": 0.0, "ACTION2": 0.0,
            "ACTION3": 0.0, "ACTION4": 0.0,
            "ACTION5": 0.0,
        }
        self.last_reward: float = 0.0
        self.last_action: str = "ACTION1"
        self.stuck_count: int = 0
        self._explore_idx: int = 0
        self._explore_actions = ["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5"] * 3

    def choose(self, step: int, reward: float) -> str:
        self.action_rewards[self.last_action] = (
            self.action_rewards.get(self.last_action, 0) + reward
        )
        if reward == 0:
            self.stuck_count += 1
        else:
            self.stuck_count = 0

        # Systematic exploration for first N steps
        if step < len(self._explore_actions):
            action = self._explore_actions[step % len(self._explore_actions)]
            self.last_action = action
            return action

        # Stuck: try random
        if self.stuck_count > 10:
            self.stuck_count = 0
            action = random.choice(["ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5"])
            self.last_action = action
            return action

        # Exploit best-rewarding action with ε-greedy
        best = max(self.action_rewards, key=self.action_rewards.get)
        if random.random() < 0.15:
            action = random.choice(list(self.action_rewards.keys()))
        else:
            action = best
        self.last_action = action
        return action


# ---------------------------------------------------------------------------
# Main agent class
# ---------------------------------------------------------------------------

class MyAgent(Agent):
    """
    ARC-AGI-3 Orchestrator–Subagent Agent.

    is_done()      → signals when to stop this game run.
    choose_action() → returns the next GameAction.
    """

    def __init__(self):
        self.world_model = WorldModel()
        self.heuristic = HeuristicPolicy()
        self.frame_buffer: deque[str] = deque(maxlen=MAX_MEMORY_FRAMES)
        self.action_buffer: deque[str] = deque(maxlen=MAX_MEMORY_FRAMES)
        self.llm_calls: int = 0
        self.step: int = 0
        self.last_frame_text: str = ""
        self.last_reward: float = 0.0
        self._plan_queue: deque[str] = deque()
        self._replan_every: int = 8   # re-call orchestrator every N steps
        self._done: bool = False

    # ------------------------------------------------------------------
    # Agent interface
    # ------------------------------------------------------------------

    def is_done(self, frames, latest_frame) -> bool:
        """Stop when step limit or max LLM calls reached."""
        return self._done or self.step >= MAX_STEPS

    def choose_action(self, frames, latest_frame) -> GameAction:
        curr_frame_text = frame_to_text(latest_frame)
        reward = self._estimate_reward(latest_frame)

        # Update world model
        self.world_model.update(
            action=self.action_buffer[-1] if self.action_buffer else "",
            prev_frame=self.last_frame_text,
            curr_frame=curr_frame_text,
            reward=reward,
        )

        self.frame_buffer.append(curr_frame_text)
        self.last_frame_text = curr_frame_text
        self.last_reward = reward

        # ----- Decide action -----
        action_name = self._decide(curr_frame_text)

        self.action_buffer.append(action_name)
        self.step += 1

        # Mark done if ceiling hit
        if self.step >= MAX_STEPS or self.llm_calls >= MAX_LLM_CALLS:
            self._done = True

        return GameAction.from_name(action_name)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _decide(self, curr_frame_text: str) -> str:
        """Main decision logic: exploration → orchestration → execution."""

        # Phase 1: Pure exploration (no LLM)
        if self.step < EXPLORE_STEPS:
            return self.heuristic.choose(self.step, self.last_reward)

        # Phase 2: Periodically call orchestrator to update world model & plan
        if (
            self.step % self._replan_every == 0
            and self.llm_calls < MAX_LLM_CALLS
            and ANTHROPIC_API_KEY
        ):
            self._replan()

        # Phase 3: Execute plan from queue (LLM-driven)
        if self._plan_queue and ANTHROPIC_API_KEY:
            return self._execute_plan_step(curr_frame_text)

        # Phase 4: Heuristic fallback
        if HEURISTIC_FALLBACK:
            return self.heuristic.choose(self.step, self.last_reward)

        return random.choice(["ACTION1", "ACTION2", "ACTION3", "ACTION4"])

    def _replan(self):
        """Call orchestrator to refresh hypothesis and plan."""
        compressed = delta_compress(list(self.frame_buffer))
        result = orchestrate(self.world_model, compressed)
        self.llm_calls += 1

        if result:
            hyp = result.get("hypothesis", "")
            plan = result.get("plan", [])
            if hyp:
                self.world_model.hypothesis = hyp
            if plan:
                self.world_model.plan = plan
                self._plan_queue = deque(plan)
                print(f"[Orchestrator] Hypothesis: {hyp}")
                print(f"[Orchestrator] Plan: {plan}")

    def _execute_plan_step(self, curr_frame_text: str) -> str:
        """Pop the next planned action; verify via subagent if budget allows."""
        planned = self._plan_queue.popleft() if self._plan_queue else ""

        # Use subagent to sanity-check if LLM budget available
        if self.llm_calls < MAX_LLM_CALLS - 5 and self.step % 4 == 0:
            directive = self.world_model.hypothesis
            subagent_action = subagent_choose(directive, curr_frame_text, list(self._plan_queue))
            self.llm_calls += 1
            if subagent_action:
                print(f"[Subagent] Override: {planned} → {subagent_action}")
                return subagent_action

        if planned and re.match(r"(RESET|ACTION[1-6])", planned):
            return planned

        # Fallback if plan is empty or invalid
        return self.heuristic.choose(self.step, self.last_reward)

    def _estimate_reward(self, frame: Any) -> float:
        """
        Estimate reward from the frame object.
        The SDK may provide a .reward or .score field.
        Falls back to 0 if unavailable.
        """
        if frame is None:
            return 0.0
        if hasattr(frame, "reward"):
            return float(frame.reward or 0)
        if hasattr(frame, "score"):
            return float(frame.score or 0)
        if isinstance(frame, dict):
            return float(frame.get("reward", frame.get("score", 0)))
        return 0.0
