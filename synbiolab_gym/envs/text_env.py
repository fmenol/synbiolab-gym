"""Text / tool-calling Gymnasium environment for LLM agents.

action:      JSON string {"tool": "<name>", "args": {...}}
observation: JSON string with the tool result (and, after reset, the task)
reward:      0 until submit; then the task score. Truncation gives the score of
             nothing delivered (cost and time penalties only).
"""

from __future__ import annotations

import json
import string
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..bench import TOOLS, Bench, tool_specs
from ..tasks import Task, build_state, generate_task, score_tube

_CHARSET = string.printable


class SynBioLabPCREnv(gym.Env):
    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 1}

    def __init__(self, level: int | None = 0, render_mode: str | None = None, max_obs_chars: int = 200_000):
        super().__init__()
        self.level = level
        self.render_mode = render_mode
        self.max_obs_chars = max_obs_chars
        self.action_space = spaces.Text(max_length=20_000, charset=_CHARSET)
        self.observation_space = spaces.Text(max_length=max_obs_chars, charset=_CHARSET)
        self.task: Task | None = None
        self.bench: Bench | None = None
        self.ids: dict = {}
        self.steps = 0
        self._last_obs = ""

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        level = options.get("level", self.level)
        if level is None:
            level = int(self.np_random.integers(0, 4))
        self.task = generate_task(self.np_random, int(level))
        state, self.ids = build_state(self.task, self.np_random)
        self.bench = Bench(state)
        self.steps = 0
        self._done = False
        self._score = None
        obs = {
            "task": self.task.describe(self.ids["template"]),
            "level": self.task.level,
            "tools": sorted(TOOLS),
            "action_format": '{"tool": "<name>", "args": {...}}',
            "max_steps": self.task.max_steps,
        }
        return self._encode(obs), self._info()

    def step(self, action: str | dict):
        assert self.bench is not None and self.task is not None, "call reset() first"
        if self._done:
            return self._encode({"error": "episode is over; call reset()"}), 0.0, self.bench.submitted is not None, self.bench.submitted is None, self._info()
        self.steps += 1
        name, args, parse_error = self._parse(action)
        if parse_error:
            result = {"error": parse_error}
        else:
            result = self.bench.call(name, args)

        terminated = self.bench.submitted is not None
        time_h = self.bench.clock / 60.0
        truncated = (not terminated) and (self.steps >= self.task.max_steps or time_h > self.task.time_budget_h)
        reward = 0.0
        if terminated or truncated:
            tube = self.bench.state.tubes.get(self.bench.submitted) if terminated else None
            score = score_tube(self.task, tube, self.bench.state.ledger.cost_gbp, time_h)
            reward = float(score.reward)
            result["episode_end"] = "submitted" if terminated else "out of steps or time"
            result["score"] = {
                "reward": round(score.reward, 3),
                "success": score.success,
                "delivered_target_ng": round(score.target_ng, 1),
                "purity": round(score.purity, 3),
            }
            self._score = score
            self._done = True
        return self._encode(result), reward, terminated, truncated, self._info()

    def render(self):
        if self.render_mode == "ansi":
            return self._last_obs
        if self.render_mode == "rgb_array":
            img = None if self.bench is None else self.bench.state.last_gel_image
            return img if img is not None else np.zeros((240, 60, 3), dtype=np.uint8)
        return None

    # ------------------------------------------------------------------ helpers
    def tool_specs(self, fmt: str = "anthropic") -> list[dict]:
        return tool_specs(fmt)

    def call(self, name: str, args: dict | None = None):
        """Convenience for tool-calling loops: step with a (name, args) pair."""
        return self.step({"tool": name, "args": args or {}})

    def _parse(self, action: Any) -> tuple[str, dict, str | None]:
        if isinstance(action, dict):
            obj = action
        else:
            try:
                obj = json.loads(action)
            except (json.JSONDecodeError, TypeError) as e:
                return "", {}, f"action is not valid JSON: {e}"
        if not isinstance(obj, dict) or "tool" not in obj:
            return "", {}, 'action must be an object like {"tool": "<name>", "args": {...}}'
        args = obj.get("args", {}) or {}
        if not isinstance(args, dict):
            return "", {}, "args must be an object"
        return str(obj["tool"]), args, None

    def _encode(self, obj: dict) -> str:
        s = json.dumps(obj, default=str)
        s = "".join(ch if ch in _CHARSET else "?" for ch in s)
        if len(s) > self.max_obs_chars:
            s = s[: self.max_obs_chars - 20] + "...(truncated)"
        self._last_obs = s
        return s

    def _info(self) -> dict:
        """Ground truth for analysis and reward shaping. Never show this to the agent."""
        if self.bench is None:
            return {}
        info = {
            "steps": self.steps,
            "clock_h": self.bench.clock / 60.0,
            "cost_gbp": self.bench.state.ledger.cost_gbp,
            "stock_ids": dict(self.ids),
        }
        if getattr(self, "_score", None) is not None:
            info["score"] = self._score.as_dict()
        return info
