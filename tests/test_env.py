import json

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import synbiolab_gym  # noqa: F401  (registers envs)
from synbiolab_gym.agents.scripted import ScriptedPCRAgent
from synbiolab_gym.bench import TOOLS, tool_specs


@pytest.mark.parametrize("env_id", ["SynBioLab-PCR-v0", "SynBioLab-PCRParams-v0"])
def test_gymnasium_api_conformance(env_id):
    env = gym.make(env_id)
    check_env(env.unwrapped, skip_render_check=True)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("seed", range(5))
def test_scripted_expert_solves_curriculum(level, seed):
    env = gym.make("SynBioLab-PCR-v0", level=level)
    obs, info = env.reset(seed=seed)
    agent = ScriptedPCRAgent(env)
    reward = agent.run(obs)
    score = env.unwrapped._score
    assert score.success, score.as_dict()
    assert reward > 1.5


def test_tool_specs_formats():
    a = tool_specs("anthropic")
    o = tool_specs("openai")
    assert {t["name"] for t in a} == set(TOOLS)
    assert {t["function"]["name"] for t in o} == set(TOOLS)
    for t in a:
        assert t["input_schema"]["type"] == "object"
        json.dumps(t)


def test_bad_actions_are_observations_not_crashes():
    env = gym.make("SynBioLab-PCR-v0", level=0)
    env.reset(seed=0)
    for bad in ["not json", '{"no_tool": 1}', '{"tool": "teleport"}', '{"tool": "pipette", "args": {"source_id": "X"}}']:
        obs, r, term, trunc, _ = env.step(bad)
        assert "error" in json.loads(obs)
        assert r == 0.0 and not term


def test_truncation_after_max_steps_penalises_cost_and_time():
    env = gym.make("SynBioLab-PCR-v0", level=0)
    env.reset(seed=0)
    max_steps = env.unwrapped.task.max_steps
    for i in range(max_steps):
        obs, r, term, trunc, info = env.step('{"tool": "list_inventory"}')
    assert trunc and not term
    assert r <= 0.0


def test_pipetting_conserves_volume_and_requires_bench():
    env = gym.make("SynBioLab-PCR-v0", level=0)
    _, info = env.reset(seed=0)
    e = env.unwrapped
    tpl = info["stock_ids"]["template"]
    out = json.loads(e.call("pipette", {"source_id": tpl, "dest_id": tpl, "volume_ul": 1})[0])
    assert "error" in out
    e.call("retrieve", {"item_id": tpl})
    tube = json.loads(e.call("new_tube", {"label": "x"})[0])["tube_id"]
    out = json.loads(e.call("pipette", {"source_id": tpl, "dest_id": tube, "volume_ul": 5})[0])
    assert out["dest_volume_ul"] == 5 and out["source_volume_left_ul"] == 45


def test_ordered_oligos_arrive_after_24h():
    env = gym.make("SynBioLab-PCR-v0", level=2)
    env.reset(seed=0)
    e = env.unwrapped
    oid = json.loads(e.call("order_oligo", {"name": "p", "sequence": "ACGTACGTACGTACGTAC"})[0])["ordered"]
    assert "error" in json.loads(e.call("retrieve", {"item_id": oid})[0])
    e.call("wait", {"hours": 24})
    assert "error" not in json.loads(e.call("retrieve", {"item_id": oid})[0])


def test_hidden_truth_stays_out_of_observations():
    env = gym.make("SynBioLab-PCR-v0", level=0)
    obs, info = env.reset(seed=0)
    agent = ScriptedPCRAgent(env)
    agent.run(obs)
    for _tool, _args, out in agent.transcript:
        assert "last_pcr" not in json.dumps(out)


def test_param_env_rewards_good_conditions_over_bad():
    env = gym.make("SynBioLab-PCRParams-v0", level=0)
    obs, _ = env.reset(seed=1)
    tm = min(obs[1], obs[2]) * 100
    good = env.step(np.array([tm + 2, 30, 30, 0.5, 1], dtype=np.float32))[1]
    bad = env.step(np.array([tm + 15, 30, 30, 0.5, 1], dtype=np.float32))[1]
    assert good > 1.5 > bad


def test_render_rgb_array_after_gel():
    env = gym.make("SynBioLab-PCR-v0", level=0, render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    ScriptedPCRAgent(env).run(obs)
    img = env.render()
    assert img.ndim == 3 and img.shape[2] == 3 and img.max() > 0


def test_steps_after_episode_end_are_refused():
    env = gym.make("SynBioLab-PCR-v0", level=0)
    obs, _ = env.reset(seed=0)
    ScriptedPCRAgent(env).run(obs)
    obs, r, term, trunc, _ = env.unwrapped.step('{"tool": "list_inventory"}')
    assert "episode is over" in json.loads(obs)["error"] and r == 0.0 and term


def test_scripted_expert_success_rate_over_many_seeds():
    wins = 0
    for level in range(4):
        for seed in range(25):
            env = gym.make("SynBioLab-PCR-v0", level=level)
            obs, _ = env.reset(seed=seed)
            ScriptedPCRAgent(env).run(obs)
            wins += env.unwrapped._score.success
    assert wins >= 98
