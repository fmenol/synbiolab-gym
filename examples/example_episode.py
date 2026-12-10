"""Run one episode with the scripted expert and print what the agent sees.

    python examples/example_episode.py --level 1 --seed 3
"""

import argparse
import json

import gymnasium as gym

import synbiolab_gym  # noqa: F401  (registers the environments)
from synbiolab_gym.agents.scripted import ScriptedPCRAgent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    env = gym.make("SynBioLab-PCR-v0", level=args.level)
    obs, info = env.reset(seed=args.seed)
    print("TASK\n" + json.loads(obs)["task"] + "\n")

    agent = ScriptedPCRAgent(env, verbose=True)
    reward = agent.run(obs)

    score = env.unwrapped._score.as_dict()
    print("\nRESULT")
    print(json.dumps(score, indent=2))
    print(f"reward = {reward:.3f}, steps = {len(agent.transcript)}")
    print("\nEvent log (for replay or 3D rendering later):")
    for ev in env.unwrapped.bench.state.events[:8]:
        print("  ", ev)
    print("   ...")


if __name__ == "__main__":
    main()
