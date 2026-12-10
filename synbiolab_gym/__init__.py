"""SynBioLab Gym: a simulated synthetic biology lab for training agents.

v1 ships a deterministic PCR simulator behind a Gymnasium API:

    import gymnasium as gym
    import synbiolab_gym  # registers the environments

    env = gym.make("SynBioLab-PCR-v0", level=0)
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step('{"tool": "list_inventory", "args": {}}')
"""

from gymnasium.envs.registration import register

from .bench import TOOLS, Bench, tool_specs
from .lab import LabState, Species, Tube
from .sim.pcr import Program, simulate_pcr
from .tasks import Task, generate_task, score_tube

__version__ = "0.1.0"

register(id="SynBioLab-PCR-v0", entry_point="synbiolab_gym.envs.text_env:SynBioLabPCREnv")
register(id="SynBioLab-PCRParams-v0", entry_point="synbiolab_gym.envs.param_env:SynBioLabPCRParamsEnv")

__all__ = [
    "TOOLS",
    "Bench",
    "LabState",
    "Program",
    "Species",
    "Task",
    "Tube",
    "generate_task",
    "score_tube",
    "simulate_pcr",
    "tool_specs",
]
