# SynBioLab Gym

A simulated synthetic biology lab, with a Gymnasium API, for training tool-using
agents (LLMs trained with RL, or classic RL policies) to run E. coli projects end
to end. **v0.1 simulates PCR**: freezer stocks, pipetting, a thermocycler, gels,
cleanup, quantification and oligo ordering, on a deterministic kinetic model
that runs an episode in about 10 ms.

Design doc: https://claude.ai/artifact/PrU1jEZLdUmjnJtvroVEn2 (summary in `docs/DESIGN.md`).

## Install

```bash
pip install -e ".[test]"
pytest            # 48 tests, ~3 s
python examples/example_episode.py --level 1 --seed 3
```

## Use

```python
import gymnasium as gym
import synbiolab_gym  # registers the environments

env = gym.make("SynBioLab-PCR-v0", level=1)
obs, info = env.reset(seed=0)            # obs: JSON with the task text and tool list
obs, reward, terminated, truncated, info = env.step(
    '{"tool": "find_binding_sites", "args": {"oligo_sequence": "ACGT...", "template_id": "P001"}}'
)

# For native LLM tool calling:
tools = env.unwrapped.tool_specs("anthropic")   # or "openai"
obs, reward, terminated, truncated, info = env.unwrapped.call("list_inventory", {})
```

| Env id | Action | Observation | Use |
| --- | --- | --- | --- |
| `SynBioLab-PCR-v0` | JSON tool call (Text) | JSON tool result (Text) | LLM agents |
| `SynBioLab-PCRParams-v0` | Box(5): Ta, extension s, cycles, primer uM, template ng | Box(6) task features | classic RL, one step |

Reward is paid on `submit`: correct product x yield fraction x purity, +1 for full
success (>= 1000 ng, >= 90% purity), minus 0.1 x cost/budget and 0.1 x time/time budget.
`info` carries ground truth for analysis; it is never shown to the agent.

## Curriculum

| Level | Task |
| --- | --- |
| 0 | Correct primers are in the freezer |
| 1 | Anonymous oligos incl. decoys (too short, 3' mismatch, wrong strand, off-target); the plasmid carries a partial primer site that misprimes |
| 2 | Design and order primers (24 h delivery, GBP 0.25/nt) |
| 3 | As 2, with 5' restriction-site tails on the product |

The scripted expert in `synbiolab_gym/agents/scripted.py` solves 400/400 seeds
across the four levels using only the public tools.

## Tools

`list_inventory`, `get_sequence`, `inspect_tube`, `write_note`, `read_notebook`,
`analyze_oligo`, `find_binding_sites`, `design_primers`, `order_oligo`, `wait`,
`retrieve`, `new_tube`, `pipette`, `run_thermocycler`, `run_gel`, `pcr_cleanup`,
`gel_extract`, `quantify_dna`, `submit`. Coordinates are 1-based, inclusive.

## Layout

```
synbiolab_gym/
  lab.py          lab state: species, tubes, ledger, event log
  reagents.py     polymerases, master mixes, prices, durations
  sim/pcr.py      PCR kinetics (binding sites, products, dimers, plateau)
  sim/gel.py      gel bands, detection limit, rendering
  bench.py        tool implementations + JSON schemas
  tasks.py        task generator and scoring
  envs/           Gymnasium envs (text and numeric)
  agents/         scripted expert baseline
```

Built on Gymnasium, primer3-py, Biopython; pydna is used in tests as an
independent reference for PCR products.

## Model caveats

Parameters are literature-typical, not fitted to data. Known simplifications:
products from the original template are seeded as full-length from cycle 1;
nested products formed from other products are not enumerated; final extension
and hot-start activation are not modelled. See `docs/DESIGN.md`.
