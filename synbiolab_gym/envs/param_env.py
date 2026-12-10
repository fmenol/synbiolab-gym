"""Numeric-action PCR environment for classic RL baselines.

One step per episode: choose reaction parameters for a fixed setup (Q5 master
mix, the task's correct primers, 50 uL). Observation describes the task.

action (Box, 5):  anneal_c [45, 75], extend_s [5, 180], cycles [10, 40],
                  primer_uM [0.05, 1.0], template_ng [0.01, 50]
observation (Box, 6): product length / 5000, fwd Tm / 100, rev Tm / 100,
                  plasmid length / 10000, product GC, level / 3
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..bench import Bench
from ..reagents import MASTER_MIXES, POLYMERASES
from ..seqtools import gc_fraction
from ..sim.pcr import Buffer, primer_tm
from ..tasks import build_state, generate_task, score_tube

LOW = np.array([45.0, 5.0, 10.0, 0.05, 0.01], dtype=np.float32)
HIGH = np.array([75.0, 180.0, 40.0, 1.0, 50.0], dtype=np.float32)


class SynBioLabPCRParamsEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, level: int = 0):
        super().__init__()
        self.level = level
        self.action_space = spaces.Box(LOW, HIGH, dtype=np.float32)
        self.observation_space = spaces.Box(0.0, 2.0, shape=(6,), dtype=np.float32)
        self.task = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.task = generate_task(self.np_random, (options or {}).get("level", self.level))
        mm = MASTER_MIXES["Q5_2X_MM"]
        buf = Buffer(mm.mv_mM, mm.dv_mM, 4 * mm.dntp_each_uM / 1000.0, 500.0)
        off = POLYMERASES["Q5"].tm_offset_c
        f, r = self.task.reference_primers
        obs = np.array(
            [
                len(self.task.target_product) / 5000.0,
                primer_tm(f[-36:], buf, off) / 100.0,
                primer_tm(r[-36:], buf, off) / 100.0,
                len(self.task.template_seq) / 10000.0,
                gc_fraction(self.task.target_product),
                self.task.level / 3.0,
            ],
            dtype=np.float32,
        )
        return obs, {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), LOW, HIGH)
        anneal_c, extend_s, cycles, primer_uM, template_ng = a
        cycles = int(round(cycles))
        state, ids = build_state(self.task, self.np_random)
        bench = Bench(state)
        # Fixed recipe: 25 uL Q5 2X mix, primers, template, water to 50 uL.
        from ..lab import Species  # noqa: F401  (kept for clarity of the recipe)

        st = state
        fwd_seq, rev_seq = self.task.reference_primers
        fwd = st.make_stock("fwd", "bench", 100.0, species=Species(fwd_seq, False, False, "fwd"), conc_um=10.0)
        rev = st.make_stock("rev", "bench", 100.0, species=Species(rev_seq, False, False, "rev"), conc_um=10.0)
        for tid in (ids["template"],):
            bench.call("retrieve", {"item_id": tid})
        mm_id = next(t.id for t in st.tubes.values() if "Q5_2X_MM" in t.reagents)
        water_id = next(t.id for t in st.tubes.values() if "water" in t.reagents)
        for tid in (mm_id, water_id):
            bench.call("retrieve", {"item_id": tid})
        tube = bench.call("new_tube", {"label": "rxn"})["tube_id"]
        primer_ul = max(0.5, primer_uM * 50.0 / 10.0)
        templ_ul = max(0.5, template_ng / 10.0)
        templ_ul = min(templ_ul, 50.0 - 25.0 - 2 * primer_ul)
        water = 50.0 - 25.0 - 2 * primer_ul - templ_ul
        steps = [(mm_id, 25.0), (fwd.id, primer_ul), (rev.id, primer_ul), (ids["template"], templ_ul)]
        if water >= 0.5:
            steps.insert(0, (water_id, water))
        for src, v in steps:
            r = bench.call("pipette", {"source_id": src, "dest_id": tube, "volume_ul": float(v)})
            assert "error" not in r, r
        bench.call(
            "run_thermocycler",
            {
                "tube_ids": [tube],
                "program": {"cycles": cycles, "anneal_c": float(anneal_c), "extend_s": float(extend_s)},
            },
        )
        clean = bench.call("pcr_cleanup", {"tube_id": tube})["new_tube_id"]
        score = score_tube(self.task, st.tubes[clean], st.ledger.cost_gbp, st.ledger.clock_min / 60.0)
        obs = np.zeros(6, dtype=np.float32)
        return obs, float(score.reward), True, False, {"score": score.as_dict()}
