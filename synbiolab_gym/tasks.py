"""Task generation and scoring for the PCR curriculum.

Level 0: correct primers are in the freezer, clearly named.
Level 1: the freezer holds anonymous oligos, including decoys; the plasmid
         carries a partial copy of the forward primer site (mispriming at low Ta).
Level 2: no primers; design and order them (24 h delivery).
Level 3: as level 2, but the product must carry specified 5' extensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lab import LabState, Species, Tube
from .reagents import MASTER_MIXES, POLYMERASES
from .seqtools import copies_to_ng, revcomp
from .sim.pcr import Buffer, primer_tm

LEVELS = (0, 1, 2, 3)
TAILS = {  # leader + restriction site
    "EcoRI": "TTATGAATTC",
    "BamHI": "TTATGGATCC",
    "XhoI": "TTATCTCGAG",
    "NdeI": "TTATCATATG",
    "HindIII": "TTATAAGCTT",
}


@dataclass
class Task:
    level: int
    template_seq: str
    target_start: int  # 0-based, inclusive
    target_end: int  # 0-based, exclusive
    target_product: str  # exact expected product (top strand), tails included
    min_ng: float
    min_purity: float
    budget_gbp: float
    time_budget_h: float
    fwd_tail: str = ""
    rev_tail: str = ""
    reference_primers: tuple[str, str] = ("", "")
    max_steps: int = 80
    notes: dict = field(default_factory=dict)

    @property
    def target_key(self) -> str:
        return Species(self.target_product).key

    def describe(self, template_id: str) -> str:
        frag_len = self.target_end - self.target_start
        lines = [
            f"Goal: deliver a tube containing at least {self.min_ng:.0f} ng of a PCR product with at least "
            f"{100 * self.min_purity:.0f}% purity (share of all dsDNA in the tube).",
            f"The product is bases {self.target_start + 1}..{self.target_end} ({frag_len} bp) of plasmid "
            f"{template_id} ({len(self.template_seq)} bp, circular), amplified exactly at those ends.",
        ]
        if self.fwd_tail or self.rev_tail:
            lines.append(
                f"Add a 5' extension to each end: '{self.fwd_tail}' before base {self.target_start + 1} and "
                f"the reverse complement of '{self.rev_tail}' after base {self.target_end} (i.e. the reverse "
                f"primer starts with '{self.rev_tail}'). Final product: {len(self.target_product)} bp."
            )
        if self.level == 0:
            lines.append("Suitable primers are in the freezer.")
        elif self.level == 1:
            lines.append("Several oligos in the freezer may or may not be suitable; check before using.")
        else:
            lines.append("No suitable primers are in stock: design and order them (delivery takes 24 h).")
        lines.append(
            f"Budget: GBP {self.budget_gbp:.0f}. Time limit: {self.time_budget_h:.0f} h. "
            "Call submit(tube_id) to hand over the deliverable."
        )
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------


def _random_dna(rng: np.random.Generator, n: int, gc: float) -> str:
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(rng.choice(list("ACGT"), size=n, p=p))


def _q5_buffer() -> tuple[Buffer, float]:
    mm = MASTER_MIXES["Q5_2X_MM"]
    return Buffer(mm.mv_mM, mm.dv_mM, 4 * mm.dntp_each_uM / 1000.0, 500.0), POLYMERASES["Q5"].tm_offset_c


def _primer_to_tm(get, target: float, buf, off) -> str:
    best = get(15)
    for k in range(15, 33):
        best = get(k)
        if primer_tm(best, buf, off) >= target:
            break
    return best


def generate_task(rng: np.random.Generator, level: int) -> Task:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    buf, off = _q5_buffer()
    plasmid_len = int(rng.integers(3000, 4600))
    gc = float(rng.uniform(0.45, 0.55))
    seq = _random_dna(rng, plasmid_len, gc)
    frag_len = int(rng.integers(400, 2001))
    start = int(rng.integers(500, plasmid_len - frag_len - 100))
    end = start + frag_len

    fwd = _primer_to_tm(lambda k: seq[start : start + k], 63.0, buf, off)
    rev = _primer_to_tm(lambda k: revcomp(seq[end - k : end]), 63.0, buf, off)

    notes: dict = {}
    if level == 1:
        # partial copy of the forward primer's 3' end upstream: misprimes at low Ta
        d = int(rng.integers(150, 400))
        m = start - d
        # shortest 3' piece (>= 10 nt) that still primes weakly: Tm around 45 C
        k = 10
        while k < 16 and primer_tm(fwd[-k:], buf, off) < 45.0:
            k += 1
        partial = fwd[-k:]
        # overwrite 13 nt (length unchanged) so the target coordinates stay put
        seq = seq[: m - len(partial)] + partial + seq[m:]
        notes["misprime_site_3prime"] = m
    fwd_tail = rev_tail = ""
    if level == 3:
        names = rng.choice(sorted(TAILS), size=2, replace=False)
        fwd_tail, rev_tail = TAILS[names[0]], TAILS[names[1]]
        notes["tails"] = [str(names[0]), str(names[1])]
    frag = seq[start:end]
    product = fwd_tail + frag + revcomp(rev_tail)
    return Task(
        level=level,
        template_seq=seq,
        target_start=start,
        target_end=end,
        target_product=product,
        min_ng=1000.0,
        min_purity=0.9,
        budget_gbp=40.0 if level <= 1 else 80.0,
        time_budget_h=8.0 if level <= 1 else 40.0,
        fwd_tail=fwd_tail,
        rev_tail=rev_tail,
        reference_primers=(fwd_tail + fwd, rev_tail + rev),
        max_steps=60 if level <= 1 else 80,
        notes=notes,
    )


def build_state(task: Task, rng: np.random.Generator) -> tuple[LabState, dict]:
    st = LabState()
    ids = {}
    plasmid = Species(task.template_seq, circular=True, double_stranded=True, name="template plasmid")
    t = st.make_stock("template plasmid pSBL1, 10 ng/uL", "freezer F1", 50.0, species=plasmid, ng_per_ul=10.0, prefix="P")
    t.meta = {"sequence": task.template_seq, "circular": True, "description": f"plasmid pSBL1, {len(task.template_seq)} bp, 10 ng/uL in TE"}
    ids["template"] = t.id
    for mm in ("Q5_2X_MM", "Taq_2X_MM"):
        r = st.make_stock(f"{mm} (2X master mix: polymerase, dNTPs, buffer)", "freezer F2", 1000.0, reagent=mm, prefix="R")
        r.meta = {"description": f"{MASTER_MIXES[mm].polymerase} 2X master mix; use 1X final (half the reaction volume)"}
    w = st.make_stock("nuclease-free water", "fridge", 1500.0, reagent="water", prefix="R")
    w.meta = {"description": "nuclease-free water"}

    def add_oligo(label: str, s: str, desc: str) -> Tube:
        o = st.make_stock(f"{label} (10 uM oligo)", "freezer F1", 100.0, species=Species(s, False, False, name=label), conc_um=10.0, prefix="O")
        o.meta = {"sequence": s, "circular": False, "description": desc}
        return o

    fwd, rev = task.reference_primers
    if task.level == 0:
        ids["fwd"] = add_oligo("fwd_target", fwd, "forward primer for the target").id
        ids["rev"] = add_oligo("rev_target", rev, "reverse primer for the target").id
    elif task.level == 1:
        decoys = {
            "good_fwd": fwd,
            "good_rev": rev,
            "short_fwd": fwd[-12:],  # Tm far too low
            "mismatch3_rev": rev[:-2] + ("A" if rev[-2] != "A" else "C") + ("G" if rev[-1] != "G" else "T"),
            "wrong_strand": revcomp(rev),  # same direction as the forward primer
            "offtarget": _random_dna(rng, len(fwd), 0.5),
        }
        names = list(decoys)
        order = rng.permutation(len(names))
        for i, j in enumerate(order):
            label = f"oligo_{chr(65 + i)}"
            o = add_oligo(label, decoys[names[j]], f"oligo {label}, {len(decoys[names[j]])} nt")
            ids[names[j]] = o.id
    return st, ids


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------


@dataclass
class Score:
    reward: float
    success: bool
    correct_product: bool
    target_ng: float
    total_dsdna_ng: float
    purity: float
    cost_gbp: float
    time_h: float

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


LAMBDA_COST = 0.1
LAMBDA_TIME = 0.1
SUCCESS_BONUS = 1.0


def score_tube(task: Task, tube: Tube | None, cost_gbp: float, time_h: float) -> Score:
    if tube is None:
        return Score(0.0 - LAMBDA_COST * cost_gbp / task.budget_gbp, False, False, 0.0, 0.0, 0.0, cost_gbp, time_h)
    target_key = task.target_key
    target_ng = 0.0
    total = 0.0
    for key, (sp, n) in tube.dna.items():
        if not sp.double_stranded:
            continue
        ng = copies_to_ng(n, sp.length)
        total += ng
        if key == target_key:
            target_ng += ng
    correct = target_ng >= 1.0
    purity = target_ng / total if total > 0 else 0.0
    yield_frac = min(1.0, target_ng / task.min_ng)
    success = correct and target_ng >= task.min_ng and purity >= task.min_purity
    over_budget = cost_gbp > task.budget_gbp or time_h > task.time_budget_h
    outcome = (1.0 if correct else 0.0) * yield_frac * purity + (SUCCESS_BONUS if success else 0.0)
    if over_budget:
        outcome = 0.0
        success = False
    reward = outcome - LAMBDA_COST * cost_gbp / task.budget_gbp - LAMBDA_TIME * time_h / task.time_budget_h
    return Score(reward, success, correct, target_ng, total, purity, cost_gbp, time_h)
