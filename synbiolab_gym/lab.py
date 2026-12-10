"""Lab state: molecules, containers, locations, clock and ledger.

Everything here is plain data so a state can be deep-copied, serialised and
replayed. Simulators read and write it; only tools expose it to the agent.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .seqtools import canonical_key, copies_to_ng, ng_to_copies


@dataclass(frozen=True)
class Species:
    """A molecular species. Identity is the canonical key, not the name."""

    seq: str
    circular: bool = False
    double_stranded: bool = True
    name: str = ""

    @property
    def key(self) -> str:
        return canonical_key(self.seq, self.circular, self.double_stranded)

    @property
    def length(self) -> int:
        return len(self.seq)

    @property
    def is_primer(self) -> bool:
        return (not self.double_stranded) and len(self.seq) <= 120


@dataclass
class Tube:
    id: str
    label: str
    volume_ul: float = 0.0
    max_volume_ul: float = 200.0
    location: str = "bench"
    dna: dict[str, list] = field(default_factory=dict)  # key -> [Species, copies]
    reagents: dict[str, float] = field(default_factory=dict)  # stock name -> uL of stock
    available_at_min: float = 0.0  # for ordered items still in transit
    history: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)  # sequence on file, description, ground truth

    def add_dna(self, sp: Species, copies: float) -> None:
        if copies <= 0:
            return
        entry = self.dna.get(sp.key)
        if entry is None:
            self.dna[sp.key] = [sp, float(copies)]
        else:
            entry[1] += float(copies)

    def dna_mass_ng(self, double_stranded: bool | None = None) -> float:
        total = 0.0
        for sp, n in self.dna.values():
            if double_stranded is not None and sp.double_stranded != double_stranded:
                continue
            total += copies_to_ng(n, sp.length, sp.double_stranded)
        return total

    def take_fraction(self, frac: float) -> tuple[dict[str, list], dict[str, float]]:
        """Remove a fraction of everything in the tube and return it."""
        frac = min(max(frac, 0.0), 1.0)
        dna_out: dict[str, list] = {}
        for key, (sp, n) in list(self.dna.items()):
            moved = n * frac
            dna_out[key] = [sp, moved]
            self.dna[key][1] = n - moved
            if self.dna[key][1] <= 1e-9:
                del self.dna[key]
        reag_out: dict[str, float] = {}
        for name, v in list(self.reagents.items()):
            moved = v * frac
            reag_out[name] = moved
            self.reagents[name] = v - moved
            if self.reagents[name] <= 1e-12:
                del self.reagents[name]
        return dna_out, reag_out


@dataclass
class Ledger:
    clock_min: float = 0.0
    cost_gbp: float = 0.0

    def charge(self, gbp: float) -> None:
        self.cost_gbp += gbp

    def advance(self, minutes: float) -> None:
        self.clock_min += max(minutes, 0.0)


@dataclass
class LabState:
    tubes: dict[str, Tube] = field(default_factory=dict)
    ledger: Ledger = field(default_factory=Ledger)
    events: list[dict[str, Any]] = field(default_factory=list)
    notebook: list[str] = field(default_factory=list)
    last_gel_image: Any = None
    _next_id: int = 1

    # --- ids and bookkeeping -------------------------------------------------
    def new_id(self, prefix: str = "T") -> str:
        tid = f"{prefix}{self._next_id:03d}"
        self._next_id += 1
        return tid

    def log(self, action: str, **details: Any) -> None:
        """Physical event log: enough to replay or render the episode later."""
        self.events.append({"t_min": round(self.ledger.clock_min, 2), "action": action, **details})

    def snapshot(self) -> "LabState":
        return copy.deepcopy(self)

    # --- containers -----------------------------------------------------------
    def add_tube(self, tube: Tube) -> Tube:
        self.tubes[tube.id] = tube
        return tube

    def get(self, tube_id: str) -> Tube:
        if tube_id not in self.tubes:
            raise KeyError(f"no tube or stock with id '{tube_id}'")
        return self.tubes[tube_id]

    def make_stock(
        self,
        label: str,
        location: str,
        volume_ul: float,
        species: Species | None = None,
        ng_per_ul: float | None = None,
        conc_um: float | None = None,
        reagent: str | None = None,
        available_at_min: float = 0.0,
        prefix: str = "S",
    ) -> Tube:
        t = Tube(
            id=self.new_id(prefix),
            label=label,
            volume_ul=volume_ul,
            max_volume_ul=max(volume_ul, 1500.0),
            location=location,
            available_at_min=available_at_min,
        )
        if species is not None:
            if ng_per_ul is not None:
                copies = ng_to_copies(ng_per_ul * volume_ul, species.length, species.double_stranded)
            elif conc_um is not None:
                from .seqtools import um_ul_to_copies

                copies = um_ul_to_copies(conc_um, volume_ul)
            else:
                raise ValueError("give ng_per_ul or conc_um for a DNA stock")
            t.add_dna(species, copies)
        if reagent is not None:
            t.reagents[reagent] = volume_ul
        return self.add_tube(t)
