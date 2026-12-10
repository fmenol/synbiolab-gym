"""The bench: every agent-facing tool, its JSON schema, and its effect on the lab.

All coordinates shown to the agent are 1-based and inclusive, as in common
sequence editors. Tool results are plain JSON-serialisable dicts; invalid calls
return {"error": ...} and cost a step, never raise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import primer3

from .lab import LabState, Species, Tube
from .reagents import DURATIONS_MIN, MASTER_MIXES, POLYMERASES, PRICES
from .seqtools import (
    clean,
    copies_to_ng,
    copies_to_um,
    gc_fraction,
    revcomp,
)
from .sim import gel as gelsim
from .sim.pcr import Buffer, Program, find_binding_sites, primer_tm, simulate_pcr


class ToolError(Exception):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema of the arguments
    fn: Callable[..., dict]
    group: str


TOOLS: dict[str, ToolSpec] = {}


def tool(name: str, description: str, parameters: dict, group: str):
    def deco(fn):
        TOOLS[name] = ToolSpec(name, description, parameters, fn, group)
        return fn

    return deco


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


_STR = {"type": "string"}
_NUM = {"type": "number"}
_INT = {"type": "integer"}


def _buffer_for(polymerase: str, primer_nM: float = 500.0) -> tuple[Buffer, float]:
    if polymerase not in POLYMERASES:
        raise ToolError(f"unknown polymerase '{polymerase}'; choose one of {sorted(POLYMERASES)}")
    mm = next(m for m in MASTER_MIXES.values() if m.polymerase == polymerase)
    buf = Buffer(mm.mv_mM, mm.dv_mM, 4 * mm.dntp_each_uM / 1000.0, primer_nM)
    return buf, POLYMERASES[polymerase].tm_offset_c


class Bench:
    """Wraps a LabState and executes tools against it."""

    def __init__(self, state: LabState):
        self.state = state
        self.submitted: str | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def clock(self) -> float:
        return self.state.ledger.clock_min

    def _spend(self, minutes: float, gbp: float = 0.0) -> None:
        self.state.ledger.advance(minutes)
        self.state.ledger.charge(gbp)

    def _tube(self, tube_id: str, on_bench: bool = True) -> Tube:
        try:
            t = self.state.get(tube_id)
        except KeyError as e:
            raise ToolError(str(e)) from None
        if t.available_at_min > self.clock:
            eta = (t.available_at_min - self.clock) / 60.0
            raise ToolError(f"'{tube_id}' has not arrived yet (ETA {eta:.1f} h); use wait")
        if on_bench and t.location != "bench":
            raise ToolError(f"'{tube_id}' is in {t.location}; retrieve it to the bench first")
        return t

    def _sequence_on_file(self, item_id: str) -> tuple[str, bool]:
        t = self._tube(item_id, on_bench=False)
        meta = getattr(t, "meta", None) or {}
        if "sequence" not in meta:
            raise ToolError(f"no sequence on file for '{item_id}'")
        return meta["sequence"], meta.get("circular", False)

    def call(self, name: str, args: dict | None) -> dict:
        spec = TOOLS.get(name)
        if spec is None:
            return {"error": f"unknown tool '{name}'", "available_tools": sorted(TOOLS)}
        args = args or {}
        allowed = set(spec.parameters.get("properties", {}))
        extra = set(args) - allowed
        if extra:
            return {"error": f"unexpected argument(s) {sorted(extra)} for {name}; allowed: {sorted(allowed)}"}
        missing = [k for k in spec.parameters.get("required", []) if k not in args]
        if missing:
            return {"error": f"missing argument(s) {missing} for {name}"}
        try:
            out = spec.fn(self, **args)
        except ToolError as e:
            out = {"error": str(e)}
        except (ValueError, TypeError) as e:
            out = {"error": f"invalid arguments: {e}"}
        out.setdefault("clock_h", round(self.clock / 60.0, 2))
        out.setdefault("spent_gbp", round(self.state.ledger.cost_gbp, 2))
        return out


def _tube_summary(t: Tube, clock: float) -> dict:
    meta = getattr(t, "meta", None) or {}
    d = {
        "id": t.id,
        "label": t.label,
        "location": t.location,
        "volume_ul": round(t.volume_ul, 2),
    }
    if meta.get("description"):
        d["description"] = meta["description"]
    if "sequence" in meta:
        d["sequence_on_file"] = True
    if t.available_at_min > clock:
        d["arrives_in_h"] = round((t.available_at_min - clock) / 60.0, 1)
    return d


# ============================================================================
# Look up
# ============================================================================


@tool("list_inventory", "List every stock, reagent and tube in the lab with its location and volume.", _obj({}), "look up")
def list_inventory(b: Bench) -> dict:
    items = [_tube_summary(t, b.clock) for t in b.state.tubes.values() if t.volume_ul > 0 or t.location == "bench"]
    return {"items": items}


@tool(
    "get_sequence",
    "Return the sequence on file for a stock (plasmid or oligo), 5'->3'. Coordinates elsewhere are 1-based.",
    _obj({"item_id": _STR}, ["item_id"]),
    "look up",
)
def get_sequence(b: Bench, item_id: str) -> dict:
    seq, circ = b._sequence_on_file(item_id)
    return {"item_id": item_id, "length": len(seq), "topology": "circular" if circ else "linear", "sequence": seq}


@tool(
    "inspect_tube",
    "Show a tube's label, volume, and the log of what was added to it (not its true contents).",
    _obj({"tube_id": _STR}, ["tube_id"]),
    "look up",
)
def inspect_tube(b: Bench, tube_id: str) -> dict:
    t = b._tube(tube_id, on_bench=False)
    d = _tube_summary(t, b.clock)
    d["history"] = t.history[-30:]
    return d


@tool("write_note", "Append a line to your lab notebook.", _obj({"text": _STR}, ["text"]), "look up")
def write_note(b: Bench, text: str) -> dict:
    b.state.notebook.append(text[:2000])
    return {"ok": True, "notes": len(b.state.notebook)}


@tool("read_notebook", "Read your lab notebook.", _obj({}), "look up")
def read_notebook(b: Bench) -> dict:
    return {"notebook": b.state.notebook[-100:]}


# ============================================================================
# Design (in silico, free, instant)
# ============================================================================


@tool(
    "analyze_oligo",
    "Thermodynamic analysis of an oligo with primer3 in a polymerase's buffer: Tm, GC, hairpin, "
    "self-dimer and, optionally, dimer with a partner oligo.",
    _obj(
        {
            "sequence": _STR,
            "partner_sequence": _STR,
            "polymerase": {"type": "string", "enum": sorted(POLYMERASES)},
        },
        ["sequence"],
    ),
    "design",
)
def analyze_oligo(b: Bench, sequence: str, partner_sequence: str | None = None, polymerase: str = "Q5") -> dict:
    s = clean(sequence)
    buf, off = _buffer_for(polymerase)
    kw = dict(mv_conc=buf.mv_mM, dv_conc=buf.dv_mM, dntp_conc=buf.dntp_mM, dna_conc=buf.primer_nM)
    out = {
        "length": len(s),
        "gc_percent": round(100 * gc_fraction(s), 1),
        "tm_c": round(primer_tm(s, buf, off), 1),
        "hairpin_tm_c": round(primer3.calc_hairpin(s[-60:], **kw).tm, 1),
        "self_dimer_dg_kcal": round(primer3.calc_homodimer(s[-60:], **kw).dg / 1000.0, 2),
        "three_prime_self_dg_kcal": round(primer3.calc_end_stability(s[-60:], s[-60:], **kw).dg / 1000.0, 2),
        "polymerase_buffer": polymerase,
    }
    if partner_sequence:
        p = clean(partner_sequence)
        out["hetero_dimer_dg_kcal"] = round(primer3.calc_heterodimer(s[-60:], p[-60:], **kw).dg / 1000.0, 2)
        out["three_prime_hetero_dg_kcal"] = round(primer3.calc_end_stability(s[-60:], p[-60:], **kw).dg / 1000.0, 2)
    return out


@tool(
    "find_binding_sites",
    "Find where an oligo can prime on a stock's sequence on file (both strands). Strand '+' means the "
    "oligo extends rightwards along the top strand, '-' leftwards. position_3prime is 1-based.",
    _obj(
        {"oligo_sequence": _STR, "template_id": _STR, "polymerase": {"type": "string", "enum": sorted(POLYMERASES)}},
        ["oligo_sequence", "template_id"],
    ),
    "design",
)
def find_binding_sites_tool(b: Bench, oligo_sequence: str, template_id: str, polymerase: str = "Q5") -> dict:
    s = clean(oligo_sequence)
    tseq, circ = b._sequence_on_file(template_id)
    buf, off = _buffer_for(polymerase)
    sites = find_binding_sites("oligo", s, tseq, "t", circ, buf, off)
    out = []
    for site in sorted(sites, key=lambda x: -x.tm):
        d = site.describe()
        d.pop("primer")
        # report the 1-based coordinate of the 3'-terminal template base
        d["position_3prime"] = site.pos3 if site.strand > 0 else site.pos3 + 1
        out.append(d)
    return {"template_id": template_id, "sites": out[:20], "n_sites": len(out)}


@tool(
    "design_primers",
    "Design a primer pair with primer3 that amplifies exactly bases start..end (1-based, inclusive) of a "
    "stock's sequence, with optional 5' tails. Returns sequences and Tm; does not order them.",
    _obj(
        {
            "template_id": _STR,
            "start": _INT,
            "end": _INT,
            "target_tm_c": _NUM,
            "fwd_tail": _STR,
            "rev_tail": _STR,
            "polymerase": {"type": "string", "enum": sorted(POLYMERASES)},
        },
        ["template_id", "start", "end"],
    ),
    "design",
)
def design_primers(
    b: Bench,
    template_id: str,
    start: int,
    end: int,
    target_tm_c: float = 62.0,
    fwd_tail: str = "",
    rev_tail: str = "",
    polymerase: str = "Q5",
) -> dict:
    tseq, circ = b._sequence_on_file(template_id)
    L = len(tseq)
    if not (1 <= start < end <= L):
        raise ToolError(f"need 1 <= start < end <= {L}")
    buf, off = _buffer_for(polymerase)
    s0, e0 = start - 1, end
    region = tseq[s0:e0]
    # primer3 picks within forced ends; Tm in primer3 is computed in the same buffer.
    seq_args = {
        "SEQUENCE_ID": template_id,
        "SEQUENCE_TEMPLATE": region,
        "SEQUENCE_FORCE_LEFT_START": 0,
        "SEQUENCE_FORCE_RIGHT_START": len(region) - 1,
    }
    raw_target = target_tm_c - off
    global_args = {
        "PRIMER_OPT_SIZE": 22,
        "PRIMER_MIN_SIZE": 12,
        "PRIMER_MAX_SIZE": 36,
        "PRIMER_OPT_TM": raw_target,
        "PRIMER_MIN_TM": raw_target - 8,
        "PRIMER_MAX_TM": raw_target + 12,
        "PRIMER_PAIR_MAX_DIFF_TM": 20.0,
        # ends are fixed, so secondary-structure limits are relaxed and reported instead
        "PRIMER_MAX_HAIRPIN_TH": 70.0,
        "PRIMER_MAX_SELF_ANY_TH": 70.0,
        "PRIMER_MAX_SELF_END_TH": 70.0,
        "PRIMER_PAIR_MAX_COMPL_ANY_TH": 70.0,
        "PRIMER_PAIR_MAX_COMPL_END_TH": 70.0,
        "PRIMER_MAX_POLY_X": 8,
        "PRIMER_MIN_GC": 20.0,
        "PRIMER_MAX_GC": 80.0,
        "PRIMER_SALT_MONOVALENT": buf.mv_mM,
        "PRIMER_SALT_DIVALENT": buf.dv_mM,
        "PRIMER_DNTP_CONC": buf.dntp_mM,
        "PRIMER_DNA_CONC": buf.primer_nM,
        "PRIMER_PRODUCT_SIZE_RANGE": [[len(region), len(region)]],
        "PRIMER_NUM_RETURN": 1,
        "PRIMER_PICK_INTERNAL_OLIGO": 0,
        "PRIMER_EXPLAIN_FLAG": 1,
    }
    fwd = rev = None
    try:
        res = primer3.design_primers(seq_args, global_args)
        if res.get("PRIMER_PAIR_NUM_RETURNED", 0) > 0:
            fwd = res["PRIMER_LEFT_0_SEQUENCE"]
            rev = res["PRIMER_RIGHT_0_SEQUENCE"]
    except OSError:
        pass
    method = "primer3"
    if fwd is None:
        # fall back: grow each primer from its fixed end until it reaches the target Tm
        method = "length-walk (primer3 found no pair within its constraints)"

        def walk(get):
            best = None
            for k in range(12, 37):
                p = get(k)
                tm = primer_tm(p, buf, off)
                best = p
                if tm >= target_tm_c:
                    break
            return best

        fwd = walk(lambda k: region[:k])
        rev = walk(lambda k: revcomp(region[-k:]))
    ft, rt = clean(fwd_tail) if fwd_tail else "", clean(rev_tail) if rev_tail else ""
    fwd_full, rev_full = ft + fwd, rt + rev
    product = fwd_full + region[len(fwd) : len(region) - len(rev)] + revcomp(rev_full)
    kw = dict(mv_conc=buf.mv_mM, dv_conc=buf.dv_mM, dntp_conc=buf.dntp_mM, dna_conc=buf.primer_nM)
    checks = {
        "fwd_hairpin_tm_c": round(primer3.calc_hairpin(fwd_full[-60:], **kw).tm, 1),
        "rev_hairpin_tm_c": round(primer3.calc_hairpin(rev_full[-60:], **kw).tm, 1),
        "pair_3prime_dimer_dg_kcal": round(primer3.calc_end_stability(fwd_full[-60:], rev_full[-60:], **kw).dg / 1000.0, 2),
    }
    return {
        "checks": checks,
        "method": method,
        "forward": {"sequence": fwd_full, "annealing_part": fwd, "tm_annealing_c": round(primer_tm(fwd, buf, off), 1)},
        "reverse": {"sequence": rev_full, "annealing_part": rev, "tm_annealing_c": round(primer_tm(rev, buf, off), 1)},
        "expected_product_bp": len(product),
        "polymerase_buffer": polymerase,
    }


# ============================================================================
# Procure
# ============================================================================


@tool(
    "order_oligo",
    "Order a DNA oligo (desalted, delivered as a 10 uM working stock, 100 uL). Costs GBP 0.25 per nt; "
    "arrives in the freezer 24 h later.",
    _obj({"name": _STR, "sequence": _STR}, ["name", "sequence"]),
    "procure",
)
def order_oligo(b: Bench, name: str, sequence: str) -> dict:
    s = clean(sequence)
    if not 10 <= len(s) <= 120:
        raise ToolError("oligos must be 10-120 nt")
    b._spend(DURATIONS_MIN["order_oligo"], PRICES["oligo_per_nt"] * len(s))
    t = b.state.make_stock(
        label=f"{name} (10 uM oligo)",
        location="freezer F1",
        volume_ul=100.0,
        species=Species(s, circular=False, double_stranded=False, name=name),
        conc_um=10.0,
        available_at_min=b.clock + DURATIONS_MIN["oligo_delivery"],
        prefix="O",
    )
    t.meta = {"sequence": s, "circular": False, "description": f"oligo {name}, {len(s)} nt, 10 uM"}
    b.state.log("order_oligo", item=t.id, nt=len(s))
    return {"ordered": t.id, "name": name, "length": len(s), "cost_gbp": round(PRICES["oligo_per_nt"] * len(s), 2), "arrives_in_h": 24.0}


@tool("wait", "Let time pass (for deliveries or overnight steps).", _obj({"hours": _NUM}, ["hours"]), "procure")
def wait(b: Bench, hours: float) -> dict:
    if not 0 < hours <= 72:
        raise ToolError("hours must be in (0, 72]")
    b._spend(hours * 60.0)
    b.state.log("wait", hours=hours)
    return {"waited_h": hours}


# ============================================================================
# Bench
# ============================================================================


@tool("retrieve", "Take a stock out of storage to the bench (thawed and ready to pipette).", _obj({"item_id": _STR}, ["item_id"]), "bench")
def retrieve(b: Bench, item_id: str) -> dict:
    t = b._tube(item_id, on_bench=False)
    if t.location == "bench":
        return {"item_id": item_id, "location": "bench", "note": "already on the bench"}
    src = t.location
    t.location = "bench"
    b._spend(DURATIONS_MIN["retrieve"])
    b.state.log("retrieve", item=item_id, source=src)
    return {"item_id": item_id, "location": "bench", "from": src}


@tool(
    "new_tube",
    "Get a new empty tube on the bench. kind 'pcr' is a 0.2 mL PCR tube, 'eppendorf' a 1.5 mL tube.",
    _obj({"label": _STR, "kind": {"type": "string", "enum": ["pcr", "eppendorf"]}}, ["label"]),
    "bench",
)
def new_tube(b: Bench, label: str, kind: str = "pcr") -> dict:
    t = Tube(id=b.state.new_id("T"), label=label[:60], max_volume_ul=200.0 if kind == "pcr" else 1500.0)
    t.meta = {}
    b.state.add_tube(t)
    b._spend(DURATIONS_MIN["new_tube"], PRICES["tube"])
    b.state.log("new_tube", item=t.id, kind=kind)
    return {"tube_id": t.id, "label": t.label, "max_volume_ul": t.max_volume_ul}


@tool(
    "pipette",
    "Transfer volume_ul from one bench item to another (0.5-1000 uL). Mixes the destination.",
    _obj({"source_id": _STR, "dest_id": _STR, "volume_ul": _NUM}, ["source_id", "dest_id", "volume_ul"]),
    "bench",
)
def pipette(b: Bench, source_id: str, dest_id: str, volume_ul: float) -> dict:
    v = float(volume_ul)
    if not 0.5 <= v <= 1000:
        raise ToolError("volume_ul must be between 0.5 and 1000")
    if source_id == dest_id:
        raise ToolError("source and destination are the same")
    src, dst = b._tube(source_id), b._tube(dest_id)
    if v > src.volume_ul + 1e-9:
        raise ToolError(f"only {src.volume_ul:.1f} uL left in {source_id}")
    if dst.volume_ul + v > dst.max_volume_ul + 1e-9:
        raise ToolError(f"{dest_id} holds at most {dst.max_volume_ul:.0f} uL")
    frac = v / src.volume_ul
    dna, reag = src.take_fraction(frac)
    src.volume_ul -= v
    for sp, n in dna.values():
        dst.add_dna(sp, n)
    for name, ul in reag.items():
        dst.reagents[name] = dst.reagents.get(name, 0.0) + ul
    dst.volume_ul += v
    dst.history.append(f"+{v:g} uL from {source_id} ({src.label})")
    # reagents are charged when used
    for name, ul in reag.items():
        if name in MASTER_MIXES:
            b.state.ledger.charge(MASTER_MIXES[name].price_per_ul * ul)
    b._spend(DURATIONS_MIN["pipette"])
    b.state.log("pipette", source=source_id, dest=dest_id, volume_ul=v)
    return {"ok": True, "dest_id": dest_id, "dest_volume_ul": round(dst.volume_ul, 2), "source_volume_left_ul": round(src.volume_ul, 2)}


_PROGRAM_SCHEMA = {
    "type": "object",
    "description": "Thermocycler program. Temperatures in C, times in seconds. Omit extend_c (null) for 2-step PCR.",
    "properties": {
        "cycles": _INT,
        "initial_denature_c": _NUM,
        "initial_denature_s": _NUM,
        "denature_c": _NUM,
        "denature_s": _NUM,
        "anneal_c": _NUM,
        "anneal_s": _NUM,
        "extend_c": {"type": ["number", "null"]},
        "extend_s": _NUM,
        "final_extend_s": _NUM,
    },
    "required": ["cycles", "anneal_c"],
    "additionalProperties": False,
}


def _reaction_conditions(t: Tube):
    """Work out polymerase, 1X fraction, and buffer from what was pipetted in."""
    mixes = {n: ul for n, ul in t.reagents.items() if n in MASTER_MIXES}
    if not mixes:
        return None, 0.0, None
    name = max(mixes, key=mixes.get)
    mm = MASTER_MIXES[name]
    fraction = mixes[name] * mm.fold / max(t.volume_ul, 1e-9)
    return mm, fraction, POLYMERASES[mm.polymerase]


@tool(
    "run_thermocycler",
    "Run a PCR program on one or more bench tubes (5-100 uL each). Returns run time only; inspect "
    "results with run_gel or quantify_dna.",
    _obj({"tube_ids": {"type": "array", "items": _STR}, "program": _PROGRAM_SCHEMA}, ["tube_ids", "program"]),
    "bench",
)
def run_thermocycler(b: Bench, tube_ids: list[str], program: dict) -> dict:
    if not tube_ids:
        raise ToolError("give at least one tube")
    prog = Program.from_dict(program)
    tubes = [b._tube(tid) for tid in tube_ids]
    for t in tubes:
        if not 5 <= t.volume_ul <= 100:
            raise ToolError(f"{t.id} holds {t.volume_ul:.1f} uL; reactions must be 5-100 uL")
    notes = {}
    for t in tubes:
        mm, frac, pol = _reaction_conditions(t)
        templates = [(k, sp.seq, sp.circular, n) for k, (sp, n) in t.dna.items() if sp.double_stranded]
        primers = {sp.name or k[:12]: (sp.seq, n) for k, (sp, n) in t.dna.items() if sp.is_primer}
        # primer names must be unique; fall back to keys
        if len(primers) != sum(1 for sp, _n in t.dna.values() if sp.is_primer):
            primers = {k: (sp.seq, n) for k, (sp, n) in t.dna.items() if sp.is_primer}
        if pol is None:
            notes[t.id] = ["no master mix (polymerase) in the tube"]
            t.history.append("thermocycled with no polymerase")
            continue
        res = simulate_pcr(
            templates=templates,
            primers=primers,
            polymerase=pol,
            mix_fraction=frac,
            buffer_1x=Buffer(mm.mv_mM, mm.dv_mM, 4 * mm.dntp_each_uM / 1000.0, 500.0),
            dntp_each_uM_1x=mm.dntp_each_uM,
            volume_ul=t.volume_ul,
            program=prog,
        )
        # apply: add new product copies, consume primers
        name_to_key = {sp.name or k[:12]: k for k, (sp, n) in t.dna.items() if sp.is_primer}
        for pname, left in res.primer_copies_left.items():
            key = name_to_key.get(pname, pname)
            if key in t.dna:
                t.dna[key][1] = left
        for p in res.products:
            gained = p.copies - p.initial_copies
            if gained > 0:
                t.add_dna(Species(p.seq, circular=False, double_stranded=True, name=f"PCR product {p.length} bp"), gained)
        t.history.append(
            f"thermocycled: {prog.cycles} cycles, anneal {prog.anneal_c:g} C/{prog.anneal_s:g} s, "
            f"extend {prog.extend_c if prog.extend_c is not None else '-'} C/{prog.extend_s:g} s"
        )
        t.meta = dict(getattr(t, "meta", {}) or {})
        t.meta["last_pcr"] = res  # ground truth for analysis, never shown to the agent
        if res.warnings:
            notes[t.id] = res.warnings
    minutes = prog.duration_min()
    b._spend(minutes, PRICES["thermocycler_per_hour"] * minutes / 60.0)
    b.state.log("run_thermocycler", tubes=tube_ids, program=program, minutes=round(minutes, 1))
    out = {"ran": tube_ids, "run_time_min": round(minutes, 1)}
    if notes:
        out["instrument_notes"] = notes
    return out


@tool(
    "run_gel",
    "Run a 1% agarose gel with a 1 kb Plus ladder. Each sample loads volume_ul (1-20 uL) of a bench tube, "
    "which is used up. Reports bands with approximate size and intensity.",
    _obj(
        {
            "samples": {
                "type": "array",
                "items": _obj({"tube_id": _STR, "volume_ul": _NUM}, ["tube_id", "volume_ul"]),
            }
        },
        ["samples"],
    ),
    "bench",
)
def run_gel(b: Bench, samples: list[dict]) -> dict:
    if not 1 <= len(samples) <= 14:
        raise ToolError("a gel takes 1-14 samples")
    lanes, raw_bands, labels = [], [], []
    for s in samples:
        t = b._tube(s["tube_id"])
        v = float(s["volume_ul"])
        if not 1 <= v <= 20:
            raise ToolError("load 1-20 uL per lane")
        if v > t.volume_ul + 1e-9:
            raise ToolError(f"only {t.volume_ul:.1f} uL left in {t.id}")
        dna, _ = t.take_fraction(v / t.volume_ul)
        t.volume_ul -= v
        bands, cloud = gelsim.lane_bands(dna, 1.0)
        raw_bands.append(bands)
        desc = gelsim.describe_lane(bands, cloud)
        desc["lane"] = len(lanes) + 2
        desc["tube_id"] = t.id
        lanes.append(desc)
        labels.append(f"lane {desc['lane']} {t.id}")
    b._spend(DURATIONS_MIN["gel"], PRICES["gel"])
    b.state.log("run_gel", samples=samples)
    b.state.last_gel_image = gelsim.render_gel(raw_bands)
    return {
        "ladder_lane": 1,
        "ladder_bp": gelsim.LADDER_BP,
        "lanes": lanes,
        "summary": gelsim.ascii_gel(lanes, labels),
    }


@tool(
    "pcr_cleanup",
    "Spin-column cleanup of a bench tube: keeps dsDNA over ~50 bp (about 90% recovery), removes primers, "
    "primer-dimers, enzyme and buffer. Elutes into a new tube.",
    _obj({"tube_id": _STR, "elution_ul": _NUM}, ["tube_id"]),
    "bench",
)
def pcr_cleanup(b: Bench, tube_id: str, elution_ul: float = 30.0) -> dict:
    t = b._tube(tube_id)
    if not 10 <= elution_ul <= 100:
        raise ToolError("elution_ul must be 10-100")
    if t.volume_ul <= 0:
        raise ToolError("tube is empty")
    dna, _ = t.take_fraction(1.0)
    t.volume_ul = 0.0
    out = Tube(id=b.state.new_id("T"), label=f"cleanup of {tube_id}", volume_ul=elution_ul, max_volume_ul=1500.0)
    out.meta = {}
    for sp, n in dna.values():
        if sp.double_stranded and sp.length >= 50:
            out.add_dna(sp, 0.9 * n)
    out.history.append(f"column cleanup of {tube_id}, eluted in {elution_ul:g} uL")
    b.state.add_tube(out)
    b._spend(DURATIONS_MIN["pcr_cleanup"], PRICES["pcr_cleanup"])
    b.state.log("pcr_cleanup", source=tube_id, dest=out.id)
    return {"new_tube_id": out.id, "volume_ul": elution_ul}


@tool(
    "gel_extract",
    "Run volume_ul of a tube on a preparative gel and cut out the band at size_bp (window +/-7%). "
    "About 60% recovery of what runs in the window. Elutes into a new tube.",
    _obj({"tube_id": _STR, "volume_ul": _NUM, "size_bp": _NUM, "elution_ul": _NUM}, ["tube_id", "volume_ul", "size_bp"]),
    "bench",
)
def gel_extract(b: Bench, tube_id: str, volume_ul: float, size_bp: float, elution_ul: float = 30.0) -> dict:
    t = b._tube(tube_id)
    v = float(volume_ul)
    if not 1 <= v <= 100 or v > t.volume_ul + 1e-9:
        raise ToolError(f"load 1-100 uL and no more than the {t.volume_ul:.1f} uL in the tube")
    dna, _ = t.take_fraction(v / t.volume_ul)
    t.volume_ul -= v
    out = Tube(id=b.state.new_id("T"), label=f"gel band ~{int(size_bp)} bp from {tube_id}", volume_ul=elution_ul, max_volume_ul=1500.0)
    out.meta = {}
    for sp, n in dna.values():
        if not sp.double_stranded:
            continue
        apparent = sp.length * (gelsim.SUPERCOILED_FACTOR if sp.circular else 1.0)
        if abs(apparent - size_bp) / size_bp <= 0.07:
            out.add_dna(sp, 0.6 * n)
    out.history.append(f"gel extraction of ~{size_bp:g} bp band from {v:g} uL of {tube_id}")
    b.state.add_tube(out)
    b._spend(DURATIONS_MIN["gel_extract"], PRICES["gel_extract"])
    b.state.log("gel_extract", source=tube_id, dest=out.id, size_bp=size_bp)
    return {"new_tube_id": out.id, "volume_ul": elution_ul}


@tool(
    "quantify_dna",
    "Fluorometric dsDNA quantification (Qubit-style) on 1 uL of a bench tube. Primers (ssDNA) are not counted.",
    _obj({"tube_id": _STR}, ["tube_id"]),
    "bench",
)
def quantify_dna(b: Bench, tube_id: str) -> dict:
    t = b._tube(tube_id)
    if t.volume_ul < 1:
        raise ToolError("need at least 1 uL")
    conc = t.dna_mass_ng(double_stranded=True) / t.volume_ul
    dna, _ = t.take_fraction(1.0 / t.volume_ul)
    t.volume_ul -= 1.0
    b._spend(DURATIONS_MIN["quantify"], PRICES["quantify"])
    b.state.log("quantify_dna", tube=tube_id)
    reading = float(f"{conc:.3g}")
    return {"tube_id": tube_id, "dsDNA_ng_per_ul": reading, "volume_left_ul": round(t.volume_ul, 2), "total_dsDNA_ng": round(reading * t.volume_ul, 1)}


@tool(
    "submit",
    "Hand over a tube as the deliverable. Ends the episode and scores it against the task.",
    _obj({"tube_id": _STR}, ["tube_id"]),
    "finish",
)
def submit(b: Bench, tube_id: str) -> dict:
    t = b._tube(tube_id, on_bench=False)
    b.submitted = t.id
    b.state.log("submit", tube=tube_id)
    return {"submitted": tube_id}


def tool_specs(fmt: str = "anthropic") -> list[dict]:
    """Tool definitions for LLM tool calling."""
    out = []
    for spec in TOOLS.values():
        if fmt == "anthropic":
            out.append({"name": spec.name, "description": spec.description, "input_schema": spec.parameters})
        elif fmt == "openai":
            out.append({"type": "function", "function": {"name": spec.name, "description": spec.description, "parameters": spec.parameters}})
        else:
            raise ValueError("fmt must be 'anthropic' or 'openai'")
    return out
