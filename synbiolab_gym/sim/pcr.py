"""Deterministic, cycle-by-cycle PCR simulator.

Model summary (see docs/DESIGN.md for the full write-up):

1. Every primer is scanned against both strands of every dsDNA species in the
   tube. A site needs a near-perfect 3' anchor; the annealed stretch extends
   5'-wards until two adjacent mismatches. 5' tails hang off.
2. The site Tm comes from primer3 nearest-neighbour thermodynamics in the
   reaction buffer, so mismatches lower it naturally.
3. Any right-pointing site paired with any left-pointing site within the
   polymerase's reach makes a product: primer1 + template between the sites +
   revcomp(primer2). Mispriming and single-primer products fall out of this.
4. Primer-dimers are seeded from 3'-complementary primer pairs.
5. Each cycle, each product grows by an efficiency that multiplies denaturation,
   annealing of both primers, extension completeness and resource saturation;
   new copies are also seeded linearly from the original template.
6. Products compete for primers, dNTPs and polymerase capacity (plateau).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import primer3

from ..reagents import Polymerase
from ..seqtools import (
    AVOGADRO,
    copies_to_ng,
    duplex_melting_temp,
    logistic,
    revcomp,
)

ANCHOR_LEN = 10  # 3'-terminal nt that must (almost) match for extension
ANCHOR_MAX_MM = 1
ANCHOR_CLEAN_3P = 2  # last N nt must match perfectly
MIN_SITE_TM = 20.0  # sites weaker than this are ignored
ANNEAL_WIDTH_C = 1.5  # logistic width of the binding curve
# Priming stays efficient a few degrees above the equilibrium Tm, because a
# polymerase only needs a short-lived duplex to start extending. Chosen so the
# vendor rule for Q5 (Ta = Tm + 3 C) gives ~90% priming per primer.
PRIMING_MARGIN_C = 6.0
DENAT_MARGIN_C = 6.0
DENAT_WIDTH_C = 2.0
EXT_TEMP_WIDTH_C = 12.0
DIMER_SEED_RATE = 1e-7  # per cycle, per primer molecule, when the overlap is bound
DIMER_RT_SEED_RATE = 1e-6  # during room-temperature setup, non-hot-start only
MIN_DIMER_OVERLAP = 4

_ENC = {"A": 0, "C": 1, "G": 2, "T": 3}


def _encode(seq: str) -> np.ndarray:
    return np.frombuffer(seq.encode(), dtype=np.uint8)


# ----------------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Buffer:
    mv_mM: float
    dv_mM: float
    dntp_mM: float  # total dNTP (all four)
    primer_nM: float  # per primer, for Tm


@dataclass(frozen=True)
class BindingSite:
    primer: str  # primer name
    primer_seq: str
    template_key: str
    strand: int  # +1: primer matches top strand, extends right; -1: extends left
    pos3: int  # top-strand coordinate of the base just after (+1) / at (-1) the 3' end
    anneal_len: int
    mismatches: int
    tm: float

    def describe(self) -> dict:
        return {
            "primer": self.primer,
            "strand": "+" if self.strand > 0 else "-",
            "position_3prime": self.pos3,
            "annealed_nt": self.anneal_len,
            "mismatches": self.mismatches,
            "tm_c": round(self.tm, 1),
        }


@dataclass
class Program:
    """Thermocycler program. Temperatures in C, times in s."""

    cycles: int
    denature_c: float = 98.0
    denature_s: float = 10.0
    anneal_c: float = 60.0
    anneal_s: float = 20.0
    extend_c: float | None = 72.0
    extend_s: float = 30.0
    initial_denature_c: float = 98.0
    initial_denature_s: float = 30.0
    final_extend_s: float = 120.0
    ramp_c_per_s: float = 3.0

    @classmethod
    def from_dict(cls, d: dict) -> "Program":
        p = dict(d)
        out = cls(cycles=int(p.pop("cycles")))
        for k, v in p.items():
            if not hasattr(out, k):
                raise ValueError(f"unknown program field '{k}'")
            setattr(out, k, None if v is None else float(v))
        if not 1 <= out.cycles <= 60:
            raise ValueError("cycles must be between 1 and 60")
        for name in ("denature_c", "anneal_c", "initial_denature_c"):
            if not 4.0 <= getattr(out, name) <= 100.0:
                raise ValueError(f"{name} must be between 4 and 100 C")
        if out.extend_c is not None and not 4.0 <= out.extend_c <= 100.0:
            raise ValueError("extend_c must be between 4 and 100 C")
        return out

    def duration_min(self) -> float:
        ramp = self.ramp_c_per_s
        ext_c = self.extend_c if self.extend_c is not None else self.anneal_c
        per_cycle = (
            self.denature_s
            + self.anneal_s
            + (self.extend_s if self.extend_c is not None else 0.0)
            + abs(self.denature_c - self.anneal_c) / ramp
            + abs(ext_c - self.anneal_c) / ramp
            + abs(self.denature_c - ext_c) / ramp
        )
        total_s = self.initial_denature_s + self.cycles * per_cycle + self.final_extend_s + 120.0
        return total_s / 60.0


@dataclass
class Product:
    key: str
    seq: str
    fwd: str
    rev: str
    kind: str  # "amplicon" or "primer-dimer"
    tm_fwd_site: float
    tm_rev_site: float
    tm_fwd_full: float
    tm_rev_full: float
    template_key: str | None
    copies: float = 0.0
    initial_copies: float = 0.0  # copies already in the tube before cycling
    seed_eff: float = 0.0  # last-cycle efficiency from the original template
    amp_eff: float = 0.0  # last-cycle efficiency on its own product

    @property
    def length(self) -> int:
        return len(self.seq)


@dataclass
class PCRResult:
    products: list[Product]
    primer_copies_left: dict[str, float]
    trace: dict[str, list[float]]  # product key -> copies after each cycle
    duration_min: float
    warnings: list[str] = field(default_factory=list)
    error_free_fraction: dict[str, float] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Thermodynamics helpers
# ----------------------------------------------------------------------------


def primer_tm(seq: str, buf: Buffer, offset: float = 0.0) -> float:
    return (
        primer3.calc_tm(
            seq[-60:],
            mv_conc=buf.mv_mM,
            dv_conc=buf.dv_mM,
            dntp_conc=buf.dntp_mM,
            dna_conc=buf.primer_nM,
        )
        + offset
    )


def duplex_tm(primer_part: str, template_part_top: str, buf: Buffer, offset: float = 0.0) -> float:
    """Tm of primer_part annealed to the strand complementary to template_part_top."""
    if primer_part == template_part_top:
        return primer_tm(primer_part, buf, offset)
    res = primer3.calc_heterodimer(
        primer_part[-60:],
        revcomp(template_part_top)[:60],
        mv_conc=buf.mv_mM,
        dv_conc=buf.dv_mM,
        dntp_conc=buf.dntp_mM,
        dna_conc=buf.primer_nM,
    )
    if not res.structure_found:
        return -100.0
    return res.tm + offset


def anneal_fraction(ta: float, tm: float) -> float:
    return logistic((tm + PRIMING_MARGIN_C - ta) / ANNEAL_WIDTH_C)


# ----------------------------------------------------------------------------
# Binding-site search
# ----------------------------------------------------------------------------


def _scan_strand(primer: str, strand_seq: str) -> list[tuple[int, int, int]]:
    """Find 3'-anchored matches of primer on one strand written 5'->3'.

    Returns (end_index_exclusive, annealed_len, mismatches) with indices in
    strand_seq coordinates; the primer's 3' end sits at end_index - 1.
    """
    a = min(ANCHOR_LEN, len(primer))
    if len(strand_seq) < a:
        return []
    arr = _encode(strand_seq)
    anchor = _encode(primer[-a:])
    win = np.lib.stride_tricks.sliding_window_view(arr, a)
    mism = win != anchor
    total_mm = mism.sum(axis=1)
    clean_3p = ~mism[:, a - ANCHOR_CLEAN_3P :].any(axis=1)
    hits = np.nonzero((total_mm <= ANCHOR_MAX_MM) & clean_3p)[0]
    out = []
    for start in hits:
        end = int(start) + a
        # extend 5'-wards while the primer keeps matching (stop at 2 adjacent mismatches)
        mm = int(total_mm[start])
        length = a
        consecutive = 0
        last_good_len, last_good_mm = a, mm
        pi = len(primer) - a - 1
        ti = end - a - 1
        while pi >= 0 and ti >= 0:
            if primer[pi] == strand_seq[ti]:
                consecutive = 0
                length += 1
                last_good_len, last_good_mm = length, mm
            else:
                consecutive += 1
                mm += 1
                length += 1
                if consecutive >= 2:
                    break
            pi -= 1
            ti -= 1
        out.append((end, last_good_len, last_good_mm))
    return out


def find_binding_sites(
    primer_name: str,
    primer_seq: str,
    template_seq: str,
    template_key: str,
    circular: bool,
    buf: Buffer,
    tm_offset: float = 0.0,
) -> list[BindingSite]:
    L = len(template_seq)
    pad = min(len(primer_seq), L) if circular else 0
    top = template_seq + template_seq[:pad]
    bottom = revcomp(top)  # 5'->3' of the bottom strand
    sites: dict[tuple[int, int], BindingSite] = {}

    for strand, s in ((+1, top), (-1, bottom)):
        for end, k, mm in _scan_strand(primer_seq, s):
            if strand > 0:
                pos3 = end % L if circular else end  # top coordinate after the 3' end
                region = s[end - k : end]
                if not circular and end > L:
                    continue
            else:
                # primer 3' end sits at bottom index end-1 -> top coordinate:
                top_index_of_3p = len(top) - end  # top index paired with bottom[end-1]
                if circular:
                    pos3 = top_index_of_3p % L
                else:
                    pos3 = top_index_of_3p
                region = s[end - k : end]
                if not circular and top_index_of_3p < 0:
                    continue
            tm = duplex_tm(primer_seq[-k:], region, buf, tm_offset)
            if tm < MIN_SITE_TM:
                continue
            site = BindingSite(primer_name, primer_seq, template_key, strand, pos3, k, mm, tm)
            sites[(strand, pos3)] = site
    return list(sites.values())


# ----------------------------------------------------------------------------
# Product enumeration
# ----------------------------------------------------------------------------


def _region(template: str, circular: bool, a: int, b: int) -> str | None:
    """Top-strand sequence from coordinate a (inclusive) to b (exclusive)."""
    L = len(template)
    if not circular:
        if b < a:
            return None
        return template[a:b]
    d = (b - a) % L
    doubled = template + template
    return doubled[a : a + d]


def enumerate_products(
    template_seq: str,
    template_key: str,
    circular: bool,
    sites: list[BindingSite],
    max_len: int,
) -> list[tuple[BindingSite, BindingSite, str]]:
    fwd_sites = [s for s in sites if s.strand > 0]
    rev_sites = [s for s in sites if s.strand < 0]
    out = []
    for f in fwd_sites:
        for r in rev_sites:
            # forward 3' end is just before top index f.pos3; reverse primer's
            # 3' end pairs with top index r.pos3 (its annealed region runs right).
            a = f.pos3
            b = r.pos3
            if not circular and b < a:
                continue
            mid = _region(template_seq, circular, a, b)
            if mid is None:
                continue
            length = len(f.primer_seq) + len(mid) + len(r.primer_seq)
            if length > max_len:
                continue
            seq = f.primer_seq + mid + revcomp(r.primer_seq)
            out.append((f, r, seq))
    return out


def dimer_products(primers: dict[str, str]) -> list[tuple[str, str, str, int]]:
    """3'-complementary primer pairs: (p1, p2, product seq, overlap)."""
    out = []
    names = sorted(primers)
    for i, n1 in enumerate(names):
        for n2 in names[i:]:
            p1, p2 = primers[n1], primers[n2]
            rc2 = revcomp(p2)
            best = None
            for k in range(min(len(p1), len(p2), 16), MIN_DIMER_OVERLAP - 1, -1):
                idx = rc2.find(p1[-k:])
                if idx >= 0:
                    best = (k, idx)
                    break
            if best is None:
                continue
            k, idx = best
            seq = p1 + rc2[idx + k :]
            if len(seq) <= max(len(p1), len(p2)):
                continue
            out.append((n1, n2, seq, k))
    return out


# ----------------------------------------------------------------------------
# Main simulation
# ----------------------------------------------------------------------------


def simulate_pcr(
    templates: list[tuple[str, str, bool, float]],  # (key, seq, circular, copies)
    primers: dict[str, tuple[str, float]],  # name -> (seq, copies)
    polymerase: Polymerase,
    mix_fraction: float,  # 1.0 = 1X master mix
    buffer_1x: Buffer,
    dntp_each_uM_1x: float,
    volume_ul: float,
    program: Program,
) -> PCRResult:
    warnings: list[str] = []
    mf = max(mix_fraction, 0.0)
    if mf < 0.5:
        warnings.append(f"master mix at {mf:.2f}X: polymerase and buffer are too dilute")
    if mf > 1.5:
        warnings.append(f"master mix at {mf:.2f}X: excess Mg2+ and enzyme reduce specificity")

    primer_uM = {n: c / AVOGADRO / (volume_ul * 1e-6) * 1e6 for n, (s, c) in primers.items()}
    mean_primer_nM = 1000.0 * (sum(primer_uM.values()) / max(len(primer_uM), 1))
    buf = Buffer(
        mv_mM=buffer_1x.mv_mM * mf,
        dv_mM=buffer_1x.dv_mM * mf,
        dntp_mM=4 * dntp_each_uM_1x * mf / 1000.0,
        primer_nM=max(mean_primer_nM, 1.0),
    )
    offset = polymerase.tm_offset_c
    # Off-optimum buffer strength lowers efficiency; too much Mg2+ widens binding.
    buffer_factor = min(1.0, mf / 1.0) if mf < 1.0 else max(0.6, 1.0 - 0.4 * (mf - 1.0))
    anneal_width_scale = 1.0 + max(0.0, mf - 1.0)

    def f_ann(ta: float, tm: float) -> float:
        return logistic((tm + PRIMING_MARGIN_C - ta) / (ANNEAL_WIDTH_C * anneal_width_scale))

    ta = program.anneal_c
    # --- extension capacity per cycle (nt)
    def rate_at(temp: float) -> float:
        return polymerase.rate_nt_s * math.exp(-(((temp - polymerase.ext_opt_c) / EXT_TEMP_WIDTH_C) ** 2))

    ext_nt = rate_at(ta) * program.anneal_s * 0.5
    if program.extend_c is not None:
        ext_nt += rate_at(program.extend_c) * program.extend_s
    anneal_time_factor = 1.0 - math.exp(-program.anneal_s / 3.0)
    denat_time_factor = 1.0 - math.exp(-program.denature_s / 2.0)

    def f_den(seq: str) -> float:
        tm_melt = duplex_melting_temp(seq, buf.mv_mM, buf.dv_mM, buf.dntp_mM)
        return logistic((program.denature_c - (tm_melt + DENAT_MARGIN_C)) / DENAT_WIDTH_C) * denat_time_factor

    def f_ext(length: int) -> float:
        if length > polymerase.max_product_bp:
            return 0.0
        return min(1.0, ext_nt / max(length, 1))

    # --- products from every template
    products: dict[str, Product] = {}
    seeds: dict[str, list[tuple[str, float]]] = {}  # product key -> [(template key, seed eff)]
    from ..lab import Species  # local import to avoid a cycle

    for tkey, tseq, circ, tcopies in templates:
        all_sites: list[BindingSite] = []
        for pname, (pseq, _c) in primers.items():
            all_sites += find_binding_sites(pname, pseq, tseq, tkey, circ, buf, offset)
        for f, r, seq in enumerate_products(tseq, tkey, circ, all_sites, polymerase.max_product_bp):
            pkey = Species(seq).key
            tm_ff = primer_tm(f.primer_seq, buf, offset)
            tm_rf = primer_tm(r.primer_seq, buf, offset)
            seed = (
                polymerase.e_max
                * buffer_factor
                * f_den(tseq)
                * f_ann(ta, f.tm)
                * f_ann(ta, r.tm)
                * f_ext(len(seq))
                * anneal_time_factor
            )
            if pkey not in products:
                products[pkey] = Product(
                    key=pkey,
                    seq=seq,
                    fwd=f.primer,
                    rev=r.primer,
                    kind="amplicon",
                    tm_fwd_site=f.tm,
                    tm_rev_site=r.tm,
                    tm_fwd_full=tm_ff,
                    tm_rev_full=tm_rf,
                    template_key=tkey,
                )
            seeds.setdefault(pkey, []).append((tkey, seed))
            # template already identical to the product: it is the product
            if pkey == tkey:
                products[pkey].copies += tcopies
                products[pkey].initial_copies += tcopies

    # --- primer-dimers
    prim_seqs = {n: s for n, (s, _c) in primers.items()}
    dimer_seed: dict[str, float] = {}
    for n1, n2, seq, k in dimer_products(prim_seqs):
        pkey = Species(seq).key
        if pkey in products:
            continue
        tm_overlap = primer_tm(prim_seqs[n1][-k:], buf, offset)
        products[pkey] = Product(
            key=pkey,
            seq=seq,
            fwd=n1,
            rev=n2,
            kind="primer-dimer",
            tm_fwd_site=tm_overlap,
            tm_rev_site=tm_overlap,
            tm_fwd_full=primer_tm(prim_seqs[n1], buf, offset),
            tm_rev_full=primer_tm(prim_seqs[n2], buf, offset),
            template_key=None,
        )
        n_min = min(primers[n1][1], primers[n2][1])
        dimer_seed[pkey] = DIMER_SEED_RATE * n_min * f_ann(ta, tm_overlap) * buffer_factor
        if not polymerase.hot_start:
            products[pkey].copies += DIMER_RT_SEED_RATE * n_min * f_ann(25.0, tm_overlap)

    # --- resources
    primer_left = {n: float(c) for n, (s, c) in primers.items()}
    primer_start = dict(primer_left)
    dntp_nt_total = 4 * dntp_each_uM_1x * mf * 1e-6 * volume_ul * 1e-6 * AVOGADRO
    dntp_nt_used = 0.0
    cap_bp = (
        polymerase.plateau_ug_per_50ul
        * 1e-6
        * min(mf, 1.0)
        * (volume_ul / 50.0)
        / 650.0
        * AVOGADRO
    )
    template_copies = {tkey: c for tkey, _s, _circ, c in templates}

    trace: dict[str, list[float]] = {k: [] for k in products}
    if mf <= 0.0 or polymerase is None:
        warnings.append("no polymerase in the tube: nothing amplified")
        cycles = 0
    else:
        cycles = program.cycles

    if program.initial_denature_c < 90 or program.initial_denature_s < 5:
        warnings.append("short or cool initial denaturation: first cycles are inefficient")
        first_cycle_factor = 0.5
    else:
        first_cycle_factor = 1.0

    total_bp = sum(p.copies * p.length for p in products.values())
    for cycle in range(cycles):
        sat_global = max(total_bp / cap_bp if cap_bp > 0 else 1.0, dntp_nt_used / max(dntp_nt_total, 1.0))
        new_copies: dict[str, float] = {}
        for pkey, p in products.items():
            pf = primer_left.get(p.fwd, 0.0) / max(primer_start.get(p.fwd, 1.0), 1.0)
            pr = primer_left.get(p.rev, 0.0) / max(primer_start.get(p.rev, 1.0), 1.0)
            sat = max(sat_global, 1.0 - min(pf, pr))
            growth = max(0.0, 1.0 - sat)
            amp = (
                polymerase.e_max
                * buffer_factor
                * f_den(p.seq)
                * f_ann(ta, p.tm_fwd_full)
                * f_ann(ta, p.tm_rev_full)
                * f_ext(p.length)
                * anneal_time_factor
            )
            if cycle == 0:
                amp *= first_cycle_factor
            p.amp_eff = amp
            dn = p.copies * amp * growth
            if p.kind == "amplicon":
                seed_total = 0.0
                for tkey, seff in seeds.get(pkey, []):
                    if tkey == pkey:
                        continue
                    seed_total += template_copies.get(tkey, 0.0) * seff
                p.seed_eff = max((s for _t, s in seeds.get(pkey, [])), default=0.0)
                dn += seed_total * growth * (first_cycle_factor if cycle == 0 else 1.0)
            else:
                dn += dimer_seed.get(pkey, 0.0) * growth
            # cannot use more primer than is left
            dn = min(dn, primer_left.get(p.fwd, 0.0), primer_left.get(p.rev, 0.0))
            new_copies[pkey] = max(dn, 0.0)
        for pkey, dn in new_copies.items():
            p = products[pkey]
            p.copies += dn
            primer_left[p.fwd] = max(primer_left.get(p.fwd, 0.0) - dn, 0.0)
            if p.rev != p.fwd:
                primer_left[p.rev] = max(primer_left.get(p.rev, 0.0) - dn, 0.0)
            else:
                primer_left[p.fwd] = max(primer_left.get(p.fwd, 0.0) - dn, 0.0)
            total_bp += dn * p.length
            dntp_nt_used += 2 * dn * p.length
        for pkey, p in products.items():
            trace[pkey].append(p.copies)

    # fidelity: expected fraction of error-free molecules
    error_free = {}
    for pkey, p in products.items():
        base = sum(template_copies.get(t, 0.0) for t, _s in seeds.get(pkey, [])) or 1.0
        doublings = math.log2(1.0 + p.copies / base) if p.copies > 0 else 0.0
        error_free[pkey] = math.exp(-polymerase.error_rate * p.length * doublings)

    kept = [p for p in products.values() if p.copies >= 1.0]
    kept.sort(key=lambda p: -copies_to_ng(p.copies, p.length))
    return PCRResult(
        products=kept,
        primer_copies_left=primer_left,
        trace={p.key: trace[p.key] for p in kept},
        duration_min=program.duration_min(),
        warnings=warnings,
        error_free_fraction={p.key: error_free[p.key] for p in kept},
    )
