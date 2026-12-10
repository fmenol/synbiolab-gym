"""Small sequence and unit helpers shared by all simulators."""

from __future__ import annotations

import math

from Bio.Seq import Seq

AVOGADRO = 6.02214076e23
DS_BP_MASS = 650.0  # g/mol per base pair of dsDNA (average)
SS_NT_MASS = 330.0  # g/mol per nucleotide of ssDNA (average)

_VALID = set("ACGT")


def clean(seq: str) -> str:
    """Upper-case a DNA sequence and reject anything that is not ACGT."""
    s = "".join(seq.split()).upper()
    bad = set(s) - _VALID
    if bad:
        raise ValueError(f"sequence contains non-ACGT characters: {sorted(bad)}")
    return s


def revcomp(seq: str) -> str:
    return str(Seq(seq).reverse_complement())


def gc_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq)


def canonical_key(seq: str, circular: bool, double_stranded: bool) -> str:
    """Identity of a molecule independent of which strand or rotation is written.

    Linear dsDNA: the lexicographically smaller of the two strands.
    Circular dsDNA: the smallest rotation of either strand.
    ssDNA: the sequence itself.
    """
    if not double_stranded:
        return "ss:" + seq
    if circular:
        cands = []
        for s in (seq, revcomp(seq)):
            doubled = s + s
            cands.append(min(doubled[i : i + len(s)] for i in range(len(s))))
        return "dsc:" + min(cands)
    return "ds:" + min(seq, revcomp(seq))


def copies_to_ng(copies: float, length: int, double_stranded: bool = True) -> float:
    mw = length * (DS_BP_MASS if double_stranded else SS_NT_MASS)
    return copies * mw / AVOGADRO * 1e9


def ng_to_copies(ng: float, length: int, double_stranded: bool = True) -> float:
    mw = length * (DS_BP_MASS if double_stranded else SS_NT_MASS)
    return ng * 1e-9 / mw * AVOGADRO


def um_ul_to_copies(conc_um: float, vol_ul: float) -> float:
    return conc_um * 1e-6 * vol_ul * 1e-6 * AVOGADRO


def copies_to_um(copies: float, vol_ul: float) -> float:
    if vol_ul <= 0:
        return 0.0
    return copies / AVOGADRO / (vol_ul * 1e-6) * 1e6


def logistic(x: float) -> float:
    if x > 50:
        return 1.0
    if x < -50:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def duplex_melting_temp(seq: str, mv_mM: float, dv_mM: float, dntp_mM: float) -> float:
    """Melting temperature of a long dsDNA (Marmur-Doty style, salt corrected).

    Divalent cations are folded into an equivalent monovalent concentration
    (von Ahsen et al. 2001): Na_eq = Na + 120 * sqrt(Mg - dNTP).
    """
    free_mg = max(dv_mM - dntp_mM, 0.0)
    na_eq_M = (mv_mM + 120.0 * math.sqrt(free_mg)) / 1000.0
    na_eq_M = max(na_eq_M, 1e-4)
    n = max(len(seq), 1)
    return 81.5 + 16.6 * math.log10(na_eq_M) + 41.0 * gc_fraction(seq) - 675.0 / n
