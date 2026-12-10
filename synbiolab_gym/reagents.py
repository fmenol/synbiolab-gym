"""Reagent and polymerase catalogue.

Numbers are literature-typical values for v1, not fitted to data. Each entry
says where the value comes from in spirit so it can be calibrated later.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Polymerase:
    name: str
    rate_nt_s: float  # extension rate at optimum temperature
    max_product_bp: int  # longest product amplified efficiently
    e_max: float  # best-case per-cycle efficiency
    error_rate: float  # errors per bp per doubling
    hot_start: bool
    tm_offset_c: float  # buffer-specific duplex stabilisation added to primer3 Tm
    ext_opt_c: float = 72.0
    plateau_ug_per_50ul: float = 3.0  # practical yield ceiling of a 50 uL 1X reaction


POLYMERASES: dict[str, Polymerase] = {
    # Taq: ~1 kb/min, error ~2e-5 (Cline et al. 1996), Ta usually Tm - 5 C.
    "Taq": Polymerase(
        name="Taq",
        rate_nt_s=1000 / 60,
        max_product_bp=5000,
        e_max=0.90,
        error_rate=2e-5,
        hot_start=False,
        tm_offset_c=0.0,
        plateau_ug_per_50ul=2.0,
    ),
    # Q5 / Phusion-like: 20-30 s/kb, error ~5e-7, Ta = Tm + 3 C in the vendor's
    # calculator; the high-salt buffer is approximated by +3 C on primer3's Tm.
    "Q5": Polymerase(
        name="Q5",
        rate_nt_s=3000 / 60,
        max_product_bp=20000,
        e_max=0.95,
        error_rate=5e-7,
        hot_start=True,
        tm_offset_c=3.0,
        plateau_ug_per_50ul=4.0,
    ),
}


@dataclass(frozen=True)
class MasterMix:
    """A 2X master mix: at 1X it supplies this buffer and polymerase."""

    name: str
    polymerase: str
    fold: float  # 2.0 for a 2X mix
    mv_mM: float  # monovalent salt at 1X
    dv_mM: float  # Mg2+ at 1X
    dntp_each_uM: float  # each dNTP at 1X
    price_per_ul: float  # GBP


MASTER_MIXES: dict[str, MasterMix] = {
    "Q5_2X_MM": MasterMix("Q5_2X_MM", "Q5", 2.0, 50.0, 2.0, 200.0, 0.12),
    "Taq_2X_MM": MasterMix("Taq_2X_MM", "Taq", 2.0, 50.0, 1.5, 200.0, 0.03),
}

# Simple price list (GBP) and durations (minutes) for bench operations.
PRICES = {
    "oligo_per_nt": 0.25,
    "tube": 0.05,
    "gel": 3.0,
    "pcr_cleanup": 2.0,
    "gel_extract": 3.5,
    "quantify": 1.0,
    "thermocycler_per_hour": 0.5,
}

DURATIONS_MIN = {
    "retrieve": 2.0,
    "pipette": 0.5,
    "new_tube": 0.2,
    "gel": 50.0,
    "pcr_cleanup": 15.0,
    "gel_extract": 45.0,
    "quantify": 5.0,
    "order_oligo": 2.0,
    "oligo_delivery": 24 * 60.0,
    "analysis": 0.0,
}
