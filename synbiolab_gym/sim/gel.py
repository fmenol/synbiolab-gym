"""Agarose gel and DNA quantification readouts.

The gel reports what a person would read off a gel image: bands with an
approximate size (read against a ladder) and a qualitative intensity. The exact
identity of a band is never revealed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..seqtools import copies_to_ng

LADDER_BP = [100, 200, 300, 400, 500, 650, 850, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000]
DETECTION_NG = 1.0  # SYBR Safe / EtBr per band, roughly
RESOLUTION = 0.05  # bands within 5% of size merge on a 1% gel
SUPERCOILED_FACTOR = 0.7  # supercoiled plasmid runs ahead of its linear size


@dataclass
class Band:
    apparent_bp: float
    ng: float
    keys: list[str]

    def intensity(self) -> str:
        if self.ng < 10:
            return "faint"
        if self.ng < 50:
            return "moderate"
        if self.ng < 200:
            return "strong"
        return "very strong (saturated)"


def _read_size(bp: float) -> int:
    """Size as read by eye against a ladder: about 2 significant figures."""
    if bp < 100:
        return int(round(bp / 5.0) * 5)
    if bp < 1000:
        return int(round(bp / 10.0) * 10)
    return int(round(bp / 50.0) * 50)


def lane_bands(dna: dict[str, list], loaded_fraction: float) -> tuple[list[Band], bool]:
    """Bands for one lane. Returns (visible bands, primer cloud visible)."""
    raw: list[Band] = []
    primer_ng = 0.0
    for key, (sp, copies) in dna.items():
        ng = copies_to_ng(copies * loaded_fraction, sp.length, sp.double_stranded)
        if not sp.double_stranded:
            primer_ng += ng
            continue
        size = sp.length * (SUPERCOILED_FACTOR if sp.circular else 1.0)
        raw.append(Band(size, ng, [key]))
    raw.sort(key=lambda b: -b.apparent_bp)
    merged: list[Band] = []
    for b in raw:
        if merged and abs(merged[-1].apparent_bp - b.apparent_bp) / merged[-1].apparent_bp < RESOLUTION:
            m = merged[-1]
            tot = m.ng + b.ng
            m.apparent_bp = (m.apparent_bp * m.ng + b.apparent_bp * b.ng) / max(tot, 1e-12)
            m.ng = tot
            m.keys += b.keys
        else:
            merged.append(b)
    visible = [b for b in merged if b.ng >= DETECTION_NG]
    # ssDNA stains weakly; a large excess shows as a diffuse front below 50 bp
    return visible, primer_ng > 20 * DETECTION_NG


def describe_lane(bands: list[Band], primer_cloud: bool) -> dict:
    return {
        "bands": [
            {"approx_size_bp": _read_size(b.apparent_bp), "intensity": b.intensity(), "approx_ng": _round_ng(b.ng)}
            for b in bands
        ],
        "primer_front_below_50bp": primer_cloud,
    }


def _round_ng(ng: float) -> float:
    """Band mass estimated from intensity against the ladder: ~1 significant figure."""
    if ng <= 0:
        return 0.0
    mag = 10 ** math.floor(math.log10(ng))
    return float(round(ng / mag) * mag)


def render_gel(lanes: list[list[Band]], height: int = 240, lane_w: int = 28) -> np.ndarray:
    """A simple RGB image of the gel (ladder in lane 0) for rgb_array rendering."""
    n = len(lanes) + 1
    img = np.zeros((height, n * lane_w + lane_w, 3), dtype=np.uint8)
    img[:] = (18, 18, 30)

    def y_of(bp: float) -> int:
        # migration ~ linear in log(size) between 50 bp and 12 kb
        lo, hi = math.log10(50), math.log10(12000)
        frac = (hi - math.log10(min(max(bp, 50), 12000))) / (hi - lo)
        return int(12 + frac * (height - 24))

    def draw(lane: int, bp: float, ng: float) -> None:
        x0 = lane_w // 2 + lane * lane_w + 3
        y = y_of(bp)
        level = int(min(255, 60 + 60 * math.log10(max(ng, 1.0))))
        img[max(y - 1, 0) : y + 2, x0 : x0 + lane_w - 6] = (level // 3, level, level // 3)

    for bp in LADDER_BP:
        draw(0, bp, 30.0)
    for i, bands in enumerate(lanes, start=1):
        for b in bands:
            draw(i, b.apparent_bp, b.ng)
    return img


def ascii_gel(lane_descriptions: list[dict], labels: list[str]) -> str:
    lines = []
    for lab, desc in zip(labels, lane_descriptions):
        parts = [f"{b['approx_size_bp']} bp ({b['intensity']})" for b in desc["bands"]] or ["no bands"]
        if desc.get("primer_front_below_50bp"):
            parts.append("primer front <50 bp")
        lines.append(f"{lab}: " + ", ".join(parts))
    return "\n".join(lines)
