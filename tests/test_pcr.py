import numpy as np
import pytest
from pydna.amplify import pcr as pydna_pcr
from pydna.dseqrecord import Dseqrecord

from synbiolab_gym.lab import Species
from synbiolab_gym.reagents import MASTER_MIXES, POLYMERASES
from synbiolab_gym.seqtools import AVOGADRO, copies_to_ng, ng_to_copies, revcomp, um_ul_to_copies
from synbiolab_gym.sim.pcr import Buffer, Program, simulate_pcr


def random_dna(n, seed=1, gc=0.5):
    rng = np.random.default_rng(seed)
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(rng.choice(list("ACGT"), size=n, p=p))


PLASMID = random_dna(4000, seed=7)
START, END = 1000, 1800  # 0-based half-open
FWD = PLASMID[START : START + 22]
REV = revcomp(PLASMID[END - 22 : END])


def run(
    primers=None,
    template=PLASMID,
    circular=True,
    template_ng=1.0,
    polymerase="Q5",
    mix_fraction=1.0,
    primer_um=0.5,
    volume=50.0,
    **prog,
):
    primers = primers if primers is not None else {"f": FWD, "r": REV}
    mm = next(m for m in MASTER_MIXES.values() if m.polymerase == polymerase)
    sp = Species(template, circular=circular)
    templates = [(sp.key, template, circular, ng_to_copies(template_ng, len(template)))] if template else []
    program = Program(**{"cycles": 30, "anneal_c": 64.0, "extend_s": 30.0, **prog})
    return simulate_pcr(
        templates=templates,
        primers={n: (s, um_ul_to_copies(primer_um, volume)) for n, s in primers.items()},
        polymerase=POLYMERASES[polymerase],
        mix_fraction=mix_fraction,
        buffer_1x=Buffer(mm.mv_mM, mm.dv_mM, 4 * mm.dntp_each_uM / 1000.0, 500.0),
        dntp_each_uM_1x=mm.dntp_each_uM,
        volume_ul=volume,
        program=program,
    )


def target_ng(res, seq):
    key = Species(seq).key
    return sum(copies_to_ng(p.copies, p.length) for p in res.products if p.key == key)


EXPECTED = PLASMID[START:END]


def test_product_matches_pydna_reference():
    ref = pydna_pcr(FWD, REV, Dseqrecord(PLASMID, circular=True))
    assert str(ref.seq).upper() == EXPECTED
    res = run()
    main = res.products[0]
    assert main.seq == EXPECTED
    assert main.kind == "amplicon"


def test_product_across_origin_of_circular_template():
    rotated = PLASMID[1500:] + PLASMID[:1500]  # target now spans the origin
    res = run(template=rotated)
    assert res.products[0].seq == EXPECTED


def test_yield_is_in_plausible_range_and_bounded_by_primers():
    res = run()
    ng = target_ng(res, EXPECTED)
    assert 1000 < ng < 5000  # a good 50 uL Q5 reaction gives ~1-5 ug
    primer_copies = um_ul_to_copies(0.5, 50.0)
    assert res.products[0].copies <= primer_copies


def test_no_polymerase_no_product():
    res = run(mix_fraction=0.0)
    assert target_ng(res, EXPECTED) == 0.0
    assert any("polymerase" in w for w in res.warnings)


def test_no_template_no_amplicon():
    res = run(template="")
    assert all(p.kind == "primer-dimer" for p in res.products)


def test_yield_rises_with_cycles_until_plateau():
    ngs = [target_ng(run(cycles=c), EXPECTED) for c in (8, 12, 16, 20, 35)]
    assert all(a < b for a, b in zip(ngs[:4], ngs[1:4]))
    assert ngs[-1] == pytest.approx(ngs[-2], rel=0.3) or ngs[-1] >= ngs[-2]


def test_annealing_too_hot_kills_product():
    assert target_ng(run(anneal_c=64.0), EXPECTED) > 1000
    assert target_ng(run(anneal_c=80.0), EXPECTED) < 1.0


def test_extension_too_short_for_long_product_with_taq():
    long_end = START + 3000
    rev_long = revcomp(PLASMID[long_end - 22 : long_end])
    prod = PLASMID[START:long_end]
    ok = target_ng(run(primers={"f": FWD, "r": rev_long}, polymerase="Taq", anneal_c=58, extend_s=180), prod)
    short = target_ng(run(primers={"f": FWD, "r": rev_long}, polymerase="Taq", anneal_c=58, extend_s=15), prod)
    assert ok > 500
    assert short < ok / 5


def test_taq_cannot_amplify_beyond_its_reach_but_q5_can():
    big = random_dna(12000, seed=3)
    f, r = big[100:124], revcomp(big[8100:8124])
    prod = big[100:8124]
    assert target_ng(run(primers={"f": f, "r": r}, template=big, polymerase="Taq", anneal_c=58, extend_s=600), prod) == 0.0
    assert target_ng(run(primers={"f": f, "r": r}, template=big, polymerase="Q5", anneal_c=64, extend_s=240), prod) > 100


def test_three_prime_mismatch_blocks_priming():
    bad_rev = REV[:-2] + ("A" if REV[-2] != "A" else "C") + ("G" if REV[-1] != "G" else "T")
    res = run(primers={"f": FWD, "r": bad_rev})
    assert target_ng(res, EXPECTED) == 0.0


def test_wrong_strand_pair_gives_no_target():
    res = run(primers={"f": FWD, "r": revcomp(REV)})
    assert all(p.kind != "amplicon" or p.seq != EXPECTED for p in res.products)


def test_five_prime_tails_are_carried_into_product():
    tail_f, tail_r = "TTATGAATTC", "TTATGGATCC"
    res = run(primers={"f": tail_f + FWD, "r": tail_r + REV})
    assert res.products[0].seq == tail_f + EXPECTED + revcomp(tail_r)


def test_primer_dimer_from_complementary_three_prime_ends():
    # two primers whose 3' ends are complementary over 8 nt, Taq (not hot-start), no template
    p1 = "ACGTTGCATGCAGTCAGGCATGCC"
    p2 = "TTAGCATCGATCGAAAGGCATGCC"
    res = run(primers={"a": p1, "b": p2}, template="", polymerase="Taq", anneal_c=50)
    assert any(p.kind == "primer-dimer" for p in res.products)
    hot = run(primers={"a": p1, "b": p2}, template="", polymerase="Taq", anneal_c=68)
    cold_ng = sum(copies_to_ng(p.copies, p.length) for p in res.products)
    hot_ng = sum(copies_to_ng(p.copies, p.length) for p in hot.products)
    assert hot_ng < cold_ng


def test_mispriming_rises_at_low_annealing_temperature():
    # overwrite 12 nt 300 bp upstream with the forward primer's 3' end (length unchanged)
    planted = PLASMID[: START - 300 - 12] + FWD[-12:] + PLASMID[START - 300 :]
    res_cold = run(template=planted, anneal_c=52)
    res_hot = run(template=planted, anneal_c=66)
    def offtarget(res):
        return sum(copies_to_ng(p.copies, p.length) for p in res.products if p.seq != EXPECTED)
    assert offtarget(res_cold) > offtarget(res_hot)


def test_deterministic():
    a, b = run(), run()
    assert [(p.key, p.copies) for p in a.products] == [(p.key, p.copies) for p in b.products]


def test_unit_conversions():
    assert copies_to_ng(ng_to_copies(5.0, 1000), 1000) == pytest.approx(5.0)
    assert um_ul_to_copies(1.0, 1.0) == pytest.approx(1e-12 * AVOGADRO)
