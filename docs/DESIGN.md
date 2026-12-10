# SynBioLab Gym design (summary)

The full design doc, with diagrams, lives at
https://claude.ai/artifact/PrU1jEZLdUmjnJtvroVEn2. This file records the v0.1
PCR model as implemented, so the code and the doc can be checked against each other.

## PCR model (synbiolab_gym/sim/pcr.py)

1. **Sites.** Each primer is scanned on both strands of every dsDNA species
   (circular templates wrap). A site needs the 3'-terminal 10 nt to match with
   at most 1 mismatch and none in the last 2. The annealed stretch extends 5'-wards
   until two adjacent mismatches.
2. **Site Tm.** primer3 `calc_heterodimer` (`calc_tm` for perfect matches) in the
   master mix buffer at the actual primer concentration, plus a polymerase buffer
   offset (Q5 +3 C). Sites below 20 C are ignored.
3. **Products.** Every right-pointing site x left-pointing site within the
   polymerase's maximum length: primer1 + template between + revcomp(primer2).
4. **Primer-dimers.** Primer pairs whose 3' end (>= 4 nt) matches the other's
   reverse complement. Seeded each cycle at 1e-7 x primers x priming fraction of the
   overlap; non-hot-start enzymes add a room-temperature seed at setup.
5. **Per-cycle efficiency** = E_max x buffer factor x f_den x f_ann(fwd) x
   f_ann(rev) x f_ext x anneal-time factor x (1 - saturation).
   - f_ann = logistic((Tm + 6 - Ta) / 1.5). The 6 C priming margin makes the Q5
     vendor rule (Ta = Tm + 3) give ~90% priming per primer.
   - f_den = logistic((T_den - (Tm_melt + 6)) / 2), Tm_melt from a salt-corrected
     Marmur-Doty formula.
   - f_ext = min(1, extendable nt / product length), extendable nt = rate(T_ext) x
     t_ext + 0.5 x rate(Ta) x t_anneal, with a Gaussian rate profile around 72 C.
   - Template seeding uses site Tm; amplification of an existing product uses
     full-primer Tm (tails included), which is why misprimed products, once
     formed, amplify well.
6. **Plateau.** Saturation = max(bp made / polymerase capacity, dNTP used /
   dNTP total, primer used / primer total). Capacity: Q5 4 ug, Taq 2 ug per 50 uL.
7. **Readouts.** Gel: bands merge within 5%, detection 1 ng, supercoiled plasmid
   runs at 0.7x its size, sizes read to ~2 significant figures. Qubit: dsDNA only.

## Reward

R = 1[correct] x min(1, ng / 1000) x purity + 1[success] - 0.1 cost/budget - 0.1 time/time budget.
Over budget or over time: outcome term is 0.
