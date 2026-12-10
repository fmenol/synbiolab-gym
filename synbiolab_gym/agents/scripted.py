"""A scripted expert that solves levels 0-3 using only the public tools.

It is the reference baseline for the curriculum gate and a worked example of
the action API. It reads the task text, so it relies on the task wording.
"""

from __future__ import annotations

import json
import re


class ScriptedPCRAgent:
    def __init__(self, env, verbose: bool = False):
        self.env = env
        self.verbose = verbose
        self.transcript: list[tuple[str, dict, dict]] = []
        self.done = False
        self.reward = 0.0

    def act(self, tool: str, **args) -> dict:
        obs, reward, term, trunc, info = self.env.unwrapped.call(tool, args)
        out = json.loads(obs)
        self.transcript.append((tool, args, out))
        if self.verbose:
            print(f">>> {tool} {json.dumps(args)[:160]}")
            print(f"    {json.dumps(out)[:300]}")
        if term or trunc:
            self.done = True
            self.reward = reward
        return out

    def run(self, reset_obs: str) -> float:
        task = json.loads(reset_obs)["task"]
        m = re.search(r"bases (\d+)\.\.(\d+) .* plasmid (\S+) ", task)
        start, end, template = int(m.group(1)), int(m.group(2)), m.group(3)
        tails = re.search(r"extension to each end: '([ACGT]+)' .* of '([ACGT]+)'", task)
        fwd_tail, rev_tail = (tails.group(1), tails.group(2)) if tails else ("", "")

        inv = self.act("list_inventory")["items"]
        oligos = [i for i in inv if i["id"].startswith("O")]
        design = self.act(
            "design_primers", template_id=template, start=start, end=end, fwd_tail=fwd_tail, rev_tail=rev_tail
        )
        want_f, want_r = design["forward"]["sequence"], design["reverse"]["sequence"]
        product_bp = design["expected_product_bp"]

        # 1. find usable primers in stock: each must prime once, on the right strand, at the target end
        fwd_id = rev_id = None
        for o in oligos:
            seq = self.act("get_sequence", item_id=o["id"])["sequence"]
            sites = self.act("find_binding_sites", oligo_sequence=seq, template_id=template)["sites"]
            ana = self.act("analyze_oligo", sequence=seq)
            if not sites or ana["tm_c"] < 55:
                continue
            s = sites[0]  # strongest site; weaker secondary sites are dealt with on the gel
            if s["mismatches"] or s["tm_c"] < 55:
                continue
            if s["strand"] == "+" and s["position_3prime"] - s["annealed_nt"] + 1 == start:
                fwd_id, fwd_seq = o["id"], seq
            elif s["strand"] == "-" and s["position_3prime"] + s["annealed_nt"] - 1 == end:
                rev_id, rev_seq = o["id"], seq
        if fwd_tail or rev_tail:
            fwd_id = rev_id = None  # stocked primers carry no tails

        # 2. otherwise order the designed pair and wait for delivery
        if fwd_id is None or rev_id is None:
            fwd_id = self.act("order_oligo", name="fwd_designed", sequence=want_f)["ordered"]
            rev_id = self.act("order_oligo", name="rev_designed", sequence=want_r)["ordered"]
            fwd_seq, rev_seq = want_f, want_r
            self.act("wait", hours=24)

        # 3. annealing temperature: Q5 rule, Ta = lower annealing Tm + 1, capped at 72
        tms = []
        for seq, tail in ((fwd_seq, fwd_tail), (rev_seq, rev_tail)):
            ann = seq[len(tail):] if tail and seq.startswith(tail) else seq
            tms.append(self.act("analyze_oligo", sequence=ann)["tm_c"])
        ta = min(min(tms) + 1.0, 72.0)
        ext_s = max(20.0, 30.0 * product_bp / 1000.0)

        # 4. set up a 50 uL Q5 reaction: 25 uL 2X mix, 2.5 uL each 10 uM primer, 1 uL (10 ng) template
        mm = next(i["id"] for i in inv if "Q5_2X_MM" in i["label"])
        water = next(i["id"] for i in inv if "water" in i["label"])
        for item in (mm, water, template, fwd_id, rev_id):
            self.act("retrieve", item_id=item)
        tube = self.act("new_tube", label="PCR target")["tube_id"]
        for src, vol in ((water, 19.0), (mm, 25.0), (fwd_id, 2.5), (rev_id, 2.5), (template, 1.0)):
            self.act("pipette", source_id=src, dest_id=tube, volume_ul=vol)
        self.act(
            "run_thermocycler",
            tube_ids=[tube],
            program={"cycles": 30, "anneal_c": ta, "anneal_s": 20, "extend_c": 72, "extend_s": ext_s},
        )

        # 5. check on a gel, then purify: gel-extract if there are extra bands, column otherwise
        gel = self.act("run_gel", samples=[{"tube_id": tube, "volume_ul": 3}])
        bands = gel["lanes"][0]["bands"]
        near = [b for b in bands if abs(b["approx_size_bp"] - product_bp) / product_bp < 0.07]
        others = [b for b in bands if b not in near and b["intensity"] != "faint"]
        if others:
            final = self.act("gel_extract", tube_id=tube, volume_ul=47, size_bp=product_bp)["new_tube_id"]
        else:
            final = self.act("pcr_cleanup", tube_id=tube)["new_tube_id"]
        self.act("quantify_dna", tube_id=final)
        self.act("submit", tube_id=final)
        return self.reward
