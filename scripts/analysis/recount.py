#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Recompute only the Test 2 counts (BRD complex runs, B' -2) and update RESULTS/paper.summary.json in place."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from nittinger_paper import A, FS, MET, SPHERE, TARGETS, load_frames, count_sites, set_for_bprime, rd
from nittinger_map import load

def job(args):
    target, pdb, cpd = args
    S = load(pdb)
    rows = [r for r in rd(f"{A}/nittinger.map.tsv") if r["pdb"] == pdb and r["pdb_water"] != ""]
    wat = {int(r["water"]): S["wxyz"][S["wid"].index(int(r["pdb_water"]))] for r in rows}
    w1 = wat.get(1)
    ligO = [x for n, x in S["lig_by_name"].items() if n.startswith("O")]
    lo_ = min(ligO, key=lambda x: np.linalg.norm(x - w1))
    met = [x for n, x in S["polar"] if n == f"MET{MET[target]}:O"][0]
    sph = (lo_ + met) / 2
    case = f"{pdb}_holo"
    frames = load_frames(f"{FS}/{case}", set_for_bprime(case), sph - SPHERE - 2, sph + SPHERE + 2)
    ncr = int(sum(np.linalg.norm(x - sph) <= SPHERE for x in S["wxyz"]))
    npred, sites = count_sites(frames, sph, SPHERE)
    return case, {"crystal": ncr, "predicted": int(npred), "sites": [[float(v) for v in c] + [round(o, 2)] for c, o in sites]}

jobs = [(t, p, c) for t, m in TARGETS.items() if t != "BTK" for p, c in m]
summ = json.load(open(f"{A}/paper.summary.json"))
with ProcessPoolExecutor(6) as ex:
    for case, v in ex.map(job, jobs):
        summ["counts"][case] = v
        print(f"  {case:10} crystal {v['crystal']:2d} predicted {v['predicted']:2d}  occ {[s[3] for s in v['sites']]}")
tc = sum(v["crystal"] for v in summ["counts"].values()); tp = sum(v["predicted"] for v in summ["counts"].values())
print(f"total crystal {tc} predicted {tp}")
json.dump(summ, open(f"{A}/paper.summary.json", "w"), indent=1)
