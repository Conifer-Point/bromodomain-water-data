#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Per-replicate placement of the numbered crystal waters (BRD complex runs), to compare with the pooled peak:
for each water: pooled-peak distance (reported in the paper), mean/median of per-replicate peak distances,
best replicate, share of replicates within 0.5 A, and the within-replicate spread of the oxygen position
(snapshots at B' -2, as nittinger_paper.py)."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from nittinger_paper import A, FS, TARGETS, rd, set_for_bprime, peaks
from nittinger_map import load
from water_site_autocorr import SNAP_RE, read_frames

def job(args):
    target, pdb, cpd = args
    S = load(pdb)
    rows = [r for r in rd(f"{A}/nittinger.map.tsv") if r["pdb"] == pdb and r["pdb_water"] != ""]
    wat = {int(r["water"]): S["wxyz"][S["wid"].index(int(r["pdb_water"]))] for r in rows}
    ks = sorted(wat); tg = np.array([wat[k] for k in ks])
    lo, hi = tg.min(0) - 4, tg.max(0) + 4
    case = f"{pdb}_holo"; setno = set_for_bprime(case)
    per_rep = {k: [] for k in ks}; spread = {k: [] for k in ks}; allframes = []
    for rd_ in sorted(glob.glob(f"{FS}/{case}/water*")):
        frames = []
        for p in glob.glob(os.path.join(rd_, f"*-{setno}.snap*")):
            if SNAP_RE.search(p):
                it = read_frames(p, lo, hi); next(it); frames.extend(pos for _s, _n, pos in it)
        allframes.extend(frames)
        for k, (c, occ, nf) in zip(ks, peaks(frames, tg)):
            if c is not None:
                per_rep[k].append(float(np.linalg.norm(c - wat[k])))
                near = [pos[np.linalg.norm(pos - c, axis=1).argmin()] for pos in frames if len(pos) and np.linalg.norm(pos - c, axis=1).min() <= 1.4]
                spread[k].append(float(np.sqrt(np.mean(np.sum((np.array(near) - c) ** 2, axis=1)))))
    pooled = {k: (float(np.linalg.norm(c - wat[k])) if c is not None else np.nan) for k, (c, _o, _n) in zip(ks, peaks(allframes, tg))}
    out = []
    for k in ks:
        d = np.array(per_rep[k])
        out.append((pdb, cpd, k, pooled[k], d.mean() if len(d) else np.nan, np.median(d) if len(d) else np.nan,
                    d.min() if len(d) else np.nan, float(np.mean(d <= 0.5)) if len(d) else np.nan, len(d),
                    float(np.mean(spread[k])) if spread[k] else np.nan))
    return out

jobs = [(t, p, c) for t, m in TARGETS.items() if t != "BTK" for p, c in m]
res = []
with ProcessPoolExecutor(6) as ex:
    for r in ex.map(job, jobs):
        res.extend(r)
print(f"{'pdb':5} {'cpd':>3} {'w':>2} {'pooled':>6} {'rep mean':>8} {'rep med':>7} {'best':>5} {'f<0.5':>5} {'n':>2} {'spread':>6}")
for pdb, cpd, k, pooled, m, med, best, f05, n, sp in res:
    print(f"{pdb:5} {cpd:>3} #{k:<1} {pooled:6.2f} {m:8.2f} {med:7.2f} {best:5.2f} {f05:5.2f} {n:>2} {sp:6.2f}")
pooled = np.array([r[3] for r in res]); rm = np.array([r[4] for r in res]); best = np.array([r[6] for r in res])
print(f"\nshare of the 41 waters within 0.5 / 1.0 A:  pooled peak {np.mean(pooled<=0.5):.2f} / {np.mean(pooled<=1.0):.2f};"
      f"  replicate-mean distance {np.mean(rm<=0.5):.2f} / {np.mean(rm<=1.0):.2f};  best replicate {np.mean(best<=0.5):.2f} / {np.mean(best<=1.0):.2f}")
print(f"median within-replicate spread of the oxygen about its peak: {np.nanmedian([r[9] for r in res]):.2f} A; "
      f"median pooled-peak distance {np.nanmedian(pooled):.2f} A")
