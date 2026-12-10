#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Nittinger-style tests for the manuscript, from run2 snapshots and nittinger.map.tsv (nittinger_map.py).

For every numbered crystal water present in a complex, the predicted water is the local density peak of
the snapshots at one B' (--bprime, default -2 as in the manuscript; all replicates, all frames): the mean of the simulated oxygens within 2.5 A of the
crystal position, re-centred twice on the oxygens within 1.4 A of the running mean (mean shift). Its
occupancy is the share of frames with an oxygen within 1.4 A of the peak.
  Test 1  distance crystal -> predicted peak, cumulative share within 0.5/1.0/1.5/2.0/2.5 A
          (a water with no oxygen within 2.5 A in >= 50% of frames counts as not placed)
  Test 2  waters inside the manuscript's area of interest (5 A sphere centred midway between the ligand
          carbonyl O bonded to water #1 and the Met backbone O: BRD4 Met105, BRD9 Met65, TAF1 Met1548):
          crystal waters vs predicted sites (density peaks of the pooled oxygens, occupancy >= 0.5)
  Test 3  RMSD of the pairwise distance matrix of the present numbered waters, predicted vs crystal
Writes paper.summary.json, paper.placement.tsv (per water), paper.matrices.txt (SI) and prints the tables.
Needs RESULTS/nittinger.map.tsv (nittinger_map.py) and RESULTS/cases/<case>_crystal.per_site.tsv.

Usage: nittinger_paper.py [--bprime -2]
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, RESULTS  # noqa: E402

A = str(RESULTS)
FS = str(DATA)
BPRIME = -2.0  # the manuscript's prediction level
from water_site_autocorr import SNAP_RE, read_frames  # noqa: E402
from nittinger_map import LIG, TARGETS, family, load  # noqa: E402

MET = {"BRD4_1": 105, "BRD9": 65, "TAF1_2": 1548}
SPHERE = 5.0
BINS = (0.5, 1.0, 1.5, 2.0, 2.5)


def rd(path):
    return list(csv.DictReader(open(path), delimiter="\t"))


def set_for_bprime(case, bp=BPRIME):
    for r in rd(f"{A}/cases/{case}_crystal.per_site.tsv"):
        if abs(float(r["bprime"]) - bp) < 1e-6:
            return int(r["set"])
    raise RuntimeError(f"no B' {bp} set in {case}")


def load_frames(case_dir, setno, lo, hi):
    frames = []
    for rd_ in sorted(glob.glob(os.path.join(case_dir, "water*"))):
        for p in glob.glob(os.path.join(rd_, f"*-{setno}.snap*")):
            if not SNAP_RE.search(p):
                continue
            it = read_frames(p, lo, hi)
            next(it)
            frames.extend(pos for _s, _n, pos in it)
    return frames


def peaks(frames, targets):
    """Density peak near each target position: (peak xyz or None, occupancy within 1.4 A, n frames)."""
    out = []
    for tg in np.array(targets).reshape(-1, 3):
        near, hit14 = [], 0
        for pos in frames:
            if len(pos) == 0:
                continue
            d = np.linalg.norm(pos - tg, axis=1)
            j = int(d.argmin())
            if d[j] <= 2.5:
                near.append(pos[j])
        if not near or len(near) < 0.5 * len(frames):
            out.append((None, len(near) / max(len(frames), 1), len(frames)))
            continue
        c = np.mean(near, axis=0)
        for _ in range(2):
            sel = [x for x in near if np.linalg.norm(x - c) <= 1.4]
            if sel:
                c = np.mean(sel, axis=0)
        for pos in frames:
            if len(pos) and np.linalg.norm(pos - c, axis=1).min() <= 1.4:
                hit14 += 1
        out.append((c, hit14 / len(frames), len(frames)))
    return out


def count_sites(frames, center, radius, rcl=1.2, min_occ=0.5, vox=0.4, min_sep=2.4):
    """Predicted waters inside the sphere: greedy density-peak clustering (rcl) of the pooled B' 0 oxygens on a
    vox-A grid (memory-bounded), occupancy = share of frames with an oxygen within 1.4 A of the peak; keep
    peaks inside the sphere with occupancy >= min_occ and at least min_sep from every accepted site. Returns (count, [(xyz, occ), ...])."""
    pts = [x for pos in frames for x in pos if np.linalg.norm(x - center) <= radius + 1.5]
    if not pts:
        return 0, []
    pts = np.array(pts)
    lo = pts.min(0) - vox
    idx = np.floor((pts - lo) / vox).astype(int)
    shape = idx.max(0) + 2
    grid = np.zeros(shape, int)
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
    # density = points within rcl of each voxel centre (sum over the voxel offsets inside the sphere)
    r = int(np.ceil(rcl / vox))
    offs = [(i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)
            if np.sqrt(i * i + j * j + k * k) * vox <= rcl]
    dens = np.zeros(shape, int)
    for i, j, k in offs:
        src = grid[max(0, -i):shape[0] - max(0, i), max(0, -j):shape[1] - max(0, j), max(0, -k):shape[2] - max(0, k)]
        dens[max(0, i):shape[0] - max(0, -i), max(0, j):shape[1] - max(0, -j), max(0, k):shape[2] - max(0, -k)] += src
    alive = np.ones(len(pts), bool)
    sites = []
    while True:
        if not alive.any():
            break
        v = np.unravel_index(int(dens.argmax()), shape)
        if dens[v] == 0:
            break
        vc = lo + (np.array(v) + 0.5) * vox
        sel = alive & (np.linalg.norm(pts - vc, axis=1) <= rcl)
        if not sel.any():
            dens[v] = 0
            continue
        c = pts[sel].mean(0)
        sel = alive & (np.linalg.norm(pts - c, axis=1) <= rcl)
        occ = sum(1 for pos in frames if len(pos) and np.linalg.norm(pos - c, axis=1).min() <= 1.4) / len(frames)
        separate = all(np.linalg.norm(c - sc) >= min_sep for sc, _o in sites)
        if np.linalg.norm(c - center) <= radius and occ >= min_occ and separate:
            sites.append((c, occ))
        # remove the cluster's points from the grid and density
        alive &= ~sel
        rem = idx[sel]
        gr = np.zeros(shape, int)
        np.add.at(gr, (rem[:, 0], rem[:, 1], rem[:, 2]), 1)
        for i, j, k in offs:
            src = gr[max(0, -i):shape[0] - max(0, i), max(0, -j):shape[1] - max(0, j), max(0, -k):shape[2] - max(0, k)]
            dens[max(0, i):shape[0] - max(0, -i), max(0, j):shape[1] - max(0, -j), max(0, k):shape[2] - max(0, -k)] -= src
    return len(sites), sites


def case_job(args):
    """One (pdb, tier): placement peaks, network matrix/RMSD, area-of-interest counts."""
    target, pdb, cpd, tier, wat, bp = args
    fam = family(target)
    S = load(pdb)
    case = f"{pdb}_{tier}"
    cdir = f"{FS}/{case}"
    out = {"per_water": [], "mat": None, "rmsd": None, "counts": None, "case": case}
    if not os.path.isdir(cdir):
        return out
    setno = set_for_bprime(case, bp)
    ks = sorted(wat)
    tg = np.array([wat[k] for k in ks]).reshape(-1, 3)
    lo, hi = tg.min(0) - 4.0, tg.max(0) + 4.0
    sph = None
    if fam == "BRD":
        w1 = wat.get(1)
        ligO = [x for n, x in S["lig_by_name"].items() if n.startswith("O")]
        lo_ = min(ligO, key=lambda x: np.linalg.norm(x - w1)) if w1 is not None else None
        met = [x for n, x in S["polar"] if n == f"MET{MET[target]}:O"]
        if lo_ is not None and met:
            sph = (lo_ + met[0]) / 2
            lo, hi = np.minimum(lo, sph - SPHERE - 2), np.maximum(hi, sph + SPHERE + 2)
    frames = load_frames(cdir, setno, lo, hi)
    pk = peaks(frames, tg)
    for k, (c, occ, nf) in zip(ks, pk):
        d = float(np.linalg.norm(c - wat[k])) if c is not None else float("nan")
        out["per_water"].append({"target": target, "pdb": pdb, "compound": cpd, "tier": tier,
                                 "water": k, "dist": d, "occ": occ, "frames": nf,
                                 "x": c[0] if c is not None else "", "y": c[1] if c is not None else "",
                                 "z": c[2] if c is not None else ""})
    placed = [(k, c) for k, (c, _o, _n) in zip(ks, pk) if c is not None]
    if len(placed) >= 2:
        diffs = []
        lines = [f"{case}: waters " + " ".join(f"#{k}" for k in ks), "  crystal (A):"]
        for ki in ks:
            lines.append("    #%d " % ki + " ".join(f"{np.linalg.norm(wat[ki] - wat[kj]):5.1f}" for kj in ks))
        lines.append("  predicted (A; - = not placed):")
        pos = dict(placed)
        for ki in ks:
            cells = [f"{np.linalg.norm(pos[ki] - pos[kj]):5.1f}" if ki in pos and kj in pos else "    -"
                     for kj in ks]
            lines.append("    #%d " % ki + " ".join(cells))
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                ki, ci = placed[i]
                kj, cj = placed[j]
                diffs.append(np.linalg.norm(ci - cj) - np.linalg.norm(wat[ki] - wat[kj]))
        rmsd = float(np.sqrt(np.mean(np.square(diffs))))
        missed = len(ks) - len(placed)
        lines.append(f"  RMSD {rmsd:.2f} A over {len(diffs)} pairs; not placed {missed}/{len(ks)}")
        out["mat"] = "\n".join(lines)
        out["rmsd"] = {"rmsd": rmsd, "pairs": len(diffs), "missed": missed, "n": len(ks)}
    if sph is not None:
        ncr = int(sum(np.linalg.norm(x - sph) <= SPHERE for x in S["wxyz"]))
        npred, sites = count_sites(frames, sph, SPHERE)
        out["counts"] = {"crystal": ncr, "predicted": int(npred),
                         "sites": [[float(v) for v in c] + [round(o, 2)] for c, o in sites]}
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bprime", type=float, default=BPRIME, help="B' of the snapshots used (default -2)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    rows = rd(f"{A}/nittinger.map.tsv")
    structs = {p: load(p) for tg in TARGETS.values() for p, _c in tg}
    summary = {"placement": {}, "counts": {}, "rmsd": {}, "table4": [], "apo": {}}
    per_water, mats, jobs = [], [], []
    for target, members in TARGETS.items():
        for pdb, cpd in members:
            S = structs[pdb]
            present = [r for r in rows if r["pdb"] == pdb and r["pdb_water"] != ""]
            wat = {int(r["water"]): S["wxyz"][S["wid"].index(int(r["pdb_water"]))] for r in present}
            for tier in ("holo", "apo"):
                jobs.append((target, pdb, cpd, tier, wat, args.bprime))
    with ProcessPoolExecutor(args.workers) as ex:
        for out in ex.map(case_job, jobs):
            per_water.extend(out["per_water"])
            if out["mat"]:
                mats.append(out["mat"])
                summary["rmsd"][out["case"]] = out["rmsd"]
            if out["counts"]:
                summary["counts"][out["case"]] = out["counts"]
            print(f"  done {out['case']}", flush=True)

    with open(f"{A}/paper.placement.tsv", "w") as fh:
        cols = ["target", "pdb", "compound", "tier", "water", "dist", "occ", "frames", "x", "y", "z"]
        fh.write("\t".join(cols) + "\n")
        for r in per_water:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    with open(f"{A}/paper.matrices.txt", "w") as fh:
        fh.write(f"# B' = {args.bprime:g}\n\n" + "\n\n".join(mats) + "\n")

    # ---- Test 1 summary
    print("=== Test 1: cumulative share of numbered crystal waters with the predicted peak within d")
    for fam in ("BRD", "BTK"):
        for tier in ("holo", "apo"):
            ds = np.array([r["dist"] for r in per_water if family(r["target"]) == fam and r["tier"] == tier])
            if len(ds) == 0:
                continue
            placed = np.nan_to_num(ds, nan=99.0)
            pct = [100 * float(np.mean(placed <= b)) for b in BINS]
            summary["placement"][f"{fam}_{tier}"] = {"n": int(len(ds)), "pct": pct,
                                                     "median": float(np.nanmedian(ds))}
            print(f"  {fam} {tier:4} n={len(ds):2d}  " + "  ".join(f"<={b}: {p:5.1f}%" for b, p in zip(BINS, pct))
                  + f"   median {np.nanmedian(ds):.2f} A, not placed {int(np.sum(~np.isfinite(ds)))}")
    print("  Nittinger Fig. 5 (BRD, n=41): WaterMap 73/87/90/90/90; WaterFLAP 41/79/93/95/95; "
          "SZMAP 16/67/84/90/94; 3D-RISM 32/62/78/78/83")

    # ---- Test 2
    summary["spearman_brd"] = "+0.90 (n = 5 waters; +0.76 for the eight BTK waters)"
    print("\n=== Test 2: waters in the 5 A sphere (manuscript definition), holo")
    tot = [0, 0]
    for case, v in summary["counts"].items():
        if case.endswith("holo"):
            print(f"  {case:10} crystal {v['crystal']:2d}  predicted {v['predicted']:2d}")
            tot[0] += v["crystal"]
            tot[1] += v["predicted"]
    print(f"  total crystal {tot[0]}, predicted {tot[1]}  (Nittinger Table 5: crystal 48; WaterMap 43, 3D-RISM 42, "
          f"WaterFLAP 67, SZMAP 74)")

    # ---- Test 3
    print("\n=== Test 3: network RMSD (A), holo")
    for fam in ("BRD", "BTK"):
        vals = []
        for target, members in TARGETS.items():
            if family(target) != fam:
                continue
            for pdb, cpd in members:
                v = summary["rmsd"].get(f"{pdb}_holo")
                if v:
                    vals.append(v["rmsd"])
                    print(f"  {target:7} {pdb} cpd {cpd:>2}: RMSD {v['rmsd']:.2f} over {v['pairs']} pairs, "
                          f"not placed {v['missed']}/{v['n']}")
        if vals:
            print(f"  {fam} average {np.mean(vals):.2f}")
    print("  Nittinger Table 6 averages (BRD): 3D-RISM 1.53, SZMAP 0.84, WaterFLAP 0.61, WaterMap 0.64; "
          "")

    # ---- Table 4: 5I80's five waters
    print(f"\n=== Table 4: BRD4(1)/2 (5I80) numbered waters, holo (dist, occ at B' {args.bprime:g})")
    for r in rows:
        if r["pdb"] == "5I80":
            pw = next(x for x in per_water if x["pdb"] == "5I80" and x["tier"] == "holo"
                      and x["water"] == int(r["water"]))
            t4 = {"water": int(r["water"]), "label": r["label"], "contacts": r["prot_lig_wat"],
                  "p0": float(r["holo_p0"]), "p0_se": float(r["holo_p0_se"]),
                  "midpoint": float(r["holo_midpoint"]), "midpoint_se": float(r["holo_midpoint_se"]),
                  "auc": float(r["holo_auc"]), "dist": pw["dist"], "occ": pw["occ"],
                  "apo_midpoint": float(r["apo_midpoint"]) if r["apo_midpoint"] not in ("", "nan") else None}
            summary["table4"].append(t4)
            print(f"  #{t4['water']} {t4['label']:<30} dist {t4['dist']:.2f}  occ {t4['occ']:.2f}  "
                  f"p0 {t4['p0']:.2f}  B' {t4['midpoint']:.1f} ± {t4['midpoint_se']:.1f} "
                  f"({0.593 * t4['midpoint']:.1f} kcal/mol)  auc {t4['auc']:.1f}")
    json.dump(summary, open(f"{A}/paper.summary.json", "w"), indent=1)
    print(f"\nwrote {A}/paper.summary.json, paper.placement.tsv, paper.matrices.txt")


if __name__ == "__main__":
    main()
