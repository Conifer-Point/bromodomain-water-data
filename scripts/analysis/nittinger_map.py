#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Map Nittinger 2019's numbered waters onto the run2 crystal sites and score run2 the paper's way.

Paper (JCAMD 33:307): BRD waters #0-#4 (Crawford et al. numbering; Table 2 gives presence / shift /
displacement per complex), BTK waters #1-#8 (Table 3). Evaluation: (1) distance from each numbered
crystal water to the nearest predicted water (Figs 5, 15: fraction within 0.5/1.0/1.5/2.0/2.5 A);
(2) number of predicted waters in an 'area of interest' vs crystal (Tables 5, 10); (4) consistency
of water energetics with the SAR expectations of Table 4.

Identification: within a target, complexes are superposed on the reference by pocket C-alpha
(BRD4 5I80, BRD9 5I40, TAF1 5I29, BTK 6BLN = compound 12, all eight waters present). Each
reference water within 8 A of the ligand is a candidate; its status in every other complex is
'x' (water within the paper's shift threshold), a shift (A), or '-' (a ligand heavy atom within
2.2 A of the position). Candidates are scored against the Table 2/3 patterns. BRD numbering is
anchored in BRD4 and transferred to BRD9 and TAF1 through compound 2 (ligand 67B, same atom
names, in 5I80, 5I7X and 5I29), then checked against TAF1's Table 2 pattern.

Writes nittinger.map.tsv (per complex x numbered water: our site, status, occupancy, midpoint, auc,
distance to the nearest predicted site) and prints the comparison.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import INPUTS, RESULTS  # noqa: E402

A = str(RESULTS)
STRUCT = f"{INPUTS}/structures"
from water_nittinger_score import kabsch, label, load_pdb  # noqa: E402

# target -> [(pdb, compound)], paper numbering (Table 3 for BTK: 10=6bkh, 11=6bke, 12=6bln, 13=6bkw)
TARGETS = {
    "BRD4_1": [("5I80", 2), ("5I88", 4)],
    "BRD9": [("5I40", 1), ("5I7X", 2), ("5I7Y", 4), ("6BQA", 5)],
    "TAF1_2": [("5I29", 2), ("6BQD", 4), ("5I1Q", 5)],
    "BTK": [("6AUB", 6), ("6BIK", 7), ("6AUA", 8), ("6EP9", 9), ("6BKH", 10), ("6BKE", 11),
            ("6BLN", 12), ("6BKW", 13), ("5VFI", 14)],
}
REF = {"BRD4_1": "5I80", "BRD9": "5I40", "TAF1_2": "5I29", "BTK": "6BLN"}
LIG = {"5I80": "67B", "5I88": "69G", "5I40": "67N", "5I7X": "67B", "5I7Y": "69G", "6BQA": "67C",
       "5I29": "67B", "6BQD": "69G", "5I1Q": "67C", "6AUB": "BXM", "6BIK": "DTJ", "6AUA": "BXJ",
       "6EP9": "BNB", "6BKH": "DVD", "6BKE": "DVJ", "6BLN": "DY4", "6BKW": "DXM", "5VFI": "9AJ"}
IC50 = {"5I80": 0.092, "5I88": 0.46, "5I40": 13.7, "5I7X": 0.23, "5I7Y": 0.16, "6BQA": 1.4,
        "5I29": 0.059, "6BQD": 0.41, "5I1Q": 0.046, "6AUB": 0.012, "6BIK": 0.0064, "6AUA": 0.0013,
        "6EP9": 0.145, "6BKH": 0.0013, "6BKE": 0.0045, "6BLN": 0.0016, "6BKW": 0.005,
        "5VFI": 0.00091}
# Table 2 (waters #0..#4) and Table 3 (#1..#8): x present, - displaced, number = shift in A
PATTERN = {
    "5I80": "x x x x x", "5I88": "1.2 x x 2.9 -",
    "5I40": "x x x x x", "5I7X": "x x x x x", "5I7Y": "x x x x x", "6BQA": "x x x x x",
    "5I29": "x x x x x", "6BQD": "1.2 x x - -", "5I1Q": "1.3 x x 3.0 -",
    "6AUB": "- x x 1.71 x x x x", "6BIK": "- x x 1.64 x - x x", "6AUA": "x x x 1.69 x x x x",
    "6EP9": "- x x 2.10 x x x x", "6BKH": "x x x 1.04 x x x x", "6BKE": "x x x x x x x x",
    "6BLN": "x x x x x x x x", "6BKW": "- x x x x x x x", "5VFI": "- x 1.55 x 1.71 x x x",
}
NUMBERS = {"BRD": [0, 1, 2, 3, 4], "BTK": [1, 2, 3, 4, 5, 6, 7, 8]}
SHIFT_THR = {"BRD": 1.2, "BTK": 1.5}
# Table 4 expectations, as an ordinal: 3 highly favorable, 2 favorable, 1 slightly favorable,
# 0 neutral, -1 slightly unfavorable
EXPECT = {"BRD": {0: 2, 1: 3, 2: 1, 3: 1, 4: -1},
          "BTK": {1: 3, 2: 2, 3: 2, 4: 0, 5: 0, 6: 0, 7: 3, 8: 3}}
SURVEY = "--survey" in sys.argv
# reference-water ids (PDB residue numbers) for each numbered water; filled from the survey
ASSIGN: dict[str, dict[int, int]] = {
    # BRD4 5I80: Table 2 shifts (#0 1.2, #3 2.9, #4 displaced in 5I88) and footnotes d/e; TAF1 checks
    # the transfer (#0 1.2/1.3, #3 -/3.0, #4 -/-).
    "BRD4_1": {0: 331, 1: 309, 2: 333, 3: 319, 4: 336},
    # BRD9 5I40 and TAF1 5I29: the residue equivalents (Tyr57/Tyr1540 = Tyr97, Met65/Met1548 = Met105,
    # Met92/Ile1575 = Met132, Phe47-Phe44/His1530-Pro1527 = Gln85-Pro82); TAF1 reproduces Table 2
    # (#0 1.2/1.2, #3 -/3.0, #4 -/-).
    "BRD9": {0: 316, 1: 306, 2: 361, 3: 364, 4: 324},
    "TAF1_2": {0: 1833, 1: 1832, 2: 1882, 3: 1860, 4: 1891},
    # BTK 6BLN: unique match of Fig. 17a's crystal distance matrix for compound 6 (6AUB; RMS 0.06 A),
    # transferred to 6BLN by pocket C-alpha superposition; #1 (absent in 6) from Table 3's pattern.
    "BTK": {1: 826, 2: 837, 3: 919, 4: 987, 5: 809, 6: 886, 7: 883, 8: 910},
}
EXPECT_TXT = {3: "highly favorable", 2: "favorable", 1: "slightly favorable", 0: "neutral",
              -1: "slightly unfavorable"}


def rd(path):
    return list(csv.DictReader(open(path), delimiter="\t"))


def family(target):
    return "BTK" if target == "BTK" else "BRD"


def superpose_ca(src, dst, cen, radius=12.0):
    """Rotation/translation taking src onto dst, fitted on common C-alpha within radius of cen (dst frame)."""
    ids = [i for i, x in dst["ca"].items() if np.linalg.norm(x - cen) <= radius and i in src["ca"]]
    return kabsch(np.array([src["ca"][i] for i in ids]), np.array([dst["ca"][i] for i in ids]))


def superpose_lig(src, dst):
    """Rotation/translation on the shared ligand atom names (compound 2 = 67B)."""
    names = [n for n in dst["lig_names"] if n in src["lig_names"]]
    s = np.array([src["lig_by_name"][n] for n in names])
    d = np.array([dst["lig_by_name"][n] for n in names])
    return kabsch(s, d)


def load(pdb):
    s = load_pdb(f"{STRUCT}/{pdb}.pdb", "A", LIG[pdb])
    names, by = [], {}
    for ln in open(f"{STRUCT}/{pdb}.pdb"):
        if ln.startswith("HETATM") and ln[17:20].strip() == LIG[pdb] and ln[21] == "A" \
                and ln[16] in " A" and ln[76:78].strip() != "H":
            an = ln[12:16].strip()
            names.append(an)
            by[an] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    s["lig_names"], s["lig_by_name"] = names, by
    s["wxyz"] = np.array([x for _i, x in s["waters"]]).reshape(-1, 3)
    s["wid"] = [i for i, _x in s["waters"]]
    s["ligpolar"] = [x for n, x in by.items() if n[0] in "NO"]
    return s


def status(pos, other, rot, t, thr, shift_expected=False):
    """Status of a reference-frame position in another complex (superposed into the reference frame)."""
    w = other["wxyz"] @ rot.T + t
    lig = other["lig"] @ rot.T + t
    dw = np.linalg.norm(w - pos, axis=1)
    dl = np.linalg.norm(lig - pos, axis=1).min()
    j = int(dw.argmin())
    if dw[j] < thr:
        return "x", float(dw[j]), j
    if dw[j] <= 2.5 or (dw[j] <= 3.5 and (dl > 2.5 or shift_expected)):
        return f"{dw[j]:.1f}", float(dw[j]), j
    return ("-" if dl <= 2.5 else "a"), float(dw[j]), None


def mismatch(expected, observed, dobs):
    if expected == "x":
        return 0.0 if observed == "x" else 1.0
    if expected == "-":
        return 0.0 if observed in ("-", "a") else 1.0
    e = float(expected)
    if observed in ("-", "a"):
        return 1.0
    return 0.0 if abs(dobs - e) <= 0.7 else 0.5 + min(abs(dobs - e), 2.0) / 4


def interactions(pos, s, rot=None, t=None):
    """Counts of protein N/O, ligand N/O and other waters within 3.4 A (in s's own frame)."""
    if rot is not None:
        pos = (pos - t) @ np.linalg.inv(rot).T  # back to s's frame
    dp = sum(np.linalg.norm(x - pos) <= 3.4 for _n, x in s["polar"])
    dl = sum(np.linalg.norm(x - pos) <= 3.4 for x in s["ligpolar"])
    dw = sum(0 < np.linalg.norm(x - pos) <= 3.4 for x in s["wxyz"])
    return int(dp), int(dl), int(dw)


def main():
    structs = {p: load(p) for tg in TARGETS.values() for p, _c in tg}
    sites_tbl = defaultdict(dict)  # case -> site -> row of nittinger.sites.tsv
    for r in rd(f"{A}/nittinger.sites.tsv"):
        sites_tbl[r["case"]][int(r["site"])] = r
    out_rows = []
    assigned = {}  # (target) -> {number: ref water index}

    # ---- identify the numbered waters in each target's reference
    for target, members in TARGETS.items():
        fam = family(target)
        ref = REF[target]
        R = structs[ref]
        cen = R["lig"].mean(0)
        cand = [i for i, x in enumerate(R["wxyz"]) if np.linalg.norm(R["lig"] - x, axis=1).min() <= 8.0]
        xf = {p: superpose_ca(structs[p], R, cen) for p, _c in members}
        obs = {}  # (cand, pdb) -> (status, d, j)
        for c in cand:
            for p, _c in members:
                rot, t = xf[p]
                obs[(c, p)] = status(R["wxyz"][c], structs[p], rot, t, SHIFT_THR[fam])
        def reobserve(k, c, p):
            """Re-evaluate with the paper's pattern known (a listed shift keeps the nearest water)."""
            pat = PATTERN[p].split()[NUMBERS[fam].index(k)]
            rot, t = xf[p]
            return status(R["wxyz"][c], structs[p], rot, t, SHIFT_THR[fam], shift_expected=pat not in ("x", "-"))
        print(f"\n=== {target} (reference {ref}, {len(cand)} candidate waters within 8 A of the ligand)")
        if SURVEY:
            print(f"  {'water':>6} {'label':<32} {'p/l/w':>6} {'dlig':>5}  " + " ".join(f"{p:>9}" for p, _c in members))
            for c in sorted(cand, key=lambda c: np.linalg.norm(R["lig"] - R["wxyz"][c], axis=1).min()):
                dlig = np.linalg.norm(R["lig"] - R["wxyz"][c], axis=1).min()
                cells = []
                for p, _c in members:
                    st, d, _j = obs[(c, p)]
                    cells.append(f"{st:>4}{d:5.1f}")
                print(f"  {R['wid'][c]:>6} {label(R['wxyz'][c], R['polar']):<32} {'/'.join(map(str, interactions(R['wxyz'][c], R))):>6} {dlig:5.1f}  " + " ".join(cells))
            if target not in ASSIGN:
                continue
        best = {}
        for k in NUMBERS[fam]:
            col = NUMBERS[fam].index(k)
            scores = []
            for c in cand:
                sc = sum(mismatch(PATTERN[p].split()[col], obs[(c, p)][0], obs[(c, p)][1])
                         for p, _c in members)
                scores.append((sc, c))
            scores.sort()
            best[k] = scores
        if False:
            # transfer BRD4's numbering through compound 2 (67B): 5I80 -> 5I7X / 5I29 -> target ref
            c2 = {"BRD9": "5I7X", "TAF1_2": "5I29"}[target]
            rot1, t1 = superpose_lig(structs["5I80"], structs[c2])  # 5I80 frame -> c2 frame
            rot2, t2 = superpose_ca(structs[c2], R, cen)  # c2 frame -> ref frame
            for k, c80 in assigned["BRD4_1"].items():
                pos = (structs["5I80"]["wxyz"][c80] @ rot1.T + t1) @ rot2.T + t2
                d = np.linalg.norm(R["wxyz"][cand] - pos, axis=1)
                c = cand[int(d.argmin())]
                sc = dict((cc, s) for s, cc in best[k]).get(c, np.nan)
                print(f"  #{k}: transferred from 5I80 -> ref water {R['wid'][c]} at {d.min():.2f} A "
                      f"(pattern mismatch {sc:.1f}; best by pattern alone: "
                      + ", ".join(f"{R['wid'][cc]}({s:.1f})" for s, cc in best[k][:3]) + ")")
                assigned.setdefault(target, {})[k] = c
        else:
            assigned[target] = {}
            for k in NUMBERS[fam]:
                c = R["wid"].index(ASSIGN[target][k])
                sc = dict((cc, s_) for s_, cc in best[k]).get(c, np.nan)
                print(f"  #{k}: water {R['wid'][c]} (pattern mismatch {sc:.1f}) [{label(R['wxyz'][c], R['polar'])}] "
                      f"prot/lig/wat={interactions(R['wxyz'][c], R)}; best by pattern: "
                      + ", ".join(f"{R['wid'][cc]}({s_:.1f})" for s_, cc in best[k][:3]))
                assigned[target][k] = c
        # sanity: distinct, and the status table
        used = list(assigned[target].values())
        if len(set(used)) != len(used):
            print("  WARNING: a reference water was assigned to two numbers")
        print(f"  {'pdb':6} {'cpd':>3}  " + "  ".join(f"#{k:<5}" for k in NUMBERS[fam]) + "   (paper pattern / observed)")
        for p, cpd in members:
            cells = []
            for k in NUMBERS[fam]:
                st, d, _j = reobserve(k, assigned[target][k], p)
                cells.append(f"{PATTERN[p].split()[NUMBERS[fam].index(k)]:>4}/{st:<4}")
            print(f"  {p:6} {cpd:>3}  " + " ".join(cells))

        # ---- per complex x numbered water: our site, run2 statistics, predicted placement
        for p, cpd in members:
            S = structs[p]
            rot, t = xf[p]
            inv_rot = np.linalg.inv(rot)
            for k in NUMBERS[fam]:
                c = assigned[target][k]
                st, d, j = reobserve(k, c, p)
                row = {"target": target, "pdb": p, "compound": cpd, "water": k,
                       "paper": PATTERN[p].split()[NUMBERS[fam].index(k)], "observed": st,
                       "expect": EXPECT[fam][k]}
                # position in p's own frame: the matched water if any, else the transferred reference position
                if j is not None:
                    pos = S["wxyz"][j]
                    row["pdb_water"] = S["wid"][j]
                else:
                    pos = (R["wxyz"][c] - t) @ inv_rot.T
                    row["pdb_water"] = ""
                row["label"] = label(pos, S["polar"])
                row["prot_lig_wat"] = "/".join(map(str, interactions(pos, S)))
                for tier in ("holo", "apo"):
                    case = f"{p}_{tier}"
                    ps = f"{A}/cases/{case}_crystal.per_site.tsv"
                    co = {}
                    if os.path.exists(ps):
                        for r in rd(ps):
                            co.setdefault(int(r["site"]), np.array([float(r[a]) for a in "xyz"]))
                    sid, dist = None, np.inf
                    for s_, xyz in co.items():
                        dd = float(np.linalg.norm(xyz - pos))
                        if dd < dist:
                            sid, dist = s_, dd
                    if sid is not None and dist < 0.05 and sid in sites_tbl[case]:
                        sr = sites_tbl[case][sid]
                        row[f"{tier}_site"] = sid
                        for key in ("p0", "p0_se", "midpoint", "midpoint_se", "auc", "censored"):
                            row[f"{tier}_{key}"] = sr[key]
                    else:
                        row[f"{tier}_site"] = ""
                    # nearest predicted (cluster) site with occupancy >= 0.5 at B' 0
                    pc = f"{A}/cases/{case}_cluster.per_site.tsv"
                    dmin = np.nan
                    if os.path.exists(pc):
                        rows0 = [r for r in rd(pc) if abs(float(r["bprime"])) < 1e-6]
                        last = {}
                        for r in rows0:
                            last[int(r["site"])] = r
                        pts = [np.array([float(r[a]) for a in "xyz"]) for r in last.values()
                               if float(r["mean_p"]) >= 0.5]
                        if pts:
                            dmin = float(min(np.linalg.norm(x - pos) for x in pts))
                    row[f"{tier}_pred_dist"] = dmin
                out_rows.append(row)

    if SURVEY:
        return
    cols = ["target", "pdb", "compound", "water", "paper", "observed", "expect", "pdb_water", "label",
            "prot_lig_wat"] + [f"{t}_{k}" for t in ("holo", "apo") for k in
                               ("site", "p0", "p0_se", "midpoint", "midpoint_se", "auc", "censored",
                                "pred_dist")]
    with open(f"{A}/nittinger.map.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in out_rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")

    # ---- (1) placement accuracy for the numbered waters that are present (paper: 41 BRD, 66 BTK)
    print("\n=== Placement accuracy: distance from each present numbered crystal water to the nearest "
          "predicted site (replicate-mean occupancy >= 0.5 at B' 0)")
    for fam in ("BRD", "BTK"):
        for tier in ("holo", "apo"):
            ds = np.array([float(r[f"{tier}_pred_dist"]) for r in out_rows
                           if family(r["target"]) == fam and r["paper"] != "-"
                           and r[f"{tier}_site"] != ""])
            ds = ds[np.isfinite(ds)]
            fr = "  ".join(f"<{c}: {100 * np.mean(ds < c):3.0f}%" for c in (0.5, 1.0, 1.5, 2.0, 2.5))
            print(f"  {fam} {tier:4} n={len(ds):2d}  {fr}")
    print("  paper (complex): WaterMap >70% <0.5 A, ~90% <1.0 A; WaterFLAP/SZMAP/3D-RISM ~80/70/60% <1.0 A (BRD), ~60% (BTK)")

    # ---- (2) predicted waters in the area of interest vs crystal waters there
    print("\n=== Area of interest: crystal waters vs predicted sites (occupancy >= 0.5 at B' 0), holo")
    print("  area = union of 2.5 A spheres around the numbered water positions plus 4.5 A spheres around "
          "the centroid of each water cluster (BRD: the five; BTK: #1-#3, #4-#6, #7; #8 alone 2.5 A)")
    tot_c = tot_p = 0
    for target, members in TARGETS.items():
        fam = family(target)
        for p, cpd in members:
            S = structs[p]
            rows_p = [r for r in out_rows if r["pdb"] == p]
            cen = S["lig"].mean(0)
            # numbered positions in p's frame (from the map rows: re-derive)
            pos = {}
            for r in rows_p:
                if r["pdb_water"] != "":
                    pos[r["water"]] = S["wxyz"][S["wid"].index(int(r["pdb_water"]))]
            if not pos:
                continue
            spheres = [(x, 2.5) for x in pos.values()]
            if fam == "BRD":
                spheres.append((np.mean(list(pos.values()), axis=0), 4.5))
            else:
                for grp in ((1, 2, 3), (4, 5, 6), (7,)):
                    pts = [pos[k] for k in grp if k in pos]
                    if pts:
                        spheres.append((np.mean(pts, axis=0), 4.5))

            def inside(x):
                return any(np.linalg.norm(x - c) <= rr for c, rr in spheres)

            ncr = sum(inside(x) for x in S["wxyz"])
            pc = f"{A}/cases/{p}_holo_cluster.per_site.tsv"
            last = {}
            for r in rd(pc):
                if abs(float(r["bprime"])) < 1e-6:
                    last[int(r["site"])] = r
            npred = sum(inside(np.array([float(r[a]) for a in "xyz"])) for r in last.values()
                        if float(r["mean_p"]) >= 0.5)
            tot_c += ncr
            tot_p += npred
            print(f"  {target:7} {p} cpd {cpd:>2}: crystal {ncr:2d}  predicted {npred:2d}")
    print(f"  sum: crystal {tot_c}, predicted {tot_p}  (paper BRD: crystal 48; WaterMap 43, 3D-RISM 42, "
          f"WaterFLAP 67, SZMAP 74. BTK: crystal 65; WaterMap 67, 3D-RISM 80, SZMAP 87, WaterFLAP 98)")

    # ---- (4) energetics vs Table 4 expectations
    print("\n=== Numbered waters: run2 holo statistics per complex (midpoint B'; occupancy at B' 0)")
    for fam in ("BRD", "BTK"):
        print(f"  {fam}: water  expectation            n  mean midpoint  range            mean auc  mean p0   apo midpoint")
        summary = []
        for k in NUMBERS[fam]:
            rows_k = [r for r in out_rows if family(r["target"]) == fam and r["water"] == k
                      and r.get("holo_midpoint", "") not in ("", "nan")]
            mids = np.array([float(r["holo_midpoint"]) for r in rows_k])
            aucs = np.array([float(r["holo_auc"]) for r in rows_k])
            p0s = np.array([float(r["holo_p0"]) for r in rows_k])
            amid = np.array([float(r["apo_midpoint"]) for r in rows_k
                             if r.get("apo_midpoint", "") not in ("", "nan")])
            if len(mids) == 0:
                continue
            summary.append((k, EXPECT[fam][k], mids.mean(), aucs.mean()))
            print(f"  {fam}: #{k:<4}  {EXPECT_TXT[EXPECT[fam][k]]:<22} {len(mids):2d}  {mids.mean():8.1f}      "
                  f"{mids.min():6.1f}..{mids.max():<6.1f}  {aucs.mean():7.1f}  {p0s.mean():7.2f}   "
                  f"{amid.mean() if len(amid) else float('nan'):8.1f}")
        e = np.array([s[1] for s in summary], float)
        m = np.array([s[2] for s in summary])
        a = np.array([s[3] for s in summary])

        def spear(x, y):
            return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])

        print(f"  {fam}: Spearman(expectation, -midpoint) = {spear(e, -m):+.2f}; "
              f"Spearman(expectation, auc) = {spear(e, a):+.2f}  (n = {len(e)} waters; "
              f"the hypothesis predicts +1)")
    print("\n=== Per-complex detail")
    for r in out_rows:
        if r.get("holo_midpoint", "") in ("", "nan"):
            continue
        print(f"  {r['target']:7} {r['pdb']} cpd {r['compound']:>2} #{r['water']} paper {r['paper']:>4} "
              f"obs {r['observed']:>4}  site {str(r['holo_site']):>3} {r['label']:<28} int {r['prot_lig_wat']:<6} "
              f"p0 {float(r['holo_p0']):.2f}  mid {float(r['holo_midpoint']):6.1f} ± {float(r['holo_midpoint_se']):.1f}"
              f"  auc {float(r['holo_auc']):5.1f}  pred {float(r['holo_pred_dist']):.2f} A")
    print(f"\nwrote {A}/nittinger.map.tsv")


if __name__ == "__main__":
    main()
