#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""For each SAR pair A->B: superpose B's chain A onto A's (binding-site C-alpha, Kabsch), then list A's crystal
waters (within 8 A of A's ligand centroid) that B's ligand heavy atoms overlap. Those are the waters B displaces.
Each water is labelled by its nearest polar protein atoms, to be matched to the papers' numbering by hand."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import INPUTS  # noqa: E402
W = str(INPUTS)
man = {r[1]: r for r in csv.reader(open(f"{W}/manifest.tsv"), delimiter="\t") if r and not r[0].startswith("#")}
cpd2pdb = {(r[0], r[3]): r[1] for r in man.values()}

def load(pdb):
    ca, lig, wat, polar = {}, [], [], []
    for l in open(f"{W}/structures/{pdb}.pdb"):
        if not l.startswith(("ATOM", "HETATM")) or l[21] != "A" or l[16] not in " A": continue
        rn, an, el = l[17:20].strip(), l[12:16].strip(), l[76:78].strip()
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]); resid = int(l[22:26])
        if l.startswith("ATOM") and an == "CA": ca[resid] = xyz
        if rn == man[pdb][2] and el != "H": lig.append(xyz)
        elif rn == "HOH" and an == "O": wat.append((resid, xyz))
        elif l.startswith("ATOM") and el in ("N", "O"): polar.append((f"{rn}{resid}:{an}", xyz))
    return ca, np.array(lig), wat, polar

def kabsch(P, Q):  # rotate/translate P onto Q
    pc, qc = P.mean(0), Q.mean(0); H = (P - pc).T @ (Q - qc); U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); D = np.diag([1, 1, d]); R = Vt.T @ D @ U.T
    return R, qc - pc @ R.T

print("target\tpair\tA\tB\tCA_used\tCA_rmsd\twaters_in_region\tdisplaced_1.5A\tdisplaced_2.0A\tdisplaced waters (A resid: nearest polar atoms)")
pairs = []
if len(sys.argv) > 1:  # explicit PDB pairs: target<TAB>A_pdb<TAB>B_pdb
    for l in open(sys.argv[1]):
        if l.strip() and not l.startswith("#"):
            t, pa, pb = l.split()[:3]; pairs.append((t, f"{pa}->{pb}", pa, pb))
else:
    for r in csv.DictReader((l for l in open(f"{W}/sar_pairs.tsv") if not l.startswith("#")), delimiter="\t"):
        t, a, b = r["target"], r["cpd_A"], r["cpd_B"]; pairs.append((t, f"{a}->{b}", cpd2pdb[(t, a)], cpd2pdb[(t, b)]))
for t, lab, pa, pb in pairs:
    caA, ligA, watA, polA = load(pa); caB, ligB, watB, polB = load(pb)
    cen = ligA.mean(0)
    site = [i for i, x in caA.items() if np.linalg.norm(x - cen) <= 12 and i in caB]
    P = np.array([caB[i] for i in site]); Q = np.array([caA[i] for i in site])
    R, tr = kabsch(P, Q); ligB_A = ligB @ R.T + tr
    rmsd = np.sqrt(((P @ R.T + tr - Q) ** 2).sum(1).mean())
    region = [(i, x) for i, x in watA if np.linalg.norm(x - cen) <= 8]
    out15, out20 = [], []
    for i, x in region:
        d = np.linalg.norm(ligB_A - x, axis=1).min()
        if d <= 2.0:
            near = sorted(polA, key=lambda q: np.linalg.norm(q[1] - x))[:3]
            labw = f"HOH{i}({','.join(n for n, q in near if np.linalg.norm(q - x) <= 3.4)})"
            out20.append(labw)
            if d <= 1.5: out15.append(labw)
    print(f"{t}\t{lab}\t{pa}\t{pb}\t{len(site)}\t{rmsd:.2f}\t{len(region)}\t{len(out15)}\t{len(out20)}\t{'; '.join(out20)}")
