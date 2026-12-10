#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Independent post-prep check of every case in <root>/manifest.tsv (read-only).

Per entry, prints and checks:
  * apo residues selected by bfd == chain-A residues modelled in the deposited PDB
    (+ kept ions) -- catches any silently dropped protein residue;
  * holo ligand fdb formal charge == 1 if protonate=yes else 0;
  * holo ligand fdb atom count == the RCSB formula (+1 H if protonated);
  * CYM present wherever OCS was mapped;
  * no prep log contains a truncation-to-ALA message;
  * nearest rebuilt (PDBFixer) side-chain atom to the ligand, as a clash check (> 2.5 A).
Exit 1 if anything fails.

Usage: crosscheck.py --root DIR [--manifest TSV]
"""
import argparse
import ast
import math
import re
import sys
from pathlib import Path

ROOT = Path(".")  # campaign root, set from --root in main()
FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_atoms(lig: str) -> int:
    for ln in (ROOT / "ligands" / "rcsb_smiles.txt").read_text().splitlines():
        if ln.startswith(lig + " "):
            inchi = ast.literal_eval(ln.split(" ", 1)[1])["InChI"]
            f = inchi.split("/")[1]
            return sum(int(n or 1) for _, n in FORMULA.findall(f))
    raise KeyError(lig)


def snap_residues(path: Path) -> dict:
    out, cur = {}, None
    for ln in path.read_text().splitlines():
        m = re.match(r"^(\S+) (\S+) A (\S+) (\d+)", ln)
        if m:
            cur = (m.group(1), m.group(3))
            out[cur] = []
            continue
        f = ln.split()
        if cur and len(f) >= 4 and not ln[:1].isalpha():
            try:
                out[cur].append((f[0], float(f[1]), float(f[2]), float(f[3])))
            except ValueError:
                pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="campaign root (as for prep_cases.py)")
    ap.add_argument("--manifest", type=Path, help="default: <root>/manifest.tsv")
    args = ap.parse_args()
    global ROOT
    ROOT = args.root.resolve()
    bad = 0
    for ln in (args.manifest or ROOT / "manifest.tsv").read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        proj, pdb, lig, _cpd, ions, maps, prot = ln.split("\t")[:7]
        problems = []
        modelled = {
            rec[22:27]
            for rec in (ROOT / "structures" / f"{pdb}.pdb").read_text().splitlines()
            if rec[21:22] == "A" and (rec.startswith("ATOM") or rec[17:20] == "OCS")
        }
        n_ions = 0 if ions == "-" else len(ions.split(","))
        apo_log = (ROOT / "projects" / proj / f"{pdb}_apo" / f"{pdb}_apo.prep.log").read_text()
        n_apo = int(re.findall(r"(\d+) residues, \d+ fragments", apo_log)[-1])
        if n_apo != len(modelled) + n_ions:
            problems.append(f"apo residues {n_apo} != modelled {len(modelled)}+{n_ions}")
        hdir = ROOT / "projects" / proj / f"{pdb}_holo"
        fdb = (hdir / f"{lig}_{pdb}_holo.fdb").read_text()
        q = int(re.search(r"formal-charge (-?\d+)", fdb).group(1))
        want_q = 1 if prot == "yes" else 0
        n_at = len(re.findall(r"^a ", fdb, re.M))
        want_at = formula_atoms(lig) + want_q
        if q != want_q:
            problems.append(f"charge {q} != {want_q}")
        if n_at != want_at:
            problems.append(f"ligand atoms {n_at} != {want_at}")
        sr = snap_residues(hdir / f"{pdb}_holo-solute.snap")
        if maps != "-" and "CYM" in maps and not any(nm == "CYM" for nm, _ in sr):
            problems.append("CYM missing")
        for case in (f"{pdb}_holo", f"{pdb}_apo"):
            if (
                "with ALA type"
                in (ROOT / "projects" / proj / case / f"{case}.prep.log").read_text()
            ):
                problems.append(f"{case}: residue truncated to ALA")
        lig_xyz = [
            a
            for (nm, _), atoms in sr.items()
            if nm == lig
            for a in atoms
            if not a[0].startswith("H")
        ]
        nearest = (math.inf, "-")
        rebuilt = [
            x
            for x in (ROOT / "structures" / "fixed" / f"{pdb}.rebuilt.txt").read_text().split()
            if ":" in x
        ]
        for item in rebuilt:
            resnum = re.match(r"[A-Z]+(\d+)", item).group(1)
            names = set(item.split(":")[1].split("+"))
            for (nm, num), atoms in sr.items():
                if re.sub(r"\D", "", num) == resnum and nm not in (lig, "HOH"):
                    for a in atoms:
                        if a[0] in names:
                            d = min(math.dist(a[1:], b[1:]) for b in lig_xyz)
                            nearest = min(nearest, (d, f"{nm}{resnum}.{a[0]}"))
        if nearest[0] < 2.5:
            problems.append(f"rebuilt atom {nearest[1]} {nearest[0]:.1f} A from ligand")
        near = f"{nearest[1]} {nearest[0]:.1f}A" if rebuilt else "-"
        print(
            f"{pdb:5s} {lig:3s} apo {n_apo:3d} q={q:+d} atoms={n_at:3d} rebuilt={len(rebuilt):2d} "
            f"nearest-rebuilt={near:18s} {'OK' if not problems else 'FAIL: ' + '; '.join(problems)}"
        )
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
