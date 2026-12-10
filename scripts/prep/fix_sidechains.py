#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Rebuild missing side-chain (heavy) atoms in chain A of a deposited PDB with PDBFixer.

Without this, bfd-server truncates any residue with missing side-chain atoms to ALA
(e.g. BTK Arg544, 5-6 A from the ligand, in 6 of the 9 BTK entries), which changes the
pocket's shape and charge inconsistently across the set.

Scope is deliberately narrow:
  * missing heavy atoms in standard residues of chain A only -- no missing loops
    (missingResidues cleared), no terminal OXT (missingTerminals cleared), no hydrogens
    (reduce adds those downstream);
  * every heterogen and water is kept as deposited (OCS, ligands, ions, additives -- the
    bmoc selector strips what is not wanted);
  * altlocs collapse to the first conformer (A), matching the campaign's altloc-A rule;
  * header records bfd reads (HEADER/TITLE, HELIX/SHEET, SSBOND, CRYST1, MODRES, HET*)
    are carried over from the deposited file, since OpenMM writes none of them.

Usage: fix_sidechains.py <deposited.pdb> <out.pdb>   (prints the rebuilt residues)
"""
import io
import sys

from openmm.app import PDBFile
from pdbfixer import PDBFixer

SEED = 20261001  # PDBFixer minimisation integrator seed (reproducible rebuilds)
KEEP_HEADER = (
    "HEADER",
    "TITLE",
    "COMPND",
    "SOURCE",
    "HELIX",
    "SHEET",
    "SSBOND",
    "CRYST1",
    "MODRES",
    "HET   ",
    "HETNAM",
    "HETSYN",
    "FORMUL",
)


def main() -> int:
    src, dst = sys.argv[1:3]
    fixer = PDBFixer(filename=src)
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.missingAtoms = {r: a for r, a in fixer.missingAtoms.items() if r.chain.id == "A"}
    fixer.missingTerminals = {}
    rebuilt = [
        f"{r.name}{r.id}:{'+'.join(a.name for a in atoms)}"
        for r, atoms in sorted(fixer.missingAtoms.items(), key=lambda kv: int(kv[0].id))
    ]
    fixer.addMissingAtoms(seed=SEED)  # seeded: unseeded runs place flexible side chains differently

    buf = io.StringIO()
    PDBFile.writeFile(fixer.topology, fixer.positions, buf, keepIds=True)
    header = [ln for ln in open(src).read().splitlines() if ln.startswith(KEEP_HEADER)]
    body = [ln for ln in buf.getvalue().splitlines() if not ln.startswith(("REMARK", "CRYST1"))]
    open(dst, "w").write("\n".join(header + body) + "\n")
    print(" ".join(rebuilt) if rebuilt else "(none)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
