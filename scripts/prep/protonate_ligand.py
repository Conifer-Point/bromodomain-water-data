#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Rebuild a ligand in its cationic state inside a reduce'd PDB, with explicit bonds.

bfd-server's `postprocessing: all` path protonates the protein with reduce but gives
het ligands their neutral components.cif hydrogens, and its `ligandSmiles` override only
applies to ligands that arrive with no hydrogens -- which never happens on that path.
So for a ligand whose dominant state at pH 7 is cationic: take the reduce output
(`postprocessing: keep_reduce_files`), replace the ligand with an RDKit rebuild (crystal
heavy-atom coordinates, template bond orders, protonated amine, all H placed), and load the
result with `load_and_type`.

CONECT records are mandatory: without the het dictionary bfd-server has no ligand bonds and
discards every ligand hydrogen as unbonded (bdata.elp "Doomed atom"), after which the ligand
fails typing and is silently left out of the simulation. Bond order is encoded the PDB way,
by repeating the CONECT pair. All atom serials are renumbered because reduce writes serial 0
for the hydrogens it adds, which CONECT cannot reference.

The amine is located with SMARTS: an sp3 N with three sp3-carbon neighbours, not attached
to an aromatic atom or a carbonyl/imine carbon. Exactly one match is required.

Usage: protonate_ligand.py <in_reduce.pdb> <out.pdb> <LIG> '<neutral template SMILES>'
"""
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

BASIC_AMINE = Chem.MolFromSmarts(
    "[NX3;H0;!$(N-a);!$(N-C=[O,N,S]);!$(N-[#6]=[#6])](-[CX4])(-[CX4])-[CX4]"
)


def main() -> int:
    src, dst, lig, template_smiles = sys.argv[1:5]
    lines = open(src).read().splitlines()
    is_lig = [ln.startswith("HETATM") and ln[17:20].strip() == lig for ln in lines]
    lig_lines = [ln for ln, f in zip(lines, is_lig, strict=True) if f]
    if not lig_lines:
        sys.exit(f"no HETATM records for {lig} in {src}")
    heavy = [ln for ln in lig_lines if ln[76:78].strip() != "H"]
    mol = Chem.MolFromPDBBlock("\n".join(heavy) + "\nEND\n", removeHs=False, proximityBonding=True)
    if mol is None:
        sys.exit("RDKit could not parse ligand heavy atoms")
    mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(template_smiles), mol)
    hits = mol.GetSubstructMatches(BASIC_AMINE)
    if len(hits) != 1:
        sys.exit(f"expected exactly one basic tertiary amine in {lig}, found {len(hits)}")
    n_atom = mol.GetAtomWithIdx(hits[0][0])
    n_atom.SetFormalCharge(1)
    n_atom.SetNoImplicit(False)
    Chem.SanitizeMol(mol)
    molh = Chem.AddHs(mol, addCoords=True, addResidueInfo=True)
    Chem.Kekulize(molh, clearAromaticFlags=True)

    ref = heavy[0]
    chain, resseq = ref[21], ref[22:27]
    taken: set[str] = set()
    names = []
    for a in molh.GetAtoms():
        if a.GetAtomicNum() == 1:
            nm = next(f"H{n}" for n in range(1, 999) if f"H{n}" not in taken)
        else:
            nm = a.GetPDBResidueInfo().GetName().strip()
        taken.add(nm)
        names.append(nm)

    # Renumber every atom record; the ligand goes where its old block was.
    out, serial, lig_serial = [], 0, {}
    conf = molh.GetConformer()
    for ln, f in zip(lines, is_lig, strict=True):
        if f:
            if lig_serial:
                continue  # whole ligand already emitted at its first record
            for a in molh.GetAtoms():
                serial += 1
                lig_serial[a.GetIdx()] = serial
                p = conf.GetAtomPosition(a.GetIdx())
                el = a.GetSymbol()
                nm = names[a.GetIdx()]
                nm_f = f" {nm:<3s}" if len(nm) < 4 and len(el) == 1 else f"{nm:<4s}"
                chg = f"{a.GetFormalCharge():+d}"[::-1] if a.GetFormalCharge() else "  "
                out.append(
                    f"HETATM{serial:5d} {nm_f} {lig:>3s} {chain}{resseq}   "
                    f"{p.x:8.3f}{p.y:8.3f}{p.z:8.3f}  1.00 20.00          {el:>2s}{chg}"
                )
        elif ln.startswith(("ATOM", "HETATM")):
            serial += 1
            out.append(f"{ln[:6]}{serial:5d}{ln[11:]}")
        elif ln.startswith(("CONECT", "END", "MASTER")):
            continue
        else:
            out.append(ln)
    for a in molh.GetAtoms():
        partners = []
        for b in a.GetBonds():
            order = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}[
                b.GetBondType()
            ]
            partners += [lig_serial[b.GetOtherAtomIdx(a.GetIdx())]] * order
        for i in range(0, len(partners), 4):
            out.append(
                "CONECT"
                + f"{lig_serial[a.GetIdx()]:5d}"
                + "".join(f"{s:5d}" for s in partners[i : i + 4])
            )
    out.append("END")
    open(dst, "w").write("\n".join(out) + "\n")
    print(
        f"{lig}: protonated {names[n_atom.GetIdx()]} -> formal charge "
        f"{Chem.GetFormalCharge(molh):+d}, {molh.GetNumAtoms()} atoms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
