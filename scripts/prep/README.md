# Structure preparation

How the 36 simulation start states (18 PDB entries, holo and apo) were prepared from the
deposited entries. The prepared structures are in `../../data/<case>/<case>-solute.snap`; these
scripts document how they were made.

## Choices

- **Source:** the deposited RCSB entry (`../inputs/structures/<PDB>.pdb`), chain A only,
  first alternate location (A) only.
- **Holo and apo:** the apo case is the holo entry's coordinates with the ligand removed; both
  load the same input file and differ only in the residue selection.
- **Kept:** chain A protein, the ligand (holo), and the ions listed in the manifest (Ca²⁺ in
  5I29). Organic crystallization additives and the crystal waters are not simulated.
- **Missing side chains:** rebuilt with PDBFixer (`fix_sidechains.py`, chain A, heavy atoms,
  fixed seed). Without this, residues with incomplete side chains would be truncated to Ala
  (for example BTK Arg544, 5-6 Å from the ligand, in six of the nine BTK entries).
- **Oxidized Cys481** (OCS, in 6BIK, 6BKE, 6BKH, 6BKW, 6BLN) is mapped to thiolate cysteine
  (CYM), its extra oxygens discarded.
- **Ligand protonation:** cationic for DVJ, DVD (ring N-methyl) and BNB (methylpiperazine), by
  `protonate_ligand.py`; all other ligands neutral, including fenebrutinib (9AJ, 5VFI;
  oxetanyl-piperazine pKa about 6.4).
- **Protein hydrogens:** added by reduce through `bfd-server` (`postprocessing: all`).

## Scripts

| Script | Needs | Does |
|---|---|---|
| `fix_sidechains.py <deposited.pdb> <out.pdb>` | PDBFixer, OpenMM | rebuilds missing chain-A side-chain atoms; prints the rebuilt residues |
| `protonate_ligand.py <reduce.pdb> <out.pdb> <LIG> '<SMILES>'` | RDKit | rebuilds the ligand with its basic amine protonated and writes CONECT bond records |
| `prep_cases.py --root DIR --bfd-server PATH` | `bfd-server` (BMaps), and a Python with the above | for each manifest entry: side-chain rebuild, protonation if requested, then `bfd-server -write-solute-files` for holo and apo; fails a case on any silent drop (ligand left out, residue truncated, wrong formal charge) |
| `crosscheck.py --root DIR` | | independent check of the prepared cases: residue counts against the deposited entry, ligand charge and atom count, CYM present, no Ala truncation, rebuilt side chains not clashing with the ligand |

`prep_cases.py` expects `DIR` to hold `manifest.tsv`, `structures/<PDB>.pdb` and
`ligands/rcsb_smiles.txt` (as in `../inputs/`), and writes `DIR/projects/<target>/<case>/`.

Versions used: bfd-server build 2455, RDKit 2024.09.2, PDBFixer 1.12.0, OpenMM 8.4.0.
