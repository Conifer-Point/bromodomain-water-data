# bromodomain-water-data

Simulation data and analysis scripts for a water-placement benchmark on bromodomain and BTK
crystal structures, run with BMOC grand-canonical water simulations.

> **Status:** complete: snapshot data, structure-preparation and analysis scripts. See
> [`scripts/README.md`](scripts/README.md) to reproduce the analysis.

## Contents

- **18 PDB entries:** bromodomains (BRD4 BD1: 5I80, 5I88; BRD9: 5I40, 5I7X, 5I7Y, 6BQA;
  TAF1 BD2: 5I1Q, 5I29, 6BQD) and BTK (5VFI, 6AUA, 6AUB, 6BIK, 6BKE, 6BKH, 6BKW, 6BLN, 6EP9).
- **Two cases per entry:** `holo` (protein with its ligand) and `apo` (the same coordinates
  with the ligand removed). That makes 36 cases.
- **30 independent replicates per case.** Each replicate anneals the water chemical potential
  (B') down a schedule and writes one snapshot file per B' set.

## Layout

```
data/
  <PDB>_<holo|apo>/          one folder per case, e.g. 5I80_holo
    water, water_2 ... water_30/       one folder per replicate
      <name>-<set>.snap.zst            BMOC snapshot file for one B' set (zstd-compressed)
      frame_counts.tsv                 per-frame water counts before and after reduction
    <case>-solute.snap                 prepared structure (protein, ligand, crystal waters)
scripts/                     structure preparation, snapshot reduction and analysis (scripts/README.md)
```

### Snapshot files

The files keep the BMOC snapshot format (version 20). The `parameters` line on line 2 gives the
set's B' as `B`. Each `snapshot` frame lists one water per line: type, position (x y z, Å, in the
deposited PDB frame), orientation, and energy terms. Two reductions were made for publication:

- **Solute moved to its own file:** the frames hold waters only. Each case's solute is in
  `<case>-solute.snap` (see below).
- **Analysis region only:** each frame keeps only the waters within 9.4 Å of any heavy atom of
  the holo entry's ligand. This is the analysis region (8 Å) plus the site radius (1.4 Å), so
  every water the analysis can count is kept. Apo cases use the holo ligand's coordinates.
  Each frame's `nFragments` count is rewritten to the number of waters kept. The original
  whole-box counts are in each replicate's `frame_counts.tsv` (set, step, waters in the whole
  box, waters kept).

### Truncated originals

Six of the 75,515 original snapshot files end partway through their last frame (the run stopped while
writing it). The published versions keep only the complete frames:

| Case | Replicate | Set file | Frames kept |
|---|---|---|---|
| 5I29_holo | water_18 | V2425_H2O_18-48 | 46 of 47 |
| 6BIK_holo | water_27 | V2435_H2O_27-5 | 50 of 51 |
| 6BKE_apo | water_15 | V2438_H2O_15-56 | 50 of 51 |
| 6BKW_apo | water_20 | V2442_H2O_20-19 | 50 of 51 |
| 6BQA_holo | water_25 | V2423_H2O_25-51 | 33 of 34 |
| 6EP9_apo | water_2 | V2446_H2O_2-30 | 50 of 51 |

### Solute files

`data/<case>/<case>-solute.snap` is the structure as prepared for simulation, in the same snapshot
format with no frames (`nTotalSnapshots 0`, `nBaseFragments 0`). Every solute atom of the simulation
is in it with exactly the coordinates the simulation used (checked atom by atom against the
simulation snapshots for all 36 cases), so use it rather than the PDB entry. It also holds entries
that were **not** part of the simulated solute:

- the crystallographic waters (`HOH`), kept as a reference for the placement tests;
- in `apo` cases, the ligand (apo and holo cases share one prepared file; the apo simulation
  had no ligand);
- crystallization additives: sulfate (`SO4_*`) in 6BKE and 6BKH, `FPZ` in 6BKW;
- chain B of 6BQD (only chain A was simulated).

The simulated solute is chain A protein, plus the ligand in `holo` cases and, for 5I29, the
Ca²⁺ ion.

Read the `.snap.zst` files with `zstd -dc`, or with the readers in `scripts/`, which accept `.snap.zst`
directly. They are stored with [Git LFS](https://git-lfs.com/): install it before cloning,
or set `GIT_LFS_SKIP_SMUDGE=1` to clone the scripts without the data.

## License

- Code in `scripts/`: [MIT](LICENSE). The deposited structures in `scripts/inputs/structures/`
  are from the wwPDB, and the pIC50 values in `scripts/inputs/reference_lukac2021.tsv` are from
  Lukac et al. (2021).
- Data in `data/`: [Creative Commons Attribution 4.0 International (CC BY 4.0)](data/LICENSE).

© 2026 Conifer Point Pharmaceuticals.
