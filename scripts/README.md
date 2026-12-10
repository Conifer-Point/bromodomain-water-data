# scripts

Python used to prepare the structures, reduce the published snapshots, and run the analysis
reported in the manuscript. All code here is under the MIT License (`../LICENSE`).

```
analysis/     the analysis, run in order by run_analysis.sh
prep/         structure preparation from the deposited PDB entries (see prep/README.md)
reduction/    filter_binding_site_waters.py: how the published snapshots were made from the originals
inputs/       manifest.tsv, reference tables, deposited and side-chain-completed structures
```

## Requirements

- Python 3.10 or later with NumPy.
- The `zstd` command-line tool (snapshot files are `.snap.zst`).
- Git LFS, to fetch the snapshot files (`git lfs pull`).
- For `prep/` only: RDKit, PDBFixer and OpenMM, and BMaps' `bfd-server` (not included).

## Running the analysis

```bash
git lfs pull                                   # fetch the snapshot files
scripts/analysis/run_analysis.sh -j 8          # writes ./results
```

`run_analysis.sh` takes optional case names (for example `5I80_holo 5I80_apo`) to run part of
the set; steps 2-4 need every case. Locations come from `analysis/paths.py` and can be changed
with the environment variables `BWD_DATA` (default `data/`), `BWD_INPUTS` (default
`scripts/inputs/`) and `BWD_RESULTS` (default `./results`).

| Step | Script | Output |
|---|---|---|
| 1 | `water_site_autocorr.py` (with `water_convergence_stats.py`) | `results/cases/<case>_{crystal,cluster}.per_{run,site}.tsv`: occupancy of each crystal water and of each simulated density peak, per replicate and B' set, with convergence statistics |
| 2 | `water_nittinger_score.py` | `results/nittinger.{placement,sites,sar}.tsv`: placement at B' 0, threshold B' (B'½) per water, and the SAR pairs |
| 3 | `nittinger_map.py` | `results/nittinger.map.tsv`: the numbered waters of Nittinger et al. (2019) mapped onto the crystal sites |
| 4 | `nittinger_paper.py --bprime -2` | `results/paper.{placement.tsv,matrices.txt,summary.json}`: Tests 1-3 of the manuscript (placement distances, waters in the area of interest, network distance matrices and RMSDs) |

Also included, run by hand after step 4: `recount.py` (Test 2 counts only), `placement_by_replicate.py`
(placement per replicate against the pooled peak) and `displaced_waters.py` (crystal waters a
ligand displaces in each SAR pair; used to check the compound mapping in
`inputs/reference_lukac2021.tsv`).

### Reproducibility check

Run on the published files, the pipeline gives the same output as the original analysis of the
full snapshots: every column of `results/cases/` is identical for 30 of the 36 cases, and the
manuscript's tables (`paper.placement.tsv`, `paper.matrices.txt`, the numbered-water map and the
SAR pairs) are identical for all 36. The other six cases each contain one original snapshot file
that ends partway through its last frame (listed in `../README.md`); the original analysis read
that partial frame and the published file drops it, which changes 10 area-under-curve values in
`nittinger.sites.tsv` in the fourth significant figure. The `meter_pass` column of
`nittinger.placement.tsv` is empty here: it comes from BMOC's equilibrium meters, whose summary
script and log files are not included.

## Inputs

- `manifest.tsv`: one row per PDB entry: target, PDB ID, ligand, compound number, kept ions,
  residue-name mappings, whether the ligand was protonated (cationic).
- `reference_lukac2021.tsv`: pIC50 and PIE values from Lukac et al., J. Comput.-Aided Mol. Des.
  35:1025 (2021), with the compound-to-PDB mapping used here.
- `sar_pairs.tsv`: the matched pairs compared for water displacement.
- `structures/<PDB>.pdb`: the deposited entries (wwPDB); `structures/fixed/` holds the same
  entries with incomplete chain-A side chains rebuilt by `prep/fix_sidechains.py`
  (`<PDB>.rebuilt.txt` lists the rebuilt residues).
- `ligands/rcsb_smiles.txt`: RCSB chemical-component SMILES and InChI for the ligands.

## Reduced snapshots

`reduction/filter_binding_site_waters.py` made the published snapshot files from the originals:
it drops the solute block and keeps the waters within 9.4 Å of any heavy atom of the holo ligand,
rewriting each frame's water count and logging the original count (`frame_counts.tsv`).
`water_site_autocorr.py` reads `frame_counts.tsv` when present, so its output is the same as
from the original files.
