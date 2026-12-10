# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Where the analysis scripts look for data, inputs and results.

  DATA     case folders <PDB>_<holo|apo>/ with water*/ replicate folders   (env BWD_DATA,    default <repo>/data)
  INPUTS   manifest.tsv, reference tables, structures/<PDB>.pdb           (env BWD_INPUTS,  default <repo>/scripts/inputs)
  RESULTS  analysis outputs; per-case tables go in RESULTS/cases/         (env BWD_RESULTS, default ./results)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BWD_DATA", REPO / "data"))
INPUTS = Path(os.environ.get("BWD_INPUTS", REPO / "scripts" / "inputs"))
RESULTS = Path(os.environ.get("BWD_RESULTS", Path.cwd() / "results"))
