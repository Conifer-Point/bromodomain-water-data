#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Prep holo + apo BMOC start states from deposited PDB entries (water-map campaigns).

Reads <root>/manifest.tsv (format and this campaign's entries: ../inputs/manifest.tsv; procedure in
README.md beside this script).
For each entry writes projects/<project>/<PDB>_{holo,apo}/ holding the deposited <PDB>.pdb
(crystal-water reference), <case>.prep.json, and bfd-server's <case>-solute.snap /
<case>-start.ckpt / <lig>_<case>.fdb.

Every load path starts from structures/fixed/<PDB>.pdb: the deposited entry with chain-A side
chains rebuilt by fix_sidechains.py (PDBFixer), since bfd truncates incomplete side
chains to ALA.

Two load paths:
  * protonate=no  -- the fixed PDB with `postprocessing: all` (reduce + het-dict ligand H).
  * protonate=yes -- pass 1 runs `keep_reduce_files` to capture bfd's own reduce output, then
    protonate_ligand.py rebuilds the ligand cationic with CONECT bonds, and pass 2 loads
    that with `load_and_type` + `source: user` (the user source enables the final
    add-missing-hydrogens pass, so the protein is atom-for-atom what `all` produces).
Holo and apo of an entry always load the same input; only the selector differs.

Guards (a case is FAIL unless all hold): rc 0; snap + ckpt written; the log has none of
bfd's silent-drop messages (a ligand that fails typing is left out of the simulation with
rc 0); holo has <lig>_<case>.fdb with the expected formal charge; holo selects exactly
one more residue than apo; no residue was truncated to ALA.

Usage: prep_cases.py --root DIR --bfd-server PATH [--manifest TSV] [--only PDB,PDB]
                     [--rdkit-python PATH] [--workers N]
"""
import argparse
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = Path(".")  # campaign root, set from --root in main()
DEFAULT_RDKIT_PYTHON = sys.executable  # any Python with RDKit + PDBFixer + OpenMM
PYTHON_RDKIT = DEFAULT_RDKIT_PYTHON
MANIFEST_COLUMNS = (
    "project",
    "pdb",
    "ligand",
    "compound",
    "keep_ions",
    "name_mappings",
    "protonate",
    "note",
)
SILENT_DROPS = (
    "Skipping for simulation",
    "Skipping writing fdb",
    "Failed getting charges",
    "Typing Error",
    "with ALA type",
    "full complement of backbone atoms",
)


def run_bfd(bfd: str, prep_json: Path, log: Path, keep_workdir: bool = False):
    """One bfd-server process in a private cwd and its own process group."""
    work = Path(tempfile.mkdtemp(prefix="bfdprep_", dir=ROOT / ".scratch"))
    with log.open("w") as fh:
        p = subprocess.Popen(
            [bfd, "-write-solute-files", str(prep_json)],
            cwd=work,
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            rc = p.wait(timeout=900)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = -9
    if not keep_workdir:
        shutil.rmtree(work, ignore_errors=True)
    return rc, work


def selector(row: dict, holo: bool) -> str:
    parts = ["protein"]
    if holo:
        parts.append(f"ligand {row['ligand']}")
    if row["keep_ions"] != "-":
        parts += [f"ligand {ion}" for ion in row["keep_ions"].split(",")]
    # bfd's selector grammar rejects a parenthesised single term: "(protein)" is an error.
    return "chain A and " + (parts[0] if len(parts) == 1 else "(" + " or ".join(parts) + ")")


def write_json(
    path: Path,
    pdb_id: str,
    file: Path,
    postprocessing: str,
    mappings: str,
    case: str,
    sel: str,
    source: str | None = None,
) -> None:
    lo = {"postprocessing": postprocessing}
    if mappings != "-":
        lo["nameMappings"] = mappings
    fls = {"pdbId": pdb_id, "file": str(file), "loadOptions": lo}
    if source:
        fls["source"] = source
    spec = {"file_load_specs": fls, "case": case, "bmoc_selector": sel}
    if case.endswith("_tmp"):
        spec["destination"] = str(path.parent)
    path.write_text(json.dumps(spec, indent=1) + "\n")


def template_smiles(lig: str) -> str:
    for ln in (ROOT / "ligands" / "rcsb_smiles.txt").read_text().splitlines():
        if ln.startswith(lig + " "):
            return ast.literal_eval(ln.split(" ", 1)[1])["SMILES_stereo"]
    raise KeyError(lig)


def fixed_input(pdb: str) -> Path:
    """Deposited PDB with chain-A side chains rebuilt by fix_sidechains.py (PDBFixer)."""
    out = ROOT / "structures" / "fixed" / f"{pdb}.pdb"
    out.parent.mkdir(exist_ok=True)
    r = subprocess.run(
        [
            PYTHON_RDKIT,
            str(TOOLS / "fix_sidechains.py"),
            str(ROOT / "structures" / f"{pdb}.pdb"),
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError("fix_sidechains: " + (r.stderr or r.stdout).strip().splitlines()[-1])
    (out.parent / f"{pdb}.rebuilt.txt").write_text(r.stdout.strip().splitlines()[-1] + "\n")
    return out


def protonated_input(row: dict, bfd: str, entry_dir: Path, fixed: Path) -> Path:
    """Pass 1 (bfd reduce) + ligand rebuild. Returns the fully hydrogenated input PDB."""
    pdb = row["pdb"]
    scratch = entry_dir / "_pass1"
    scratch.mkdir(parents=True, exist_ok=True)
    pj = scratch / "pass1.prep.json"
    write_json(
        pj, pdb, fixed, "keep_reduce_files", row["name_mappings"], f"{pdb}_tmp", selector(row, True)
    )
    rc, work = run_bfd(bfd, pj, scratch / "pass1.log", keep_workdir=True)
    reduced = work / "temp" / f"{pdb}_1_reduce.pdb"
    if rc != 0 or not reduced.exists():
        raise RuntimeError(f"pass 1 rc={rc}, reduce output present={reduced.exists()}")
    shutil.copy2(reduced, entry_dir / f"{pdb}_reduce.pdb")
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(scratch, ignore_errors=True)
    # bfd writes binding-site-specs to <dest>/../structures/<dest name>/ -- pass 1's by-product.
    shutil.rmtree(entry_dir.parent / "structures" / "_pass1", ignore_errors=True)
    try:
        (entry_dir.parent / "structures").rmdir()  # only if now empty
    except OSError:
        pass
    out = entry_dir / f"{pdb}_prot.pdb"
    r = subprocess.run(
        [
            PYTHON_RDKIT,
            str(TOOLS / "protonate_ligand.py"),
            str(entry_dir / f"{pdb}_reduce.pdb"),
            str(out),
            row["ligand"],
            template_smiles(row["ligand"]),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError("protonate_ligand: " + (r.stderr or r.stdout).strip().splitlines()[-1])
    (entry_dir / f"{pdb}_prot.txt").write_text(r.stdout)
    return out


def prep_entry(row: dict, bfd: str) -> list[tuple]:
    pdb, proj, lig = row["pdb"], row["project"], row["ligand"]
    results = []
    entry_dir = ROOT / "projects" / proj / f"{pdb}_holo"
    entry_dir.mkdir(parents=True, exist_ok=True)
    try:
        fixed = fixed_input(pdb)
        if row["protonate"] == "yes":
            src, pp, source = protonated_input(row, bfd, entry_dir, fixed), "load_and_type", "user"
            want_charge = 1
        else:
            src, pp, source = fixed, "all", None
            want_charge = 0
    except Exception as e:  # noqa: BLE001 - reported per case
        return [(proj, f"{pdb}_{s}", "FAIL", str(e)) for s in ("holo", "apo")]

    selected = {}
    for state in ("holo", "apo"):
        case = f"{pdb}_{state}"
        cdir = ROOT / "projects" / proj / case
        cdir.mkdir(parents=True, exist_ok=True)
        for stale in [*cdir.glob("*-solute.snap"), *cdir.glob("*-start.ckpt"), *cdir.glob("*.fdb")]:
            stale.unlink()
        shutil.copy2(ROOT / "structures" / f"{pdb}.pdb", cdir / f"{pdb}.pdb")
        file_ = cdir / (f"{pdb}_fixed.pdb" if src == fixed else src.name)
        if src.resolve() != file_.resolve():
            shutil.copy2(src, file_)
        pj = cdir / f"{case}.prep.json"
        write_json(
            pj, pdb, file_, pp, row["name_mappings"], case, selector(row, state == "holo"), source
        )
        log = cdir / f"{case}.prep.log"
        rc, _ = run_bfd(bfd, pj, log)
        text = log.read_text(errors="replace")
        problems = []
        if rc != 0:
            problems.append(f"rc={rc}")
        if (
            not (cdir / f"{case}-solute.snap").exists()
            or not (cdir / f"{case}-start.ckpt").exists()
        ):
            problems.append("missing snap/ckpt")
        problems += [f"log: {m}" for m in SILENT_DROPS if m in text]
        m = re.findall(r"(\d+) residues, \d+ fragments, \d+ skGroups selected", text)
        selected[state] = int(m[-1]) if m else None
        if state == "holo":
            fdb = cdir / f"{lig}_{case}.fdb"
            if not fdb.exists():
                problems.append(f"no {fdb.name}")
            else:
                fc = re.search(
                    rf"^name {re.escape(lig)} .*?\nformal-charge (-?\d+)",
                    fdb.read_text(),
                    re.S | re.M,
                )
                if not fc or int(fc.group(1)) != want_charge:
                    problems.append(
                        f"{lig} formal charge {fc.group(1) if fc else '?'} != {want_charge}"
                    )
        results.append(
            [proj, case, "FAIL" if problems else "ok", "; ".join(problems), selected[state]]
        )
    if None not in selected.values() and selected["holo"] != selected["apo"] + 1:
        for r in results:
            r[2] = "FAIL"
            r[3] = (
                r[3] + "; " if r[3] else ""
            ) + f"holo/apo residues {selected['holo']}/{selected['apo']}"
    return [tuple(r) for r in results]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument(
        "--root",
        type=Path,
        required=True,
        help="campaign root holding manifest.tsv, structures/, ligands/, projects/",
    )
    ap.add_argument("--manifest", type=Path, help="default: <root>/manifest.tsv")
    ap.add_argument(
        "--rdkit-python",
        default=DEFAULT_RDKIT_PYTHON,
        help="Python with RDKit + PDBFixer + OpenMM (default %(default)s)",
    )
    ap.add_argument("--bfd-server", required=True, help="bfd-server executable (BMaps)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    global ROOT, PYTHON_RDKIT
    ROOT, PYTHON_RDKIT = args.root.resolve(), args.rdkit_python
    (ROOT / ".scratch").mkdir(exist_ok=True)
    rows = []
    for ln in (args.manifest or ROOT / "manifest.tsv").read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        fields = (ln.split("\t") + [""] * len(MANIFEST_COLUMNS))[: len(MANIFEST_COLUMNS)]
        rows.append(dict(zip(MANIFEST_COLUMNS, fields, strict=True)))
    if args.only:
        want = set(args.only.split(","))
        rows = [r for r in rows if r["pdb"] in want]
    with ThreadPoolExecutor(args.workers) as ex:
        out = [r for res in ex.map(lambda r: prep_entry(r, args.bfd_server), rows) for r in res]
    summary = ROOT / ("prep_summary.tsv" if not args.only else "prep_summary.only.tsv")
    with summary.open("w") as fh:
        fh.write(f"# bfd-server {args.bfd_server}\nproject\tcase\tstatus\tresidues\tproblems\n")
        for proj, case, st, why, n in out:
            fh.write(f"{proj}\t{case}\t{st}\t{n}\t{why}\n")
    print(summary.read_text())
    try:
        (ROOT / ".scratch").rmdir()  # per-process scratch dirs are removed as they finish
    except OSError:
        pass
    return 0 if all(r[2] == "ok" for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
