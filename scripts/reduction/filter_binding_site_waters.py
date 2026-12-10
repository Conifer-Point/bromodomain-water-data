#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Reduce a BMOC water snapshot file to the waters in the analysis region around the ligand.

The output keeps the BMOC snapshot format (version 20): the header and `parameters` lines, the
fragment definitions, and every `snapshot` frame. Two things change:

* the solute block (from the `solute` line up to `nBaseFragments`) is removed;
* each frame keeps only the fragments in the region, and its `nFragments` / `nGCFragments` counts
  are rewritten to match. The original counts can be written with --frame-log.

The region (pick one):
  --ligand-pdb PDB --ligand RES [--chain A] [--radius 9.4]
        waters within --radius of any heavy atom of ligand RES (chain --chain, altloc blank or A)
        in PDB. This is the region of water_site_autocorr.py (--region-radius 8) widened by its
        --site-radius (1.4 A), so every water that analysis can count is kept.
  --center X Y Z --radius R
        one sphere.
  (neither)
        the bindingSites "<radius> <x> <y> <z>" sphere(s) of the file's own `parameters` line.

A water's position is its fragment origin (columns 2-4 of a fragment line).

Usage: filter_binding_site_waters.py IN OUT [region options] [--frame-log TSV]
       IN/OUT may be .snap or .snap.zst; '-' = stdin/stdout (plain text).
"""

import argparse
import io
import re
import subprocess
import sys

SNAP_RE = re.compile(r"^snapshot step (\S+) nFragments (\d+) nGCFragments (\d+)(.*)$")
BSITE_RE = re.compile(r'bindingSites "([^"]*)"')


def header_spheres(params_line):
    m = BSITE_RE.search(params_line)
    if not m:
        raise SystemExit("no bindingSites field in the parameters line; give a region")
    spheres = []
    for part in m.group(1).split(";"):
        vals = [float(v) for v in part.split()]
        if len(vals) != 4:
            raise SystemExit(f"cannot parse binding site {part!r}")
        r, x, y, z = vals
        spheres.append((x, y, z, r))
    return spheres


def ligand_atoms(path, resname, chain):
    """Heavy atoms of resname in chain, altloc blank or A (as water_site_autocorr.pdb_atoms)."""
    out = []
    for ln in open(path):
        if not ln.startswith(("ATOM", "HETATM")) or ln[21] != chain:
            continue
        if ln[17:20].strip() == resname and ln[76:78].strip() != "H" and ln[16] in " A":
            out.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    if not out:
        raise SystemExit(f"ligand {resname} (chain {chain}) not found in {path}")
    return out


class Region:
    """Union of spheres (x, y, z, r), with a bounding-box prefilter."""

    def __init__(self, spheres):
        self.spheres = [(x, y, z, r * r) for x, y, z, r in spheres]
        self.lo = [min(s[i] - s[3] for s in spheres) for i in range(3)]
        self.hi = [max(s[i] + s[3] for s in spheres) for i in range(3)]

    def contains(self, x, y, z):
        lo, hi = self.lo, self.hi
        if not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]):
            return False
        for cx, cy, cz, r2 in self.spheres:
            if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2:
                return True
        return False


def open_in(path):
    if path == "-":
        return sys.stdin
    if path.endswith(".zst"):
        p = subprocess.Popen(["zstd", "-dcq", path], stdout=subprocess.PIPE)
        return io.TextIOWrapper(p.stdout, encoding="ascii")
    return open(path, encoding="ascii")


def filter_stream(fin, fout, region=None, frame_log=None):
    """Return (frames, waters_in, waters_kept). frame_log gets (step, n_total, n_kept) per frame."""
    header = []
    for line in fin:
        if line.startswith("solute "):
            break
        header.append(line)
    else:
        raise SystemExit("no solute line: not a full BMOC snapshot file")
    if not header or not header[0].startswith("BMOC snapshot version"):
        raise SystemExit("not a BMOC snapshot file")
    if region is None:
        params = next((h for h in header if h.startswith("parameters ")), None)
        if params is None:
            raise SystemExit("no parameters line")
        region = Region(header_spheres(params))
    fout.writelines(header)
    for line in fin:  # skip the solute block
        if line.startswith("nBaseFragments"):
            fout.write(line)
            break
    else:
        raise SystemExit("no nBaseFragments line")

    frames = n_in = n_kept = 0
    cur = None  # [match, kept lines, nFragments, nGCFragments, lines seen]

    def close_frame():
        nonlocal n_kept
        if cur is None:
            return
        m, kept, n_frag, n_gc, seen = cur
        if seen != n_frag:
            raise SystemExit(f"frame has {seen} fragment lines, header says {n_frag}")
        # In these water runs every fragment is a grand-canonical fragment.
        if n_frag != n_gc:
            raise SystemExit(f"nFragments {n_frag} != nGCFragments {n_gc}: not handled")
        fout.write(
            f"snapshot step {m.group(1)} nFragments {len(kept)} nGCFragments {len(kept)}{m.group(4)}\n"
        )
        fout.writelines(kept)
        n_kept += len(kept)
        if frame_log is not None:
            frame_log.append((m.group(1), n_frag, len(kept)))

    for line in fin:
        m = SNAP_RE.match(line)
        if m:
            close_frame()
            cur = [m, [], int(m.group(2)), int(m.group(3)), 0]
            frames += 1
            continue
        if cur is None:
            fout.write(line)  # fragment definitions, blank lines
            continue
        f = line.split()
        if not f:
            continue
        cur[4] += 1
        n_in += 1
        if region.contains(float(f[1]), float(f[2]), float(f[3])):
            cur[1].append(line)
    close_frame()
    return frames, n_in, n_kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--ligand-pdb")
    ap.add_argument("--ligand")
    ap.add_argument("--chain", default="A")
    ap.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    ap.add_argument("--radius", type=float, help="default 9.4 with --ligand-pdb")
    ap.add_argument("--frame-log", help="append step, original and kept counts per frame (TSV)")
    ap.add_argument("--level", type=int, default=19, help="zstd level for .zst output (default 19)")
    a = ap.parse_args()

    region = None
    if a.ligand_pdb or a.ligand:
        if not (a.ligand_pdb and a.ligand) or a.center:
            ap.error("--ligand-pdb and --ligand go together, without --center")
        r = 9.4 if a.radius is None else a.radius
        region = Region([(*xyz, r) for xyz in ligand_atoms(a.ligand_pdb, a.ligand, a.chain)])
    elif a.center:
        if a.radius is None:
            ap.error("--center needs --radius")
        region = Region([(*a.center, a.radius)])
    elif a.radius is not None:
        ap.error("--radius needs --center or --ligand-pdb")

    fin = open_in(a.input)
    proc = None
    if a.output == "-":
        fout = sys.stdout
    elif a.output.endswith(".zst"):
        proc = subprocess.Popen(
            ["zstd", "-q", f"-{a.level}", "-f", "-o", a.output], stdin=subprocess.PIPE
        )
        fout = io.TextIOWrapper(proc.stdin, encoding="ascii")
    else:
        fout = open(a.output, "w", encoding="ascii")
    log = [] if a.frame_log else None
    frames, n_in, n_kept = filter_stream(fin, fout, region, log)
    fout.close()
    if proc and proc.wait() != 0:
        raise SystemExit("zstd failed")
    if a.frame_log:
        with open(a.frame_log, "a") as fh:
            fh.writelines(f"{s}\t{n}\t{k}\n" for s, n, k in log)
    print(f"{a.input}\tframes {frames}\twaters {n_in}\tkept {n_kept}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
