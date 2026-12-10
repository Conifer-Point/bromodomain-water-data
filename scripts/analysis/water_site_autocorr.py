#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Per-site water occupancy autocorrelation and effective sample size from BMOC water runs.

Purpose: choose observation settings for water annealing runs, and score sites against crystal waters.
Within one B' set, BMOC writes `number-of-samples` frames, spaced
steps-per-frag-per-snap x N moves apart. Whether those frames are independent depends on each site's
correlation time. This script measures it per site and per B' set, so production can store only as
many frames as carry information (n ~ n_eff) and spend the rest of the budget on total steps or
replicates.

For every replicate dir (water, water_2, ...), every snapshot file (one per schedule set; .snap
or .snap.zst) and every site, it builds the occupancy time series x_t (1 if any water lies
within --site-radius of the site in frame t) and reports:
  p        mean occupancy
  g        statistical inefficiency 1 + 2 * sum_t (1 - t/T) C(t), summed until C(t) first <= 0
           (Chodera/pymbar initial-sequence estimator); n_eff = T / g
  tau_sw   correlation time in sweeps (moves per water): (g - 1)/2 x frame spacing in sweeps
  se_in    within-run standard error of p: sqrt(p(1 - p) / n_eff)
  frozen   occupancy never changed during the set (g undefined; the set says nothing about
           fluctuations, only the state it sat in)
Across replicates, for each site and B' set it compares the between-replicate SD of p with the
typical within-run SE. If between >> within, replicates (network diversity) dominate the error,
and more frames or steps per run will not help.

Equilibrium tests:
  drift    within one replicate and set: occupancy in the last third of the frames minus the
           first third, and drift_z = drift / sqrt(var_1 g_1 / k + var_3 g_3 / k), each third with
           its own variance and g (Geweke form, as bmoc's equilibrium meters). |drift_z| > 2 in
           about 5% of series is chance; more means the set is still relaxing when observation
           starts, so its frames are not samples of one distribution. Frozen series carry no drift
           information and are left out.
  R-hat    across replicates, per site and set: split-R-hat (Gelman-Rubin) over 2R chains, each
           replicate cut into halves so drift within a run also counts. With W the mean within-chain
           variance and B the between-chain variance of the chain means (L frames per chain),
           R-hat = sqrt(((L - 1)/L W + B/L) / W). Values above 1.1 mean the replicates have not
           sampled the same distribution. All chains frozen in one state give 1; frozen in
           different states (W = 0, B > 0) give infinity.

Replicates needed: the per-run occupancy spread across replicates, sd_between, already includes
within-run noise, so the standard error of the replicate mean is sd_between / sqrt(R), and
R_needed = ceil((sd_between / --target-se)^2) for a target SE on each site's mean occupancy
(default 0.05). Reported per set as median / p90 / max over sites. "Bimodal" sites are held
mostly empty in some replicates and mostly full in others (min p < 0.1, max p > 0.9): they are
different network states, and only more replicates sample them. sd_between from a handful of
replicates is itself uncertain (relative error ~ 1/sqrt(2(R-1)), ~24% at R = 10), so treat
R_needed as an estimate and confirm it with more replicates where it matters.

Sites (--sites):
  crystal  water oxygens (HOH, chain --chain) from the deposited PDB, i.e. the comparison set.
  cluster  density peaks of the simulated waters: oxygens pooled over all frames of every set
           at or below --cluster-bprime in all replicates, greedily clustered (--site-radius);
           peaks with pooled occupancy >= --min-site-occ are kept.
Restrict to an area of interest with --ligand-pdb/--ligand/--region-radius (sites within R of
any ligand heavy atom; for an apo case, pass the holo entry's PDB + ligand -- same coordinates).

Snapshot coordinates are in the deposited PDB frame (solute translation 0, identity rotation;
checked for 5I80). A water's position is its fragment origin, within 0.07 A of its oxygen.

Published snapshots (bromodomain-water-data) keep only the waters near the ligand, so a frame's
nFragments is the number kept. When a replicate folder holds frame_counts.tsv, the whole-box count
is read from it instead (it sets mean_waters, frame_spacing_sweeps and tau_sweeps).

Usage:
  water_site_autocorr.py --case-dir DIR [--sites crystal --pdb X.pdb] [--ligand-pdb X.pdb
      --ligand LIG --region-radius 8] [--site-radius 1.4] [--out PREFIX]
Writes PREFIX.per_run.tsv, PREFIX.per_site.tsv, and prints a summary per B' set.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
from collections import defaultdict
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from water_convergence_stats import drift_z as rank_drift_z  # noqa: E402
from water_convergence_stats import ess_bulk as rank_ess_bulk  # noqa: E402
from water_convergence_stats import rhat as rank_rhat  # noqa: E402

SNAP_RE = re.compile(r"-(\d+)\.snap(\.zst)?$")
BPRIME_RE = re.compile(r"\sB\s+(-?\d+(?:\.\d*)?)\s")
FRAME_RE = re.compile(r"^snapshot step (\d+) nFragments (\d+)")


def open_snap(path: str):
    """Text line iterator over a .snap or .snap.zst."""
    if path.endswith(".zst"):
        p = subprocess.Popen(
            ["zstd", "-dcq", path], stdout=subprocess.PIPE, text=True, errors="replace"
        )
        return p.stdout
    return open(path, errors="replace")


def read_frames(path: str, lo: np.ndarray | None, hi: np.ndarray | None):
    """Yield (step, n_waters, positions) per frame; positions clipped to the [lo, hi] box."""
    fh = open_snap(path)
    bprime = None
    step = n = None
    rows: list[list[float]] = []
    for i, line in enumerate(fh):
        if i == 1:
            m = BPRIME_RE.search(" " + line + " ")
            bprime = float(m.group(1)) if m else None
            yield ("bprime", bprime, None)
            continue
        m = FRAME_RE.match(line)
        if m:
            if step is not None:
                yield (step, n, np.array(rows).reshape(-1, 3))
            step, n, rows = int(m.group(1)), int(m.group(2)), []
            continue
        if step is None:
            continue
        f = line.split()
        if len(f) < 4:
            continue
        try:
            xyz = [float(f[1]), float(f[2]), float(f[3])]
        except ValueError:
            continue
        if lo is not None and not (
            lo[0] <= xyz[0] <= hi[0] and lo[1] <= xyz[1] <= hi[1] and lo[2] <= xyz[2] <= hi[2]
        ):
            continue
        rows.append(xyz)
    if step is not None:
        yield (step, n, np.array(rows).reshape(-1, 3))


def frame_counts(rep_dir: str) -> dict[tuple[int, int], int]:
    """(set, step) -> whole-box water count from rep_dir/frame_counts.tsv, if present."""
    path = os.path.join(rep_dir, "frame_counts.tsv")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as fh:
        next(fh)
        for ln in fh:
            s, step, n, _kept = ln.split()
            out[(int(s), int(step))] = int(n)
    return out


def pdb_atoms(path: str, chain: str, resname: str | None, hoh: bool) -> np.ndarray:
    out = []
    for ln in open(path):
        if not ln.startswith(("ATOM", "HETATM")) or ln[21] != chain:
            continue
        rn = ln[17:20].strip()
        if hoh and rn == "HOH" and ln[12:16].strip() == "O" and ln[16] in " A":
            out.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        elif resname and rn == resname and ln[76:78].strip() != "H" and ln[16] in " A":
            out.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.array(out).reshape(-1, 3)


def stat_inefficiency(x: np.ndarray) -> float | None:
    """g = 1 + 2 sum (1 - t/T) C(t), truncated at the first C(t) <= 0. None if x is constant."""
    n = len(x)
    dx = x - x.mean()
    var = (dx * dx).mean()
    if var == 0 or n < 4:
        return None
    g = 1.0
    for t in range(1, n - 1):
        c = (dx[:-t] * dx[t:]).mean() / var
        if c <= 0:
            break
        g += 2.0 * c * (1.0 - t / n)
    return max(g, 1.0)


def cluster_sites(
    points: np.ndarray, radius: float, n_frames: int, min_occ: float, voxel: float = 0.5
) -> np.ndarray:
    """Greedy density peaks on a voxel grid: take the densest voxel, assign every pooled point
    within ``radius`` of it to a site (centre = their mean), remove them, repeat until a
    candidate's pooled occupancy (points / frames) falls below ``min_occ``."""
    if not len(points):
        return np.zeros((0, 3))
    keys = np.floor(points / voxel).astype(np.int64)
    uniq, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    vox_pts = {tuple(uniq[v]): order[bounds[v] : bounds[v + 1]] for v in range(len(uniq))}
    alive = np.ones(len(points), bool)
    live_count = {k: len(ix) for k, ix in vox_pts.items()}
    reach = int(np.ceil(radius / voxel))
    offs = [
        (a, b, c)
        for a in range(-reach, reach + 1)
        for b in range(-reach, reach + 1)
        for c in range(-reach, reach + 1)
    ]
    sites = []
    while live_count:
        k = max(live_count, key=live_count.get)
        center = (np.array(k) + 0.5) * voxel
        near = []
        for o in offs:
            ix = vox_pts.get((k[0] + o[0], k[1] + o[1], k[2] + o[2]))
            if ix is None:
                continue
            ix = ix[alive[ix]]
            if len(ix):
                d2 = ((points[ix] - center) ** 2).sum(1)
                near.append(ix[d2 < radius * radius])
        near = np.concatenate(near) if near else np.zeros(0, int)
        if len(near) / n_frames < min_occ:
            break
        sites.append(points[near].mean(0))
        alive[near] = False
        for o in offs:
            kk = (k[0] + o[0], k[1] + o[1], k[2] + o[2])
            if kk in live_count:
                c = int(alive[vox_pts[kk]].sum())
                if c:
                    live_count[kk] = c
                else:
                    del live_count[kk]
    return np.array(sites).reshape(-1, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case-dir", required=True, help="case dir holding water*/ replicate dirs")
    ap.add_argument("--sites", choices=["crystal", "cluster"], default="crystal")
    ap.add_argument("--pdb", help="deposited PDB for crystal sites")
    ap.add_argument("--chain", default="A")
    ap.add_argument("--ligand-pdb", help="PDB holding the ligand that defines the region")
    ap.add_argument("--ligand", help="ligand residue name for the region")
    ap.add_argument("--region-radius", type=float, default=8.0)
    ap.add_argument("--site-radius", type=float, default=1.4)
    ap.add_argument(
        "--cluster-bprime",
        type=float,
        default=-2.0,
        help="cluster sites from sets with B' at or below this value",
    )
    ap.add_argument("--min-site-occ", type=float, default=0.2)
    ap.add_argument(
        "--target-se",
        type=float,
        default=0.05,
        help="target standard error of a site's replicate-mean occupancy",
    )
    ap.add_argument(
        "--strides",
        default="1",
        help="comma list: also analyse every k-th snapshot (e.g. 1,2,4). Thinning a run by k is "
        "the same as storing 1/k of the snapshots at k-times the spacing, at equal total steps.",
    )
    ap.add_argument("--out", default="water_autocorr")
    ap.add_argument(
        "--replicates",
        help="regex on replicate dir names to keep (e.g. '^water(_([2-9]|1[01]))?$' for the "
        "first 11)",
    )
    args = ap.parse_args()
    strides = sorted({int(x) for x in args.strides.split(",") if x.strip()})

    reps = sorted(d for d in glob.glob(os.path.join(args.case_dir, "water*")) if os.path.isdir(d))
    if args.replicates:
        keep = re.compile(args.replicates)
        reps = [d for d in reps if keep.search(os.path.basename(d))]
    if not reps:
        sys.exit(f"no water*/ dirs under {args.case_dir}")

    region = None
    if args.ligand_pdb and args.ligand:
        region = pdb_atoms(args.ligand_pdb, args.chain, args.ligand, hoh=False)
        if not len(region):
            sys.exit(f"ligand {args.ligand} not found in {args.ligand_pdb}")
    pad = args.region_radius + args.site_radius
    lo = region.min(0) - pad if region is not None else None
    hi = region.max(0) + pad if region is not None else None

    def in_region(pts: np.ndarray) -> np.ndarray:
        if region is None:
            return np.ones(len(pts), bool)
        d2 = ((pts[:, None, :] - region[None, :, :]) ** 2).sum(-1)
        return d2.min(1) <= args.region_radius**2

    # Read every frame once: per (rep, set) -> bprime, steps, N, positions-in-box.
    data: dict[tuple[str, int], dict] = {}
    for rep in reps:
        box_n = frame_counts(rep)
        for path in sorted(glob.glob(os.path.join(rep, "*.snap*"))):
            m = SNAP_RE.search(path)
            if not m:
                continue
            setno = int(m.group(1))
            frames, bp = [], None
            for item in read_frames(path, lo, hi):
                if item[0] == "bprime":
                    bp = item[1]
                    continue
                if box_n:
                    item = (item[0], box_n.get((setno, item[0]), item[1]), item[2])
                frames.append(item)
            if frames:
                data[(os.path.basename(rep), setno)] = {"bprime": bp, "frames": frames}
    if not data:
        sys.exit("no frames read")

    if args.sites == "crystal":
        if not args.pdb:
            sys.exit("--sites crystal needs --pdb")
        sites = pdb_atoms(args.pdb, args.chain, None, hoh=True)
    else:
        pool, nf = [], 0
        for v in data.values():
            if v["bprime"] is not None and v["bprime"] <= args.cluster_bprime:
                for _, _, pos in v["frames"]:
                    pool.append(pos[in_region(pos)] if len(pos) else pos)
                    nf += 1
        sites = cluster_sites(np.vstack(pool), args.site_radius, nf, args.min_site_occ)
    sites = sites[in_region(sites)] if len(sites) else sites
    if not len(sites):
        sys.exit("no sites in the region")
    print(f"{len(sites)} {args.sites} sites; {len(reps)} replicates; {len(data)} snapshot files")

    r2 = args.site_radius**2
    occs = {}
    for (rep, setno), v in sorted(data.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        frames = v["frames"]
        occ = np.zeros((len(frames), len(sites)), dtype=np.int8)
        for t, (_, _, pos) in enumerate(frames):
            if len(pos):
                d2 = ((pos[:, None, :] - sites[None, :, :]) ** 2).sum(-1)
                occ[t] = (d2 < r2).any(0)
        occs[(rep, setno)] = (
            occ,
            np.array([f[0] for f in frames]),
            np.array([f[1] for f in frames]),
            v["bprime"],
        )
    del data

    for stride in strides:
        out = args.out if stride == 1 else f"{args.out}.stride{stride}"
        if len(strides) > 1:
            print(f"\n=== stride {stride}: every {stride}th snapshot ===")
        report(occs, stride, sites, out, args.target_se)
    return 0


def drift_z(x: np.ndarray, g: float) -> tuple[float, float]:
    """Last-third minus first-third occupancy and its Geweke-style z-score (each third's own
    variance and g; see water_convergence_stats.drift_z)."""
    k = len(x) // 3
    if k < 2:
        return float("nan"), float("nan")
    d = float(x[-k:].mean() - x[:k].mean())
    return d, rank_drift_z(x)


def split_rhat(halves: list[np.ndarray]) -> float:
    """Split-R-hat over chains (each a half of one replicate's series)."""
    halves = [h for h in halves if len(h) >= 2]
    if len(halves) < 2:
        return float("nan")
    n_len = float(np.mean([len(h) for h in halves]))
    means = np.array([h.mean() for h in halves])
    w = float(np.mean([h.var(ddof=1) for h in halves]))
    b = float(n_len * means.var(ddof=1))
    if w == 0:
        return 1.0 if b == 0 else float("inf")
    return float((((n_len - 1) / n_len * w + b / n_len) / w) ** 0.5)


def site_verdict(
    chains: list[np.ndarray], r_rank: float, ess: float, rhat_max: float, ess_min: float
) -> str:
    """converged, unconverged, frozen-agree (all one state) or frozen-disagree."""
    if all(np.ptp(c) == 0 for c in chains):
        return "frozen-agree" if len({float(c[0]) for c in chains}) == 1 else "frozen-disagree"
    if np.isfinite(r_rank) and r_rank < rhat_max and np.isfinite(ess) and ess >= ess_min:
        return "converged"
    return "unconverged"


def report(
    occs: dict,
    stride: int,
    sites: np.ndarray,
    out: str,
    target_se: float,
    rhat_max: float = 1.1,
    ess_min: float = 100.0,
) -> None:
    """Per-run / per-site statistics and the per-set summary from every ``stride``-th snapshot."""
    per_run: list[tuple[Any, ...]] = []
    halves: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    series: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for (rep, setno), (occ_all, steps_all, nwat_all, bprime) in occs.items():
        occ, steps, nwat = occ_all[::stride], steps_all[::stride], nwat_all[::stride]
        spacing_sw = (
            (np.median(np.diff(steps)) / max(nwat.mean(), 1)) if len(steps) > 1 else float("nan")
        )
        n_frames = len(occ)
        for s in range(len(sites)):
            x = occ[:, s].astype(float)
            p = x.mean()
            g = stat_inefficiency(x)
            h = len(x) // 2
            halves[(setno, s)] += [x[:h], x[h : 2 * h]]
            series[(setno, s)].append(x)
            if g is None:
                per_run.append(
                    (
                        rep,
                        setno,
                        bprime,
                        s,
                        n_frames,
                        p,
                        "",
                        "",
                        "",
                        "",
                        1,
                        spacing_sw,
                        nwat.mean(),
                        "",
                        "",
                    )
                )
                continue
            neff = n_frames / g
            tau = (g - 1) / 2 * spacing_sw
            se = (p * (1 - p) / neff) ** 0.5
            drift, dz = drift_z(x, g)
            per_run.append(
                (
                    rep,
                    setno,
                    bprime,
                    s,
                    n_frames,
                    p,
                    g,
                    neff,
                    tau,
                    se,
                    0,
                    spacing_sw,
                    nwat.mean(),
                    drift,
                    dz,
                )
            )

    with open(out + ".per_run.tsv", "w") as f:
        f.write(
            "replicate\tset\tbprime\tsite\tframes\tp\tg\tn_eff\ttau_sweeps\tse_within\tfrozen\t"
            "frame_spacing_sweeps\tmean_waters\tdrift\tdrift_z\n"
        )
        for r in per_run:
            f.write(
                "\t".join(
                    "" if x == "" else (f"{x:.4g}" if isinstance(x, float) else str(x)) for x in r
                )
                + "\n"
            )

    by_site = defaultdict(list)
    for r in per_run:
        by_site[(r[1], r[2], r[3])].append(r)
    with open(out + ".per_site.tsv", "w") as f:
        f.write(
            "set\tbprime\tsite\tx\ty\tz\tn_reps\tmean_p\tsd_between\tmean_se_within\t"
            "frozen_reps\tmedian_g\treps_needed\tbimodal\trhat\tdrifting_reps\trhat_rank\tess_bulk\t"
            "verdict\n"
        )
        summary: dict[tuple[Any, Any], dict[str, Any]] = defaultdict(
            lambda: {
                "g": [],
                "frozen": 0,
                "n": 0,
                "ratio": [],
                "neff": [],
                "rneed": [],
                "bimodal": 0,
                "sites": 0,
                "rhat": [],
                "dz": [],
                "verdicts": [],
            }
        )
        for (setno, bp, s), rows in sorted(by_site.items()):
            ps = np.array([r[5] for r in rows])
            ses = [r[9] for r in rows if r[9] != ""]
            gs = [r[6] for r in rows if r[6] != ""]
            frozen = sum(r[10] for r in rows)
            sd = ps.std(ddof=1) if len(ps) > 1 else float("nan")
            se = float(np.mean(ses)) if ses else float("nan")
            rneed = int(np.ceil((sd / target_se) ** 2)) if len(ps) > 1 else -1
            rneed = max(rneed, 1) if rneed >= 0 else rneed
            bimodal = int(len(ps) > 1 and ps.min() < 0.1 and ps.max() > 0.9)
            rhat = split_rhat(halves[(setno, s)])
            chains = series[(setno, s)]
            r_rank = rank_rhat(chains)
            ess = rank_ess_bulk(chains)
            verdict = site_verdict(chains, r_rank, ess, rhat_max, ess_min)
            dzs = [r[14] for r in rows if r[14] != "" and np.isfinite(r[14])]
            drifting = sum(abs(z) > 2 for z in dzs)
            f.write(
                f"{setno}\t{bp}\t{s}\t{sites[s][0]:.2f}\t{sites[s][1]:.2f}\t{sites[s][2]:.2f}\t"
                f"{len(rows)}\t{ps.mean():.3f}\t{sd:.3f}\t{se:.3f}\t{frozen}\t"
                f"{(np.median(gs) if gs else float('nan')):.2f}\t{rneed}\t{bimodal}\t"
                f"{rhat:.3f}\t{drifting}\t{r_rank:.3f}\t{ess:.0f}\t{verdict}\n"
            )
            agg = summary[(setno, bp)]
            agg["g"] += gs
            agg["neff"] += [r[7] for r in rows if r[7] != ""]
            agg["frozen"] += frozen
            agg["n"] += len(rows)
            agg["sites"] += 1
            agg["bimodal"] += bimodal
            if np.isfinite(rhat) or rhat == float("inf"):
                agg["rhat"].append(rhat)
            agg["dz"] += dzs
            agg["verdicts"].append(verdict)
            if rneed > 0:
                agg["rneed"].append(rneed)
            if ses and len(ps) > 1 and se > 0:
                agg["ratio"].append(sd / se)

    print(
        f"{'set':>3} {'Bprime':>7} {'frames':>6} {'sweeps/frame':>12} {'median g':>8} "
        f"{'p90 g':>6} {'median n_eff':>12} {'frozen %':>8} {'SDbetween/SEwithin':>18} "
        f"{'reps needed med/p90/max':>23} {'bimodal %':>9} {'median Rhat':>11} "
        f"{'Rhat<1.1 %':>10} {'drift |z|>2 %':>13} {'converged %':>11} {'frozen-disagree %':>17}"
    )
    for (setno, bp), a in sorted(summary.items()):
        conv_pct = 100 * np.mean([v in ("converged", "frozen-agree") for v in a["verdicts"]])
        fdis_pct = 100 * np.mean([v == "frozen-disagree" for v in a["verdicts"]])
        frames = next(r[4] for r in per_run if r[1] == setno)
        spacing = next(r[11] for r in per_run if r[1] == setno)
        g = np.array(a["g"])
        print(
            f"{setno:>3} {bp:>7} {frames:>6} {spacing:>12.2f} "
            f"{(np.median(g) if len(g) else float('nan')):>8.1f} "
            f"{(np.percentile(g, 90) if len(g) else float('nan')):>6.1f} "
            f"{(np.median(a['neff']) if a['neff'] else float('nan')):>12.1f} "
            f"{100 * a['frozen'] / a['n']:>8.0f} "
            f"{(np.median(a['ratio']) if a['ratio'] else float('nan')):>18.2f} "
            + (
                f"{int(np.median(a['rneed'])):>7}/{int(np.percentile(a['rneed'], 90)):>4}/"
                f"{max(a['rneed']):>4}"
                if a["rneed"]
                else f"{'n/a':>17}"
            ).rjust(23)
            + f" {100 * a['bimodal'] / max(a['sites'], 1):>9.0f}"
            + (
                f" {np.median(a['rhat']):>11.2f} {100 * np.mean(np.array(a['rhat']) < 1.1):>10.0f}"
                if a["rhat"]
                else f" {'n/a':>11} {'n/a':>10}"
            )
            + (f" {100 * np.mean(np.abs(a['dz']) > 2):>13.0f}" if a["dz"] else f" {'n/a':>13}")
            + f" {conv_pct:>11.0f} {fdis_pct:>17.0f}"
        )
    print(
        f"reps needed = ceil((sd_between / {target_se})^2): replicates for a "
        f"{target_se} SE on each site's mean occupancy"
    )
    print(
        "Rhat: split-R-hat across replicates (> 1.1 = not the same distribution; inf = replicates "
        "frozen in different states). drift: share of non-frozen series whose last third differs "
        "from the first by |z| > 2 (about 5% by chance). converged: rank-normalized split-R-hat < "
        f"{rhat_max:g} and bulk ESS >= {ess_min:g} across replicates, or every replicate frozen in "
        "the same state (Vehtari et al. 2021)"
    )
    print(f"wrote {out}.per_run.tsv and {out}.per_site.tsv")


if __name__ == "__main__":
    sys.exit(main())
