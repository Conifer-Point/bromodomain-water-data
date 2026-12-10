#!/usr/bin/env python3
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Score water runs against crystal waters and SAR water displacement (Nittinger 2019, Lukac 2021).

Inputs, per case <PDB>_{holo,apo} under --cases-dir (written by water_site_autocorr.py and
water_equilibrium_meters.py, which is not included here; see run_analysis.sh):
  <case>_crystal.per_run.tsv / .per_site.tsv   occupancy of each crystal water (site) per replicate
  and B' set
  <case>_cluster.per_site.tsv                  density-peak sites from the simulation itself
  <case>.equilibrium.tsv                       bmoc per-set equilibrium meters (optional)

Three tables (TSV) plus a printed summary:

placement  per case: crystal waters in the region (8 A around the ligand); how many are reproduced
           at B' 0 (replicate-mean occupancy >= 0.5, and >= 0.8); extra predicted sites (cluster
           sites occupied >= 0.5 at B' 0 that are > 1.5 A from every crystal water); frozen share
           and
           median rank-R-hat at B' 0 to -5; bmoc meter PASS share. For an apo case the region and
           the
           crystal waters are those of the holo entry (same file), so apo recovery counts waters the
           ligand would displace as well as the conserved network.

sites      per crystal water: occupancy at B' 0 with SE over replicates; the transition midpoint
           (first B' going down where the replicate's occupancy falls below 0.5; replicates that
           never
           cross are censored at the deepest B' and counted); its mean and SE; the occupancy
           integral
           over B' <= 0 (area under the curve, in B' units) with SE; nearest polar protein atoms, so
           the water can be matched to the papers' numbering.

sar        per pair A->B: the crystal waters of A overlapped by B's ligand after superposing B's
           binding-site C-alphas on A's (within --overlap A), with those waters' holo-A and apo-A
           statistics, the mean over A's other region waters as a baseline, and delta pIC50 (B - A)
           from --reference. Then the correlation across pairs of the displaced waters' midpoint
           (and integral) with delta pIC50: the test the papers found every tool failed.

Usage: water_nittinger_score.py --cases-dir DIR --manifest TSV --structures DIR --reference TSV
                                --pairs TSV --out PREFIX [--overlap 2.0] [--extra-dist 1.5]
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from typing import Any

import numpy as np

KT_PER_BPRIME = 0.583  # kcal/mol


def read_tsv(path: str) -> list[dict[str, str]]:
    with open(path) as fh:
        return list(csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"))


def load_pdb(path: str, chain: str, lig: str) -> dict[str, Any]:
    ca: dict[int, np.ndarray] = {}
    ligxyz, waters, polar = [], [], []
    for ln in open(path):
        if not ln.startswith(("ATOM", "HETATM")) or ln[21] != chain or ln[16] not in " A":
            continue
        rn, an, el = ln[17:20].strip(), ln[12:16].strip(), ln[76:78].strip()
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        resid = int(ln[22:26])
        if ln.startswith("ATOM") and an == "CA":
            ca[resid] = xyz
        if rn == lig and el != "H":
            ligxyz.append(xyz)
        elif rn == "HOH" and an == "O":
            waters.append((resid, xyz))
        elif ln.startswith("ATOM") and el in ("N", "O"):
            polar.append((f"{rn}{resid}:{an}", xyz))
    return {"ca": ca, "lig": np.array(ligxyz).reshape(-1, 3), "waters": waters, "polar": polar}


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation rot and translation t with src @ rot.T + t ~ dst."""
    sc, dc = src.mean(0), dst.mean(0)
    h = (src - sc).T @ (dst - dc)
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, dc - sc @ rot.T


def label(xyz: np.ndarray, polar: list[tuple[str, np.ndarray]], cut: float = 3.4) -> str:
    near = sorted(polar, key=lambda p: np.linalg.norm(p[1] - xyz))[:3]
    return ",".join(n for n, p in near if np.linalg.norm(p - xyz) <= cut) or "-"


def site_series(per_run: list[dict[str, str]]) -> dict[tuple[str, int], list[tuple[float, float]]]:
    """{(replicate, site): [(B', p), ...] for B' <= 0, one entry per B' (last set), descending}."""
    by: dict[tuple[str, int], dict[float, tuple[int, float]]] = defaultdict(dict)
    for r in per_run:
        b = round(float(r["bprime"]), 3)
        if b > 0:
            continue
        k = (r["replicate"], int(r["site"]))
        st = int(r["set"])
        if b not in by[k] or st > by[k][b][0]:
            by[k][b] = (st, float(r["p"]))
    return {k: sorted(((b, v[1]) for b, v in d.items()), reverse=True) for k, d in by.items()}


def site_stats(per_run: list[dict[str, str]]) -> dict[int, dict[str, float]]:
    ser = site_series(per_run)
    sites = sorted({k[1] for k in ser})
    out: dict[int, dict[str, float]] = {}
    for s in sites:
        p0, mids, cens, aucs = [], [], [], []
        for (_rep, ss), series in ser.items():
            if ss != s or len(series) < 2:
                continue
            bs = np.array([b for b, _ in series])
            ps = np.array([p for _, p in series])
            p0.append(ps[0] if bs[0] == 0 else np.nan)
            below = np.where(ps < 0.5)[0]
            if ps[0] < 0.5:
                mids.append(bs[0])
                cens.append(0)
            elif len(below):
                i = below[0]
                f = (ps[i - 1] - 0.5) / (ps[i - 1] - ps[i])
                mids.append(bs[i - 1] + f * (bs[i] - bs[i - 1]))
                cens.append(0)
            else:
                mids.append(bs[-1])
                cens.append(1)
            trap = getattr(np, "trapezoid", None) or np.trapz
            aucs.append(float(trap(ps, -bs)))  # B' descending -> positive area
        n = len(mids)
        if n == 0:
            continue

        def mse(v: list[float]) -> tuple[float, float]:
            a = np.array(v, float)
            a = a[np.isfinite(a)]
            return (
                (float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))))
                if len(a) > 1
                else (
                    float(a.mean()) if len(a) else float("nan"),
                    float("nan"),
                )
            )

        m0, se0 = mse(p0)
        mm, sem = mse(mids)
        ma, sea = mse(aucs)
        out[s] = {
            "n_reps": n,
            "p0": m0,
            "p0_se": se0,
            "midpoint": mm,
            "midpoint_se": sem,
            "censored": float(np.mean(cens)),
            "auc": ma,
            "auc_se": sea,
        }
    return out


def site_coords(per_site: list[dict[str, str]]) -> dict[int, np.ndarray]:
    out = {}
    for r in per_site:
        s = int(r["site"])
        if s not in out:
            out[s] = np.array([float(r["x"]), float(r["y"]), float(r["z"])])
    return out


def diag(per_site: list[dict[str, str]], lo: float = -5.0) -> dict[str, float]:
    rows = [r for r in per_site if lo <= float(r["bprime"]) <= 0]
    fr = [int(r["frozen_reps"]) / int(r["n_reps"]) for r in rows if int(r["n_reps"])]
    rh = [float(r["rhat_rank"]) for r in rows if r.get("rhat_rank") not in (None, "", "nan", "inf")]
    return {
        "frozen": float(np.mean(fr)) if fr else float("nan"),
        "rhat": float(np.median(rh)) if rh else float("nan"),
    }


def meter_pass(path: str, lo: float = -12.0) -> float:
    if not os.path.exists(path):
        return float("nan")
    rows = [
        r
        for r in read_tsv(path)
        if r.get("bprime") not in ("", "nan") and lo <= float(r["bprime"]) <= 0
    ]
    return float(np.mean([r["verdict"] == "PASS" for r in rows])) if rows else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--structures", required=True)
    ap.add_argument(
        "--reference", required=True, help="pIC50 table (target, compound, lukac_pdb, pIC50)"
    )
    ap.add_argument("--pairs", required=True, help="SAR pairs (target, cpd_A, cpd_B, pdb_A, pdb_B)")
    ap.add_argument("--out", default="nittinger")
    ap.add_argument("--overlap", type=float, default=2.0, help="water O to ligand heavy atom (A)")
    ap.add_argument(
        "--extra-dist", type=float, default=1.5, help="cluster site to crystal water (A)"
    )
    ap.add_argument("--chain", default="A")
    args = ap.parse_args()

    man: dict[str, dict[str, str]] = {}
    for row in csv.reader(
        (ln for ln in open(args.manifest) if not ln.startswith("#")), delimiter="\t"
    ):
        if row:
            man[row[1]] = {"project": row[0], "pdb": row[1], "ligand": row[2], "compound": row[3]}
    pic50 = {r["lukac_pdb"]: float(r["pIC50"]) for r in read_tsv(args.reference)}

    cases: dict[str, dict[str, Any]] = {}
    for pdb, _m in man.items():
        for tier in ("holo", "apo"):
            case = f"{pdb}_{tier}"
            pr = os.path.join(args.cases_dir, f"{case}_crystal.per_run.tsv")
            ps = os.path.join(args.cases_dir, f"{case}_crystal.per_site.tsv")
            if not (os.path.exists(pr) and os.path.exists(ps)):
                continue
            per_run, per_site = read_tsv(pr), read_tsv(ps)
            cl = os.path.join(args.cases_dir, f"{case}_cluster.per_site.tsv")
            cases[case] = {
                "pdb": pdb,
                "tier": tier,
                "stats": site_stats(per_run),
                "coords": site_coords(per_site),
                "diag": diag(per_site),
                "cluster": read_tsv(cl) if os.path.exists(cl) else [],
                "meter_pass": meter_pass(os.path.join(args.cases_dir, f"{case}.equilibrium.tsv")),
            }
    if not cases:
        raise SystemExit("no analysed cases found")
    structs = {
        pdb: load_pdb(os.path.join(args.structures, f"{pdb}.pdb"), args.chain, m["ligand"])
        for pdb, m in man.items()
    }

    # ---- placement and sites
    place_rows, site_rows = [], []
    for case, c in sorted(cases.items()):
        st, co = c["stats"], c["coords"]
        pol = structs[c["pdb"]]["polar"]
        n = len(st)
        rec5 = sum(v["p0"] >= 0.5 for v in st.values())
        rec8 = sum(v["p0"] >= 0.8 for v in st.values())
        xyz = np.array([co[s] for s in st]) if st else np.zeros((0, 3))
        extra = 0
        for r in c["cluster"]:
            if round(float(r["bprime"]), 3) != 0.0 or float(r["mean_p"]) < 0.5:
                continue
            p = np.array([float(r["x"]), float(r["y"]), float(r["z"])])
            if len(xyz) == 0 or np.linalg.norm(xyz - p, axis=1).min() > args.extra_dist:
                extra += 1
        place_rows.append(
            {
                "case": case,
                "target": man[c["pdb"]]["project"],
                "crystal_waters": n,
                "recovered_0.5": rec5,
                "recovered_0.8": rec8,
                "mean_occ_B0": (
                    float(np.mean([v["p0"] for v in st.values()])) if n else float("nan")
                ),
                "extra_sites": extra,
                "frozen": c["diag"]["frozen"],
                "rhat_median": c["diag"]["rhat"],
                "meter_pass": c["meter_pass"],
            }
        )
        for s, v in st.items():
            site_rows.append(
                {"case": case, "site": s, "label": label(co[s], pol), **{k: v[k] for k in v}}
            )

    # ---- SAR pairs
    sar_rows = []
    for pr_ in read_tsv(args.pairs):
        pa, pb = pr_["pdb_A"], pr_["pdb_B"]
        sa, sb = structs[pa], structs[pb]
        cen = sa["lig"].mean(0)
        site = [i for i, x in sa["ca"].items() if np.linalg.norm(x - cen) <= 12 and i in sb["ca"]]
        rot, t = kabsch(
            np.array([sb["ca"][i] for i in site]), np.array([sa["ca"][i] for i in site])
        )
        lig_b = sb["lig"] @ rot.T + t
        holo, apo = cases.get(f"{pa}_holo"), cases.get(f"{pa}_apo")
        dpic = pic50.get(pb, np.nan) - pic50.get(pa, np.nan)
        displaced = []
        if holo:
            for s, xyz in holo["coords"].items():
                d = float(np.linalg.norm(lig_b - xyz, axis=1).min())
                if d <= args.overlap:
                    displaced.append((s, d))
        base = (
            [v for s, v in holo["stats"].items() if s not in {d[0] for d in displaced}]
            if holo
            else []
        )

        def mean_of(key: str, vals: list[dict[str, float]]) -> float:
            a = [v[key] for v in vals if np.isfinite(v[key])]
            return float(np.mean(a)) if a else float("nan")

        if not displaced:
            sar_rows.append(
                {
                    **{k: pr_[k] for k in ("target", "cpd_A", "cpd_B", "pdb_A", "pdb_B")},
                    "site": "",
                    "label": "none overlapped",
                    "dist_to_ligB": "",
                    "holo_p0": "",
                    "holo_midpoint": "",
                    "holo_midpoint_se": "",
                    "holo_auc": "",
                    "apo_p0": "",
                    "apo_midpoint": "",
                    "base_midpoint": mean_of("midpoint", base),
                    "base_auc": mean_of("auc", base),
                    "delta_pIC50": dpic,
                }
            )
        for s, d in displaced:
            assert holo is not None
            hv = holo["stats"].get(s, {})
            av = apo["stats"].get(s, {}) if apo else {}
            sar_rows.append(
                {
                    **{k: pr_[k] for k in ("target", "cpd_A", "cpd_B", "pdb_A", "pdb_B")},
                    "site": s,
                    "label": label(holo["coords"][s], sa["polar"]),
                    "dist_to_ligB": round(d, 2),
                    "holo_p0": hv.get("p0", np.nan),
                    "holo_midpoint": hv.get("midpoint", np.nan),
                    "holo_midpoint_se": hv.get("midpoint_se", np.nan),
                    "holo_auc": hv.get("auc", np.nan),
                    "apo_p0": av.get("p0", np.nan),
                    "apo_midpoint": av.get("midpoint", np.nan),
                    "base_midpoint": mean_of("midpoint", base),
                    "base_auc": mean_of("auc", base),
                    "delta_pIC50": dpic,
                }
            )

    def write(name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0])
        with open(f"{args.out}.{name}.tsv", "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write(
                    "\t".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols)
                    + "\n"
                )

    write("placement", place_rows)
    write("sites", site_rows)
    write("sar", sar_rows)

    # ---- summary
    def fnum(v: Any, w: int, d: int = 2) -> str:
        try:
            return f"{float(v):>{w}.{d}f}"
        except (TypeError, ValueError):
            return f"{'-':>{w}}"

    print(f"{len(cases)} analysed cases")
    hdr = ["case", "waters", ">=0.5", ">=0.8", "mean occ", "extra", "frozen", "Rhat", "meter PASS"]
    print(" ".join(f"{h:>{w}}" for h, w in zip(hdr, (12, 6, 5, 5, 8, 5, 6, 5, 10), strict=True)))
    for r in place_rows:
        print(
            f"{r['case']:<12} {r['crystal_waters']:>6} {r['recovered_0.5']:>5}"
            f" {r['recovered_0.8']:>5}"
            f" {fnum(r['mean_occ_B0'], 8)} {r['extra_sites']:>5} {fnum(r['frozen'], 6)}"
            f" {fnum(r['rhat_median'], 5)} {fnum(r['meter_pass'], 10)}"
        )
    holo_rows = [r for r in place_rows if r["case"].endswith("_holo")]
    if holo_rows:
        tot = sum(r["crystal_waters"] for r in holo_rows)
        n5 = sum(r["recovered_0.5"] for r in holo_rows)
        n8 = sum(r["recovered_0.8"] for r in holo_rows)
        nx = sum(r["extra_sites"] for r in holo_rows)
        print(
            f"holo cases: {n5}/{tot} crystal waters reproduced at B' 0 (occupancy >= 0.5); "
            f"{n8}/{tot} at >= 0.8; {nx} extra sites"
        )
    disp = [r for r in sar_rows if r["site"] != "" and np.isfinite(float(r["delta_pIC50"]))]
    if disp:
        print("\nSAR: displaced waters (holo-A statistics) vs delta pIC50 (B - A)")
        hdr2 = [
            "pair",
            "site",
            "label",
            "d(ligB)",
            "holo p0",
            "midpoint",
            "+-",
            "auc",
            "base mid",
            "apo p0",
            "dpIC50",
        ]
        print(
            " ".join(
                f"{h:>{w}}" for h, w in zip(hdr2, (16, 4, 34, 7, 7, 8, 5, 6, 8, 6, 6), strict=True)
            )
        )
        for r in disp:
            pair = f"{r['target']} {r['cpd_A']}->{r['cpd_B']}"
            print(
                f"{pair:<16} {r['site']:>4} {r['label']:<34} {fnum(r['dist_to_ligB'], 7)}"
                f" {fnum(r['holo_p0'], 7)} {fnum(r['holo_midpoint'], 8)}"
                f" {fnum(r['holo_midpoint_se'], 5)}"
                f" {fnum(r['holo_auc'], 6, 1)} {fnum(r['base_midpoint'], 8)} {fnum(r['apo_p0'], 6)}"
                f" {fnum(r['delta_pIC50'], 6)}"
            )
        by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in disp:
            by_pair[(r["target"], r["cpd_A"], r["cpd_B"])].append(r)
        xs = np.array([np.mean([float(r["holo_midpoint"]) for r in v]) for v in by_pair.values()])
        xa = np.array([np.mean([float(r["holo_auc"]) for r in v]) for v in by_pair.values()])
        ys = np.array([float(v[0]["delta_pIC50"]) for v in by_pair.values()])
        if len(xs) > 2:
            rp = np.corrcoef(xs, ys)[0, 1]
            ra = np.corrcoef(xa, ys)[0, 1]
            rs = np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys)))[0, 1]
            print(
                f"\n{len(xs)} pairs with displaced waters: Pearson r(midpoint, dpIC50) = {rp:.2f}, "
                f"Spearman = {rs:.2f}; Pearson r(auc, dpIC50) = {ra:.2f}"
            )
            print(
                "(the hypothesis is that displacing a strongly bound water costs potency; a more"
                " negative midpoint = more strongly bound, so it predicts r(midpoint) > 0, and a"
                " larger auc = more strongly bound, so r(auc) < 0)"
            )
    print(f"\nwrote {args.out}.placement.tsv, {args.out}.sites.tsv, {args.out}.sar.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
