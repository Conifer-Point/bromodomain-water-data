# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
"""Convergence statistics across replicate chains: rank-normalized split-R-hat and bulk/tail ESS.

Follows Vehtari, Gelman, Simpson, Carpenter & Bürkner, "Rank-normalization, folding, and
localization: an improved R-hat for assessing convergence of MCMC", Bayesian Analysis 16 (2021):
  * every chain is split in half, so drift within a chain counts against convergence
  * values are rank-normalized over all chains (average ranks for ties, then the normal quantile of
    (r - 3/8) / (S + 1/4)), which makes R-hat robust to heavy tails and to 0/1 series
  * R-hat = max(R-hat of the rank-normalized values, R-hat of the rank-normalized |x - median|);
    the folded version catches chains that agree in location but not in spread
  * ESS from the multi-chain autocorrelation with Geyer's initial monotone sequence; bulk ESS on
    the rank-normalized values, tail ESS = min ESS of the indicators x <= q5 and x >= q95

Chains are 1-D numpy arrays of one observable (frames of one replicate in one B' set). Degenerate
cases: if every chain is constant, R-hat is 1 when they all hold the same value and infinity when
they differ, and ESS is NaN. numpy only (no scipy).
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

_ND = NormalDist()


def split_chains(chains: list[np.ndarray]) -> list[np.ndarray]:
    """Halves of every chain with at least 4 values (an odd middle value is dropped)."""
    out = []
    for c in chains:
        c = np.asarray(c, dtype=float)
        h = len(c) // 2
        if h >= 2:
            out += [c[:h], c[len(c) - h :]]
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..S with ties given their average rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def rank_normalize(chains: list[np.ndarray]) -> list[np.ndarray]:
    """Normal scores of the pooled ranks, returned in the original chain shapes."""
    lens = [len(c) for c in chains]
    pooled = np.concatenate(chains)
    s = len(pooled)
    z = np.array([_ND.inv_cdf((r - 0.375) / (s + 0.25)) for r in _ranks(pooled)])
    out, k = [], 0
    for n in lens:
        out.append(z[k : k + n])
        k += n
    return out


def _rhat_basic(chains: list[np.ndarray]) -> float:
    n = float(np.mean([len(c) for c in chains]))
    means = np.array([c.mean() for c in chains])
    w = float(np.mean([c.var(ddof=1) for c in chains]))
    b = float(n * means.var(ddof=1))
    if w == 0:
        return 1.0 if b == 0 else float("inf")
    return float((((n - 1) / n * w + b / n) / w) ** 0.5)


def _all_constant(chains: list[np.ndarray]) -> bool:
    return all(np.ptp(c) == 0 for c in chains)


def rhat(chains: list[np.ndarray]) -> float:
    """Rank-normalized split-R-hat (max of bulk and folded)."""
    sp = split_chains(chains)
    if len(sp) < 4:
        return float("nan")
    if _all_constant(sp):
        return 1.0 if len({float(c[0]) for c in sp}) == 1 else float("inf")
    bulk = _rhat_basic(rank_normalize(sp))
    med = float(np.median(np.concatenate(sp)))
    folded = [np.abs(c - med) for c in sp]
    fold = 1.0 if _all_constant(folded) else _rhat_basic(rank_normalize(folded))
    return max(bulk, fold)


def _autocov(x: np.ndarray) -> np.ndarray:
    """Autocovariance at lags 0..n-1 (biased estimator, as in Stan)."""
    n = len(x)
    d = x - x.mean()
    f = np.fft.rfft(d, n=2 * n)
    ac = np.fft.irfft(f * np.conjugate(f))[:n] / n
    return ac


def _ess(chains: list[np.ndarray]) -> float:
    m = len(chains)
    n = min(len(c) for c in chains)
    chains = [c[:n] for c in chains]
    if n < 4 or m < 2:
        return float("nan")
    acov = np.array([_autocov(c) for c in chains])
    w = float(acov[:, 0].mean() * n / (n - 1))
    means = np.array([c.mean() for c in chains])
    var_plus = w * (n - 1) / n + (means.var(ddof=1) if m > 1 else 0.0)
    if var_plus <= 0:
        return float("nan")
    rho = 1.0 - (w - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    # Geyer: sum adjacent pairs while positive, and keep the pair sums non-increasing.
    tau_pairs = []
    t = 0
    prev = float("inf")
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p <= 0:
            break
        p = min(p, prev)
        tau_pairs.append(p)
        prev = p
        t += 2
    tau = -1.0 + 2.0 * float(sum(tau_pairs))
    tau = max(tau, 1.0 / np.log10(m * n)) if m * n > 1 else tau
    return float(m * n / tau)


def ess_bulk(chains: list[np.ndarray]) -> float:
    sp = split_chains(chains)
    if len(sp) < 4 or _all_constant(sp):
        return float("nan")
    return _ess(rank_normalize(sp))


def ess_tail(chains: list[np.ndarray]) -> float:
    sp = split_chains(chains)
    if len(sp) < 4 or _all_constant(sp):
        return float("nan")
    pooled = np.concatenate(sp)
    q5, q95 = np.quantile(pooled, [0.05, 0.95])
    lo = [(c <= q5).astype(float) for c in sp]
    hi = [(c >= q95).astype(float) for c in sp]
    vals = [_ess(x) for x in (lo, hi) if not _all_constant(x)]
    vals = [v for v in vals if np.isfinite(v)]
    return min(vals) if vals else float("nan")


def stat_inefficiency(x: np.ndarray) -> float | None:
    """g = 1 + 2 sum (1 - t/T) C(t), truncated at the first C(t) <= 0. None if x is constant."""
    n = len(x)
    dx = x - x.mean()
    var = (dx * dx).mean()
    if var == 0 or n < 4:
        return None
    g = 1.0
    for t in range(1, n // 2 + 1):
        c = (dx[:-t] * dx[t:]).mean() / var
        if c <= 0:
            break
        g += 2.0 * c * (1.0 - t / n)
    return max(g, 1.0)


def t_crit95(df: float) -> float:
    """Two-sided 95% Student-t critical value: exact for df 1 and 2, Cornish-Fisher above."""
    if not np.isfinite(df) or df <= 0:
        return float("nan")
    if df <= 1:
        return 12.706
    if df <= 2:
        return 4.303
    z = 1.959964
    return float(
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def _detrended_g(x: np.ndarray) -> float:
    t = np.arange(len(x), dtype=float)
    resid = x - np.polyval(np.polyfit(t, x, 1), t)
    return stat_inefficiency(resid) or 1.0


def drift_test(x: np.ndarray) -> tuple[float, float]:
    """Geweke drift z of the last third vs the first third, and the independent samples per third.

    Matches bmoc's equilibrium meters:
    z = (mean_last - mean_first) / sqrt(var_1 g_1/k + var_3 g_3/k), each third with its own variance
    and statistical inefficiency, every g floored at the g of the whole series after a fitted line
    is removed (short thirds underestimate g; a steady drift does not inflate the detrended g).
    neff_third = k / max(g_1, g_3). Compare |z| with t_crit95(neff_third - 1); fewer than 4
    independent samples per third is too short to judge. Returns (NaN, NaN) for
    fewer than 2 values per third; z = 0 when both thirds are constant and equal, +/-inf when they
    differ.
    """
    k = len(x) // 3
    if k < 2:
        return float("nan"), float("nan")
    x = np.asarray(x, float)
    first, last = x[:k], x[-k:]
    d = float(last.mean() - first.mean())
    floor = _detrended_g(x)
    gs, var_sum = [], 0.0
    for part in (first, last):
        gi = max(stat_inefficiency(part) or 1.0, floor)
        gs.append(gi)
        var_sum += float(part.var(ddof=1)) * gi / k
    neff_third = k / max(gs)
    if var_sum <= 0:
        return (0.0 if d == 0 else float(np.sign(d) * np.inf)), neff_third
    return float(d / var_sum**0.5), neff_third


def drift_z(x: np.ndarray, g: float | None = None) -> float:
    """z from drift_test (``g`` is accepted for compatibility and ignored)."""
    return drift_test(x)[0]


def drifting(x: np.ndarray, min_neff_third: float = 4.0) -> bool | None:
    """True if |z| exceeds the Student-t cutoff for neff_third - 1 degrees of freedom, False if not,
    None if the series is too short to tell (neff_third < min_neff_third)."""
    z, neff = drift_test(x)
    if not np.isfinite(neff) or neff < min_neff_third:
        return None
    return bool(abs(z) > t_crit95(neff - 1))
