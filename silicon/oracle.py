"""Independent Python/NumPy/SciPy reference oracle for conindex-silicon.

Implements the exact O'Donnell et al. (2016) `conindex`, Wagstaff (2005), Erreygers (2009),
Wagstaff-van Doorslaer-Watanabe (2003) linear decomposition, Lerman-Yitzhaki weighted Gini,
Rockafellar-Uryasev (2000) weighted Expected Shortfall, and Rao-Wu-Yue (1992) stratified-PSU
reweighted bootstrap (SplitMix64 + UMULH near-unbiased range reduction) without re-sorting.
"""

from __future__ import annotations

import pathlib
import struct
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

IN_MAGIC = b"CONIDX01"
OUT_MAGIC = b"CONOUT01"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_OPEN_IN = 3
EXIT_STAT_IN = 4
EXIT_MAGIC_OR_DIMS = 5
EXIT_ALLOC = 6
EXIT_READ_IN = 7
EXIT_OPEN_OUT = 8
EXIT_ALIAS_OUT = 9
EXIT_TRUNC_OR_WRITE_OUT = 10
EXIT_NONFINITE_INPUT = 11
EXIT_ZERO_MEAN = 12
EXIT_DEGENERATE_BINARY = 13
EXIT_EQUAL_INCOME = 14
EXIT_SPARSE_STRATA = 15
EXIT_SPARSE_BOOT = 16
EXIT_SINGULAR_X = 17
EXIT_NONFINITE_OUTPUT = 18

MAX_M = 8
MAX_T = 4
MAX_K = 16


@dataclass
class ConindexInput:
    n: int
    m: int
    t: int
    k: int
    h: int
    p: int
    boot_reps: int
    binary_mask: int
    seed: int
    w: np.ndarray
    rank_var: np.ndarray
    y: np.ndarray
    x_tail: np.ndarray
    z: np.ndarray
    psu_id: np.ndarray
    stratum_start: np.ndarray
    stratum_npsu: np.ndarray


@dataclass
class ConindexOutput:
    n: int
    m: int
    t: int
    k: int
    boot_reps: int
    binary_mask: int
    cntfrq_hz: int
    compute_ticks: int
    total_ticks: int
    valid_boot_draws: int
    total_weight: float
    outcomes: np.ndarray  # shape (M, 13)
    tails: np.ndarray     # shape (T, 29)
    beta_0: float
    gc_resid: float
    resid_contrib: float
    decomp: np.ndarray    # shape (K, 5)


def read_input_pack(path: pathlib.Path) -> ConindexInput:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError("Input file shorter than 64-byte header")
    magic, n, m, t, k, h, p, boot_reps, binary_mask, seed, r0, r1 = struct.unpack(
        "<8sIIIIIIIIQQQ", raw[:64]
    )
    if magic != IN_MAGIC or r0 != 0 or r1 != 0:
        raise ValueError("Invalid CONIDX01 header")

    off = 64
    def take_f64(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += 8 * count
        return arr

    def take_u32(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<u4", count=count, offset=off).copy()
        off += 4 * count
        return arr

    w = take_f64(n)
    rank_var = take_f64(n)
    y = take_f64(m * n).reshape(m, n)
    x_tail = take_f64(t * n).reshape(t, n)
    z = take_f64(k * n).reshape(k, n)
    psu_id = take_u32(n)
    stratum_start = take_u32(h)
    stratum_npsu = take_u32(h)
    if off != len(raw):
        raise ValueError(f"Input file size mismatch: parsed {off}, file has {len(raw)}")

    return ConindexInput(
        n=n,
        m=m,
        t=t,
        k=k,
        h=h,
        p=p,
        boot_reps=boot_reps,
        binary_mask=binary_mask,
        seed=seed,
        w=w,
        rank_var=rank_var,
        y=y,
        x_tail=x_tail,
        z=z,
        psu_id=psu_id,
        stratum_start=stratum_start,
        stratum_npsu=stratum_npsu,
    )


def read_output_pack(path: pathlib.Path) -> ConindexOutput:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError("Output file shorter than 64-byte header")
    (
        magic,
        n,
        m,
        t,
        k,
        boot_reps,
        binary_mask,
        cntfrq_hz,
        compute_ticks,
        total_ticks,
        valid_boot_draws,
    ) = struct.unpack("<8sIIIIIIQQQQ", raw[:64])
    if magic != OUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic!r}")
    n_doubles = 1 + m * 13 + t * 29 + 3 + k * 5
    expected = 64 + 8 * n_doubles
    if len(raw) != expected:
        raise ValueError(f"Output size mismatch: expected {expected}, got {len(raw)}")

    vals = np.frombuffer(raw, dtype="<f8", count=n_doubles, offset=64).copy()
    pos = 0
    total_weight = float(vals[pos])
    pos += 1
    outcomes = vals[pos : pos + m * 13].reshape(m, 13)
    pos += m * 13
    tails = vals[pos : pos + t * 29].reshape(t, 29)
    pos += t * 29
    beta_0 = float(vals[pos])
    gc_resid = float(vals[pos + 1])
    resid_contrib = float(vals[pos + 2])
    pos += 3
    decomp = vals[pos : pos + k * 5].reshape(k, 5)
    return ConindexOutput(
        n=n,
        m=m,
        t=t,
        k=k,
        boot_reps=boot_reps,
        binary_mask=binary_mask,
        cntfrq_hz=cntfrq_hz,
        compute_ticks=compute_ticks,
        total_ticks=total_ticks,
        valid_boot_draws=valid_boot_draws,
        total_weight=total_weight,
        outcomes=outcomes,
        tails=tails,
        beta_0=beta_0,
        gc_resid=gc_resid,
        resid_contrib=resid_contrib,
        decomp=decomp,
    )


def _tie_group_bounds(sorted_vals: np.ndarray) -> np.ndarray:
    """Return group start indices [g_0, g_1, ..., g_G] with g_0=0 and g_G=N."""
    n = sorted_vals.shape[0]
    changes = np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1
    return np.concatenate(([0], changes, [n])).astype(np.int64)


def _centered_midrank_from_groups(w: np.ndarray, bounds: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute W and centered tie-averaged fractional midranks d_i = R_i - 0.5."""
    n = w.shape[0]
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        return total_w, np.zeros(n, dtype=np.float64)
    # Vectorized group weight sums via add.reduceat
    starts = bounds[:-1]
    ends = bounds[1:]
    group_w = np.add.reduceat(w, starts)
    w_below = np.empty_like(group_w)
    w_below[0] = 0.0
    if group_w.shape[0] > 1:
        np.cumsum(group_w[:-1], out=w_below[1:])
    group_d = (w_below + 0.5 * group_w) / total_w - 0.5
    counts = ends - starts
    d = np.repeat(group_d, counts)
    return total_w, d


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def _boot_se_ci(samples: np.ndarray) -> tuple[float, float, float]:
    """Sample SE (ddof=1) and linear-interpolated 2.5% / 97.5% percentile CI."""
    b = samples.shape[0]
    if b < 2:
        return 0.0, 0.0, 0.0
    se = float(np.std(samples, ddof=1))
    s = np.sort(samples)
    def pct(p: float) -> float:
        pos = p * (b - 1)
        lo = int(np.floor(pos))
        hi = min(lo + 1, b - 1)
        frac = pos - lo
        return float(s[lo] + frac * (s[hi] - s[lo]))
    return se, pct(0.025), pct(0.975)


def run_oracle(inp: ConindexInput) -> ConindexOutput:
    """Run exact reference computation matching the binary specification."""
    n, m, t, k, h, p, boot_reps = inp.n, inp.m, inp.t, inp.k, inp.h, inp.p, inp.boot_reps

    # 1. Single stable sort by rank_var
    if float(inp.rank_var.min()) == float(inp.rank_var.max()):
        raise ValueError("All-equal income / rank variable (EXIT_EQUAL_INCOME)")

    perm = np.argsort(inp.rank_var, kind="mergesort")
    w = inp.w[perm]
    rank_s = inp.rank_var[perm]
    y = inp.y[:, perm]
    z = inp.z[:, perm]
    psu = inp.psu_id[perm]

    inc_bounds = _tie_group_bounds(rank_s)
    total_w, d = _centered_midrank_from_groups(w, inc_bounds)
    wd = w * d

    # 2. Point estimates for M outcomes
    outcomes = np.zeros((m, 13), dtype=np.float64)
    for mi in range(m):
        ym = y[mi]
        sum_wy = float(np.dot(w, ym))
        sum_wyd = float(np.dot(wd, ym))
        mu = sum_wy / total_w
        if mu == 0.0:
            raise ValueError(f"Zero mean for outcome {mi} (EXIT_ZERO_MEAN)")
        is_bin = bool((inp.binary_mask >> mi) & 1)
        if is_bin and (
            mu <= 0.0 or mu >= 1.0 or ((1.0 - mu) <= 1e-12 and bool(np.all(ym[w > 0.0] >= 1.0)))
        ):
            raise ValueError(f"Degenerate binary outcome {mi} (EXIT_DEGENERATE_BINARY)")
        c_val = (2.0 * sum_wyd) / sum_wy
        w_val = c_val / (1.0 - mu) if is_bin else 0.0
        e_val = (8.0 * sum_wyd) / total_w if is_bin else 0.0
        outcomes[mi, 0] = mu
        outcomes[mi, 1] = c_val
        outcomes[mi, 2] = w_val
        outcomes[mi, 3] = e_val

    # 3. Pre-sort each expenditure tail variable once + compute Gini, Q_90/95/99, ES_90/95/99
    tails = np.zeros((t, 29), dtype=np.float64)
    tail_sorted_data = []
    alphas = (0.90, 0.95, 0.99)
    for ti in range(t):
        xt_raw = inp.x_tail[ti]
        xperm = np.argsort(xt_raw, kind="mergesort")
        xs = xt_raw[xperm]
        wx = inp.w[xperm]
        psux = inp.psu_id[xperm]
        xbounds = _tie_group_bounds(xs)
        tail_sorted_data.append((xs, wx, psux, xbounds))

        _, dx = _centered_midrank_from_groups(wx, xbounds)
        sum_wx = float(np.dot(wx, xs))
        sum_wxd = float(np.dot(wx * dx, xs))
        mu_x = sum_wx / total_w
        if mu_x <= 0.0:
            raise ValueError(f"Zero mean expenditure {ti} (EXIT_ZERO_MEAN)")
        gini = (2.0 * sum_wxd) / sum_wx
        tails[ti, 0] = mu_x
        tails[ti, 1] = gini

        cw = np.cumsum(wx)
        for ai, alpha in enumerate(alphas):
            q_idx = int(np.searchsorted(cw, alpha * total_w, side="left"))
            if q_idx >= n:
                q_idx = n - 1
            q_val = float(xs[q_idx])
            excess = np.maximum(xs[q_idx:] - q_val, 0.0)
            es_val = q_val + float(np.dot(wx[q_idx:], excess)) / (total_w * (1.0 - alpha))
            tails[ti, 5 + 4 * ai] = q_val
            tails[ti, 17 + 4 * ai] = es_val

    # 4. Wagstaff-van Doorslaer-Watanabe (2003) Linear Decomposition of y[0]
    # WLS normal equations (Z^T W Z) beta = Z^T W y_0 with intercept at column 0
    z_design = np.vstack([np.ones((1, n), dtype=np.float64), z])  # (K+1, N)
    zw = z_design * w[None, :]
    a_mat = zw @ z_design.T
    b_vec = zw @ y[0]
    cho = cho_factor(a_mat, lower=True)
    beta = cho_solve(cho, b_vec)

    beta_0 = float(beta[0])
    resid = y[0] - (beta @ z_design)
    gc_resid = (2.0 * float(np.dot(wd, resid))) / total_w
    mu_0 = outcomes[0, 0]
    resid_contrib = gc_resid / mu_0

    decomp = np.zeros((k, 5), dtype=np.float64)
    for ki in range(k):
        zk = z[ki]
        bk = float(beta[ki + 1])
        xbar_k = float(np.dot(w, zk)) / total_w
        sum_wzkd = float(np.dot(wd, zk))
        elast_k = (bk * xbar_k) / mu_0
        ck = (2.0 * sum_wzkd) / (total_w * xbar_k) if xbar_k != 0.0 else 0.0
        contrib_k = (2.0 * bk * sum_wzkd) / (total_w * mu_0)
        decomp[ki] = [bk, xbar_k, elast_k, ck, contrib_k]

    # 5. Stratified-Cluster Rao-Wu-Yue (1992) PSU Reweighted Bootstrap WITHOUT re-sorting
    valid_draws = 0
    if boot_reps >= 2:
        boot_c = np.empty((m, boot_reps), dtype=np.float64)
        boot_w = np.empty((m, boot_reps), dtype=np.float64)
        boot_e = np.empty((m, boot_reps), dtype=np.float64)
        boot_g = np.empty((t, boot_reps), dtype=np.float64)
        boot_q = np.empty((t, 3, boot_reps), dtype=np.float64)
        boot_es = np.empty((t, 3, boot_reps), dtype=np.float64)

        state = inp.seed & 0xFFFFFFFFFFFFFFFF
        mult = np.empty(p, dtype=np.float64)

        for bi in range(boot_reps):
            mult.fill(0.0)
            for hi in range(h):
                s0 = int(inp.stratum_start[hi])
                nh = int(inp.stratum_npsu[hi])
                scale = float(nh) / float(nh - 1)
                for _ in range(nh - 1):
                    state, rnd = _splitmix64_next(state)
                    pick = (rnd * nh) >> 64  # exact UMULH match
                    mult[s0 + pick] += scale

            # Income-ranked pass (O(N), no re-sort)
            wb = w * mult[psu]
            tot_wb, db = _centered_midrank_from_groups(wb, inc_bounds)
            if tot_wb <= 0.0:
                raise ValueError("Zero bootstrap weight (EXIT_SPARSE_BOOT)")
            wdb = wb * db

            for mi in range(m):
                ym = y[mi]
                sum_wy = float(np.dot(wb, ym))
                if sum_wy == 0.0:
                    raise ValueError("Zero bootstrap outcome mean (EXIT_SPARSE_BOOT)")
                sum_wyd = float(np.dot(wdb, ym))
                mu_b = sum_wy / tot_wb
                is_bin = bool((inp.binary_mask >> mi) & 1)
                if is_bin and (
                    mu_b <= 0.0
                    or mu_b >= 1.0
                    or ((1.0 - mu_b) <= 1e-12 and bool(np.all(ym[wb > 0.0] >= 1.0)))
                ):
                    raise ValueError("Degenerate binary bootstrap mean (EXIT_SPARSE_BOOT)")
                cb = (2.0 * sum_wyd) / sum_wy
                boot_c[mi, bi] = cb
                boot_w[mi, bi] = cb / (1.0 - mu_b) if is_bin else 0.0
                boot_e[mi, bi] = (8.0 * sum_wyd) / tot_wb if is_bin else 0.0

            # Expenditure-ranked tail pass (O(N), no re-sort)
            for ti in range(t):
                xs, wx, psux, xbounds = tail_sorted_data[ti]
                wbx = wx * mult[psux]
                tot_wbx, dxb = _centered_midrank_from_groups(wbx, xbounds)
                sum_wx = float(np.dot(wbx, xs))
                if sum_wx <= 0.0:
                    raise ValueError("Zero bootstrap expenditure mean (EXIT_SPARSE_BOOT)")
                sum_wxd = float(np.dot(wbx * dxb, xs))
                boot_g[ti, bi] = (2.0 * sum_wxd) / sum_wx

                cw = np.cumsum(wbx)
                for ai, alpha in enumerate(alphas):
                    q_idx = int(np.searchsorted(cw, alpha * tot_wbx, side="left"))
                    if q_idx >= n:
                        q_idx = n - 1
                    q_val = float(xs[q_idx])
                    excess = np.maximum(xs[q_idx:] - q_val, 0.0)
                    es_val = q_val + float(np.dot(wbx[q_idx:], excess)) / (tot_wbx * (1.0 - alpha))
                    boot_q[ti, ai, bi] = q_val
                    boot_es[ti, ai, bi] = es_val

            valid_draws += 1

        for mi in range(m):
            se_c, lo_c, hi_c = _boot_se_ci(boot_c[mi])
            outcomes[mi, 4:7] = [se_c, lo_c, hi_c]
            if (inp.binary_mask >> mi) & 1:
                outcomes[mi, 7:10] = _boot_se_ci(boot_w[mi])
                outcomes[mi, 10:13] = _boot_se_ci(boot_e[mi])

        for ti in range(t):
            tails[ti, 2:5] = _boot_se_ci(boot_g[ti])
            for ai in range(3):
                tails[ti, 6 + 4 * ai : 9 + 4 * ai] = _boot_se_ci(boot_q[ti, ai])
                tails[ti, 18 + 4 * ai : 21 + 4 * ai] = _boot_se_ci(boot_es[ti, ai])

    return ConindexOutput(
        n=n,
        m=m,
        t=t,
        k=k,
        boot_reps=boot_reps,
        binary_mask=inp.binary_mask,
        cntfrq_hz=0,
        compute_ticks=0,
        total_ticks=0,
        valid_boot_draws=valid_draws,
        total_weight=total_w,
        outcomes=outcomes,
        tails=tails,
        beta_0=beta_0,
        gc_resid=gc_resid,
        resid_contrib=resid_contrib,
        decomp=decomp,
    )
