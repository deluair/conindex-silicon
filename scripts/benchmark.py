#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness for conindex-silicon.

Records live CNTFRQ_EL0 per binary, overflow-safe nanosecond conversion, binary SHA-256s,
Class A accuracy residuals against the independent NumPy/SciPy oracle, and full empirical
MEPS 2024 HC-256 results into `data/benchmark_results.json`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import UTC, datetime

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.fetch_data import COVARIATE_NAMES, OUTCOME_NAMES, RAW_DIR, TAIL_NAMES, _slice
from silicon.oracle import (
    ConindexInput,
    _boot_se_ci,
    _centered_midrank_from_groups,
    _splitmix64_next,
    _tie_group_bounds,
    read_input_pack,
    read_output_pack,
    run_oracle,
)

INPUT_PACK = REPO_ROOT / "data" / "processed" / "meps2024_conindex.bin"
SUMMARY_JSON = REPO_ROOT / "data" / "processed" / "meps2024_summary.json"
OUT_JSON = REPO_ROOT / "data" / "benchmark_results.json"

BIN_ARM64 = REPO_ROOT / "dist" / "conindex_arm64"
BIN_NEON_C = REPO_ROOT / "build" / "conindex_c_simd"
BIN_SCALAR_C = REPO_ROOT / "build" / "conindex_c"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ticks_to_ns(ticks: int, cntfrq_hz: int) -> int:
    """Overflow-safe exact integer conversion from CNTVCT ticks to nanoseconds."""
    secs = ticks // cntfrq_hz
    rem = ticks % cntfrq_hz
    return secs * 1_000_000_000 + (rem * 1_000_000_000) // cntfrq_hz


def count_neon_2d_ops(binary: pathlib.Path) -> int:
    res = subprocess.run(
        ["otool", "-tvj", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return sum(1 for ln in res.stdout.splitlines() if ".2d" in ln)


def get_cpu_brand() -> str:
    try:
        res = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or platform.machine()


def get_clang_version() -> str:
    res = subprocess.run(["clang", "--version"], check=True, capture_output=True, text=True)
    return res.stdout.splitlines()[0].strip()


def compute_empirical_curve(
    w: np.ndarray, rank_var: np.ndarray, y: np.ndarray, n_grid: int = 201
) -> dict:
    """Compute exact tie-grouped empirical Lorenz / Concentration curve L(p) on [0, 1]."""
    perm = np.argsort(rank_var, kind="mergesort")
    ws = w[perm]
    rs = rank_var[perm]
    ys = y[perm]
    bounds = _tie_group_bounds(rs)
    starts = bounds[:-1]
    gw = np.add.reduceat(ws, starts)
    gy = np.add.reduceat(ws * ys, starts)
    cum_p = np.concatenate(([0.0], np.cumsum(gw) / float(gw.sum())))
    cum_l = np.concatenate(([0.0], np.cumsum(gy) / float(gy.sum())))
    grid_p = np.linspace(0.0, 1.0, n_grid)
    grid_l = np.interp(grid_p, cum_p, cum_l)
    exact_index = float(1.0 - 2.0 * np.trapezoid(cum_l, cum_p))
    return {
        "p": [round(float(v), 5) for v in grid_p],
        "L": [round(float(v), 6) for v in grid_l],
        "exact_trapezoid_index": exact_index,
    }


def compute_paired_bootstrap_diffs(inp: ConindexInput) -> dict:
    """Compute paired Rao-Wu-Yue 95% CIs for W_C and E_C differences (uninsured vs fair/poor)."""
    perm = np.argsort(inp.rank_var, kind="mergesort")
    w = inp.w[perm]
    rank_s = inp.rank_var[perm]
    y_fp = inp.y[0, perm]  # fair_poor_health
    y_un = inp.y[2, perm]  # uninsured
    psu = inp.psu_id[perm]
    inc_bounds = _tie_group_bounds(rank_s)

    tw0, d0 = _centered_midrank_from_groups(w, inc_bounds)
    wd0 = w * d0
    mu_fp0 = float(np.dot(w, y_fp) / tw0)
    mu_un0 = float(np.dot(w, y_un) / tw0)
    c_fp0 = float(2.0 * np.dot(wd0, y_fp) / np.dot(w, y_fp))
    c_un0 = float(2.0 * np.dot(wd0, y_un) / np.dot(w, y_un))
    w_diff0 = (c_un0 / (1.0 - mu_un0)) - (c_fp0 / (1.0 - mu_fp0))
    e_diff0 = (4.0 * mu_fp0 * c_fp0) - (4.0 * mu_un0 * c_un0)

    b_reps = inp.boot_reps
    w_diffs = np.empty(b_reps, dtype=np.float64)
    e_diffs = np.empty(b_reps, dtype=np.float64)
    state = inp.seed & 0xFFFFFFFFFFFFFFFF
    mult = np.empty(inp.p, dtype=np.float64)

    for bi in range(b_reps):
        mult.fill(0.0)
        for hi in range(inp.h):
            s0 = int(inp.stratum_start[hi])
            nh = int(inp.stratum_npsu[hi])
            scale = float(nh) / float(nh - 1)
            for _ in range(nh - 1):
                state, rnd = _splitmix64_next(state)
                pick = (rnd * nh) >> 64
                mult[s0 + pick] += scale
        wb = w * mult[psu]
        tot_wb, db = _centered_midrank_from_groups(wb, inc_bounds)
        wdb = wb * db

        sw_fp = float(np.dot(wb, y_fp))
        swd_fp = float(np.dot(wdb, y_fp))
        mu_fp = sw_fp / tot_wb
        c_fp = (2.0 * swd_fp) / sw_fp
        w_fp = c_fp / (1.0 - mu_fp)
        e_fp = (8.0 * swd_fp) / tot_wb

        sw_un = float(np.dot(wb, y_un))
        swd_un = float(np.dot(wdb, y_un))
        mu_un = sw_un / tot_wb
        c_un = (2.0 * swd_un) / sw_un
        w_un = c_un / (1.0 - mu_un)
        e_un = (8.0 * swd_un) / tot_wb

        w_diffs[bi] = w_un - w_fp
        e_diffs[bi] = e_fp - e_un

    se_w, lo_w, hi_w = _boot_se_ci(w_diffs)
    se_e, lo_e, hi_e = _boot_se_ci(e_diffs)
    return {
        "wagstaff_uninsured_minus_fair_poor": {
            "point_diff": w_diff0,
            "se": se_w,
            "ci_lo": lo_w,
            "ci_hi": hi_w,
            "spans_zero": bool(lo_w <= 0.0 <= hi_w),
        },
        "erreygers_fair_poor_minus_uninsured": {
            "point_diff": e_diff0,
            "se": se_e,
            "ci_lo": lo_e,
            "ci_hi": hi_e,
            "spans_zero": bool(lo_e <= 0.0 <= hi_e),
        },
    }


def compute_chronic_and_tail_diagnostics(inp: ConindexInput) -> tuple[dict, dict]:
    """Compute exact adult-only chronic sensitivity & strict Q99 exceedance mean from primary MEPS."""
    # Strict exceedance mean for TOTEXP24 > Q99
    x0 = inp.x_tail[0]
    xp = np.argsort(x0, kind="mergesort")
    xs, ws = x0[xp], inp.w[xp]
    tw = float(ws.sum())
    cw = np.cumsum(ws)
    q99_idx = int(np.searchsorted(cw, 0.99 * tw, side="left"))
    q99_val = float(xs[q99_idx])
    strict_mask = xs > q99_val
    strict_mean = float(np.dot(ws[strict_mask], xs[strict_mask]) / ws[strict_mask].sum())
    tail_diag = {
        "totexp_Q99": q99_val,
        "totexp_strict_exceedance_mean_gt_Q99": strict_mean,
    }

    # Adult-only chronic sensitivity directly from raw h256dat.zip
    zpath = RAW_DIR / "h256dat.zip"
    with zipfile.ZipFile(zpath, "r") as zf, zf.open("h256.dat") as f:
        raw_lines = [ln.decode("ascii") for ln in f]

    u18_n = 0
    u18_w = 0.0
    tot_w = 0.0
    u18_any_neg_coded0 = 0
    u18_all4_inapp = 0
    all6_invalid = 0
    u18_chron_w = 0.0
    adult_w: list[float] = []
    adult_pov: list[float] = []
    adult_chron: list[float] = []

    for ln in raw_lines:
        w = float(_slice(ln, "PERWT24F"))
        if w <= 0.0:
            continue
        r53, r42, r31 = int(_slice(ln, "RTHLTH53")), int(_slice(ln, "RTHLTH42")), int(_slice(ln, "RTHLTH31"))
        rth = r53 if r53 in (1, 2, 3, 4, 5) else (
            r42 if r42 in (1, 2, 3, 4, 5) else (r31 if r31 in (1, 2, 3, 4, 5) else -1)
        )
        if rth < 0:
            continue
        age = int(_slice(ln, "AGELAST"))
        sex = int(_slice(ln, "SEX"))
        ins = int(_slice(ln, "INSCOV24"))
        tot = float(_slice(ln, "TOTEXP24"))
        slf = float(_slice(ln, "TOTSLF24"))
        er = int(_slice(ln, "ERTOT24"))
        pov = float(_slice(ln, "POVLEV24"))
        if age < 0 or sex not in (1, 2) or ins not in (1, 2, 3) or tot < 0 or slf < 0 or er < 0:
            continue

        diab = int(_slice(ln, "DIABDX_M18"))
        hibp = int(_slice(ln, "HIBPDX"))
        asth = int(_slice(ln, "ASTHDX"))
        arth = int(_slice(ln, "ARTHDX"))
        chd = int(_slice(ln, "CHDDX"))
        canc = int(_slice(ln, "CANCERDX"))
        flags = (diab, hibp, asth, arth, chd, canc)
        any_c = 1.0 if 1 in flags else 0.0
        tot_w += w
        if all(v not in (1, 2) for v in flags):
            all6_invalid += 1
        if age < 18:
            u18_n += 1
            u18_w += w
            if any_c == 1.0:
                u18_chron_w += w
            if any_c == 0.0 and any(v < 0 for v in flags):
                u18_any_neg_coded0 += 1
            if all(v == -1 for v in (hibp, arth, chd, canc)):
                u18_all4_inapp += 1
        else:
            adult_w.append(w)
            adult_pov.append(pov)
            adult_chron.append(any_c)

    aw = np.array(adult_w, dtype=np.float64)
    apov = np.array(adult_pov, dtype=np.float64)
    ac = np.array(adult_chron, dtype=np.float64)
    aperm = np.argsort(apov, kind="mergesort")
    aw_s, apov_s, ac_s = aw[aperm], apov[aperm], ac[aperm]
    ab = _tie_group_bounds(apov_s)
    tw_a, d_a = _centered_midrank_from_groups(aw_s, ab)
    mu_a = float(np.dot(aw_s, ac_s) / tw_a)
    c_a = float(2.0 * np.dot(aw_s * d_a, ac_s) / np.dot(aw_s, ac_s))
    w_a = c_a / (1.0 - mu_a)
    e_a = 4.0 * mu_a * c_a

    chronic_diag = {
        "adult_only_flags": ["HIBPDX", "ARTHDX", "CHDDX", "CANCERDX"],
        "all_ages_flags": ["DIABDX_M18", "ASTHDX"],
        "under18_n": u18_n,
        "under18_weight_share_pct": round(100.0 * u18_w / tot_w, 2),
        "under18_prevalence": float(u18_chron_w / u18_w),
        "under18_any_negative_flag_coded_zero": u18_any_neg_coded0,
        "under18_all4_adult_only_inapplicable": u18_all4_inapp,
        "all_ages_all6_invalid_coded_zero": all6_invalid,
        "adult_18plus_n": len(adult_w),
        "adult_18plus_prevalence": mu_a,
        "adult_18plus_C": c_a,
        "adult_18plus_W_C": w_a,
        "adult_18plus_E_C": e_a,
    }
    return tail_diag, chronic_diag


def run_binary_once(binary: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> dict:
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [str(binary), str(in_path), str(out_path)],
        check=False,
        capture_output=True,
    )
    t1 = time.perf_counter_ns()
    if proc.returncode != 0:
        raise RuntimeError(f"{binary.name} failed with exit code {proc.returncode}")
    out = read_output_pack(out_path)
    return {
        "cntfrq_hz": int(out.cntfrq_hz),
        "compute_ticks": int(out.compute_ticks),
        "total_ticks": int(out.total_ticks),
        "compute_ns": ticks_to_ns(int(out.compute_ticks), int(out.cntfrq_hz)),
        "total_ns": ticks_to_ns(int(out.total_ticks), int(out.cntfrq_hz)),
        "wall_ns": int(t1 - t0),
        "valid_boot_draws": int(out.valid_boot_draws),
        "output": out,
    }


def main() -> int:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    inp = read_input_pack(INPUT_PACK)

    binaries = [
        ("arm64_neon", "Raw ARM64+NEON", BIN_ARM64),
        ("neon_c", "NEON-C (-O3 -mcpu=native)", BIN_NEON_C),
        ("scalar_c", "Scalar-C (-O3 -mcpu=native no-vec)", BIN_SCALAR_C),
    ]
    for _, _, bpath in binaries:
        if not bpath.exists():
            raise FileNotFoundError(f"Missing binary: {bpath}")

    warmup_reps = 2
    measured_reps = 11
    python_reps = 5

    comp_ns: dict[str, list[int]] = {k: [] for k, _, _ in binaries}
    tot_ns: dict[str, list[int]] = {k: [] for k, _, _ in binaries}
    wall_ns: dict[str, list[int]] = {k: [] for k, _, _ in binaries}
    cntfrq_seen: dict[str, int] = {}
    last_outputs: dict[str, object] = {}

    with tempfile.TemporaryDirectory(prefix="conindex_bench_") as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # Warmup (interleaved)
        for rep in range(warmup_reps):
            for key, _, bpath in binaries:
                run_binary_once(bpath, INPUT_PACK, tmp / f"warm_{key}_{rep}.bin")

        # Interleaved measured binary reps (rotating order each rep to eliminate drift bias)
        for rep in range(measured_reps):
            order = binaries[rep % len(binaries) :] + binaries[: rep % len(binaries)]
            for key, _, bpath in order:
                rec = run_binary_once(bpath, INPUT_PACK, tmp / f"meas_{key}_{rep}.bin")
                comp_ns[key].append(rec["compute_ns"])
                tot_ns[key].append(rec["total_ns"])
                wall_ns[key].append(rec["wall_ns"])
                cntfrq_seen[key] = rec["cntfrq_hz"]
                last_outputs[key] = rec["output"]

    # Python/NumPy/SciPy oracle reps (1 warmup + python_reps measured)
    ref_out = run_oracle(inp)
    py_ns: list[int] = []
    for _ in range(python_reps):
        t0 = time.perf_counter_ns()
        ref_out = run_oracle(inp)
        t1 = time.perf_counter_ns()
        py_ns.append(int(t1 - t0))

    def summarize_ns(samples: list[int]) -> dict:
        ms = [x / 1e6 for x in samples]
        return {
            "median_ms": round(statistics.median(ms), 3),
            "mean_ms": round(statistics.mean(ms), 3),
            "min_ms": round(min(ms), 3),
            "max_ms": round(max(ms), 3),
            "iqr_ms": round(float(np.percentile(ms, 75) - np.percentile(ms, 25)), 3),
            "samples_ms": [round(x, 3) for x in ms],
        }

    # Accuracy residuals vs Python oracle
    accuracy: dict[str, dict] = {}
    for key, _, _ in binaries:
        got = last_outputs[key]
        dimless_idx_err = float(np.max(np.abs(got.outcomes[:, 1:] - ref_out.outcomes[:, 1:])))
        rel_out_err = float(
            np.max(
                np.abs(got.outcomes - ref_out.outcomes)
                / np.maximum(np.abs(ref_out.outcomes), 1.0)
            )
        )
        gini_err = float(np.max(np.abs(got.tails[:, 1:5] - ref_out.tails[:, 1:5])))
        rel_tail_err = float(
            np.max(
                np.abs(got.tails - ref_out.tails) / np.maximum(np.abs(ref_out.tails), 1.0)
            )
        )
        decomp_err = max(
            abs(got.beta_0 - ref_out.beta_0),
            abs(got.gc_resid - ref_out.gc_resid),
            abs(got.resid_contrib - ref_out.resid_contrib),
            float(np.max(np.abs(got.decomp - ref_out.decomp))),
        )
        total_w_rel = abs(got.total_weight - ref_out.total_weight) / ref_out.total_weight
        accuracy[key] = {
            "max_abs_concentration_indices": dimless_idx_err,
            "max_rel_outcomes": rel_out_err,
            "max_abs_gini": gini_err,
            "max_rel_tails": rel_tail_err,
            "max_abs_decomposition": decomp_err,
            "rel_total_weight": total_w_rel,
            "valid_boot_draws": int(got.valid_boot_draws),
            "class_a_pass": (
                dimless_idx_err < 1e-12
                and rel_out_err < 1e-12
                and gini_err < 1e-12
                and rel_tail_err < 1e-12
                and decomp_err < 1e-12
            ),
        }

    arm_out = last_outputs["arm64_neon"]
    arm_med_ms = statistics.median(comp_ns["arm64_neon"]) / 1e6
    neon_c_med_ms = statistics.median(comp_ns["neon_c"]) / 1e6
    scalar_c_med_ms = statistics.median(comp_ns["scalar_c"]) / 1e6
    py_med_ms = statistics.median(py_ns) / 1e6

    # Empirical MEPS 2024 results extracted straight from dist/conindex_arm64 output
    outcomes_report = []
    for i, name in enumerate(OUTCOME_NAMES):
        row = arm_out.outcomes[i]
        is_bin = bool((arm_out.binary_mask >> i) & 1)
        outcomes_report.append(
            {
                "name": name,
                "is_binary": is_bin,
                "mean": float(row[0]),
                "C": float(row[1]),
                "se_C": float(row[4]),
                "ci_lo_C": float(row[5]),
                "ci_hi_C": float(row[6]),
                "W_C": float(row[2]) if is_bin else None,
                "se_W": float(row[7]) if is_bin else None,
                "ci_lo_W": float(row[8]) if is_bin else None,
                "ci_hi_W": float(row[9]) if is_bin else None,
                "E_C": float(row[3]) if is_bin else None,
                "se_E": float(row[10]) if is_bin else None,
                "ci_lo_E": float(row[11]) if is_bin else None,
                "ci_hi_E": float(row[12]) if is_bin else None,
            }
        )

    tails_report = []
    for i, name in enumerate(TAIL_NAMES):
        row = arm_out.tails[i]
        tails_report.append(
            {
                "name": name,
                "mean": float(row[0]),
                "gini": float(row[1]),
                "se_gini": float(row[2]),
                "ci_lo_gini": float(row[3]),
                "ci_hi_gini": float(row[4]),
                "Q90": float(row[5]),
                "se_Q90": float(row[6]),
                "ci_lo_Q90": float(row[7]),
                "ci_hi_Q90": float(row[8]),
                "Q95": float(row[9]),
                "se_Q95": float(row[10]),
                "ci_lo_Q95": float(row[11]),
                "ci_hi_Q95": float(row[12]),
                "Q99": float(row[13]),
                "se_Q99": float(row[14]),
                "ci_lo_Q99": float(row[15]),
                "ci_hi_Q99": float(row[16]),
                "ES90": float(row[17]),
                "se_ES90": float(row[18]),
                "ci_lo_ES90": float(row[19]),
                "ci_hi_ES90": float(row[20]),
                "ES95": float(row[21]),
                "se_ES95": float(row[22]),
                "ci_lo_ES95": float(row[23]),
                "ci_hi_ES95": float(row[24]),
                "ES99": float(row[25]),
                "se_ES99": float(row[26]),
                "ci_lo_ES99": float(row[27]),
                "ci_hi_ES99": float(row[28]),
            }
        )

    c0 = float(arm_out.outcomes[0, 1])
    decomp_rows = []
    for i, name in enumerate(COVARIATE_NAMES):
        r = arm_out.decomp[i]
        decomp_rows.append(
            {
                "covariate": name,
                "beta": float(r[0]),
                "xbar": float(r[1]),
                "elasticity": float(r[2]),
                "C_k": float(r[3]),
                "contribution": float(r[4]),
                "share_pct": float(100.0 * r[4] / c0),
            }
        )
    sum_decomp = sum(r["contribution"] for r in decomp_rows) + float(arm_out.resid_contrib)

    # Paired Rao-Wu-Yue bootstrap differences, exact empirical curves, chronic & tail diagnostics
    paired_diffs = compute_paired_bootstrap_diffs(inp)
    empirical_curves = {
        "fair_poor_health_concentration": compute_empirical_curve(
            inp.w, inp.rank_var, inp.y[0], n_grid=201
        ),
        "totexp_lorenz": compute_empirical_curve(
            inp.w, inp.x_tail[0], inp.x_tail[0], n_grid=201
        ),
    }
    tail_diag, chronic_diag = compute_chronic_and_tail_diagnostics(inp)

    # Disassembly summary for ARM64 binary
    otool_txt = subprocess.run(
        ["otool", "-tvj", str(BIN_ARM64)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    insn_lines = [ln for ln in otool_txt.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]

    receipt = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "cpu": get_cpu_brand(),
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "clang": get_clang_version(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "dataset": {
            "name": summary["dataset"],
            "n": summary["analytic_n"],
            "weighted_population": float(arm_out.total_weight),
            "strata": summary["strata_count"],
            "psus": summary["psu_count"],
            "rank_variable": summary["rank_variable"],
            "rank_unique_values": summary["rank_unique_values"],
            "bootstrap_reps": summary["bootstrap_reps"],
            "input_pack_sha256": sha256_file(INPUT_PACK),
        },
        "binaries": {
            "arm64_neon": {
                "path": "dist/conindex_arm64",
                "bytes": BIN_ARM64.stat().st_size,
                "sha256": sha256_file(BIN_ARM64),
                "cntfrq_hz": cntfrq_seen["arm64_neon"],
                "instruction_count": len(insn_lines),
                "neon_2d_opcodes": count_neon_2d_ops(BIN_ARM64),
            },
            "neon_c": {
                "path": "build/conindex_c_simd",
                "bytes": BIN_NEON_C.stat().st_size,
                "sha256": sha256_file(BIN_NEON_C),
                "cntfrq_hz": cntfrq_seen["neon_c"],
            },
            "scalar_c": {
                "path": "build/conindex_c",
                "bytes": BIN_SCALAR_C.stat().st_size,
                "sha256": sha256_file(BIN_SCALAR_C),
                "cntfrq_hz": cntfrq_seen["scalar_c"],
            },
        },
        "protocol": {
            "warmup_reps": warmup_reps,
            "binary_interleaved_reps": measured_reps,
            "python_reps": python_reps,
            "timer": "CNTVCT_EL0 / CNTFRQ_EL0 (overflow-safe integer ns conversion)",
        },
        "timings": {
            "arm64_neon": {
                "compute": summarize_ns(comp_ns["arm64_neon"]),
                "total": summarize_ns(tot_ns["arm64_neon"]),
                "wall": summarize_ns(wall_ns["arm64_neon"]),
            },
            "neon_c": {
                "compute": summarize_ns(comp_ns["neon_c"]),
                "total": summarize_ns(tot_ns["neon_c"]),
                "wall": summarize_ns(wall_ns["neon_c"]),
            },
            "scalar_c": {
                "compute": summarize_ns(comp_ns["scalar_c"]),
                "total": summarize_ns(tot_ns["scalar_c"]),
                "wall": summarize_ns(wall_ns["scalar_c"]),
            },
            "python_oracle": {
                "compute": summarize_ns(py_ns),
            },
        },
        "speedups": {
            "arm64_vs_python": round(py_med_ms / arm_med_ms, 2),
            "arm64_vs_scalar_c": round(scalar_c_med_ms / arm_med_ms, 2),
            "arm64_vs_neon_c": round(neon_c_med_ms / arm_med_ms, 2),
            "neon_c_vs_scalar_c": round(scalar_c_med_ms / neon_c_med_ms, 2),
        },
        "accuracy_vs_oracle": accuracy,
        "meps2024_results": {
            "outcomes": outcomes_report,
            "tails": tails_report,
            "tail_diagnostics": tail_diag,
            "paired_bootstrap_comparisons": paired_diffs,
            "chronic_coding_sensitivity": chronic_diag,
            "empirical_curves": empirical_curves,
            "decomposition": {
                "target": OUTCOME_NAMES[0],
                "total_C": c0,
                "beta_0": float(arm_out.beta_0),
                "gc_resid": float(arm_out.gc_resid),
                "resid_contrib": float(arm_out.resid_contrib),
                "resid_share_pct": float(100.0 * arm_out.resid_contrib / c0),
                "explained_share_pct": float(
                    100.0 * sum(r["contribution"] for r in decomp_rows) / c0
                ),
                "identity_abs_error": abs(c0 - sum_decomp),
                "covariates": decomp_rows,
            },
        },
    }

    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)}")
    print(
        f"Median compute: ARM64+NEON={arm_med_ms:.2f} ms | NEON-C={neon_c_med_ms:.2f} ms "
        f"| Scalar-C={scalar_c_med_ms:.2f} ms | Python={py_med_ms:.2f} ms"
    )
    print(
        f"Speedups: {receipt['speedups']['arm64_vs_python']:.2f}x vs Python | "
        f"{receipt['speedups']['arm64_vs_scalar_c']:.2f}x vs Scalar-C | "
        f"{receipt['speedups']['arm64_vs_neon_c']:.2f}x vs NEON-C"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
