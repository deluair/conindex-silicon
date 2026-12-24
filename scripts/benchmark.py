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
from datetime import UTC, datetime

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.fetch_data import COVARIATE_NAMES, OUTCOME_NAMES, TAIL_NAMES
from silicon.oracle import read_input_pack, read_output_pack, run_oracle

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
        ("neon_c", "NEON-C (-O3)", BIN_NEON_C),
        ("scalar_c", "Scalar-C (-O3 no-vec)", BIN_SCALAR_C),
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
