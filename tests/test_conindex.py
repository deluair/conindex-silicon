"""Comprehensive accuracy, textbook formula, disassembly, and exit-code tests for conindex-silicon."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from scripts.fetch_data import pack_conindex_input, sha256_file, verify_manifest
from silicon.oracle import (
    EXIT_ALIAS_OUT,
    EXIT_DEGENERATE_BINARY,
    EXIT_EQUAL_INCOME,
    EXIT_MAGIC_OR_DIMS,
    EXIT_NONFINITE_INPUT,
    EXIT_NONFINITE_OUTPUT,
    EXIT_OK,
    EXIT_OPEN_IN,
    EXIT_OPEN_OUT,
    EXIT_SINGULAR_X,
    EXIT_SPARSE_BOOT,
    EXIT_SPARSE_STRATA,
    EXIT_STAT_IN,
    EXIT_TRUNC_OR_WRITE_OUT,
    EXIT_USAGE,
    EXIT_ZERO_MEAN,
    read_input_pack,
    read_output_pack,
    run_oracle,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_ARM64 = REPO_ROOT / "dist" / "conindex_arm64"
BIN_NEON_C = REPO_ROOT / "build" / "conindex_c_simd"
BIN_SCALAR_C = REPO_ROOT / "build" / "conindex_c"
MEPS_PACK = REPO_ROOT / "data" / "processed" / "meps2024_conindex.bin"

ALL_BINARIES = [
    pytest.param(BIN_ARM64, id="arm64_neon"),
    pytest.param(BIN_NEON_C, id="neon_c"),
    pytest.param(BIN_SCALAR_C, id="scalar_c"),
]


def _make_synthetic_pack(
    *,
    n: int = 24,
    boot_reps: int = 20,
    seed: int = 0x123456789ABCDEF0,
    w: np.ndarray | None = None,
    rank_var: np.ndarray | None = None,
    y: np.ndarray | None = None,
    x_tail: np.ndarray | None = None,
    z: np.ndarray | None = None,
    psu_id: np.ndarray | None = None,
    stratum_start: np.ndarray | None = None,
    stratum_npsu: np.ndarray | None = None,
    binary_mask: int = 0b01,
) -> bytes:
    rng = np.random.default_rng(42)
    if w is None:
        w = np.linspace(1.0, 3.0, n, dtype=np.float64)
    if rank_var is None:
        # Deliberate ties + negative income
        rank_var = np.array(
            [-10.0, 0.0, 0.0, 0.0] + list(np.repeat(np.arange(1, 11, dtype=np.float64) * 100.0, 2)),
            dtype=np.float64,
        )[:n]
    if y is None:
        y0 = np.array([1.0 if i % 3 == 0 else 0.0 for i in range(n)], dtype=np.float64)
        y1 = np.linspace(50.0, 2000.0, n, dtype=np.float64)
        y = np.vstack([y0, y1])
    if x_tail is None:
        x_tail = np.array([np.linspace(0.0, 5000.0, n, dtype=np.float64)])
    if z is None:
        z = np.vstack(
            [
                np.log1p(np.maximum(rank_var, 0.0) / 100.0),
                rng.normal(loc=4.0, scale=1.2, size=n),
            ]
        )
    if stratum_start is None or stratum_npsu is None:
        stratum_start = np.array([0, 2, 4], dtype=np.uint32)
        stratum_npsu = np.array([2, 2, 2], dtype=np.uint32)
    if psu_id is None:
        p_tot = int(stratum_npsu.sum())
        psu_id = np.array([i % p_tot for i in range(n)], dtype=np.uint32)

    return pack_conindex_input(
        w=w,
        rank_var=rank_var,
        y=y,
        x_tail=x_tail,
        z=z,
        psu_id=psu_id,
        stratum_start=stratum_start,
        stratum_npsu=stratum_npsu,
        binary_mask=binary_mask,
        boot_reps=boot_reps,
        seed=seed,
    )


# ------------------------------------------------------------------
# 1. Hardened Binary Hygiene & Disassembly Gates
# ------------------------------------------------------------------
def _run_rc(*args: str | pathlib.Path) -> int:
    return subprocess.run([str(a) for a in args], check=False, capture_output=True).returncode


def test_arm64_binary_size_codesign_nm_and_disassembly() -> None:
    assert BIN_ARM64.exists(), "dist/conindex_arm64 missing"
    size = BIN_ARM64.stat().st_size
    assert size <= 65_536, f"Binary exceeds 64 KiB budget: {size} B"

    # Zero undefined libc/libm imports
    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "", f"Unexpected external imports: {nm.stdout}"

    # Valid ad-hoc SHA-256 Mach-O code signature
    cs = subprocess.run(
        ["codesign", "-vvv", str(BIN_ARM64)], check=False, capture_output=True, text=True
    )
    assert cs.returncode == 0, f"codesign failed: {cs.stderr}"

    # Full otool -tvj disassembly audit
    dis = subprocess.run(
        ["otool", "-tvj", str(BIN_ARM64)], check=False, capture_output=True, text=True
    )
    assert dis.returncode == 0
    lines = [ln for ln in dis.stdout.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(lines) > 500

    neon_count = 0
    for ln in lines:
        parts = ln.split("\t")
        mnemonic = parts[2] if len(parts) > 2 else ""
        operands = parts[3] if len(parts) > 3 else ""
        full_op = f"{mnemonic} {operands}"
        # No undefined encodings or reserved Darwin register x18/w18
        assert ".word" not in full_op and ".long" not in full_op and "udf" not in full_op, ln
        assert not re.search(r"\b[xw]18\b", full_op), f"Forbidden x18 use: {ln}"
        # No wzr anywhere; xzr only in canonical fmov dN, xzr
        assert not re.search(r"\bwzr\b", full_op), f"Unexpected wzr: {ln}"
        if re.search(r"\bxzr\b", full_op):
            assert mnemonic == "fmov" and re.match(r"d\d+,\s*xzr$", operands.strip()), (
                f"Unexpected xzr use: {ln}"
            )
        # sp only in frame sub/add, mov x28/x29, sp, or stack load/store [sp, ...]
        if re.search(r"\bsp\b", full_op):
            allowed_sp = (
                (mnemonic in ("sub", "add") and operands.startswith("sp, sp,"))
                or (mnemonic == "mov" and operands.strip() in ("x28, sp", "x29, sp"))
                or (mnemonic in ("ldr", "ldrh", "str", "stp", "ldp") and "[sp" in operands)
            )
            assert allowed_sp, f"Unexpected SP use: {ln}"
        # Strict Darwin ABI frame-pointer check: x29/w29 ONLY in prologue/epilogue!
        assert not re.search(r"\bw29\b", full_op), f"Forbidden w29 use: {ln}"
        if re.search(r"\bx29\b", full_op):
            allowed_fp = (
                (mnemonic == "mov" and operands.strip() == "x29, sp")
                or (mnemonic in ("stp", "ldp") and operands.startswith("x29, x30, [sp"))
            )
            assert allowed_fp, f"Darwin ABI violation (x29 used outside FP prologue/epilogue): {ln}"
        if ".2d" in full_op:
            neon_count += 1

    assert neon_count >= 60, f"Expected >= 60 genuine NEON .2d opcodes, found {neon_count}"


# ------------------------------------------------------------------
# 2. Textbook Analytical Formulas (O'Donnell et al. 2016, Wagstaff, Erreygers, ES)
# ------------------------------------------------------------------
def test_analytical_textbook_formulas_and_wagstaff_erreygers_reversal() -> None:
    """Verify exact closed-form hand-derived values including tie midranks and W_C vs E_C reversal."""
    # Group A: 4 persons, weights [1, 2, 2, 5] (W=10), income [100, 200, 200, 500]
    # Tie midranks:
    #   i=0: (0 + 0.5*1)/10 = 0.05  -> d = -0.45
    #   i=1,2 (tie W_tie=4): (1 + 0.5*4)/10 = 0.30 -> d = -0.20
    #   i=3: (5 + 0.5*5)/10 = 0.75  -> d = +0.25
    # Outcome 0 (rare binary, y=[1,0,0,0]): mu=0.1, sum(w*y*d) = -0.45
    #   C = 2*(-0.45)/(10*0.1) = -0.90; W_C = -0.90/0.9 = -1.0; E_C = 4*0.1*(-0.90) = -0.36
    # Outcome 1 (prevalent binary, y=[1,1,1,0]): mu=0.5, sum(w*y*d) = -0.45 + 2*(-0.20) + 2*(-0.20) = -1.25
    #   C = 2*(-1.25)/(10*0.5) = -0.50; W_C = -0.50/0.5 = -1.0; E_C = 4*0.5*(-0.50) = -1.00
    # Wait: tweak Outcome 1 slightly so |W_C(0)| > |W_C(1)| while |E_C(1)| > |E_C(0)|!
    # Outcome 1: y=[1, 1, 0, 0] -> mu=0.3, sum(w*y*d) = -0.45 + 2*(-0.20) = -0.85
    #   C_1 = 2*(-0.85)/3 = -17/30 = -0.566666...
    #   W_C_1 = (-17/30) / 0.7 = -17/21 = -0.8095238...  (|W_C_0|=1.0 > |W_C_1|=0.8095!)
    #   E_C_1 = 4 * 0.3 * (-17/30) = -0.68               (|E_C_1|=0.68 > |E_C_0|=0.36!)
    # Exact Wagstaff vs Erreygers reversal!
    w = np.array([1.0, 2.0, 2.0, 5.0])
    inc = np.array([100.0, 200.0, 200.0, 500.0])
    y = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    # Expenditure x = [0, 100, 100, 1000]:
    #   W=10, mean = (0 + 200 + 200 + 5000)/10 = 540
    #   Self midranks d_x = [-0.45, -0.20, -0.20, +0.25]
    #   sum(w*x*d_x) = 0 + 200*(-0.20) + 200*(-0.20) + 5000*(0.25) = 1170
    #   Gini = 2*1170 / 5400 = 2340/5400 = 13/30 = 0.43333333333333335
    #   Q90 = Q95 = Q99 = 1000, ES90 = ES95 = ES99 = 1000
    x_tail = np.array([[0.0, 100.0, 100.0, 1000.0]])
    z = np.array([[1.0, 2.0, 3.0, 4.0]])
    psu = np.array([0, 1, 2, 3], dtype=np.uint32)
    s_start = np.array([0, 2], dtype=np.uint32)
    s_npsu = np.array([2, 2], dtype=np.uint32)

    pack = pack_conindex_input(
        w=w,
        rank_var=inc,
        y=y,
        x_tail=x_tail,
        z=z,
        psu_id=psu,
        stratum_start=s_start,
        stratum_npsu=s_npsu,
        binary_mask=0b11,
        boot_reps=0,
        seed=1,
    )
    with tempfile.TemporaryDirectory() as td:
        pin = pathlib.Path(td) / "in.bin"
        pout = pathlib.Path(td) / "out.bin"
        pin.write_bytes(pack)
        assert _run_rc(BIN_ARM64, pin, pout) == EXIT_OK
        got = read_output_pack(pout)

    assert math.isclose(got.outcomes[0, 1], -0.90, abs_tol=1e-14)
    assert math.isclose(got.outcomes[0, 2], -1.00, abs_tol=1e-14)
    assert math.isclose(got.outcomes[0, 3], -0.36, abs_tol=1e-14)
    assert math.isclose(got.outcomes[1, 1], -17.0 / 30.0, abs_tol=1e-14)
    assert math.isclose(got.outcomes[1, 2], -17.0 / 21.0, abs_tol=1e-14)
    assert math.isclose(got.outcomes[1, 3], -0.68, abs_tol=1e-14)
    # Ranking reversal check
    assert abs(got.outcomes[0, 2]) > abs(got.outcomes[1, 2])  # Wagstaff ranks 0 > 1
    assert abs(got.outcomes[1, 3]) > abs(got.outcomes[0, 3])  # Erreygers ranks 1 > 0
    # Exact weighted Gini & ES
    assert math.isclose(got.tails[0, 1], 13.0 / 30.0, abs_tol=1e-14)
    assert math.isclose(got.tails[0, 9], 1000.0, abs_tol=1e-14)
    assert math.isclose(got.tails[0, 21], 1000.0, abs_tol=1e-14)
    # Exact WDW decomposition identity
    assert math.isclose(
        float(got.decomp[:, 4].sum()) + got.resid_contrib,
        got.outcomes[0, 1],
        abs_tol=1e-14,
    )


# ------------------------------------------------------------------
# 3. Class A Parity on Real MEPS 2024 HC-256 (All 3 Binaries vs Oracle)
# ------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINARIES)
def test_meps2024_class_a_accuracy(binary: pathlib.Path) -> None:
    inp = read_input_pack(MEPS_PACK)
    ref = run_oracle(inp)
    with tempfile.TemporaryDirectory() as td:
        pout = pathlib.Path(td) / "out.bin"
        assert _run_rc(binary, MEPS_PACK, pout) == EXIT_OK
        got = read_output_pack(pout)

    assert got.cntfrq_hz > 0
    assert got.compute_ticks > 0
    assert got.total_ticks >= got.compute_ticks
    assert got.valid_boot_draws == inp.boot_reps

    # Class A: < 1e-12 across every index, SE, CI, Gini, tail, and decomposition term
    assert float(np.max(np.abs(got.outcomes[:, 1:] - ref.outcomes[:, 1:]))) < 1e-12
    rel_out = np.max(np.abs(got.outcomes - ref.outcomes) / np.maximum(np.abs(ref.outcomes), 1.0))
    assert float(rel_out) < 1e-12
    assert float(np.max(np.abs(got.tails[:, 1:5] - ref.tails[:, 1:5]))) < 1e-12
    rel_tail = np.max(np.abs(got.tails - ref.tails) / np.maximum(np.abs(ref.tails), 1.0))
    assert float(rel_tail) < 1e-12
    assert abs(got.beta_0 - ref.beta_0) < 1e-12
    assert abs(got.gc_resid - ref.gc_resid) < 1e-12
    assert abs(got.resid_contrib - ref.resid_contrib) < 1e-12
    assert float(np.max(np.abs(got.decomp - ref.decomp))) < 1e-12
    # Exact WDW decomposition identity
    decomp_sum = float(got.decomp[:, 4].sum()) + got.resid_contrib
    assert abs(decomp_sum - got.outcomes[0, 1]) < 1e-13


# ------------------------------------------------------------------
# 4. Hardened Deterministic Exit Codes & TOCTOU Alias Guards (All 3 Binaries)
# ------------------------------------------------------------------
@pytest.mark.parametrize("binary", ALL_BINARIES)
def test_exact_exit_codes_and_guards(binary: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        valid_in = d / "valid.bin"
        valid_bytes = _make_synthetic_pack()
        valid_in.write_bytes(valid_bytes)
        valid_sha = hashlib.sha256(valid_bytes).hexdigest()

        # EXIT_USAGE (2)
        assert _run_rc(binary) == EXIT_USAGE
        assert _run_rc(binary, valid_in) == EXIT_USAGE

        # EXIT_OPEN_IN (3)
        assert _run_rc(binary, d / "nope.bin", d / "o.bin") == EXIT_OPEN_IN

        # EXIT_STAT_IN (4): directory and <64B truncated file
        assert _run_rc(binary, d, d / "o.bin") == EXIT_STAT_IN
        short_in = d / "short.bin"
        short_in.write_bytes(b"CONIDX01" + b"\x00" * 16)
        assert _run_rc(binary, short_in, d / "o.bin") == EXIT_STAT_IN

        # EXIT_MAGIC_OR_DIMS (5): bad magic, bad size, B=1
        bad_magic = d / "bad_magic.bin"
        bad_magic.write_bytes(b"BADMAGIC" + valid_bytes[8:])
        assert _run_rc(binary, bad_magic, d / "o.bin") == EXIT_MAGIC_OR_DIMS

        bad_size = d / "bad_size.bin"
        bad_size.write_bytes(valid_bytes + b"\x00" * 8)
        assert _run_rc(binary, bad_size, d / "o.bin") == EXIT_MAGIC_OR_DIMS

        bad_b1 = d / "bad_b1.bin"
        bad_b1.write_bytes(valid_bytes[:32] + struct.pack("<I", 1) + valid_bytes[36:])
        assert _run_rc(binary, bad_b1, d / "o.bin") == EXIT_MAGIC_OR_DIMS

        # EXIT_OPEN_OUT (8)
        assert _run_rc(binary, valid_in, d / "no_such_dir" / "out.bin") == EXIT_OPEN_OUT

        # EXIT_ALIAS_OUT (9): same path, symlink, AND hardlink alias; input MUST remain intact!
        assert _run_rc(binary, valid_in, valid_in) == EXIT_ALIAS_OUT
        assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == valid_sha
        sym = d / "alias_sym.bin"
        os.symlink(valid_in, sym)
        assert _run_rc(binary, valid_in, sym) == EXIT_ALIAS_OUT
        assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == valid_sha
        hlink = d / "alias_hard.bin"
        os.link(valid_in, hlink)
        assert _run_rc(binary, valid_in, hlink) == EXIT_ALIAS_OUT
        assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == valid_sha

        # EXIT_TRUNC_OR_WRITE_OUT (10): ftruncate on non-regular pipe /dev/fd/1 fails cleanly
        pipe_proc = subprocess.run(
            [str(binary), str(valid_in), "/dev/fd/1"],
            check=False,
            capture_output=True,
        )
        assert pipe_proc.returncode == EXIT_TRUNC_OR_WRITE_OUT

        # EXIT_NONFINITE_INPUT (11): NaN, +Inf, -Inf, w<=0, x<0, binary y>1, psu>=P
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            w_bad = np.linspace(1.0, 3.0, 24)
            w_bad[5] = bad_val
            p = d / "nonfin.bin"
            p.write_bytes(_make_synthetic_pack(w=w_bad))
            assert _run_rc(binary, p, d / "o.bin") == EXIT_NONFINITE_INPUT

            rank_bad = np.arange(24, dtype=np.float64)
            rank_bad[3] = bad_val
            p.write_bytes(_make_synthetic_pack(rank_var=rank_bad))
            assert _run_rc(binary, p, d / "o.bin") == EXIT_NONFINITE_INPUT

        w_neg = np.linspace(1.0, 3.0, 24)
        w_neg[0] = 0.0
        (d / "w0.bin").write_bytes(_make_synthetic_pack(w=w_neg))
        assert _run_rc(binary, d / "w0.bin", d / "o.bin") == EXIT_NONFINITE_INPUT

        x_neg = np.array([np.linspace(-1.0, 100.0, 24)])
        (d / "xneg.bin").write_bytes(_make_synthetic_pack(x_tail=x_neg))
        assert _run_rc(binary, d / "xneg.bin", d / "o.bin") == EXIT_NONFINITE_INPUT

        y_bad_bin = np.vstack([np.full(24, 1.5), np.linspace(1.0, 24.0, 24)])
        (d / "ybin.bin").write_bytes(_make_synthetic_pack(y=y_bad_bin))
        assert _run_rc(binary, d / "ybin.bin", d / "o.bin") == EXIT_NONFINITE_INPUT

        psu_oob = np.zeros(24, dtype=np.uint32)
        psu_oob[7] = 99
        (d / "psuoob.bin").write_bytes(_make_synthetic_pack(psu_id=psu_oob))
        assert _run_rc(binary, d / "psuoob.bin", d / "o.bin") == EXIT_NONFINITE_INPUT

        # EXIT_ZERO_MEAN (12): zero-mean outcome
        y_zero = np.vstack([np.zeros(24), np.linspace(1.0, 24.0, 24)])
        (d / "yzero.bin").write_bytes(_make_synthetic_pack(y=y_zero))
        assert _run_rc(binary, d / "yzero.bin", d / "o.bin") == EXIT_ZERO_MEAN

        # EXIT_DEGENERATE_BINARY (13): all-1 binary outcome (1 - mu == 0)
        y_ones = np.vstack([np.ones(24), np.linspace(1.0, 24.0, 24)])
        (d / "yones.bin").write_bytes(_make_synthetic_pack(y=y_ones))
        assert _run_rc(binary, d / "yones.bin", d / "o.bin") == EXIT_DEGENERATE_BINARY

        # EXIT_EQUAL_INCOME (14): all-equal socioeconomic rank
        (d / "eqinc.bin").write_bytes(_make_synthetic_pack(rank_var=np.full(24, 250.0)))
        assert _run_rc(binary, d / "eqinc.bin", d / "o.bin") == EXIT_EQUAL_INCOME

        # EXIT_SPARSE_STRATA (15): stratum with n_h == 1 PSU when B >= 2
        (d / "sstr.bin").write_bytes(
            _make_synthetic_pack(
                stratum_start=np.array([0, 1], dtype=np.uint32),
                stratum_npsu=np.array([1, 2], dtype=np.uint32),
                psu_id=np.array([i % 3 for i in range(24)], dtype=np.uint32),
                boot_reps=10,
            )
        )
        assert _run_rc(binary, d / "sstr.bin", d / "o.bin") == EXIT_SPARSE_STRATA

        # EXIT_SPARSE_BOOT (16): only PSU 0 has y0=1; with 50 draws PSU 0 is dropped -> mu_b=0
        y_sparse = np.vstack([np.zeros(24), np.linspace(10.0, 240.0, 24)])
        psu_sp = np.array([i % 4 for i in range(24)], dtype=np.uint32)
        y_sparse[0, psu_sp == 0] = 1.0
        (d / "sboot.bin").write_bytes(
            _make_synthetic_pack(
                y=y_sparse,
                psu_id=psu_sp,
                stratum_start=np.array([0, 2], dtype=np.uint32),
                stratum_npsu=np.array([2, 2], dtype=np.uint32),
                boot_reps=50,
            )
        )
        assert _run_rc(binary, d / "sboot.bin", d / "o.bin") == EXIT_SPARSE_BOOT

        # EXIT_SINGULAR_X (17): duplicate collinear covariate columns
        col = np.linspace(1.0, 24.0, 24)
        (d / "singx.bin").write_bytes(_make_synthetic_pack(z=np.vstack([col, col])))
        assert _run_rc(binary, d / "singx.bin", d / "o.bin") == EXIT_SINGULAR_X

        # EXIT_NONFINITE_OUTPUT (18): finite extreme inputs causing +Inf/NaN output
        y_huge = np.array([[1e308, 1e308, 1e308, 1e308]], dtype=np.float64)
        (d / "ovfout.bin").write_bytes(
            pack_conindex_input(
                w=np.ones(4, dtype=np.float64),
                rank_var=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                y=y_huge,
                x_tail=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64),
                z=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64),
                psu_id=np.array([0, 1, 0, 1], dtype=np.uint32),
                stratum_start=np.array([0], dtype=np.uint32),
                stratum_npsu=np.array([2], dtype=np.uint32),
                binary_mask=0,
                boot_reps=0,
                seed=1,
            )
        )
        assert _run_rc(binary, d / "ovfout.bin", d / "o.bin") == EXIT_NONFINITE_OUTPUT

        # CRITICAL regression: 32-bit PSU cursor overflow (0x80000001 + 0x80000001 == 2 mod 2^32)
        base_ovf = bytearray(
            pack_conindex_input(
                w=np.ones(4, dtype=np.float64),
                rank_var=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                y=np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float64),
                x_tail=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64),
                z=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64),
                psu_id=np.array([0, 1, 0, 1], dtype=np.uint32),
                stratum_start=np.array([0, 2], dtype=np.uint32),
                stratum_npsu=np.array([2, 2], dtype=np.uint32),
                binary_mask=1,
                boot_reps=4,
                seed=1,
            )
        )
        # Patch header P=2, s_start=[0, 0x80000001], s_npsu=[0x80000001, 0x80000001]
        struct.pack_into("<I", base_ovf, 28, 2)
        struct.pack_into("<IIII", base_ovf, len(base_ovf) - 16, 0, 0x80000001, 0x80000001, 0x80000001)
        (d / "psu_ovf.bin").write_bytes(bytes(base_ovf))
        assert _run_rc(binary, d / "psu_ovf.bin", d / "o.bin") == EXIT_SPARSE_STRATA

        # MAJOR regression: 17 actual MEPS fair/poor=1 respondents -> exact EXIT_DEGENERATE_BINARY (13)
        meps = read_input_pack(MEPS_PACK)
        idx17 = np.flatnonzero(meps.y[0] == 1.0)[:17]
        assert len(idx17) == 17
        (d / "meps17_all1.bin").write_bytes(
            pack_conindex_input(
                w=meps.w[idx17],
                rank_var=meps.rank_var[idx17],
                y=meps.y[:1, idx17],
                x_tail=np.maximum(meps.x_tail[:1, idx17], 1.0),
                z=meps.z[:2, idx17],
                psu_id=np.array([i % 2 for i in range(17)], dtype=np.uint32),
                stratum_start=np.array([0], dtype=np.uint32),
                stratum_npsu=np.array([2], dtype=np.uint32),
                binary_mask=1,
                boot_reps=0,
                seed=1,
            )
        )
        assert _run_rc(binary, d / "meps17_all1.bin", d / "o.bin") == EXIT_DEGENERATE_BINARY


# ------------------------------------------------------------------
# 5. Fail-Closed Manifest Inventory Verification
# ------------------------------------------------------------------
def test_manifest_verify_fails_closed_on_reduced_or_extra_manifest() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        raw_dir = root / "data" / "raw"
        proc_dir = root / "data" / "processed"
        raw_dir.mkdir(parents=True)
        proc_dir.mkdir(parents=True)

        one_file = raw_dir / "h256stu.txt"
        one_file.write_bytes(b"stub")
        mpath = root / "data" / "manifest.json"
        mpath.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "files": {
                        "data/raw/h256stu.txt": {
                            "bytes": one_file.stat().st_size,
                            "sha256": sha256_file(one_file),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        # Reduced 1-entry manifest MUST fail closed even when its 1 file matches!
        assert verify_manifest(manifest_path=mpath, repo_root=root) == 1

        # Extra unexpected file in manifest MUST also fail closed!
        for rel in (
            "data/raw/h256dat.zip",
            "data/processed/meps2024_conindex.bin",
            "data/processed/meps2024_summary.json",
            "data/raw/extra.txt",
        ):
            p = root / rel
            p.write_bytes(b"stub")
        files_map = {
            rel: {
                "bytes": (root / rel).stat().st_size,
                "sha256": sha256_file(root / rel),
            }
            for rel in (
                "data/raw/h256dat.zip",
                "data/raw/h256stu.txt",
                "data/processed/meps2024_conindex.bin",
                "data/processed/meps2024_summary.json",
                "data/raw/extra.txt",
            )
        }
        mpath.write_text(json.dumps({"schema_version": 1, "files": files_map}), encoding="utf-8")
        assert verify_manifest(manifest_path=mpath, repo_root=root) == 1
