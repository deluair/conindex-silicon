"""Raw Apple Silicon AArch64 + NEON (.2d) code generator for conindex-silicon.

Emits `dist/conindex_arm64` directly from Python with zero clang/as/ld/libc/libm imports:
- Direct XNU `svc #0x80` syscalls (open, fstat64, read, mmap, ftruncate, write, close, exit)
- Private input copy (no mutable mmap TOCTOU) & pre-touched workspace before compute timer
- Output opened WITHOUT O_TRUNC + fstat64 (st_dev, st_ino) alias guard BEFORE ftruncate + checked close()
- Strict Darwin ARM64 frame-pointer discipline (x29 reserved exclusively as FP; x18 forbidden)
- Strict IEEE-754 finiteness guard (0x7FF exponent mask) rejecting NaN and ±Inf on inputs & outputs
- Single stable bottom-up mergesort + fused NEON `.2d` tie-averaged midrank/wd & tail Gini/quantile kernels
- Exact Kakwani/O'Donnell C, Wagstaff W_C, Erreygers E_C, Expenditure Gini, Q_90/95/99, ES_90/95/99
- Exact Wagstaff-van Doorslaer-Watanabe (2003) WLS + Cholesky linear decomposition
- Exact B=2,000 Stratified-Cluster Rao-Wu-Yue PSU reweighted bootstrap (SplitMix64 + UMULH
  near-unbiased range reduction) without re-sorting, using fused multi-outcome register-resident
  4x-unrolled NEON `.2d` FMLA inner kernels with paired LDP/STP post-index addressing
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import (
    COND_CC,
    COND_CS,
    COND_EQ,
    COND_GE,
    COND_GT,
    COND_HI,
    COND_LE,
    COND_LT,
    COND_NE,
    XZR,
    Arm64Asm,
)
from silicon.macho import emit_macho_arm64

# XNU macOS ARM64 syscalls (verified on Apple Silicon Darwin)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0x0
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (explicitly NO O_TRUNC!)
PROT_RW = 0x3
MAP_PRIV_ANON = 0x1002
EINTR = 4

# struct stat64 offsets on macOS ARM64 (144 bytes)
STAT_OFF_DEV = 0     # uint32
STAT_OFF_MODE = 4    # uint16
STAT_OFF_INO = 8     # uint64
STAT_OFF_SIZE = 96   # int64
S_IFMT = 0xF000
S_IFREG = 0x8000

# Exit codes (must match baselines/c and silicon/oracle.py)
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

MAGIC_IN_U64 = struct.unpack("<Q", b"CONIDX01")[0]
MAGIC_OUT_U64 = struct.unpack("<Q", b"CONOUT01")[0]

# Context struct layout on stack, pointed to by x28 (768 bytes total, 16-byte aligned)
CTX_ARGC = 0
CTX_ARGV = 8
CTX_FD_IN = 16
CTX_IN_SIZE = 24
CTX_IN_BUF = 32
CTX_N = 40
CTX_M = 48
CTX_T = 56
CTX_K = 64
CTX_H = 72
CTX_P = 80
CTX_B = 88
CTX_BIN_MASK = 96
CTX_SEED = 104
CTX_CNTFRQ = 112
CTX_T_TOTAL_START = 120
CTX_T_COMP_START = 128
CTX_T_COMP_END = 136
CTX_IN_DEV = 144
CTX_IN_INO = 152
CTX_W_IN = 160
CTX_RANK_IN = 168
CTX_Y_IN = 176
CTX_X_IN = 184
CTX_Z_IN = 192
CTX_PSU_IN = 200
CTX_S_START = 208
CTX_S_NPSU = 216
CTX_WORK_BASE = 224
CTX_WORK_SIZE = 232
CTX_PERM = 240
CTX_PERM_TMP = 248
CTX_W_S = 256
CTX_RANK_S = 264
CTX_Y_S = 272
CTX_Z_S = 280
CTX_PSU_S = 288
CTX_INC_BOUNDS = 296
CTX_INC_NG = 304
CTX_D_BUF = 312
CTX_WB_BUF = 320
CTX_WD_BUF = 328
CTX_X_S = 336
CTX_WX_S = 344
CTX_PSUX_S = 352
CTX_X_BOUNDS = 360
CTX_X_NGROUPS = 368  # 4 * 8 = 32 bytes (368..399)
CTX_MULT = 400
CTX_BOOT_STORE = 408
CTX_BOOT_TMP = 416
CTX_OUT_BUF = 424
CTX_OUT_SIZE = 432
CTX_N_OUT_DOUBLES = 440
CTX_TOTAL_W = 448
CTX_VALID_DRAWS = 456
CTX_A_MAT = 464
CTX_B_VEC = 472
CTX_BETA = 480
CTX_SUM_WY = 488
CTX_SUM_WYD = 496
CTX_STAT_BUF = 512   # 144 bytes (512..655)
CTX_Q_IDX = 664      # 3 * 8 = 24 bytes (664..687)
CTX_SCRATCH_M = 704
CTX_SCRATCH_BASE = 712
CTX_SCRATCH_AUX = 720
CTX_FRAME_SIZE = 768


def _emit_helpers(a: Arm64Asm) -> None:
    """Emit all reusable low-level syscall, sort, NEON, Cholesky, and bootstrap helpers."""

    # ------------------------------------------------------------------
    # exit_with(x0=code): immediate process termination
    # ------------------------------------------------------------------
    a.label("fn_exit")
    a.movz(16, SYS_EXIT)
    a.svc(0x80)
    a.b("fn_exit")

    # ------------------------------------------------------------------
    # mmap_anon(x0=size) -> x0 (ptr or 0 on error)
    # ------------------------------------------------------------------
    a.label("fn_mmap_anon")
    a.mov_reg(1, 0)                  # len = size
    a.movz(0, 0)                     # addr = NULL
    a.movz(2, PROT_RW)               # prot = PROT_READ | PROT_WRITE
    a.movz(3, MAP_PRIV_ANON)         # flags = MAP_PRIVATE | MAP_ANON
    a.mov_imm64(4, -1)               # fd = -1
    a.movz(5, 0)                     # offset = 0
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond(COND_CS, "fn_mmap_fail")
    a.ret()
    a.label("fn_mmap_fail")
    a.movz(0, 0)
    a.ret()

    # ------------------------------------------------------------------
    # read_all(x0=fd, x1=buf, x2=nbytes) -> x0 (0 ok, 1 err)
    # ------------------------------------------------------------------
    a.label("fn_read_all")
    a.stp_pre_sp(29, 30, -48)
    a.mov_from_sp(29)
    a.stp_sp(19, 20, 16)
    a.str_x_sp(21, 32)
    a.mov_reg(19, 0)  # fd
    a.mov_reg(20, 1)  # ptr
    a.mov_reg(21, 2)  # rem
    a.label("read_loop")
    a.cbz(21, "read_ok")
    a.mov_reg(0, 19)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_READ)
    a.svc(0x80)
    a.b_cond(COND_CS, "read_err_chk")
    a.cbz(0, "read_fail")  # unexpected EOF
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("read_loop")
    a.label("read_err_chk")
    a.cmp_imm(0, EINTR)
    a.b_cond(COND_EQ, "read_loop")
    a.label("read_fail")
    a.movz(0, 1)
    a.ldr_x_sp(21, 32)
    a.ldp_sp(19, 20, 16)
    a.ldp_post_sp(29, 30, 48)
    a.ret()
    a.label("read_ok")
    a.movz(0, 0)
    a.ldr_x_sp(21, 32)
    a.ldp_sp(19, 20, 16)
    a.ldp_post_sp(29, 30, 48)
    a.ret()

    # ------------------------------------------------------------------
    # write_all(x0=fd, x1=buf, x2=nbytes) -> x0 (0 ok, 1 err)
    # ------------------------------------------------------------------
    a.label("fn_write_all")
    a.stp_pre_sp(29, 30, -48)
    a.mov_from_sp(29)
    a.stp_sp(19, 20, 16)
    a.str_x_sp(21, 32)
    a.mov_reg(19, 0)
    a.mov_reg(20, 1)
    a.mov_reg(21, 2)
    a.label("write_loop")
    a.cbz(21, "write_ok")
    a.mov_reg(0, 19)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_WRITE)
    a.svc(0x80)
    a.b_cond(COND_CS, "write_err_chk")
    a.cbz(0, "write_fail")
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("write_loop")
    a.label("write_err_chk")
    a.cmp_imm(0, EINTR)
    a.b_cond(COND_EQ, "write_loop")
    a.label("write_fail")
    a.movz(0, 1)
    a.ldr_x_sp(21, 32)
    a.ldp_sp(19, 20, 16)
    a.ldp_post_sp(29, 30, 48)
    a.ret()
    a.label("write_ok")
    a.movz(0, 0)
    a.ldr_x_sp(21, 32)
    a.ldp_sp(19, 20, 16)
    a.ldp_post_sp(29, 30, 48)
    a.ret()

    # ------------------------------------------------------------------
    # check_finite_array(x0=ptr, x1=count) -> x0 (0 all finite, 1 bad)
    # Rejects BOTH NaN and ±Inf using IEEE-754 exponent mask 0x7FF0000000000000
    # ------------------------------------------------------------------
    a.label("fn_check_finite")
    a.mov_imm64(2, 0x7FF0000000000000)
    a.movz(3, 0)  # i = 0
    a.label("fin_loop")
    a.cmp_reg(3, 1)
    a.b_cond(COND_CS, "fin_ok")
    a.ldr_x_reg(4, 0, 3)
    a.and_reg(4, 4, 2)
    a.cmp_reg(4, 2)
    a.b_cond(COND_EQ, "fin_bad")
    a.add_imm(3, 3, 1)
    a.b("fin_loop")
    a.label("fin_bad")
    a.movz(0, 1)
    a.ret()
    a.label("fin_ok")
    a.movz(0, 0)
    a.ret()

    # ------------------------------------------------------------------
    # binary_is_all_one(x0=w, x1=y, x2=n) -> x0 (1 if all weighted y == 1.0, 0 else)
    # Preserves d0..d15! Called on cold (1 - mu) <= 1e-12 endpoint path.
    # ------------------------------------------------------------------
    a.label("fn_binary_is_all_one")
    a.ldr_d_lit(16, "const_one")
    a.movz(3, 0)
    a.label("biao_loop")
    a.cmp_reg(3, 2)
    a.b_cond(COND_CS, "biao_yes")
    a.ldr_d_reg(17, 0, 3)
    a.fcmp_d_zero(17)
    a.b_cond(COND_LE, "biao_next")
    a.ldr_d_reg(18, 1, 3)
    a.fcmp_d(18, 16)
    a.b_cond(COND_LT, "biao_no")
    a.label("biao_next")
    a.add_imm(3, 3, 1)
    a.b("biao_loop")
    a.label("biao_no")
    a.movz(0, 0)
    a.ret()
    a.label("biao_yes")
    a.movz(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # stable_argsort_f64(x0=keys, x1=perm, x2=tmp, x3=n)
    # Bottom-up stable mergesort on keys[perm[i]], identical to numpy mergesort
    # ------------------------------------------------------------------
    a.label("fn_argsort")
    a.stp_pre_sp(29, 30, -32)
    a.mov_from_sp(29)
    a.str_x_sp(19, 16)
    a.movz(4, 0)
    a.label("as_init")
    a.cmp_reg(4, 3)
    a.b_cond(COND_CS, "as_init_done")
    a.str_w_reg(4, 1, 4)
    a.add_imm(4, 4, 1)
    a.b("as_init")
    a.label("as_init_done")

    a.movz(5, 1)  # width = 1
    a.label("as_width_loop")
    a.cmp_reg(5, 3)
    a.b_cond(COND_CS, "as_done")
    a.movz(6, 0)  # left = 0
    a.lsl_imm(19, 5, 1)  # step = 2 * width
    a.label("as_left_loop")
    a.cmp_reg(6, 3)
    a.b_cond(COND_CS, "as_copy_back")
    a.add_reg(7, 6, 5)   # mid = min(left + width, n)
    a.cmp_reg(7, 3)
    a.csel(7, 3, 7, COND_HI)
    a.add_reg(8, 6, 19)  # right = min(left + 2*width, n)
    a.cmp_reg(8, 3)
    a.csel(8, 3, 8, COND_HI)

    a.mov_reg(9, 6)   # i = left
    a.mov_reg(10, 7)  # j = mid
    a.mov_reg(11, 6)  # k = left
    a.label("as_merge_both")
    a.cmp_reg(9, 7)
    a.b_cond(COND_CS, "as_rem_j")
    a.cmp_reg(10, 8)
    a.b_cond(COND_CS, "as_rem_i")
    a.ldr_w_reg(12, 1, 9)   # pi = perm[i]
    a.ldr_w_reg(13, 1, 10)  # pj = perm[j]
    a.ldr_d_reg(0, 0, 12)   # keys[pi]
    a.ldr_d_reg(1, 0, 13)   # keys[pj]
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "as_take_j")  # if keys[pi] <= keys[pj] take i (stable!)
    a.str_w_reg(12, 2, 11)
    a.add_imm(9, 9, 1)
    a.add_imm(11, 11, 1)
    a.b("as_merge_both")
    a.label("as_take_j")
    a.str_w_reg(13, 2, 11)
    a.add_imm(10, 10, 1)
    a.add_imm(11, 11, 1)
    a.b("as_merge_both")

    a.label("as_rem_i")
    a.cmp_reg(9, 7)
    a.b_cond(COND_CS, "as_rem_j")
    a.ldr_w_reg(12, 1, 9)
    a.str_w_reg(12, 2, 11)
    a.add_imm(9, 9, 1)
    a.add_imm(11, 11, 1)
    a.b("as_rem_i")

    a.label("as_rem_j")
    a.cmp_reg(10, 8)
    a.b_cond(COND_CS, "as_next_left")
    a.ldr_w_reg(13, 1, 10)
    a.str_w_reg(13, 2, 11)
    a.add_imm(10, 10, 1)
    a.add_imm(11, 11, 1)
    a.b("as_rem_j")

    a.label("as_next_left")
    a.add_reg(6, 6, 19)
    a.b("as_left_loop")

    a.label("as_copy_back")
    a.movz(4, 0)
    a.label("as_cb_loop")
    a.cmp_reg(4, 3)
    a.b_cond(COND_CS, "as_next_width")
    a.ldr_w_reg(12, 2, 4)
    a.str_w_reg(12, 1, 4)
    a.add_imm(4, 4, 1)
    a.b("as_cb_loop")

    a.label("as_next_width")
    a.lsl_imm(5, 5, 1)
    a.b("as_width_loop")

    a.label("as_done")
    a.ldr_x_sp(19, 16)
    a.ldp_post_sp(29, 30, 32)
    a.ret()

    # ------------------------------------------------------------------
    # mergesort_f64(x0=vals, x1=tmp, x2=n)
    # ------------------------------------------------------------------
    a.label("fn_mergesort_f64")
    a.movz(5, 1)  # width = 1
    a.label("ms_width_loop")
    a.cmp_reg(5, 2)
    a.b_cond(COND_CS, "ms_done")
    a.movz(6, 0)
    a.lsl_imm(14, 5, 1)
    a.label("ms_left_loop")
    a.cmp_reg(6, 2)
    a.b_cond(COND_CS, "ms_copy_back")
    a.add_reg(7, 6, 5)
    a.cmp_reg(7, 2)
    a.csel(7, 2, 7, COND_HI)
    a.add_reg(8, 6, 14)
    a.cmp_reg(8, 2)
    a.csel(8, 2, 8, COND_HI)
    a.mov_reg(9, 6)
    a.mov_reg(10, 7)
    a.mov_reg(11, 6)
    a.label("ms_both")
    a.cmp_reg(9, 7)
    a.b_cond(COND_CS, "ms_rem_j")
    a.cmp_reg(10, 8)
    a.b_cond(COND_CS, "ms_rem_i")
    a.ldr_d_reg(0, 0, 9)
    a.ldr_d_reg(1, 0, 10)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "ms_take_j")
    a.str_d_reg(0, 1, 11)
    a.add_imm(9, 9, 1)
    a.add_imm(11, 11, 1)
    a.b("ms_both")
    a.label("ms_take_j")
    a.str_d_reg(1, 1, 11)
    a.add_imm(10, 10, 1)
    a.add_imm(11, 11, 1)
    a.b("ms_both")
    a.label("ms_rem_i")
    a.cmp_reg(9, 7)
    a.b_cond(COND_CS, "ms_rem_j")
    a.ldr_d_reg(0, 0, 9)
    a.str_d_reg(0, 1, 11)
    a.add_imm(9, 9, 1)
    a.add_imm(11, 11, 1)
    a.b("ms_rem_i")
    a.label("ms_rem_j")
    a.cmp_reg(10, 8)
    a.b_cond(COND_CS, "ms_next_left")
    a.ldr_d_reg(1, 0, 10)
    a.str_d_reg(1, 1, 11)
    a.add_imm(10, 10, 1)
    a.add_imm(11, 11, 1)
    a.b("ms_rem_j")
    a.label("ms_next_left")
    a.add_reg(6, 6, 14)
    a.b("ms_left_loop")
    a.label("ms_copy_back")
    a.movz(4, 0)
    a.label("ms_cb_loop")
    a.cmp_reg(4, 2)
    a.b_cond(COND_CS, "ms_next_width")
    a.ldr_x_reg(12, 1, 4)
    a.str_x_reg(12, 0, 4)
    a.add_imm(4, 4, 1)
    a.b("ms_cb_loop")
    a.label("ms_next_width")
    a.lsl_imm(5, 5, 1)
    a.b("ms_width_loop")
    a.label("ms_done")
    a.ret()

    # ------------------------------------------------------------------
    # build_tie_groups(x0=sorted_vals, x1=n, x2=bounds) -> x0 (n_groups)
    # ------------------------------------------------------------------
    a.label("fn_build_tie_groups")
    a.movz(3, 0)  # g = 0
    a.str_w(3, 2, 0)  # bounds[0] = 0
    a.ldr_d(0, 0, 0)  # prev = sorted_vals[0]
    a.movz(4, 1)      # i = 1
    a.label("btg_loop")
    a.cmp_reg(4, 1)
    a.b_cond(COND_CS, "btg_done")
    a.ldr_d_reg(1, 0, 4)
    a.fcmp_d(1, 0)
    a.b_cond(COND_EQ, "btg_same")
    a.add_imm(3, 3, 1)
    a.str_w_reg(4, 2, 3)
    a.fmov_d_d(0, 1)
    a.label("btg_same")
    a.add_imm(4, 4, 1)
    a.b("btg_loop")
    a.label("btg_done")
    a.add_imm(3, 3, 1)
    a.str_w_reg(1, 2, 3)
    a.mov_reg(0, 3)
    a.ret()

    # ------------------------------------------------------------------
    # neon_sum_f64(x0=ptr, x1=n) -> d0
    # 4x unrolled NEON .2d summation with LDP post-index
    # ------------------------------------------------------------------
    a.label("fn_neon_sum")
    a.eor_16b(0, 0, 0)
    a.eor_16b(1, 1, 1)
    a.mov_reg(2, 0)  # cur ptr
    a.mov_reg(3, 1)  # rem
    a.label("nsum_vec4")
    a.cmp_imm(3, 4)
    a.b_cond(COND_CC, "nsum_reduce")
    a.ldp_q_post(2, 3, 2, 32)
    a.fadd_2d(0, 0, 2)
    a.fadd_2d(1, 1, 3)
    a.sub_imm(3, 3, 4)
    a.b("nsum_vec4")
    a.label("nsum_reduce")
    a.fadd_2d(0, 0, 1)
    a.faddp_d(0, 0)
    a.label("nsum_tail")
    a.cbz(3, "nsum_ret")
    a.ldr_d_post(2, 2, 8)
    a.fadd_d(0, 0, 2)
    a.sub_imm(3, 3, 1)
    a.b("nsum_tail")
    a.label("nsum_ret")
    a.ret()

    # ------------------------------------------------------------------
    # gather_reweight(x0=w_src, x1=psu_src, x2=mult, x3=wb_dst, x4=n) -> d0 (total_w)
    # 4x-unrolled LDP/STP post-index gather-multiply + 4 independent accumulators
    # ------------------------------------------------------------------
    a.label("fn_gather_reweight")
    a.fmov_d_x(4, XZR)
    a.fmov_d_x(5, XZR)
    a.fmov_d_x(6, XZR)
    a.fmov_d_x(7, XZR)
    a.label("grw_loop4")
    a.cmp_imm(4, 4)
    a.b_cond(COND_CC, "grw_reduce")
    a.ldp_w_post(7, 8, 1, 8)
    a.ldp_w_post(9, 10, 1, 8)
    a.ldp_d_post(0, 1, 0, 16)
    a.ldp_d_post(2, 3, 0, 16)
    a.ldr_d_reg(16, 2, 7)
    a.ldr_d_reg(17, 2, 8)
    a.ldr_d_reg(18, 2, 9)
    a.ldr_d_reg(19, 2, 10)
    a.fmul_d(0, 0, 16)
    a.fmul_d(1, 1, 17)
    a.fmul_d(2, 2, 18)
    a.fmul_d(3, 3, 19)
    a.stp_d_post(0, 1, 3, 16)
    a.stp_d_post(2, 3, 3, 16)
    a.fadd_d(4, 4, 0)
    a.fadd_d(5, 5, 1)
    a.fadd_d(6, 6, 2)
    a.fadd_d(7, 7, 3)
    a.sub_imm(4, 4, 4)
    a.b("grw_loop4")
    a.label("grw_reduce")
    a.fadd_d(4, 4, 5)
    a.fadd_d(6, 6, 7)
    a.fadd_d(0, 4, 6)
    a.label("grw_tail")
    a.cbz(4, "grw_ret")
    a.ldr_w_post(7, 1, 4)
    a.ldr_d_post(1, 0, 8)
    a.ldr_d_reg(16, 2, 7)
    a.fmul_d(1, 1, 16)
    a.str_d_post(1, 3, 8)
    a.fadd_d(0, 0, 1)
    a.sub_imm(4, 4, 1)
    a.b("grw_tail")
    a.label("grw_ret")
    a.ret()

    # ------------------------------------------------------------------
    # centered_midrank_wd(x0=w, x1=bounds, x2=n_groups, x3=wd_out, d0=total_w)
    # Fuses tie-averaged centered midrank AND wd[i] = w[i] * d[i] into ONE pass!
    # Preserves d8..d15.
    # ------------------------------------------------------------------
    a.label("fn_centered_midrank_wd")
    a.ldr_d_lit(6, "const_one")
    a.fdiv_d(6, 6, 0)             # d6 = inv_w = 1.0 / total_w
    a.ldr_d_lit(7, "const_half")  # d7 = 0.5
    a.fmov_d_x(5, XZR)            # d5 = w_below = 0.0
    a.movz(4, 0)                  # g = 0
    a.ldr_w(5, 1, 0)              # a = bounds[0]
    a.label("cmr_group_loop")
    a.cmp_reg(4, 2)
    a.b_cond(COND_CS, "cmr_done")
    a.add_imm(4, 4, 1)
    a.ldr_w_reg(6, 1, 4)          # b = bounds[g+1]
    a.sub_reg(7, 6, 5)            # len = b - a
    a.cmp_imm(7, 1)
    a.b_cond(COND_NE, "cmr_tie_group")
    # Singleton fast path: wt already in d1, compute wd = wt * d_val directly!
    a.ldr_d_reg(1, 0, 5)          # wt = w[a]
    a.fmadd_d(2, 7, 1, 5)         # w_below + 0.5 * wt
    a.fmul_d(2, 2, 6)
    a.fsub_d(2, 2, 7)             # d_val
    a.fmul_d(2, 2, 1)             # wd = wt * d_val
    a.str_d_reg(2, 3, 5)
    a.fadd_d(5, 5, 1)             # w_below += wt
    a.mov_reg(5, 6)               # a = b
    a.b("cmr_group_loop")

    # Tie group path (len >= 2): 4x NEON .2d sum + 4x NEON .2d fmul & STP store
    a.label("cmr_tie_group")
    a.eor_16b(16, 16, 16)
    a.eor_16b(17, 17, 17)
    a.add_reg(8, 0, 5, lsl=3)     # ptr_w = w + a
    a.mov_reg(9, 7)               # rem = len
    a.label("cmr_tsum_vec4")
    a.cmp_imm(9, 4)
    a.b_cond(COND_CC, "cmr_tsum_vec2")
    a.ldp_q_post(18, 19, 8, 32)
    a.fadd_2d(16, 16, 18)
    a.fadd_2d(17, 17, 19)
    a.sub_imm(9, 9, 4)
    a.b("cmr_tsum_vec4")
    a.label("cmr_tsum_vec2")
    a.fadd_2d(16, 16, 17)
    a.cmp_imm(9, 2)
    a.b_cond(COND_CC, "cmr_tsum_red")
    a.ldr_q(18, 8, 0)
    a.add_imm(8, 8, 16)
    a.fadd_2d(16, 16, 18)
    a.sub_imm(9, 9, 2)
    a.label("cmr_tsum_red")
    a.faddp_d(1, 16)              # d1 = w_tie
    a.cbz(9, "cmr_tval")
    a.ldr_d(2, 8, 0)
    a.fadd_d(1, 1, 2)
    a.label("cmr_tval")
    a.fmadd_d(2, 7, 1, 5)         # w_below + 0.5 * w_tie
    a.fmul_d(2, 2, 6)
    a.fsub_d(2, 2, 7)             # d2 = d_val
    a.dup_2d_elem0(18, 2)         # v18.2d = {d_val, d_val}
    a.add_reg(8, 0, 5, lsl=3)     # ptr_w = w + a
    a.add_reg(10, 3, 5, lsl=3)    # ptr_wd = wd_out + a
    a.mov_reg(9, 7)               # rem = len
    a.label("cmr_tstore_vec4")
    a.cmp_imm(9, 4)
    a.b_cond(COND_CC, "cmr_tstore_vec2")
    a.ldp_q_post(19, 20, 8, 32)
    a.fmul_2d(19, 19, 18)
    a.fmul_2d(20, 20, 18)
    a.stp_q_post(19, 20, 10, 32)
    a.sub_imm(9, 9, 4)
    a.b("cmr_tstore_vec4")
    a.label("cmr_tstore_vec2")
    a.cmp_imm(9, 2)
    a.b_cond(COND_CC, "cmr_tstore_tail")
    a.ldr_q(19, 8, 0)
    a.add_imm(8, 8, 16)
    a.fmul_2d(19, 19, 18)
    a.str_q(19, 10, 0)
    a.add_imm(10, 10, 16)
    a.sub_imm(9, 9, 2)
    a.label("cmr_tstore_tail")
    a.cbz(9, "cmr_tadv")
    a.ldr_d(19, 8, 0)
    a.fmul_d(19, 19, 2)
    a.str_d(19, 10, 0)
    a.label("cmr_tadv")
    a.fadd_d(5, 5, 1)
    a.mov_reg(5, 6)
    a.b("cmr_group_loop")
    a.label("cmr_done")
    a.ret()

    # ------------------------------------------------------------------
    # tail_gini_and_q(x0=w, x1=xs, x2=bounds, x3=n_groups, x4=n, d0=total_w)
    #   -> (d0=sum_wx, d1=sum_wxd) + stores q_idx[0..2] into CTX_Q_IDX!
    # Single-pass O(N) tie-group Gini + Q90/Q95/Q99 with zero d/wd writes!
    # Preserves d8..d15.
    # ------------------------------------------------------------------
    a.label("fn_tail_gini_and_q")
    a.sub_imm(5, 4, 1)            # fallback q_idx = N - 1
    a.str_x(5, 28, CTX_Q_IDX)
    a.str_x(5, 28, CTX_Q_IDX + 8)
    a.str_x(5, 28, CTX_Q_IDX + 16)

    a.ldr_d_lit(6, "const_one")
    a.fdiv_d(6, 6, 0)             # d6 = inv_w = 1.0 / total_w
    a.ldr_d_lit(7, "const_half")  # d7 = 0.5
    a.ldr_d_lit(22, "const_090")
    a.ldr_d_lit(23, "const_095")
    a.ldr_d_lit(24, "const_099")
    a.fmul_d(22, 22, 0)           # d22 = 0.90 * total_w
    a.fmul_d(23, 23, 0)           # d23 = 0.95 * total_w
    a.fmul_d(24, 24, 0)           # d24 = 0.99 * total_w

    a.fmov_d_x(5, XZR)            # d5 = w_below = 0.0
    a.fmov_d_x(20, XZR)           # d20 = sum_wx = 0.0
    a.fmov_d_x(21, XZR)           # d21 = sum_wxd = 0.0

    a.movz(4, 0)                  # g = 0
    a.ldr_w(5, 2, 0)              # a = bounds[0]
    a.movz(10, 0)                 # found = 0
    a.label("tgq_loop")
    a.cmp_reg(4, 3)
    a.b_cond(COND_CS, "tgq_done")
    a.add_imm(4, 4, 1)
    a.ldr_w_reg(6, 2, 4)          # b = bounds[g+1]
    a.sub_reg(7, 6, 5)            # len = b - a
    a.cmp_imm(7, 1)
    a.b_cond(COND_NE, "tgq_tie")
    a.ldr_d_reg(1, 0, 5)          # d1 = w_tie = w[a]
    a.b("tgq_accum")

    a.label("tgq_tie")
    a.eor_16b(16, 16, 16)
    a.eor_16b(17, 17, 17)
    a.add_reg(8, 0, 5, lsl=3)
    a.mov_reg(9, 7)
    a.label("tgq_tsum4")
    a.cmp_imm(9, 4)
    a.b_cond(COND_CC, "tgq_tsum2")
    a.ldp_q_post(18, 19, 8, 32)
    a.fadd_2d(16, 16, 18)
    a.fadd_2d(17, 17, 19)
    a.sub_imm(9, 9, 4)
    a.b("tgq_tsum4")
    a.label("tgq_tsum2")
    a.fadd_2d(16, 16, 17)
    a.cmp_imm(9, 2)
    a.b_cond(COND_CC, "tgq_tsum_red")
    a.ldr_q(18, 8, 0)
    a.add_imm(8, 8, 16)
    a.fadd_2d(16, 16, 18)
    a.sub_imm(9, 9, 2)
    a.label("tgq_tsum_red")
    a.faddp_d(1, 16)
    a.cbz(9, "tgq_accum")
    a.ldr_d(2, 8, 0)
    a.fadd_d(1, 1, 2)

    a.label("tgq_accum")
    a.ldr_d_reg(3, 1, 5)          # d3 = xv = xs[a]
    a.fmadd_d(2, 7, 1, 5)         # w_below + 0.5 * w_tie
    a.fmul_d(2, 2, 6)
    a.fsub_d(2, 2, 7)             # d2 = d_val
    a.fmul_d(4, 1, 3)             # d4 = wx_tie = w_tie * xv
    a.fadd_d(20, 20, 4)           # sum_wx += wx_tie
    a.fmadd_d(21, 4, 2, 21)       # sum_wxd += wx_tie * d_val
    a.fadd_d(5, 5, 1)             # w_below += w_tie

    # Quantile threshold check (fast path: 90% of groups hit fcmp < t0 and jump out)
    a.cmp_imm(10, 3)
    a.b_cond(COND_CS, "tgq_adv")
    a.cbnz(10, "tgq_chk1")
    a.fcmp_d(5, 22)
    a.b_cond(COND_LT, "tgq_adv")
    a.str_x(5, 28, CTX_Q_IDX)
    a.movz(10, 1)
    a.label("tgq_chk1")
    a.cmp_imm(10, 1)
    a.b_cond(COND_NE, "tgq_chk2")
    a.fcmp_d(5, 23)
    a.b_cond(COND_LT, "tgq_adv")
    a.str_x(5, 28, CTX_Q_IDX + 8)
    a.movz(10, 2)
    a.label("tgq_chk2")
    a.fcmp_d(5, 24)
    a.b_cond(COND_LT, "tgq_adv")
    a.str_x(5, 28, CTX_Q_IDX + 16)
    a.movz(10, 3)
    a.label("tgq_adv")
    a.mov_reg(5, 6)
    a.b("tgq_loop")
    a.label("tgq_done")
    a.fmov_d_d(0, 20)
    a.fmov_d_d(1, 21)
    a.ret()

    # ------------------------------------------------------------------
    # neon_precompute_wd(x0=w, x1=d, x2=wd, x3=n)
    # 4x-unrolled NEON .2d multiply with LDP/STP post-index (used by WDW normal eqs)
    # ------------------------------------------------------------------
    a.label("fn_neon_wd")
    a.mov_reg(4, 3)  # rem = n
    a.label("nwd_vec4")
    a.cmp_imm(4, 4)
    a.b_cond(COND_CC, "nwd_tail")
    a.ldp_q_post(0, 1, 0, 32)
    a.ldp_q_post(2, 3, 1, 32)
    a.fmul_2d(0, 0, 2)
    a.fmul_2d(1, 1, 3)
    a.stp_q_post(0, 1, 2, 32)
    a.sub_imm(4, 4, 4)
    a.b("nwd_vec4")
    a.label("nwd_tail")
    a.cbz(4, "nwd_done")
    a.ldr_d_post(0, 0, 8)
    a.ldr_d_post(1, 1, 8)
    a.fmul_d(0, 0, 1)
    a.str_d_post(0, 2, 8)
    a.sub_imm(4, 4, 1)
    a.b("nwd_tail")
    a.label("nwd_done")
    a.ret()

    # ------------------------------------------------------------------
    # neon_conc_dot_pair(x0=w, x1=wd, x2=y, x3=n) -> (d0=sum_wy, d1=sum_wyd)
    # 4x-unrolled NEON .2d fused inner kernel with LDP post-index
    # ------------------------------------------------------------------
    a.label("fn_neon_conc_dot")
    a.eor_16b(4, 4, 4)
    a.eor_16b(5, 5, 5)
    a.eor_16b(6, 6, 6)
    a.eor_16b(7, 7, 7)
    a.mov_reg(4, 3)  # rem = n
    a.label("ncd_vec4")
    a.cmp_imm(4, 4)
    a.b_cond(COND_CC, "ncd_reduce")
    a.ldp_q_post(0, 1, 0, 32)
    a.ldp_q_post(2, 3, 1, 32)
    a.ldp_q_post(16, 17, 2, 32)
    a.fmla_2d(4, 0, 16)
    a.fmla_2d(5, 1, 17)
    a.fmla_2d(6, 2, 16)
    a.fmla_2d(7, 3, 17)
    a.sub_imm(4, 4, 4)
    a.b("ncd_vec4")
    a.label("ncd_reduce")
    a.fadd_2d(4, 4, 5)
    a.fadd_2d(6, 6, 7)
    a.faddp_d(0, 4)  # d0 = sum_wy
    a.faddp_d(1, 6)  # d1 = sum_wyd
    a.label("ncd_tail")
    a.cbz(4, "ncd_done")
    a.ldr_d_post(2, 0, 8)
    a.ldr_d_post(3, 1, 8)
    a.ldr_d_post(16, 2, 8)
    a.fmadd_d(0, 2, 16, 0)
    a.fmadd_d(1, 3, 16, 1)
    a.sub_imm(4, 4, 1)
    a.b("ncd_tail")
    a.label("ncd_done")
    a.ret()

    # ------------------------------------------------------------------
    # neon_conc_dot_3(x0=w, x1=wd, x2=y0, x3=y1, x4=y2, x5=n, x6=out_wy, x7=out_wyd)
    # 3-outcome register-blocked 4x-unrolled NEON .2d kernel:
    # 12 independent FP64 NEON accumulators (v16..v27), 5 LDP post-index + 12 FMLA.2D per 4 elems!
    # Preserves d8..d15 completely!
    # ------------------------------------------------------------------
    a.label("fn_neon_conc_dot_3")
    for vr in range(16, 28):
        a.eor_16b(vr, vr, vr)
    a.label("ncd3_vec4")
    a.cmp_imm(5, 4)
    a.b_cond(COND_CC, "ncd3_reduce")
    a.ldp_q_post(0, 1, 0, 32)      # w
    a.ldp_q_post(2, 3, 1, 32)      # wd
    a.ldp_q_post(4, 5, 2, 32)      # y0
    a.fmla_2d(16, 0, 4)
    a.fmla_2d(17, 1, 5)
    a.fmla_2d(18, 2, 4)
    a.fmla_2d(19, 3, 5)
    a.ldp_q_post(6, 7, 3, 32)      # y1
    a.fmla_2d(20, 0, 6)
    a.fmla_2d(21, 1, 7)
    a.fmla_2d(22, 2, 6)
    a.fmla_2d(23, 3, 7)
    a.ldp_q_post(28, 29, 4, 32)    # y2
    a.fmla_2d(24, 0, 28)
    a.fmla_2d(25, 1, 29)
    a.fmla_2d(26, 2, 28)
    a.fmla_2d(27, 3, 29)
    a.sub_imm(5, 5, 4)
    a.b("ncd3_vec4")

    a.label("ncd3_reduce")
    a.fadd_2d(16, 16, 17)
    a.fadd_2d(18, 18, 19)
    a.fadd_2d(20, 20, 21)
    a.fadd_2d(22, 22, 23)
    a.fadd_2d(24, 24, 25)
    a.fadd_2d(26, 26, 27)
    a.faddp_d(16, 16)  # wy0
    a.faddp_d(18, 18)  # wyd0
    a.faddp_d(20, 20)  # wy1
    a.faddp_d(22, 22)  # wyd1
    a.faddp_d(24, 24)  # wy2
    a.faddp_d(26, 26)  # wyd2

    a.label("ncd3_tail")
    a.cbz(5, "ncd3_store")
    a.ldr_d_post(0, 0, 8)
    a.ldr_d_post(1, 1, 8)
    a.ldr_d_post(2, 2, 8)
    a.fmadd_d(16, 0, 2, 16)
    a.fmadd_d(18, 1, 2, 18)
    a.ldr_d_post(3, 3, 8)
    a.fmadd_d(20, 0, 3, 20)
    a.fmadd_d(22, 1, 3, 22)
    a.ldr_d_post(4, 4, 8)
    a.fmadd_d(24, 0, 4, 24)
    a.fmadd_d(26, 1, 4, 26)
    a.sub_imm(5, 5, 1)
    a.b("ncd3_tail")

    a.label("ncd3_store")
    a.str_d(16, 6, 0)
    a.str_d(20, 6, 8)
    a.str_d(24, 6, 16)
    a.str_d(18, 7, 0)
    a.str_d(22, 7, 8)
    a.str_d(26, 7, 16)
    a.ret()

    # ------------------------------------------------------------------
    # neon_tail_es(x0=w_start, x1=x_start, x2=count, d0=qv) -> d0 (exc)
    # 4x-unrolled NEON .2d Rockafellar-Uryasev excess sum with LDP post-index
    # ------------------------------------------------------------------
    a.label("fn_neon_tail_es")
    a.dup_2d_elem0(3, 0)   # v3.2d = {qv, qv}
    a.eor_16b(4, 4, 4)     # v4.2d = {0.0, 0.0}
    a.eor_16b(5, 5, 5)     # acc0
    a.eor_16b(6, 6, 6)     # acc1
    a.mov_reg(3, 2)        # rem = count
    a.label("ntes_vec4")
    a.cmp_imm(3, 4)
    a.b_cond(COND_CC, "ntes_reduce")
    a.ldp_q_post(16, 17, 1, 32)
    a.ldp_q_post(18, 19, 0, 32)
    a.fsub_2d(16, 16, 3)
    a.fsub_2d(17, 17, 3)
    a.fmax_2d(16, 16, 4)
    a.fmax_2d(17, 17, 4)
    a.fmla_2d(5, 18, 16)
    a.fmla_2d(6, 19, 17)
    a.sub_imm(3, 3, 4)
    a.b("ntes_vec4")
    a.label("ntes_reduce")
    a.fadd_2d(5, 5, 6)
    a.faddp_d(1, 5)        # d1 = acc, d0 still holds qv!
    a.label("ntes_tail")
    a.cbz(3, "ntes_done")
    a.ldr_d_post(16, 1, 8)
    a.ldr_d_post(18, 0, 8)
    a.fsub_d(16, 16, 0)
    a.fmax_d(16, 16, 4)    # d4 == 0.0
    a.fmadd_d(1, 18, 16, 1)
    a.sub_imm(3, 3, 1)
    a.b("ntes_tail")
    a.label("ntes_done")
    a.fmov_d_d(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # cholesky_solve(x0=a, x1=rhs, x2=sol, x3=p) -> x0 (0 ok, 1 singular)
    # ------------------------------------------------------------------
    a.label("fn_cholesky")
    a.ldr_d_lit(7, "const_piv_eps")  # 1e-15
    a.ldr_d_lit(6, "const_rel_eps")  # 1e-12
    a.mov_imm64(15, 0x7FF0000000000000)
    a.movz(4, 0)  # i = 0
    a.label("cho_i")
    a.cmp_reg(4, 3)
    a.b_cond(COND_CS, "cho_fwd")
    a.movz(5, 0)  # j = 0
    a.label("cho_j")
    a.cmp_reg(5, 4)
    a.b_cond(COND_HI, "cho_next_i")
    a.mul(6, 4, 3)
    a.add_reg(6, 6, 5)
    a.ldr_d_reg(0, 0, 6)
    a.fmov_d_d(3, 0)  # d3 = diag_orig
    a.movz(7, 0)  # c = 0
    a.mul(8, 4, 3)  # i*p
    a.mul(9, 5, 3)  # j*p
    a.label("cho_c")
    a.cmp_reg(7, 5)
    a.b_cond(COND_CS, "cho_c_done")
    a.add_reg(10, 8, 7)
    a.add_reg(11, 9, 7)
    a.ldr_d_reg(1, 0, 10)
    a.ldr_d_reg(2, 0, 11)
    a.fmsub_d(0, 1, 2, 0)  # s = s - a[i,c]*a[j,c]
    a.add_imm(7, 7, 1)
    a.b("cho_c")
    a.label("cho_c_done")
    a.cmp_reg(4, 5)
    a.b_cond(COND_NE, "cho_offdiag")
    a.fmov_x_d(12, 0)
    a.and_reg(12, 12, 15)
    a.cmp_reg(12, 15)
    a.b_cond(COND_EQ, "cho_fail")
    a.fmul_d(3, 3, 6)  # diag_orig * 1e-12
    a.fmax_d(3, 3, 7)  # max(diag_orig * 1e-12, 1e-15)
    a.fcmp_d(0, 3)
    a.b_cond(COND_LE, "cho_fail")
    a.fsqrt_d(0, 0)
    a.str_d_reg(0, 0, 6)
    a.b("cho_next_j")
    a.label("cho_offdiag")
    a.add_reg(11, 9, 5)
    a.ldr_d_reg(1, 0, 11)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 0, 6)
    a.label("cho_next_j")
    a.add_imm(5, 5, 1)
    a.b("cho_j")
    a.label("cho_next_i")
    a.add_imm(4, 4, 1)
    a.b("cho_i")

    a.label("cho_fwd")
    a.movz(4, 0)
    a.label("chof_i")
    a.cmp_reg(4, 3)
    a.b_cond(COND_CS, "cho_bwd")
    a.ldr_d_reg(0, 1, 4)
    a.mul(8, 4, 3)
    a.movz(7, 0)
    a.label("chof_c")
    a.cmp_reg(7, 4)
    a.b_cond(COND_CS, "chof_div")
    a.add_reg(10, 8, 7)
    a.ldr_d_reg(1, 0, 10)
    a.ldr_d_reg(2, 2, 7)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(7, 7, 1)
    a.b("chof_c")
    a.label("chof_div")
    a.add_reg(10, 8, 4)
    a.ldr_d_reg(1, 0, 10)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 2, 4)
    a.add_imm(4, 4, 1)
    a.b("chof_i")

    a.label("cho_bwd")
    a.mov_reg(4, 3)
    a.label("chob_i")
    a.cbz(4, "cho_ok")
    a.sub_imm(4, 4, 1)
    a.ldr_d_reg(0, 2, 4)
    a.add_imm(7, 4, 1)
    a.label("chob_c")
    a.cmp_reg(7, 3)
    a.b_cond(COND_CS, "chob_div")
    a.mul(10, 7, 3)
    a.add_reg(10, 10, 4)
    a.ldr_d_reg(1, 0, 10)
    a.ldr_d_reg(2, 2, 7)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(7, 7, 1)
    a.b("chob_c")
    a.label("chob_div")
    a.mul(10, 4, 3)
    a.add_reg(10, 10, 4)
    a.ldr_d_reg(1, 0, 10)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 2, 4)
    a.b("chob_i")

    a.label("cho_ok")
    a.movz(0, 0)
    a.ret()
    a.label("cho_fail")
    a.movz(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # boot_se_ci(x0=samples, x1=tmp, x2=B) -> (d0=se, d1=lo, d2=hi)
    # NEON .2d mean + variance + mergesort + linear 2.5%/97.5% percentiles
    # ------------------------------------------------------------------
    a.label("fn_boot_se_ci")
    a.stp_pre_sp(29, 30, -64)
    a.mov_from_sp(29)
    a.stp_sp(19, 20, 16)
    a.str_x_sp(21, 32)
    a.mov_reg(19, 0)  # samples
    a.mov_reg(20, 1)  # tmp
    a.mov_reg(21, 2)  # B

    a.mov_reg(0, 19)
    a.mov_reg(1, 21)
    a.bl("fn_neon_sum")
    a.ucvtf_d_x(1, 21)
    a.fdiv_d(2, 0, 1)        # d2 = mean

    a.dup_2d_elem0(3, 2)
    a.eor_16b(4, 4, 4)
    a.eor_16b(5, 5, 5)
    a.mov_reg(3, 19)
    a.mov_reg(4, 21)
    a.label("bsci_vec4")
    a.cmp_imm(4, 4)
    a.b_cond(COND_CC, "bsci_red")
    a.ldp_q_post(16, 17, 3, 32)
    a.fsub_2d(16, 16, 3)
    a.fsub_2d(17, 17, 3)
    a.fmla_2d(4, 16, 16)
    a.fmla_2d(5, 17, 17)
    a.sub_imm(4, 4, 4)
    a.b("bsci_vec4")
    a.label("bsci_red")
    a.fadd_2d(4, 4, 5)
    a.faddp_d(0, 4)
    a.label("bsci_tail")
    a.cbz(4, "bsci_se")
    a.ldr_d_post(16, 3, 8)
    a.fsub_d(16, 16, 2)
    a.fmadd_d(0, 16, 16, 0)
    a.sub_imm(4, 4, 1)
    a.b("bsci_tail")
    a.label("bsci_se")
    a.sub_imm(5, 21, 1)
    a.ucvtf_d_x(1, 5)
    a.fdiv_d(0, 0, 1)
    a.fsqrt_d(0, 0)
    a.str_d_sp(0, 48)        # save se on stack

    a.mov_reg(0, 19)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.bl("fn_mergesort_f64")

    a.sub_imm(5, 21, 1)
    a.ucvtf_d_x(3, 5)

    # lo (0.025)
    a.ldr_d_lit(4, "const_0025")
    a.fmul_d(4, 4, 3)
    a.fcvtzs_x_d(6, 4)
    a.add_imm(7, 6, 1)
    a.cmp_reg(7, 21)
    a.csel(7, 5, 7, COND_CS)
    a.ucvtf_d_x(5, 6)
    a.fsub_d(4, 4, 5)
    a.ldr_d_reg(1, 19, 6)
    a.ldr_d_reg(6, 19, 7)
    a.fsub_d(6, 6, 1)
    a.fmadd_d(1, 4, 6, 1)

    # hi (0.975)
    a.ldr_d_lit(4, "const_0975")
    a.fmul_d(4, 4, 3)
    a.fcvtzs_x_d(6, 4)
    a.add_imm(7, 6, 1)
    a.cmp_reg(7, 21)
    a.csel(7, 5, 7, COND_CS)
    a.ucvtf_d_x(5, 6)
    a.fsub_d(4, 4, 5)
    a.ldr_d_reg(2, 19, 6)
    a.ldr_d_reg(6, 19, 7)
    a.fsub_d(6, 6, 2)
    a.fmadd_d(2, 4, 6, 2)

    a.ldr_d_sp(0, 48)
    a.ldr_x_sp(21, 32)
    a.ldp_sp(19, 20, 16)
    a.ldp_post_sp(29, 30, 64)
    a.ret()


def emit_conindex_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit the standalone signed ARM64+NEON Mach-O binary."""
    a = Arm64Asm()

    # Constants in __TEXT,__const
    a.add_f64_const("const_half", 0.5)
    a.add_f64_const("const_one", 1.0)
    a.add_f64_const("const_two", 2.0)
    a.add_f64_const("const_eight", 8.0)
    a.add_f64_const("const_090", 0.90)
    a.add_f64_const("const_095", 0.95)
    a.add_f64_const("const_099", 0.99)
    a.add_f64_const("const_010", 0.10)
    a.add_f64_const("const_005", 0.05)
    a.add_f64_const("const_001", 0.01)
    a.add_f64_const("const_0025", 0.025)
    a.add_f64_const("const_0975", 0.975)
    a.add_f64_const("const_piv_eps", 1e-15)
    a.add_f64_const("const_rel_eps", 1e-12)
    a.add_u64_const("const_sm_inc", 0x9E3779B97F4A7C15)
    a.add_u64_const("const_sm_m1", 0xBF58476D1CE4E5B9)
    a.add_u64_const("const_sm_m2", 0x94D049BB133111EB)

    # ==================================================================
    # ENTRY POINT: _main(x0=argc, x1=argv)
    # Establishes standard Apple Darwin frame pointer in x29 and never reuses x29!
    # ==================================================================
    a.label("_main")
    a.stp_pre_sp(29, 30, -16)
    a.mov_from_sp(29)  # x29 = Darwin frame pointer (never clobbered!)
    a.sub_sp_imm(CTX_FRAME_SIZE)
    a.mov_from_sp(28)  # x28 = ctx base pointer

    a.cmp_imm(0, 3)
    a.b_cond(COND_EQ, "argc_ok")
    a.movz(0, EXIT_USAGE)
    a.b("fn_exit")
    a.label("argc_ok")
    a.str_x(0, 28, CTX_ARGC)
    a.str_x(1, 28, CTX_ARGV)

    # Record live CNTFRQ_EL0 and t_total_start
    a.mrs_cntfrq(2)
    a.str_x(2, 28, CTX_CNTFRQ)
    a.isb()
    a.mrs_cntvct(2)
    a.str_x(2, 28, CTX_T_TOTAL_START)

    # Open input file read-only: open(argv[1], O_RDONLY, 0)
    a.ldr_x(0, 1, 8)  # argv[1]
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CC, "open_in_ok")
    a.movz(0, EXIT_OPEN_IN)
    a.b("fn_exit")
    a.label("open_in_ok")
    a.str_x(0, 28, CTX_FD_IN)

    # fstat64(fd_in, &ctx.stat_buf)
    a.add_imm(1, 28, CTX_STAT_BUF)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_stat_in")

    # Verify S_ISREG and st_size >= 64
    a.ldr_h_sp(2, CTX_STAT_BUF + STAT_OFF_MODE)
    a.mov_imm64(3, S_IFMT)
    a.and_reg(2, 2, 3)
    a.mov_imm64(3, S_IFREG)
    a.cmp_reg(2, 3)
    a.b_cond(COND_NE, "err_stat_in")

    a.ldr_x_sp(2, CTX_STAT_BUF + STAT_OFF_SIZE)
    a.cmp_imm(2, 64)
    a.b_cond(COND_LT, "err_stat_in")
    a.str_x(2, 28, CTX_IN_SIZE)

    # Save (st_dev, st_ino) for output aliasing check
    a.ldr_w_sp(3, CTX_STAT_BUF + STAT_OFF_DEV)
    a.str_x(3, 28, CTX_IN_DEV)
    a.ldr_x_sp(3, CTX_STAT_BUF + STAT_OFF_INO)
    a.str_x(3, 28, CTX_IN_INO)
    a.b("alloc_in_buf")

    a.label("err_stat_in")
    a.movz(0, EXIT_STAT_IN)
    a.b("fn_exit")

    # Allocate private input buffer via anonymous mmap and read entire file (zero mmap TOCTOU!)
    a.label("alloc_in_buf")
    a.ldr_x(0, 28, CTX_IN_SIZE)
    a.bl("fn_mmap_anon")
    a.cbnz(0, "in_alloc_ok")
    a.movz(0, EXIT_ALLOC)
    a.b("fn_exit")
    a.label("in_alloc_ok")
    a.str_x(0, 28, CTX_IN_BUF)

    a.mov_reg(1, 0)
    a.ldr_x(0, 28, CTX_FD_IN)
    a.ldr_x(2, 28, CTX_IN_SIZE)
    a.bl("fn_read_all")
    a.cbz(0, "parse_hdr")
    a.movz(0, EXIT_READ_IN)
    a.b("fn_exit")

    # Parse and validate 64-byte CONIDX01 header
    a.label("parse_hdr")
    a.ldr_x(19, 28, CTX_IN_BUF)
    a.ldr_x(0, 19, 0)
    a.mov_imm64(1, MAGIC_IN_U64)
    a.cmp_reg(0, 1)
    a.b_cond(COND_NE, "err_magic")
    a.ldr_x(0, 19, 48)
    a.cbnz(0, "err_magic")
    a.ldr_x(0, 19, 56)
    a.cbnz(0, "err_magic")

    a.ldr_w(20, 19, 8)   # N
    a.ldr_w(21, 19, 12)  # M
    a.ldr_w(22, 19, 16)  # T
    a.ldr_w(23, 19, 20)  # K
    a.ldr_w(24, 19, 24)  # H
    a.ldr_w(25, 19, 28)  # P
    a.ldr_w(26, 19, 32)  # B
    a.ldr_w(27, 19, 36)  # binary_mask
    a.ldr_x(0, 19, 40)   # seed

    a.str_x(20, 28, CTX_N)
    a.str_x(21, 28, CTX_M)
    a.str_x(22, 28, CTX_T)
    a.str_x(23, 28, CTX_K)
    a.str_x(24, 28, CTX_H)
    a.str_x(25, 28, CTX_P)
    a.str_x(26, 28, CTX_B)
    a.str_x(27, 28, CTX_BIN_MASK)
    a.str_x(0, 28, CTX_SEED)

    a.cmp_imm(20, 2)
    a.b_cond(COND_CC, "err_magic")
    a.cbz(21, "err_magic")
    a.cmp_imm(21, MAX_M)
    a.b_cond(COND_HI, "err_magic")
    a.cbz(22, "err_magic")
    a.cmp_imm(22, MAX_T)
    a.b_cond(COND_HI, "err_magic")
    a.cbz(23, "err_magic")
    a.cmp_imm(23, MAX_K)
    a.b_cond(COND_HI, "err_magic")
    a.cbz(24, "err_magic")
    a.cbz(25, "err_magic")
    a.cmp_imm(26, 1)
    a.b_cond(COND_EQ, "err_magic")

    # Compute exact expected file size: 64 + 8*(2+M+T+K)*N + 4*N + 8*H
    a.movz(1, 2)
    a.add_reg(1, 1, 21)
    a.add_reg(1, 1, 22)
    a.add_reg(1, 1, 23)
    a.mul(2, 1, 20)      # n_in_doubles
    a.lsl_imm(3, 2, 3)   # 8 * n_in_doubles
    a.add_imm(3, 3, 64)
    a.add_reg(3, 3, 20, lsl=2)  # + 4*N
    a.add_reg(3, 3, 24, lsl=3)  # + 8*H
    a.ldr_x(4, 28, CTX_IN_SIZE)
    a.cmp_reg(3, 4)
    a.b_cond(COND_EQ, "hdr_valid")
    a.label("err_magic")
    a.movz(0, EXIT_MAGIC_OR_DIMS)
    a.b("fn_exit")

    # Set up input slice pointers
    a.label("hdr_valid")
    a.add_imm(3, 19, 64)         # w_in
    a.str_x(3, 28, CTX_W_IN)
    a.add_reg(4, 3, 20, lsl=3)   # rank_in
    a.str_x(4, 28, CTX_RANK_IN)
    a.add_reg(5, 4, 20, lsl=3)   # y_in
    a.str_x(5, 28, CTX_Y_IN)
    a.mul(6, 21, 20)             # M*N
    a.add_reg(6, 5, 6, lsl=3)    # x_in
    a.str_x(6, 28, CTX_X_IN)
    a.mul(7, 22, 20)             # T*N
    a.add_reg(7, 6, 7, lsl=3)    # z_in
    a.str_x(7, 28, CTX_Z_IN)
    a.mul(8, 23, 20)             # K*N
    a.add_reg(8, 7, 8, lsl=3)    # psu_in
    a.str_x(8, 28, CTX_PSU_IN)
    a.add_reg(9, 8, 20, lsl=2)   # s_start
    a.str_x(9, 28, CTX_S_START)
    a.add_reg(10, 9, 24, lsl=2)  # s_npsu
    a.str_x(10, 28, CTX_S_NPSU)

    # Validate finiteness on ALL input doubles (x2 still holds n_in_doubles!)
    a.mov_reg(0, 3)
    a.mov_reg(1, 2)
    a.bl("fn_check_finite")
    a.cbz(0, "chk_w_psu")
    a.label("err_nonfinite_in")
    a.movz(0, EXIT_NONFINITE_INPUT)
    a.b("fn_exit")

    # Validate w[i] > 0 and psu_id[i] < P
    a.label("chk_w_psu")
    a.ldr_x(3, 28, CTX_W_IN)
    a.ldr_x(4, 28, CTX_PSU_IN)
    a.movz(5, 0)
    a.label("cwp_loop")
    a.cmp_reg(5, 20)
    a.b_cond(COND_CS, "chk_bin_y")
    a.ldr_d_reg(0, 3, 5)
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "err_nonfinite_in")
    a.ldr_w_reg(6, 4, 5)
    a.cmp_reg(6, 25)
    a.b_cond(COND_CS, "err_nonfinite_in")
    a.add_imm(5, 5, 1)
    a.b("cwp_loop")

    # Validate binary y in [0, 1]
    a.label("chk_bin_y")
    a.ldr_d_lit(1, "const_one")
    a.ldr_x(3, 28, CTX_Y_IN)
    a.movz(4, 0)
    a.label("cby_m")
    a.cmp_reg(4, 21)
    a.b_cond(COND_CS, "chk_x_nonneg")
    a.movz(5, 1)
    a.mov_reg(6, 27)
    a.cbz(4, "cby_shift_done")
    a.mov_reg(7, 4)
    a.label("cby_sh")
    a.lsr_imm(6, 6, 1)
    a.sub_imm(7, 7, 1)
    a.cbnz(7, "cby_sh")
    a.label("cby_shift_done")
    a.tst_reg(6, 5)
    a.b_cond(COND_EQ, "cby_next_m")
    a.mul(7, 4, 20)
    a.add_reg(8, 3, 7, lsl=3)
    a.movz(9, 0)
    a.label("cby_i")
    a.cmp_reg(9, 20)
    a.b_cond(COND_CS, "cby_next_m")
    a.ldr_d_reg(0, 8, 9)
    a.fcmp_d_zero(0)
    a.b_cond(COND_LT, "err_nonfinite_in")
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "err_nonfinite_in")
    a.add_imm(9, 9, 1)
    a.b("cby_i")
    a.label("cby_next_m")
    a.add_imm(4, 4, 1)
    a.b("cby_m")

    # Validate x_tail >= 0
    a.label("chk_x_nonneg")
    a.ldr_x(3, 28, CTX_X_IN)
    a.mul(4, 22, 20)
    a.movz(5, 0)
    a.label("cxn_loop")
    a.cmp_reg(5, 4)
    a.b_cond(COND_CS, "chk_strata")
    a.ldr_d_reg(0, 3, 5)
    a.fcmp_d_zero(0)
    a.b_cond(COND_LT, "err_nonfinite_in")
    a.add_imm(5, 5, 1)
    a.b("cxn_loop")

    # Validate strata: 64-bit cursor with strict pre-addition overflow guard (nh <= P - cursor)
    a.label("chk_strata")
    a.ldr_x(3, 28, CTX_S_START)
    a.ldr_x(4, 28, CTX_S_NPSU)
    a.movz(5, 0)  # uint64_t cursor = 0
    a.movz(6, 0)  # h = 0
    a.label("cstr_loop")
    a.cmp_reg(6, 24)
    a.b_cond(COND_CS, "cstr_end")
    a.ldr_w_reg(7, 3, 6)  # s_start[h]
    a.cmp_reg(7, 5)
    a.b_cond(COND_NE, "err_sparse_strata")
    a.ldr_w_reg(8, 4, 6)  # nh = s_npsu[h]
    a.cbz(8, "err_sparse_strata")
    a.cmp_imm(26, 2)
    a.b_cond(COND_CC, "cstr_ok_nh")
    a.cmp_imm(8, 2)
    a.b_cond(COND_CC, "err_sparse_strata")
    a.label("cstr_ok_nh")
    a.sub_reg(9, 25, 5)   # P - cursor (safe: cursor <= P maintained as invariant)
    a.cmp_reg(8, 9)
    a.b_cond(COND_HI, "err_sparse_strata")
    a.add_reg(5, 5, 8)
    a.add_imm(6, 6, 1)
    a.b("cstr_loop")
    a.label("cstr_end")
    a.cmp_reg(5, 25)
    a.b_cond(COND_EQ, "alloc_work")
    a.label("err_sparse_strata")
    a.movz(0, EXIT_SPARSE_STRATA)
    a.b("fn_exit")

    # ==================================================================
    # Allocate ONE contiguous 16-byte-aligned anonymous mmap workspace slab
    # ==================================================================
    a.label("alloc_work")
    a.movz(1, 13)
    a.mul(2, 21, 1)
    a.movz(1, 29)
    a.madd(2, 22, 1, 2)
    a.movz(1, 5)
    a.madd(2, 23, 1, 2)
    a.add_imm(2, 2, 4)          # n_out_doubles
    a.str_x(2, 28, CTX_N_OUT_DOUBLES)
    a.lsl_imm(3, 2, 3)
    a.add_imm(3, 3, 64)         # out_size
    a.str_x(3, 28, CTX_OUT_SIZE)

    a.movz(10, 0)

    def _add_slab_u32(reg_count: int) -> None:
        a.lsl_imm(11, reg_count, 2)
        a.add_imm(11, 11, 15)
        a.mov_imm64(12, ~15)
        a.and_reg(11, 11, 12)
        a.add_reg(10, 10, 11)

    def _add_slab_f64(reg_count: int) -> None:
        a.lsl_imm(11, reg_count, 3)
        a.add_imm(11, 11, 15)
        a.mov_imm64(12, ~15)
        a.and_reg(11, 11, 12)
        a.add_reg(10, 10, 11)

    _add_slab_u32(20)  # perm
    _add_slab_u32(20)  # perm_tmp
    _add_slab_f64(20)  # w_s
    _add_slab_f64(20)  # rank_s
    a.mul(13, 21, 20)
    _add_slab_f64(13)  # y_s (M*N)
    a.mul(13, 23, 20)
    _add_slab_f64(13)  # z_s (K*N)
    _add_slab_u32(20)  # psu_s
    a.add_imm(13, 20, 1)
    _add_slab_u32(13)  # inc_bounds (N+1)
    _add_slab_f64(20)  # wb_buf
    _add_slab_f64(20)  # wd_buf
    a.mul(13, 22, 20)
    _add_slab_f64(13)  # x_s (T*N)
    _add_slab_f64(13)  # wx_s (T*N)
    _add_slab_u32(13)  # psux_s (T*N)
    a.add_imm(13, 20, 1)
    a.mul(13, 13, 22)
    _add_slab_u32(13)  # x_bounds (T*(N+1))
    _add_slab_f64(25)  # mult (P)
    a.movz(14, 3)
    a.mul(13, 21, 14)
    a.movz(14, 7)
    a.madd(13, 22, 14, 13)
    a.mul(13, 13, 26)
    _add_slab_f64(13)  # boot_store
    _add_slab_f64(26)  # boot_tmp
    a.ldr_x(13, 28, CTX_OUT_SIZE)
    a.add_imm(13, 13, 15)
    a.mov_imm64(12, ~15)
    a.and_reg(13, 13, 12)
    a.add_reg(10, 10, 13)
    a.add_imm(10, 10, 1, shift12=True)  # +4096 bytes for Cholesky + small scratch

    a.str_x(10, 28, CTX_WORK_SIZE)
    a.mov_reg(0, 10)
    a.bl("fn_mmap_anon")
    a.cbnz(0, "work_alloc_ok")
    a.movz(0, EXIT_ALLOC)
    a.b("fn_exit")
    a.label("work_alloc_ok")
    a.str_x(0, 28, CTX_WORK_BASE)

    # Pre-touch workspace pages identically across all 3 binaries before compute timer
    a.ldr_x(1, 28, CTX_WORK_SIZE)
    a.movz(2, 0)
    a.movz(3, 0)
    a.label("pretouch_loop")
    a.cmp_reg(2, 1)
    a.b_cond(COND_CS, "pretouch_done")
    a.add_reg(4, 0, 2)
    a.str_b(3, 4, 0)
    a.add_imm(2, 2, 1, shift12=True)  # +4096
    a.b("pretouch_loop")
    a.label("pretouch_done")

    # Carve pointers sequentially from x10 = work_base
    a.ldr_x(10, 28, CTX_WORK_BASE)
    a.mov_imm64(12, ~15)

    def _carve_u32(ctx_off: int, reg_count: int) -> None:
        a.str_x(10, 28, ctx_off)
        a.lsl_imm(11, reg_count, 2)
        a.add_imm(11, 11, 15)
        a.and_reg(11, 11, 12)
        a.add_reg(10, 10, 11)

    def _carve_f64(ctx_off: int, reg_count: int) -> None:
        a.str_x(10, 28, ctx_off)
        a.lsl_imm(11, reg_count, 3)
        a.add_imm(11, 11, 15)
        a.and_reg(11, 11, 12)
        a.add_reg(10, 10, 11)

    _carve_u32(CTX_PERM, 20)
    _carve_u32(CTX_PERM_TMP, 20)
    _carve_f64(CTX_W_S, 20)
    _carve_f64(CTX_RANK_S, 20)
    a.mul(13, 21, 20)
    _carve_f64(CTX_Y_S, 13)
    a.mul(13, 23, 20)
    _carve_f64(CTX_Z_S, 13)
    _carve_u32(CTX_PSU_S, 20)
    a.add_imm(13, 20, 1)
    _carve_u32(CTX_INC_BOUNDS, 13)
    _carve_f64(CTX_WB_BUF, 20)
    _carve_f64(CTX_WD_BUF, 20)
    a.mul(13, 22, 20)
    _carve_f64(CTX_X_S, 13)
    _carve_f64(CTX_WX_S, 13)
    _carve_u32(CTX_PSUX_S, 13)
    a.add_imm(13, 20, 1)
    a.mul(13, 13, 22)
    _carve_u32(CTX_X_BOUNDS, 13)
    _carve_f64(CTX_MULT, 25)
    a.movz(14, 3)
    a.mul(13, 21, 14)
    a.movz(14, 7)
    a.madd(13, 22, 14, 13)
    a.mul(13, 13, 26)
    _carve_f64(CTX_BOOT_STORE, 13)
    _carve_f64(CTX_BOOT_TMP, 26)
    a.str_x(10, 28, CTX_OUT_BUF)
    a.ldr_x(13, 28, CTX_OUT_SIZE)
    a.add_imm(13, 13, 15)
    a.and_reg(13, 13, 12)
    a.add_reg(10, 10, 13)
    a.str_x(10, 28, CTX_A_MAT)
    a.add_imm(10, 10, 2400)
    a.str_x(10, 28, CTX_B_VEC)
    a.add_imm(10, 10, 144)
    a.str_x(10, 28, CTX_BETA)
    a.add_imm(10, 10, 144)
    a.str_x(10, 28, CTX_SUM_WY)
    a.add_imm(10, 10, 64)
    a.str_x(10, 28, CTX_SUM_WYD)

    # ==================================================================
    # COMPUTE KERNEL START (TIMED WITH CNTVCT_EL0!)
    # ==================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 28, CTX_T_COMP_START)

    # 1. Single stable sort by rank_in
    a.ldr_x(0, 28, CTX_RANK_IN)
    a.ldr_x(1, 28, CTX_PERM)
    a.ldr_x(2, 28, CTX_PERM_TMP)
    a.mov_reg(3, 20)
    a.bl("fn_argsort")

    # Permute w, rank, psu into w_s, rank_s, psu_s
    a.ldr_x(1, 28, CTX_PERM)
    a.ldr_x(2, 28, CTX_W_IN)
    a.ldr_x(3, 28, CTX_RANK_IN)
    a.ldr_x(4, 28, CTX_PSU_IN)
    a.ldr_x(5, 28, CTX_W_S)
    a.ldr_x(6, 28, CTX_RANK_S)
    a.ldr_x(7, 28, CTX_PSU_S)
    a.movz(8, 0)
    a.label("perm_base")
    a.cmp_reg(8, 20)
    a.b_cond(COND_CS, "chk_eq_inc")
    a.ldr_w_reg(9, 1, 8)
    a.ldr_x_reg(10, 2, 9)
    a.str_x_reg(10, 5, 8)
    a.ldr_x_reg(10, 3, 9)
    a.str_x_reg(10, 6, 8)
    a.ldr_w_reg(10, 4, 9)
    a.str_w_reg(10, 7, 8)
    a.add_imm(8, 8, 1)
    a.b("perm_base")

    a.label("chk_eq_inc")
    a.ldr_d(0, 6, 0)
    a.sub_imm(9, 20, 1)
    a.ldr_d_reg(1, 6, 9)
    a.fcmp_d(0, 1)
    a.b_cond(COND_NE, "perm_yz")
    a.movz(0, EXIT_EQUAL_INCOME)
    a.b("fn_exit")

    a.label("perm_yz")
    a.ldr_x(2, 28, CTX_Y_IN)
    a.ldr_x(3, 28, CTX_Y_S)
    a.movz(4, 0)
    a.label("py_m")
    a.cmp_reg(4, 21)
    a.b_cond(COND_CS, "perm_z")
    a.mul(5, 4, 20)
    a.add_reg(6, 2, 5, lsl=3)
    a.add_reg(7, 3, 5, lsl=3)
    a.movz(8, 0)
    a.label("py_i")
    a.cmp_reg(8, 20)
    a.b_cond(COND_CS, "py_next_m")
    a.ldr_w_reg(9, 1, 8)
    a.ldr_x_reg(10, 6, 9)
    a.str_x_reg(10, 7, 8)
    a.add_imm(8, 8, 1)
    a.b("py_i")
    a.label("py_next_m")
    a.add_imm(4, 4, 1)
    a.b("py_m")

    a.label("perm_z")
    a.ldr_x(2, 28, CTX_Z_IN)
    a.ldr_x(3, 28, CTX_Z_S)
    a.movz(4, 0)
    a.label("pz_k")
    a.cmp_reg(4, 23)
    a.b_cond(COND_CS, "do_inc_midrank")
    a.mul(5, 4, 20)
    a.add_reg(6, 2, 5, lsl=3)
    a.add_reg(7, 3, 5, lsl=3)
    a.movz(8, 0)
    a.label("pz_i")
    a.cmp_reg(8, 20)
    a.b_cond(COND_CS, "pz_next_k")
    a.ldr_w_reg(9, 1, 8)
    a.ldr_x_reg(10, 6, 9)
    a.str_x_reg(10, 7, 8)
    a.add_imm(8, 8, 1)
    a.b("pz_i")
    a.label("pz_next_k")
    a.add_imm(4, 4, 1)
    a.b("pz_k")

    # Build income tie groups + total_w + fused centered midrank*w -> wd_buf
    a.label("do_inc_midrank")
    a.ldr_x(0, 28, CTX_RANK_S)
    a.mov_reg(1, 20)
    a.ldr_x(2, 28, CTX_INC_BOUNDS)
    a.bl("fn_build_tie_groups")
    a.str_x(0, 28, CTX_INC_NG)

    a.ldr_x(0, 28, CTX_W_S)
    a.mov_reg(1, 20)
    a.bl("fn_neon_sum")
    a.str_d(0, 28, CTX_TOTAL_W)
    a.ldr_x(1, 28, CTX_OUT_BUF)
    a.str_d(0, 1, 64)

    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_INC_BOUNDS)
    a.ldr_x(2, 28, CTX_INC_NG)
    a.ldr_x(3, 28, CTX_WD_BUF)
    a.bl("fn_centered_midrank_wd")

    # 2. Point estimates for M outcomes
    a.movz(19, 0)  # m = 0
    a.label("pt_m_loop")
    a.cmp_reg(19, 21)
    a.b_cond(COND_CS, "pt_tails")
    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.ldr_x(2, 28, CTX_Y_S)
    a.mul(4, 19, 20)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")  # d0=sum_wy, d1=sum_wyd

    a.ldr_x(4, 28, CTX_SUM_WY)
    a.str_d_reg(0, 4, 19)

    a.ldr_d(2, 28, CTX_TOTAL_W)
    a.fdiv_d(3, 0, 2)  # mu = sum_wy / W
    a.fcmp_d_zero(3)
    a.b_cond(COND_NE, "pt_mu_nz")
    a.movz(0, EXIT_ZERO_MEAN)
    a.b("fn_exit")

    a.label("pt_mu_nz")
    a.ldr_d_lit(4, "const_two")
    a.fmul_d(4, 4, 1)
    a.fdiv_d(4, 4, 0)  # d4 = C

    a.mov_reg(5, 27)
    a.cbz(19, "pt_sh_done")
    a.mov_reg(6, 19)
    a.label("pt_sh")
    a.lsr_imm(5, 5, 1)
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "pt_sh")
    a.label("pt_sh_done")
    a.movz(6, 1)
    a.tst_reg(5, 6)
    a.b_cond(COND_EQ, "pt_nonbin")

    # Binary endpoint guard (immune to summation-order ULP rounding!)
    a.fcmp_d_zero(3)
    a.b_cond(COND_LE, "err_degen_bin")
    a.ldr_d_lit(5, "const_one")
    a.fcmp_d(3, 5)
    a.b_cond(COND_GE, "err_degen_bin")
    a.fsub_d(5, 5, 3)  # d5 = 1 - mu
    a.ldr_d_lit(16, "const_rel_eps")
    a.fcmp_d(5, 16)
    a.b_cond(COND_GT, "pt_bin_ok")
    a.ldr_x(0, 28, CTX_W_S)
    a.mul(4, 19, 20)
    a.ldr_x(1, 28, CTX_Y_S)
    a.add_reg(1, 1, 4, lsl=3)
    a.mov_reg(2, 20)
    a.bl("fn_binary_is_all_one")
    a.cbnz(0, "err_degen_bin")
    a.label("pt_bin_ok")
    a.fdiv_d(5, 4, 5)  # d5 = W_C = C / (1 - mu)
    a.ldr_d_lit(6, "const_eight")
    a.fmul_d(6, 6, 1)
    a.fdiv_d(6, 6, 2)  # d6 = E_C = 8 * sum_wyd / W
    a.b("pt_store_m")

    a.label("err_degen_bin")
    a.movz(0, EXIT_DEGENERATE_BINARY)
    a.b("fn_exit")

    a.label("pt_nonbin")
    a.fmov_d_x(5, XZR)
    a.fmov_d_x(6, XZR)

    a.label("pt_store_m")
    a.ldr_x(7, 28, CTX_OUT_BUF)
    a.add_imm(7, 7, 72)
    a.movz(8, 104)
    a.madd(7, 19, 8, 7)
    a.str_d(3, 7, 0)
    a.str_d(4, 7, 8)
    a.str_d(5, 7, 16)
    a.str_d(6, 7, 24)

    a.add_imm(19, 19, 1)
    a.b("pt_m_loop")

    # ==================================================================
    # 3. Pre-sort each expenditure tail variable once + fused Gini & Q90/95/99 + ES90/95/99
    # (Preserves wd_buf for WDW decomposition!)
    # ==================================================================
    a.label("pt_tails")
    a.movz(19, 0)  # t = 0
    a.label("pt_t_loop")
    a.cmp_reg(19, 22)
    a.b_cond(COND_CS, "do_decomp")

    a.ldr_x(0, 28, CTX_X_IN)
    a.mul(4, 19, 20)
    a.add_reg(0, 0, 4, lsl=3)
    a.ldr_x(1, 28, CTX_PERM)
    a.ldr_x(2, 28, CTX_PERM_TMP)
    a.mov_reg(3, 20)
    a.bl("fn_argsort")

    a.mul(4, 19, 20)
    a.ldr_x(1, 28, CTX_PERM)
    a.ldr_x(2, 28, CTX_X_IN)
    a.add_reg(2, 2, 4, lsl=3)
    a.ldr_x(3, 28, CTX_W_IN)
    a.ldr_x(5, 28, CTX_PSU_IN)
    a.ldr_x(6, 28, CTX_X_S)
    a.add_reg(6, 6, 4, lsl=3)
    a.ldr_x(7, 28, CTX_WX_S)
    a.add_reg(7, 7, 4, lsl=3)
    a.ldr_x(8, 28, CTX_PSUX_S)
    a.add_reg(8, 8, 4, lsl=2)
    a.movz(9, 0)
    a.label("ptx_perm")
    a.cmp_reg(9, 20)
    a.b_cond(COND_CS, "ptx_groups")
    a.ldr_w_reg(10, 1, 9)
    a.ldr_x_reg(11, 2, 10)
    a.str_x_reg(11, 6, 9)
    a.ldr_x_reg(11, 3, 10)
    a.str_x_reg(11, 7, 9)
    a.ldr_w_reg(11, 5, 10)
    a.str_w_reg(11, 8, 9)
    a.add_imm(9, 9, 1)
    a.b("ptx_perm")

    a.label("ptx_groups")
    a.add_imm(4, 20, 1)
    a.mul(4, 4, 19)
    a.ldr_x(2, 28, CTX_X_BOUNDS)
    a.add_reg(2, 2, 4, lsl=2)
    a.mov_reg(0, 6)  # xs
    a.mov_reg(1, 20)
    a.bl("fn_build_tie_groups")
    a.add_imm(5, 28, CTX_X_NGROUPS)
    a.str_x_reg(0, 5, 19)

    # Single-pass fused Gini + Q90/95/99!
    a.mov_reg(3, 0)        # n_groups
    a.mul(4, 19, 20)
    a.ldr_x(0, 28, CTX_WX_S)
    a.add_reg(0, 0, 4, lsl=3)
    a.ldr_x(1, 28, CTX_X_S)
    a.add_reg(1, 1, 4, lsl=3)
    a.add_imm(5, 20, 1)
    a.mul(5, 5, 19)
    a.ldr_x(2, 28, CTX_X_BOUNDS)
    a.add_reg(2, 2, 5, lsl=2)
    a.mov_reg(4, 20)
    a.ldr_d(0, 28, CTX_TOTAL_W)
    a.bl("fn_tail_gini_and_q")  # d0=sum_wx, d1=sum_wxd + CTX_Q_IDX[0..2]

    a.ldr_d(2, 28, CTX_TOTAL_W)
    a.fdiv_d(3, 0, 2)  # mu_x
    a.fcmp_d_zero(3)
    a.b_cond(COND_GT, "ptx_mu_ok")
    a.movz(0, EXIT_ZERO_MEAN)
    a.b("fn_exit")
    a.label("ptx_mu_ok")
    a.ldr_d_lit(4, "const_two")
    a.fmul_d(4, 4, 1)
    a.fdiv_d(4, 4, 0)  # Gini

    a.ldr_x(7, 28, CTX_OUT_BUF)
    a.add_imm(7, 7, 72)
    a.movz(8, 104)
    a.madd(7, 21, 8, 7)
    a.movz(8, 232)
    a.madd(7, 19, 8, 7)
    a.str_d(3, 7, 0)
    a.str_d(4, 7, 8)

    for ai, one_minus_lbl in enumerate(("const_010", "const_005", "const_001")):
        a.ldr_x(5, 28, CTX_Q_IDX + 8 * ai)
        a.mul(4, 19, 20)
        a.ldr_x(6, 28, CTX_X_S)
        a.add_reg(6, 6, 4, lsl=3)
        a.ldr_d_reg(0, 6, 5)
        a.str_d(0, 7, (5 + 4 * ai) * 8)
        a.ldr_x(8, 28, CTX_WX_S)
        a.add_reg(8, 8, 4, lsl=3)
        a.add_reg(0, 8, 5, lsl=3)
        a.add_reg(1, 6, 5, lsl=3)
        a.sub_reg(2, 20, 5)
        a.bl("fn_neon_tail_es")
        a.ldr_d(1, 28, CTX_TOTAL_W)
        a.ldr_d_lit(2, one_minus_lbl)
        a.fmul_d(1, 1, 2)
        a.fdiv_d(0, 0, 1)
        a.ldr_d(3, 7, (5 + 4 * ai) * 8)
        a.fadd_d(0, 3, 0)
        a.str_d(0, 7, (17 + 4 * ai) * 8)

    a.add_imm(19, 19, 1)
    a.b("pt_t_loop")

    # ==================================================================
    # 4. Wagstaff-van Doorslaer-Watanabe (2003) Linear Decomposition of y[0]
    # (wd_buf still holds w_s * d_inc intact from do_inc_midrank!)
    # ==================================================================
    a.label("do_decomp")
    a.add_imm(19, 23, 1)         # pdim = K + 1
    a.ldr_x(5, 28, CTX_A_MAT)
    a.ldr_x(6, 28, CTX_B_VEC)
    a.ldr_d(0, 28, CTX_TOTAL_W)
    a.str_d(0, 5, 0)
    a.ldr_x(7, 28, CTX_SUM_WY)
    a.ldr_d(0, 7, 0)
    a.str_d(0, 6, 0)

    a.movz(7, 0)  # k1 = 0
    a.label("dec_k1")
    a.cmp_reg(7, 23)
    a.b_cond(COND_CS, "dec_solve")
    a.ldr_x(0, 28, CTX_W_S)
    a.mul(8, 7, 20)
    a.ldr_x(1, 28, CTX_Z_S)
    a.add_reg(1, 1, 8, lsl=3)
    a.ldr_x(2, 28, CTX_WB_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mov_reg(1, 20)
    a.bl("fn_neon_sum")
    a.ldr_x(5, 28, CTX_A_MAT)
    a.add_imm(8, 7, 1)
    a.mul(9, 8, 19)
    a.str_d_reg(0, 5, 9)
    a.str_d_reg(0, 5, 8)

    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mov_reg(1, 0)
    a.ldr_x(2, 28, CTX_Y_S)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")
    a.ldr_x(6, 28, CTX_B_VEC)
    a.add_imm(8, 7, 1)
    a.str_d_reg(0, 6, 8)

    a.movz(9, 0)  # k2 = 0
    a.label("dec_k2")
    a.cmp_reg(9, 7)
    a.b_cond(COND_HI, "dec_next_k1")
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mov_reg(1, 0)
    a.mul(10, 9, 20)
    a.ldr_x(2, 28, CTX_Z_S)
    a.add_reg(2, 2, 10, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")
    a.ldr_x(5, 28, CTX_A_MAT)
    a.add_imm(8, 7, 1)
    a.add_imm(10, 9, 1)
    a.mul(11, 8, 19)
    a.add_reg(11, 11, 10)
    a.str_d_reg(0, 5, 11)
    a.mul(11, 10, 19)
    a.add_reg(11, 11, 8)
    a.str_d_reg(0, 5, 11)
    a.add_imm(9, 9, 1)
    a.b("dec_k2")
    a.label("dec_next_k1")
    a.add_imm(7, 7, 1)
    a.b("dec_k1")

    a.label("dec_solve")
    a.ldr_x(0, 28, CTX_A_MAT)
    a.ldr_x(1, 28, CTX_B_VEC)
    a.ldr_x(2, 28, CTX_BETA)
    a.mov_reg(3, 19)
    a.bl("fn_cholesky")
    a.cbz(0, "dec_post")
    a.movz(0, EXIT_SINGULAR_X)
    a.b("fn_exit")

    a.label("dec_post")
    a.ldr_x(19, 28, CTX_OUT_BUF)
    a.add_imm(19, 19, 72)
    a.movz(8, 104)
    a.madd(19, 21, 8, 19)
    a.movz(8, 232)
    a.madd(19, 22, 8, 19)

    a.ldr_x(5, 28, CTX_BETA)
    a.ldr_d(7, 5, 0)
    a.str_d(7, 19, 0)
    a.ldr_x(6, 28, CTX_Y_S)
    a.ldr_x(7, 28, CTX_Z_S)
    a.ldr_x(8, 28, CTX_WD_BUF)
    a.fmov_d_x(0, XZR)
    a.movz(9, 0)
    a.label("dec_res_i")
    a.cmp_reg(9, 20)
    a.b_cond(COND_CS, "dec_res_done")
    a.fmov_d_d(1, 7)
    a.movz(10, 0)
    a.label("dec_res_k")
    a.cmp_reg(10, 23)
    a.b_cond(COND_CS, "dec_res_acc")
    a.add_imm(11, 10, 1)
    a.ldr_d_reg(2, 5, 11)
    a.mul(12, 10, 20)
    a.add_reg(12, 12, 9)
    a.ldr_d_reg(3, 7, 12)
    a.fmadd_d(1, 2, 3, 1)
    a.add_imm(10, 10, 1)
    a.b("dec_res_k")
    a.label("dec_res_acc")
    a.ldr_d_reg(2, 6, 9)
    a.fsub_d(2, 2, 1)
    a.ldr_d_reg(3, 8, 9)
    a.fmadd_d(0, 3, 2, 0)
    a.add_imm(9, 9, 1)
    a.b("dec_res_i")

    a.label("dec_res_done")
    a.ldr_d_lit(1, "const_two")
    a.fmul_d(0, 0, 1)
    a.ldr_d(2, 28, CTX_TOTAL_W)
    a.fdiv_d(0, 0, 2)
    a.str_d(0, 19, 8)
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.ldr_d(3, 5, 72)
    a.fdiv_d(1, 0, 3)
    a.str_d(1, 19, 16)

    a.add_imm(19, 19, 24)
    a.movz(9, 0)
    a.label("dec_cov_loop")
    a.cmp_reg(9, 23)
    a.b_cond(COND_CS, "do_bootstrap")
    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.mul(4, 9, 20)
    a.ldr_x(2, 28, CTX_Z_S)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")

    a.ldr_x(5, 28, CTX_BETA)
    a.add_imm(6, 9, 1)
    a.ldr_d_reg(2, 5, 6)
    a.ldr_d(3, 28, CTX_TOTAL_W)
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.ldr_d(4, 5, 72)

    a.fdiv_d(5, 0, 3)
    a.fmul_d(6, 2, 5)
    a.fdiv_d(6, 6, 4)

    a.fmov_d_x(7, XZR)
    a.fcmp_d_zero(5)
    a.b_cond(COND_EQ, "dec_ck_zero")
    a.ldr_d_lit(7, "const_two")
    a.fmul_d(7, 7, 1)
    a.fdiv_d(7, 7, 0)
    a.label("dec_ck_zero")

    a.ldr_d_lit(16, "const_two")
    a.fmul_d(16, 16, 2)
    a.fmul_d(16, 16, 1)
    a.fmul_d(17, 3, 4)
    a.fdiv_d(16, 16, 17)

    a.movz(7, 40)
    a.madd(8, 9, 7, 19)
    a.str_d(2, 8, 0)
    a.str_d(5, 8, 8)
    a.str_d(6, 8, 16)
    a.str_d(7, 8, 24)
    a.str_d(16, 8, 32)

    a.add_imm(9, 9, 1)
    a.b("dec_cov_loop")

    # ==================================================================
    # 5. Stratified-Cluster Rao-Wu-Yue PSU Reweighted Bootstrap (NO re-sorting!)
    # Uses callee-saved x19=rng_state and x23=b (x29 stays strictly Darwin FP!)
    # ==================================================================
    a.label("do_bootstrap")
    a.movz(0, 0)
    a.str_x(0, 28, CTX_VALID_DRAWS)
    a.cmp_imm(26, 2)
    a.b_cond(COND_CC, "compute_done")

    a.ldr_x(19, 28, CTX_SEED)
    a.movz(23, 0)  # b = 0 (K is stored in CTX_K and reloaded after bootstrap)
    a.label("boot_draw_loop")
    a.cmp_reg(23, 26)
    a.b_cond(COND_CS, "boot_summarize")

    # Zero mult[0..P-1]
    a.ldr_x(1, 28, CTX_MULT)
    a.movz(2, 0)
    a.movz(3, 0)
    a.label("bm_zero")
    a.cmp_reg(2, 25)
    a.b_cond(COND_CS, "bm_strata")
    a.str_x_reg(3, 1, 2)
    a.add_imm(2, 2, 1)
    a.b("bm_zero")

    # For each stratum h = 0..H-1: draw nh-1 PSUs via SplitMix64 + UMULH
    a.label("bm_strata")
    a.ldr_x(2, 28, CTX_S_START)
    a.ldr_x(3, 28, CTX_S_NPSU)
    a.ldr_x_lit(12, "const_sm_inc")
    a.ldr_x_lit(13, "const_sm_m1")
    a.ldr_x_lit(14, "const_sm_m2")
    a.movz(4, 0)
    a.label("bm_h_loop")
    a.cmp_reg(4, 24)
    a.b_cond(COND_CS, "boot_inc_pass")
    a.ldr_w_reg(5, 2, 4)
    a.ldr_w_reg(6, 3, 4)
    a.sub_imm(7, 6, 1)
    a.ucvtf_d_x(0, 6)
    a.ucvtf_d_x(1, 7)
    a.fdiv_d(0, 0, 1)
    a.mov_reg(8, 7)
    a.label("bm_r_loop")
    a.add_reg(19, 19, 12)
    a.eor_reg(9, 19, 19, lsr=30)
    a.mul(9, 9, 13)
    a.eor_reg(9, 9, 9, lsr=27)
    a.mul(9, 9, 14)
    a.eor_reg(9, 9, 9, lsr=31)
    a.umulh(10, 9, 6)
    a.add_reg(10, 10, 5)
    a.ldr_d_reg(1, 1, 10)
    a.fadd_d(1, 1, 0)
    a.str_d_reg(1, 1, 10)
    a.sub_imm(8, 8, 1)
    a.cbnz(8, "bm_r_loop")
    a.add_imm(4, 4, 1)
    a.b("bm_h_loop")

    # Income-ranked pass: fused gather -> fused midrank*w -> 3-outcome register-blocked NEON!
    a.label("boot_inc_pass")
    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_PSU_S)
    a.ldr_x(2, 28, CTX_MULT)
    a.ldr_x(3, 28, CTX_WB_BUF)
    a.mov_reg(4, 20)
    a.bl("fn_gather_reweight")  # d0 = tot_wb
    a.fcmp_d_zero(0)
    a.b_cond(COND_GT, "bip_w_ok")
    a.label("err_sparse_boot")
    a.movz(0, EXIT_SPARSE_BOOT)
    a.b("fn_exit")

    a.label("bip_w_ok")
    a.fmov_d_d(8, 0)  # d8 = tot_wb (preserved across all helpers!)
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_INC_BOUNDS)
    a.ldr_x(2, 28, CTX_INC_NG)
    a.ldr_x(3, 28, CTX_WD_BUF)
    a.bl("fn_centered_midrank_wd")

    # Compute (sum_wy[m], sum_wyd[m]) for all M outcomes using 3-outcome fused NEON batches
    a.movz(15, 0)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.label("bip_dot3_loop")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.add_imm(4, 15, 3)
    a.cmp_reg(4, 21)
    a.b_cond(COND_HI, "bip_dot1_loop")
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.mul(5, 15, 20)
    a.ldr_x(2, 28, CTX_Y_S)
    a.add_reg(2, 2, 5, lsl=3)       # y[m]
    a.add_reg(3, 2, 20, lsl=3)      # y[m+1]
    a.add_reg(4, 3, 20, lsl=3)      # y[m+2]
    a.mov_reg(5, 20)                # n
    a.ldr_x(6, 28, CTX_SUM_WY)
    a.add_reg(6, 6, 15, lsl=3)
    a.ldr_x(7, 28, CTX_SUM_WYD)
    a.add_reg(7, 7, 15, lsl=3)
    a.bl("fn_neon_conc_dot_3")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.add_imm(15, 15, 3)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.b("bip_dot3_loop")

    a.label("bip_dot1_loop")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.cmp_reg(15, 21)
    a.b_cond(COND_CS, "bip_finish_m")
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.mul(4, 15, 20)
    a.ldr_x(2, 28, CTX_Y_S)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.ldr_x(4, 28, CTX_SUM_WY)
    a.str_d_reg(0, 4, 15)
    a.ldr_x(5, 28, CTX_SUM_WYD)
    a.str_d_reg(1, 5, 15)
    a.add_imm(15, 15, 1)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.b("bip_dot1_loop")

    # Compute C, W_C, E_C for each m = 0..M-1 from sum_wy/sum_wyd
    a.label("bip_finish_m")
    a.movz(15, 0)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.label("bip_m_loop")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.cmp_reg(15, 21)
    a.b_cond(COND_CS, "boot_tail_pass")
    a.ldr_x(4, 28, CTX_SUM_WY)
    a.ldr_d_reg(0, 4, 15)
    a.ldr_x(5, 28, CTX_SUM_WYD)
    a.ldr_d_reg(1, 5, 15)

    a.fcmp_d_zero(0)
    a.b_cond(COND_EQ, "err_sparse_boot")
    a.fdiv_d(2, 0, 8)         # d2 = mu_b
    a.ldr_d_lit(3, "const_two")
    a.fmul_d(3, 3, 1)
    a.fdiv_d(3, 3, 0)         # d3 = cb

    a.mov_reg(5, 27)
    a.cbz(15, "bip_sh_done")
    a.mov_reg(6, 15)
    a.label("bip_sh")
    a.lsr_imm(5, 5, 1)
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "bip_sh")
    a.label("bip_sh_done")
    a.movz(6, 1)
    a.tst_reg(5, 6)
    a.b_cond(COND_EQ, "bip_nonbin")

    a.fcmp_d_zero(2)
    a.b_cond(COND_LE, "err_sparse_boot")
    a.ldr_d_lit(4, "const_one")
    a.fcmp_d(2, 4)
    a.b_cond(COND_GE, "err_sparse_boot")
    a.fsub_d(4, 4, 2)         # 1 - mu_b
    a.ldr_d_lit(16, "const_rel_eps")
    a.fcmp_d(4, 16)
    a.b_cond(COND_GT, "bip_bin_ok")
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mul(5, 15, 20)
    a.ldr_x(1, 28, CTX_Y_S)
    a.add_reg(1, 1, 5, lsl=3)
    a.mov_reg(2, 20)
    a.bl("fn_binary_is_all_one")
    a.cbnz(0, "err_sparse_boot")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.label("bip_bin_ok")
    a.fdiv_d(4, 3, 4)         # W_C_b
    a.ldr_d_lit(5, "const_eight")
    a.fmul_d(5, 5, 1)
    a.fdiv_d(5, 5, 8)         # E_C_b
    a.b("bip_store")
    a.label("bip_nonbin")
    a.fmov_d_x(4, XZR)
    a.fmov_d_x(5, XZR)

    a.label("bip_store")
    a.movz(6, 3)
    a.mul(6, 15, 6)
    a.mul(7, 6, 26)
    a.add_reg(7, 7, 23)       # + b (in x23!)
    a.ldr_x(9, 28, CTX_BOOT_STORE)
    a.str_d_reg(3, 9, 7)
    a.add_reg(7, 7, 26)
    a.str_d_reg(4, 9, 7)
    a.add_reg(7, 7, 26)
    a.str_d_reg(5, 9, 7)

    a.add_imm(15, 15, 1)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.b("bip_m_loop")

    # Expenditure-ranked tail pass: fused gather -> fused single-pass Gini+Q -> 3x NEON ES!
    a.label("boot_tail_pass")
    a.movz(15, 0)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.label("btp_t_loop")
    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.cmp_reg(15, 22)
    a.b_cond(COND_CS, "boot_next_draw")

    a.mul(4, 15, 20)
    a.ldr_x(0, 28, CTX_WX_S)
    a.add_reg(0, 0, 4, lsl=3)
    a.ldr_x(1, 28, CTX_PSUX_S)
    a.add_reg(1, 1, 4, lsl=2)
    a.ldr_x(2, 28, CTX_MULT)
    a.ldr_x(3, 28, CTX_WB_BUF)
    a.mov_reg(4, 20)
    a.bl("fn_gather_reweight")  # d0 = tot_wbx
    a.fmov_d_d(8, 0)

    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.mul(4, 15, 20)
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_X_S)
    a.add_reg(1, 1, 4, lsl=3)
    a.add_imm(5, 20, 1)
    a.mul(5, 5, 15)
    a.ldr_x(2, 28, CTX_X_BOUNDS)
    a.add_reg(2, 2, 5, lsl=2)
    a.add_imm(6, 28, CTX_X_NGROUPS)
    a.ldr_x_reg(3, 6, 15)
    a.mov_reg(4, 20)
    a.bl("fn_tail_gini_and_q")  # d0=sum_wx, d1=sum_wxd + CTX_Q_IDX[0..2]!

    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "err_sparse_boot")
    a.ldr_d_lit(2, "const_two")
    a.fmul_d(2, 2, 1)
    a.fdiv_d(2, 2, 0)         # Gini_b

    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.movz(5, 3)
    a.mul(6, 21, 5)
    a.movz(5, 7)
    a.madd(6, 15, 5, 6)
    a.str_x(6, 28, CTX_SCRATCH_BASE)
    a.mul(7, 6, 26)
    a.add_reg(7, 7, 23)       # + b (in x23!)
    a.ldr_x(9, 28, CTX_BOOT_STORE)
    a.str_d_reg(2, 9, 7)

    for ai, one_minus_lbl in enumerate(("const_010", "const_005", "const_001")):
        a.ldr_x(15, 28, CTX_SCRATCH_M)
        a.mul(4, 15, 20)
        a.ldr_x(5, 28, CTX_Q_IDX + 8 * ai)
        a.ldr_x(6, 28, CTX_X_S)
        a.add_reg(6, 6, 4, lsl=3)
        a.ldr_d_reg(0, 6, 5)        # qv
        a.fmov_d_d(9, 0)
        a.ldr_x(7, 28, CTX_SCRATCH_BASE)
        a.add_imm(7, 7, 1 + ai)
        a.mul(7, 7, 26)
        a.add_reg(7, 7, 23)
        a.ldr_x(10, 28, CTX_BOOT_STORE)
        a.str_d_reg(0, 10, 7)

        a.ldr_x(11, 28, CTX_WB_BUF)
        a.add_reg(0, 11, 5, lsl=3)
        a.add_reg(1, 6, 5, lsl=3)
        a.sub_reg(2, 20, 5)
        a.bl("fn_neon_tail_es")
        a.ldr_d_lit(1, one_minus_lbl)
        a.fmul_d(1, 8, 1)
        a.fdiv_d(0, 0, 1)
        a.fadd_d(0, 9, 0)
        a.ldr_x(7, 28, CTX_SCRATCH_BASE)
        a.add_imm(7, 7, 4 + ai)
        a.mul(7, 7, 26)
        a.add_reg(7, 7, 23)
        a.ldr_x(10, 28, CTX_BOOT_STORE)
        a.str_d_reg(0, 10, 7)

    a.ldr_x(15, 28, CTX_SCRATCH_M)
    a.add_imm(15, 15, 1)
    a.str_x(15, 28, CTX_SCRATCH_M)
    a.b("btp_t_loop")

    a.label("boot_next_draw")
    a.add_imm(23, 23, 1)
    a.b("boot_draw_loop")

    # Summarize bootstrap SEs & 95% CIs
    a.label("boot_summarize")
    a.str_x(23, 28, CTX_VALID_DRAWS)
    a.ldr_x(23, 28, CTX_K)  # restore K into x23!

    a.movz(19, 0)
    a.label("bsum_m_loop")
    a.cmp_reg(19, 21)
    a.b_cond(COND_CS, "bsum_tails")
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.add_imm(5, 5, 72)
    a.movz(6, 104)
    a.madd(5, 19, 6, 5)
    a.str_x(5, 28, CTX_SCRATCH_BASE)

    a.movz(6, 3)
    a.mul(6, 19, 6)
    a.mul(7, 6, 26)
    a.ldr_x(0, 28, CTX_BOOT_STORE)
    a.add_reg(0, 0, 7, lsl=3)
    a.ldr_x(1, 28, CTX_BOOT_TMP)
    a.mov_reg(2, 26)
    a.bl("fn_boot_se_ci")
    a.ldr_x(5, 28, CTX_SCRATCH_BASE)
    a.str_d(0, 5, 32)
    a.str_d(1, 5, 40)
    a.str_d(2, 5, 48)

    a.mov_reg(6, 27)
    a.cbz(19, "bsm_sh_done")
    a.mov_reg(7, 19)
    a.label("bsm_sh")
    a.lsr_imm(6, 6, 1)
    a.sub_imm(7, 7, 1)
    a.cbnz(7, "bsm_sh")
    a.label("bsm_sh_done")
    a.movz(7, 1)
    a.tst_reg(6, 7)
    a.b_cond(COND_EQ, "bsum_m_next")

    a.movz(6, 3)
    a.mul(6, 19, 6)
    a.add_imm(6, 6, 1)
    a.mul(7, 6, 26)
    a.ldr_x(0, 28, CTX_BOOT_STORE)
    a.add_reg(0, 0, 7, lsl=3)
    a.ldr_x(1, 28, CTX_BOOT_TMP)
    a.mov_reg(2, 26)
    a.bl("fn_boot_se_ci")
    a.ldr_x(5, 28, CTX_SCRATCH_BASE)
    a.str_d(0, 5, 56)
    a.str_d(1, 5, 64)
    a.str_d(2, 5, 72)

    a.movz(6, 3)
    a.mul(6, 19, 6)
    a.add_imm(6, 6, 2)
    a.mul(7, 6, 26)
    a.ldr_x(0, 28, CTX_BOOT_STORE)
    a.add_reg(0, 0, 7, lsl=3)
    a.ldr_x(1, 28, CTX_BOOT_TMP)
    a.mov_reg(2, 26)
    a.bl("fn_boot_se_ci")
    a.ldr_x(5, 28, CTX_SCRATCH_BASE)
    a.str_d(0, 5, 80)
    a.str_d(1, 5, 88)
    a.str_d(2, 5, 96)

    a.label("bsum_m_next")
    a.add_imm(19, 19, 1)
    a.b("bsum_m_loop")

    a.label("bsum_tails")
    a.movz(19, 0)
    a.label("bsum_t_loop")
    a.cmp_reg(19, 22)
    a.b_cond(COND_CS, "compute_done")
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.add_imm(5, 5, 72)
    a.movz(6, 104)
    a.madd(5, 21, 6, 5)
    a.movz(6, 232)
    a.madd(5, 19, 6, 5)
    a.str_x(5, 28, CTX_SCRATCH_BASE)

    a.movz(6, 3)
    a.mul(7, 21, 6)
    a.movz(6, 7)
    a.madd(7, 19, 6, 7)
    a.str_x(7, 28, CTX_SCRATCH_AUX)

    tail_out_slots = [2, 6, 10, 14, 18, 22, 26]
    for s_off, out_slot in enumerate(tail_out_slots):
        a.ldr_x(7, 28, CTX_SCRATCH_AUX)
        if s_off > 0:
            a.add_imm(7, 7, s_off)
        a.mul(8, 7, 26)
        a.ldr_x(0, 28, CTX_BOOT_STORE)
        a.add_reg(0, 0, 8, lsl=3)
        a.ldr_x(1, 28, CTX_BOOT_TMP)
        a.mov_reg(2, 26)
        a.bl("fn_boot_se_ci")
        a.ldr_x(5, 28, CTX_SCRATCH_BASE)
        a.str_d(0, 5, out_slot * 8)
        a.str_d(1, 5, (out_slot + 1) * 8)
        a.str_d(2, 5, (out_slot + 2) * 8)

    a.add_imm(19, 19, 1)
    a.b("bsum_t_loop")

    # ==================================================================
    # COMPUTE KERNEL END -> FINITENESS GUARD -> SAFE ALIAS-CHECKED WRITE + CHECKED CLOSE
    # ==================================================================
    a.label("compute_done")
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 28, CTX_T_COMP_END)

    a.ldr_x(0, 28, CTX_OUT_BUF)
    a.add_imm(0, 0, 64)
    a.ldr_x(1, 28, CTX_N_OUT_DOUBLES)
    a.bl("fn_check_finite")
    a.cbz(0, "open_out")
    a.movz(0, EXIT_NONFINITE_OUTPUT)
    a.b("fn_exit")

    a.label("open_out")
    a.ldr_x(1, 28, CTX_ARGV)
    a.ldr_x(0, 1, 16)
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CC, "open_out_ok")
    a.movz(0, EXIT_OPEN_OUT)
    a.b("fn_exit")

    a.label("open_out_ok")
    a.mov_reg(19, 0)  # fd_out

    # fstat64(fd_out, &stat_buf): failure -> EXIT_TRUNC_OR_WRITE_OUT (distinguished from alias 9!)
    a.add_imm(1, 28, CTX_STAT_BUF)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_write_out")

    a.ldr_w_sp(2, CTX_STAT_BUF + STAT_OFF_DEV)
    a.ldr_x(3, 28, CTX_IN_DEV)
    a.cmp_reg(2, 3)
    a.b_cond(COND_NE, "trunc_out")
    a.ldr_x_sp(2, CTX_STAT_BUF + STAT_OFF_INO)
    a.ldr_x(3, 28, CTX_IN_INO)
    a.cmp_reg(2, 3)
    a.b_cond(COND_NE, "trunc_out")

    a.label("err_alias_out")
    a.mov_reg(0, 19)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.movz(0, EXIT_ALIAS_OUT)
    a.b("fn_exit")

    a.label("trunc_out")
    a.mov_reg(0, 19)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_write_out")

    a.isb()
    a.mrs_cntvct(4)
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.mov_imm64(0, MAGIC_OUT_U64)
    a.str_x(0, 5, 0)
    a.str_w(20, 5, 8)
    a.str_w(21, 5, 12)
    a.str_w(22, 5, 16)
    a.str_w(23, 5, 20)
    a.str_w(26, 5, 24)
    a.str_w(27, 5, 28)
    a.ldr_x(0, 28, CTX_CNTFRQ)
    a.str_x(0, 5, 32)
    a.ldr_x(0, 28, CTX_T_COMP_END)
    a.ldr_x(1, 28, CTX_T_COMP_START)
    a.sub_reg(0, 0, 1)
    a.str_x(0, 5, 40)
    a.ldr_x(1, 28, CTX_T_TOTAL_START)
    a.sub_reg(4, 4, 1)
    a.str_x(4, 5, 48)
    a.ldr_x(0, 28, CTX_VALID_DRAWS)
    a.str_x(0, 5, 56)

    a.mov_reg(0, 19)
    a.mov_reg(1, 5)
    a.ldr_x(2, 28, CTX_OUT_SIZE)
    a.bl("fn_write_all")
    a.cbz(0, "close_and_exit")

    a.label("err_write_out")
    a.mov_reg(0, 19)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.movz(0, EXIT_TRUNC_OR_WRITE_OUT)
    a.b("fn_exit")

    # Checked close(fd_out) return code on success path!
    a.label("close_and_exit")
    a.mov_reg(0, 19)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_close_out")
    a.ldr_x(0, 28, CTX_FD_IN)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.movz(0, EXIT_OK)
    a.b("fn_exit")

    a.label("err_close_out")
    a.movz(0, EXIT_TRUNC_OR_WRITE_OUT)
    a.b("fn_exit")

    _emit_helpers(a)

    raw_bytes, code_len = a.finalize()
    return emit_macho_arm64(raw_bytes, code_len, out_path, identifier="conindex_arm64")


if __name__ == "__main__":
    out = pathlib.Path(__file__).resolve().parent.parent / "dist" / "conindex_arm64"
    info = emit_conindex_binary(out)
    print(
        f"Emitted {info['path']}: {info['bytes']:,} B "
        f"(code={info['code_bytes']:,} B, const={info['const_bytes']} B, sig={info['sig_bytes']} B) "
        f"sha256={info['sha256'][:16]}..."
    )
