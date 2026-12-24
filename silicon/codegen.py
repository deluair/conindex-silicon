"""Raw Apple Silicon AArch64 + NEON (.2d) code generator for conindex-silicon.

Emits `dist/conindex_arm64` directly from Python with zero clang/as/ld/libc/libm:
- Direct XNU `svc #0x80` syscalls (open, fstat64, read, mmap, ftruncate, write, close, exit)
- Private input copy (no mutable mmap TOCTOU)
- Output opened WITHOUT O_TRUNC + fstat64 (st_dev, st_ino) alias guard BEFORE ftruncate
- Strict IEEE-754 finiteness guard (0x7FF exponent mask) rejecting NaN and ±Inf on inputs & outputs
- Single stable bottom-up mergesort + NEON `.2d` tie-averaged fractional midrank engine
- Exact Kakwani/O'Donnell C, Wagstaff W_C, Erreygers E_C, Expenditure Gini, Q_90/95/99, ES_90/95/99
- Exact Wagstaff-van Doorslaer-Watanabe (2003) WLS + Cholesky linear decomposition
- Exact B=2,000 Stratified-Cluster Rao-Wu-Yue PSU reweighted bootstrap (SplitMix64 + UMULH)
  without re-sorting, using 4x-unrolled NEON `.2d` FMLA inner kernels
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
    a.stp_pre_sp(19, 20, -32)
    a.stp_sp(21, 30, 16)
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
    a.ldp_sp(21, 30, 16)
    a.ldp_post_sp(19, 20, 32)
    a.ret()
    a.label("read_ok")
    a.movz(0, 0)
    a.ldp_sp(21, 30, 16)
    a.ldp_post_sp(19, 20, 32)
    a.ret()

    # ------------------------------------------------------------------
    # write_all(x0=fd, x1=buf, x2=nbytes) -> x0 (0 ok, 1 err)
    # ------------------------------------------------------------------
    a.label("fn_write_all")
    a.stp_pre_sp(19, 20, -32)
    a.stp_sp(21, 30, 16)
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
    a.ldp_sp(21, 30, 16)
    a.ldp_post_sp(19, 20, 32)
    a.ret()
    a.label("write_ok")
    a.movz(0, 0)
    a.ldp_sp(21, 30, 16)
    a.ldp_post_sp(19, 20, 32)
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
    # stable_argsort_f64(x0=keys, x1=perm, x2=tmp, x3=n)
    # Bottom-up stable mergesort on keys[perm[i]], identical to numpy mergesort
    # ------------------------------------------------------------------
    a.label("fn_argsort")
    a.stp_pre_sp(19, 20, -48)
    a.stp_sp(21, 22, 16)
    a.stp_sp(23, 30, 32)
    # Init perm[i] = i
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
    a.ldp_sp(23, 30, 32)
    a.ldp_sp(21, 22, 16)
    a.ldp_post_sp(19, 20, 48)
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
    # 4x unrolled NEON .2d summation
    # ------------------------------------------------------------------
    a.label("fn_neon_sum")
    a.eor_16b(0, 0, 0)
    a.eor_16b(1, 1, 1)
    a.mov_reg(2, 0)  # cur ptr
    a.mov_reg(3, 1)  # rem
    a.label("nsum_vec4")
    a.cmp_imm(3, 4)
    a.b_cond(COND_CC, "nsum_reduce")
    a.ldr_q(2, 2, 0)
    a.ldr_q(3, 2, 16)
    a.add_imm(2, 2, 32)
    a.fadd_2d(0, 0, 2)
    a.fadd_2d(1, 1, 3)
    a.sub_imm(3, 3, 4)
    a.b("nsum_vec4")
    a.label("nsum_reduce")
    a.fadd_2d(0, 0, 1)
    a.faddp_d(0, 0)
    a.label("nsum_tail")
    a.cbz(3, "nsum_ret")
    a.ldr_d(2, 2, 0)
    a.add_imm(2, 2, 8)
    a.fadd_d(0, 0, 2)
    a.sub_imm(3, 3, 1)
    a.b("nsum_tail")
    a.label("nsum_ret")
    a.ret()

    # ------------------------------------------------------------------
    # gather_reweight(x0=w_src, x1=psu_src, x2=mult, x3=wb_dst, x4=n) -> d0 (total_w)
    # Computes wb[i] = w[i] * mult[psu[i]] and accumulates total_w in 2x NEON .2d
    # ------------------------------------------------------------------
    a.label("fn_gather_reweight")
    a.eor_16b(4, 4, 4)  # acc0
    a.eor_16b(5, 5, 5)  # acc1
    a.movz(5, 0)        # i = 0
    a.label("grw_loop2")
    a.add_imm(6, 5, 1)
    a.cmp_reg(6, 4)
    a.b_cond(COND_CS, "grw_tail")
    a.ldr_w_reg(7, 1, 5)   # psu[i]
    a.ldr_w_reg(8, 1, 6)   # psu[i+1]
    a.ldr_d_reg(0, 0, 5)   # w[i]
    a.ldr_d_reg(1, 0, 6)   # w[i+1]
    a.ldr_d_reg(2, 2, 7)   # mult[psu[i]]
    a.ldr_d_reg(3, 2, 8)   # mult[psu[i+1]]
    a.fmul_d(0, 0, 2)
    a.fmul_d(1, 1, 3)
    a.str_d_reg(0, 3, 5)
    a.str_d_reg(1, 3, 6)
    a.fadd_d(4, 4, 0)
    a.fadd_d(5, 5, 1)
    a.add_imm(5, 5, 2)
    a.b("grw_loop2")
    a.label("grw_tail")
    a.fadd_d(0, 4, 5)
    a.cmp_reg(5, 4)
    a.b_cond(COND_CS, "grw_ret")
    a.ldr_w_reg(7, 1, 5)
    a.ldr_d_reg(1, 0, 5)
    a.ldr_d_reg(2, 2, 7)
    a.fmul_d(1, 1, 2)
    a.str_d_reg(1, 3, 5)
    a.fadd_d(0, 0, 1)
    a.label("grw_ret")
    a.ret()

    # ------------------------------------------------------------------
    # centered_midrank_neon(x0=w, x1=bounds, x2=n_groups, x3=d_out, d0=total_w)
    # Computes tie-averaged centered fractional midrank d[i] = (W_below + 0.5*W_tie)/W - 0.5
    # Uses fast singleton path + NEON .2d sum & broadcast store for tie groups
    # ------------------------------------------------------------------
    a.label("fn_centered_midrank")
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
    # Singleton fast path (most groups!)
    a.ldr_d_reg(1, 0, 5)          # wt = w[a]
    a.fmadd_d(2, 7, 1, 5)         # w_below + 0.5 * wt
    a.fmsub_d(2, 2, 6, 7)         # wait: fmsub is va - vn*vm; we want (w_below+0.5*wt)*inv_w - 0.5!
    # Fix: use fmul + fsub! (Remember: AArch64 FMSUB is va - vn*vm, NOT vn*vm - va!)
    a.words.pop()
    a.fmul_d(2, 2, 6)
    a.fsub_d(2, 2, 7)
    a.str_d_reg(2, 3, 5)
    a.fadd_d(5, 5, 1)             # w_below += wt
    a.mov_reg(5, 6)               # a = b
    a.b("cmr_group_loop")

    # Tie group path (len >= 2): NEON .2d sum + NEON .2d DUP store
    a.label("cmr_tie_group")
    a.eor_16b(16, 16, 16)         # v16 = tie weight acc
    a.add_reg(8, 0, 5, lsl=3)     # ptr_w = w + a
    a.mov_reg(9, 7)               # rem = len
    a.label("cmr_tsum_vec")
    a.cmp_imm(9, 2)
    a.b_cond(COND_CC, "cmr_tsum_red")
    a.ldr_q(17, 8, 0)
    a.add_imm(8, 8, 16)
    a.fadd_2d(16, 16, 17)
    a.sub_imm(9, 9, 2)
    a.b("cmr_tsum_vec")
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
    a.add_reg(8, 3, 5, lsl=3)     # ptr_d = d_out + a
    a.mov_reg(9, 7)
    a.label("cmr_tstore_vec")
    a.cmp_imm(9, 2)
    a.b_cond(COND_CC, "cmr_tstore_tail")
    a.str_q(18, 8, 0)
    a.add_imm(8, 8, 16)
    a.sub_imm(9, 9, 2)
    a.b("cmr_tstore_vec")
    a.label("cmr_tstore_tail")
    a.cbz(9, "cmr_tadv")
    a.str_d(2, 8, 0)
    a.label("cmr_tadv")
    a.fadd_d(5, 5, 1)
    a.mov_reg(5, 6)
    a.b("cmr_group_loop")
    a.label("cmr_done")
    a.ret()

    # ------------------------------------------------------------------
    # neon_precompute_wd(x0=w, x1=d, x2=wd, x3=n)
    # 4x-unrolled NEON .2d multiply wd[i] = w[i] * d[i]
    # ------------------------------------------------------------------
    a.label("fn_neon_wd")
    a.mov_reg(4, 3)  # rem = n
    a.label("nwd_vec4")
    a.cmp_imm(4, 4)
    a.b_cond(COND_CC, "nwd_tail")
    a.ldr_q(0, 0, 0)
    a.ldr_q(1, 0, 16)
    a.ldr_q(2, 1, 0)
    a.ldr_q(3, 1, 16)
    a.fmul_2d(0, 0, 2)
    a.fmul_2d(1, 1, 3)
    a.str_q(0, 2, 0)
    a.str_q(1, 2, 16)
    a.add_imm(0, 0, 32)
    a.add_imm(1, 1, 32)
    a.add_imm(2, 2, 32)
    a.sub_imm(4, 4, 4)
    a.b("nwd_vec4")
    a.label("nwd_tail")
    a.cbz(4, "nwd_done")
    a.ldr_d(0, 0, 0)
    a.ldr_d(1, 1, 0)
    a.fmul_d(0, 0, 1)
    a.str_d(0, 2, 0)
    a.add_imm(0, 0, 8)
    a.add_imm(1, 1, 8)
    a.add_imm(2, 2, 8)
    a.sub_imm(4, 4, 1)
    a.b("nwd_tail")
    a.label("nwd_done")
    a.ret()

    # ------------------------------------------------------------------
    # neon_conc_dot_pair(x0=w, x1=wd, x2=y, x3=n) -> (d0=sum_wy, d1=sum_wyd)
    # 4x-unrolled NEON .2d fused inner kernel: 4 FMLA.2D per 4 elements!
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
    a.ldr_q(0, 0, 0)
    a.ldr_q(1, 0, 16)
    a.ldr_q(2, 1, 0)
    a.ldr_q(3, 1, 16)
    a.ldr_q(16, 2, 0)
    a.ldr_q(17, 2, 16)
    a.add_imm(0, 0, 32)
    a.add_imm(1, 1, 32)
    a.add_imm(2, 2, 32)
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
    a.ldr_d(2, 0, 0)
    a.ldr_d(3, 1, 0)
    a.ldr_d(16, 2, 0)
    a.add_imm(0, 0, 8)
    a.add_imm(1, 1, 8)
    a.add_imm(2, 2, 8)
    a.fmadd_d(0, 2, 16, 0)
    a.fmadd_d(1, 3, 16, 1)
    a.sub_imm(4, 4, 1)
    a.b("ncd_tail")
    a.label("ncd_done")
    a.ret()

    # ------------------------------------------------------------------
    # neon_tail_es(x0=w_start, x1=x_start, x2=count, d0=qv) -> d0 (exc)
    # 4x-unrolled NEON .2d Rockafellar-Uryasev excess sum: sum w_i * max(x_i - q, 0)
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
    a.ldr_q(16, 1, 0)
    a.ldr_q(17, 1, 16)
    a.ldr_q(18, 0, 0)
    a.ldr_q(19, 0, 16)
    a.add_imm(0, 0, 32)
    a.add_imm(1, 1, 32)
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
    a.ldr_d(16, 1, 0)
    a.ldr_d(18, 0, 0)
    a.add_imm(0, 0, 8)
    a.add_imm(1, 1, 8)
    a.fsub_d(16, 16, 0)
    a.fmax_d(16, 16, 4)    # d4 == 0.0
    a.fmadd_d(1, 18, 16, 1)
    a.sub_imm(3, 3, 1)
    a.b("ntes_tail")
    a.label("ntes_done")
    a.fmov_d_d(0, 1)
    a.ret()

    # ------------------------------------------------------------------
    # find_3_quantiles(x0=w, x1=n, d0=total_w) -> stores q_idx[0..2] into CTX_Q_IDX
    # Single O(N) pass for alpha = 0.90, 0.95, 0.99
    # ------------------------------------------------------------------
    a.label("fn_find_3_quantiles")
    a.sub_imm(2, 1, 1)       # default = n - 1
    a.str_x(2, 28, CTX_Q_IDX)
    a.str_x(2, 28, CTX_Q_IDX + 8)
    a.str_x(2, 28, CTX_Q_IDX + 16)
    a.ldr_d_lit(1, "const_090")
    a.ldr_d_lit(2, "const_095")
    a.ldr_d_lit(3, "const_099")
    a.fmul_d(1, 1, 0)        # t0 = 0.90 * W
    a.fmul_d(2, 2, 0)        # t1 = 0.95 * W
    a.fmul_d(3, 3, 0)        # t2 = 0.99 * W
    a.fmov_d_x(4, XZR)       # cw = 0.0
    a.movz(3, 0)             # i = 0
    a.movz(4, 0)             # found = 0
    a.label("f3q_loop")
    a.cmp_reg(3, 1)
    a.b_cond(COND_CS, "f3q_done")
    a.ldr_d_reg(5, 0, 3)
    a.fadd_d(4, 4, 5)
    a.label("f3q_chk0")
    a.cbnz(4, "f3q_chk1")
    a.fcmp_d(4, 1)
    a.b_cond(COND_LT, "f3q_next")
    a.str_x(3, 28, CTX_Q_IDX)
    a.movz(4, 1)
    a.label("f3q_chk1")
    a.cmp_imm(4, 1)
    a.b_cond(COND_NE, "f3q_chk2")
    a.fcmp_d(4, 2)
    a.b_cond(COND_LT, "f3q_next")
    a.str_x(3, 28, CTX_Q_IDX + 8)
    a.movz(4, 2)
    a.label("f3q_chk2")
    a.fcmp_d(4, 3)
    a.b_cond(COND_LT, "f3q_next")
    a.str_x(3, 28, CTX_Q_IDX + 16)
    a.ret()
    a.label("f3q_next")
    a.add_imm(3, 3, 1)
    a.b("f3q_loop")
    a.label("f3q_done")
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
    # s = diag_orig = a[i*p + j]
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
    # Diagonal: check s > max(1e-15, 1e-12 * diag_orig) and finite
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
    a.add_reg(11, 9, 5)  # j*p + j
    a.ldr_d_reg(1, 0, 11)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 0, 6)
    a.label("cho_next_j")
    a.add_imm(5, 5, 1)
    a.b("cho_j")
    a.label("cho_next_i")
    a.add_imm(4, 4, 1)
    a.b("cho_i")

    # Forward solve L y = rhs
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

    # Backward solve L^T x = y
    a.label("cho_bwd")
    a.mov_reg(4, 3)  # i_plus_1 = p..1
    a.label("chob_i")
    a.cbz(4, "cho_ok")
    a.sub_imm(4, 4, 1)
    a.ldr_d_reg(0, 2, 4)
    a.add_imm(7, 4, 1)  # c = i+1
    a.label("chob_c")
    a.cmp_reg(7, 3)
    a.b_cond(COND_CS, "chob_div")
    a.mul(10, 7, 3)
    a.add_reg(10, 10, 4)  # c*p + i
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
    a.stp_pre_sp(19, 20, -48)
    a.stp_sp(21, 30, 16)
    a.mov_reg(19, 0)  # samples
    a.mov_reg(20, 1)  # tmp
    a.mov_reg(21, 2)  # B

    # mean = neon_sum(samples, B) / B
    a.mov_reg(0, 19)
    a.mov_reg(1, 21)
    a.bl("fn_neon_sum")
    a.ucvtf_d_x(1, 21)
    a.fdiv_d(2, 0, 1)        # d2 = mean

    # NEON .2d sum of squared deviations
    a.dup_2d_elem0(3, 2)     # v3.2d = {mean, mean}
    a.eor_16b(4, 4, 4)       # acc0
    a.eor_16b(5, 5, 5)       # acc1
    a.mov_reg(3, 19)
    a.mov_reg(4, 21)
    a.label("bsci_vec4")
    a.cmp_imm(4, 4)
    a.b_cond(COND_CC, "bsci_red")
    a.ldr_q(16, 3, 0)
    a.ldr_q(17, 3, 16)
    a.add_imm(3, 3, 32)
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
    a.ldr_d(16, 3, 0)
    a.add_imm(3, 3, 8)
    a.fsub_d(16, 16, 2)
    a.fmadd_d(0, 16, 16, 0)
    a.sub_imm(4, 4, 1)
    a.b("bsci_tail")
    a.label("bsci_se")
    a.sub_imm(5, 21, 1)
    a.ucvtf_d_x(1, 5)        # (B - 1)
    a.fdiv_d(0, 0, 1)
    a.fsqrt_d(0, 0)
    a.str_d_sp(0, 32)        # save se on stack

    # Sort samples in place
    a.mov_reg(0, 19)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.bl("fn_mergesort_f64")

    # Compute 2.5% and 97.5% linear interpolated percentiles
    a.sub_imm(5, 21, 1)      # B - 1
    a.ucvtf_d_x(3, 5)        # (double)(B - 1)

    # lo (0.025)
    a.ldr_d_lit(4, "const_0025")
    a.fmul_d(4, 4, 3)        # pos_lo
    a.fcvtzs_x_d(6, 4)       # i_lo
    a.add_imm(7, 6, 1)
    a.cmp_reg(7, 21)
    a.csel(7, 5, 7, COND_CS)
    a.ucvtf_d_x(5, 6)
    a.fsub_d(4, 4, 5)        # frac
    a.ldr_d_reg(1, 19, 6)
    a.ldr_d_reg(6, 19, 7)
    a.fsub_d(6, 6, 1)
    a.fmadd_d(1, 4, 6, 1)    # d1 = lo

    # hi (0.975)
    a.ldr_d_lit(4, "const_0975")
    a.fmul_d(4, 4, 3)        # pos_hi
    a.fcvtzs_x_d(6, 4)       # i_hi
    a.add_imm(7, 6, 1)
    a.cmp_reg(7, 21)
    a.csel(7, 5, 7, COND_CS)
    a.ucvtf_d_x(5, 6)
    a.fsub_d(4, 4, 5)
    a.ldr_d_reg(2, 19, 6)
    a.ldr_d_reg(6, 19, 7)
    a.fsub_d(6, 6, 2)
    a.fmadd_d(2, 4, 6, 2)    # d2 = hi

    a.ldr_d_sp(0, 32)        # d0 = se
    a.ldp_sp(21, 30, 16)
    a.ldp_post_sp(19, 20, 48)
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
    # ==================================================================
    a.label("_main")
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

    # Dimension bounds checks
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
    a.movz(4, 0)  # m = 0
    a.label("cby_m")
    a.cmp_reg(4, 21)
    a.b_cond(COND_CS, "chk_x_nonneg")
    a.movz(5, 1)
    # test (binary_mask >> m) & 1 by shifting binary_mask right or shifting mask left?
    # Use a running bit mask in x6!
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
    a.mul(4, 22, 20)  # T*N
    a.movz(5, 0)
    a.label("cxn_loop")
    a.cmp_reg(5, 4)
    a.b_cond(COND_CS, "chk_strata")
    a.ldr_d_reg(0, 3, 5)
    a.fcmp_d_zero(0)
    a.b_cond(COND_LT, "err_nonfinite_in")
    a.add_imm(5, 5, 1)
    a.b("cxn_loop")

    # Validate strata: contiguous start, npsu >= 2 (if B >= 2) or >= 1, sum == P
    a.label("chk_strata")
    a.ldr_x(3, 28, CTX_S_START)
    a.ldr_x(4, 28, CTX_S_NPSU)
    a.movz(5, 0)  # cursor
    a.movz(6, 0)  # h = 0
    a.label("cstr_loop")
    a.cmp_reg(6, 24)
    a.b_cond(COND_CS, "cstr_end")
    a.ldr_w_reg(7, 3, 6)  # s_start[h]
    a.cmp_reg(7, 5)
    a.b_cond(COND_NE, "err_sparse_strata")
    a.ldr_w_reg(8, 4, 6)  # s_npsu[h]
    a.cbz(8, "err_sparse_strata")
    a.cmp_imm(26, 2)
    a.b_cond(COND_CC, "cstr_ok_nh")
    a.cmp_imm(8, 2)
    a.b_cond(COND_CC, "err_sparse_strata")
    a.label("cstr_ok_nh")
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
    # Calculate n_out_doubles = 1 + 13*M + 29*T + 3 + 5*K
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

    # Helper to advance cursor x0 by aligned size (round up to 16)
    # Compute total workspace size in x10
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

    # Sizes:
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
    _add_slab_f64(20)  # d_buf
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
    # boot_store: (3*M + 7*T) * B
    a.movz(14, 3)
    a.mul(13, 21, 14)
    a.movz(14, 7)
    a.madd(13, 22, 14, 13)
    a.mul(13, 13, 26)
    _add_slab_f64(13)  # boot_store
    _add_slab_f64(26)  # boot_tmp
    # out_buf + small scratch (a_mat 289*8=2312, b_vec 17*8, beta 17*8, sum_wy 8*8, sum_wyd 8*8 -> 4096 B)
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

    # Carve pointers sequentially from x10 = work_base
    a.mov_reg(10, 0)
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
    _carve_f64(CTX_D_BUF, 20)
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
    a.add_imm(10, 10, 2400)  # >= 17*17*8 = 2312, 16-aligned
    a.str_x(10, 28, CTX_B_VEC)
    a.add_imm(10, 10, 144)   # >= 17*8 = 136, 16-aligned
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

    # All-equal income guard: rank_s[0] == rank_s[N-1] -> EXIT_EQUAL_INCOME
    a.label("chk_eq_inc")
    a.ldr_d(0, 6, 0)
    a.sub_imm(9, 20, 1)
    a.ldr_d_reg(1, 6, 9)
    a.fcmp_d(0, 1)
    a.b_cond(COND_NE, "perm_yz")
    a.movz(0, EXIT_EQUAL_INCOME)
    a.b("fn_exit")

    # Permute y_in (M rows) -> y_s and z_in (K rows) -> z_s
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

    # Build income tie groups + total_w + centered midrank + wd_buf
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
    a.str_d(0, 1, 64)  # out_vals[0] = total_w

    # d0 still holds total_w
    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_INC_BOUNDS)
    a.ldr_x(2, 28, CTX_INC_NG)
    a.ldr_x(3, 28, CTX_D_BUF)
    a.bl("fn_centered_midrank")

    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_D_BUF)
    a.ldr_x(2, 28, CTX_WD_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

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

    # Save sum_wy[m] for decomposition reuse (sum_wy[0])
    a.ldr_x(4, 28, CTX_SUM_WY)
    a.str_d_reg(0, 4, 19)

    a.ldr_d(2, 28, CTX_TOTAL_W)
    a.fdiv_d(3, 0, 2)  # mu = sum_wy / W
    a.fcmp_d_zero(3)
    a.b_cond(COND_NE, "pt_mu_nz")
    a.movz(0, EXIT_ZERO_MEAN)
    a.b("fn_exit")

    a.label("pt_mu_nz")
    # C = 2 * sum_wyd / sum_wy
    a.ldr_d_lit(4, "const_two")
    a.fmul_d(4, 4, 1)
    a.fdiv_d(4, 4, 0)  # d4 = C

    # Check if binary: (binary_mask >> m) & 1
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

    # Binary guards: 0 < mu < 1
    a.fcmp_d_zero(3)
    a.b_cond(COND_LE, "err_degen_bin")
    a.ldr_d_lit(5, "const_one")
    a.fcmp_d(3, 5)
    a.b_cond(COND_GE, "err_degen_bin")
    a.fsub_d(5, 5, 3)  # 1 - mu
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
    # out_outcomes + m * 13 * 8 (out_vals starts at out_buf + 64, out_outcomes at +72)
    a.ldr_x(7, 28, CTX_OUT_BUF)
    a.add_imm(7, 7, 72)
    a.movz(8, 104)  # 13 * 8
    a.madd(7, 19, 8, 7)
    a.str_d(3, 7, 0)   # mu
    a.str_d(4, 7, 8)   # C
    a.str_d(5, 7, 16)  # W_C
    a.str_d(6, 7, 24)  # E_C

    a.add_imm(19, 19, 1)
    a.b("pt_m_loop")

    # ==================================================================
    # 3. Pre-sort each expenditure tail variable once + Gini, Q90/95/99, ES90/95/99
    # ==================================================================
    a.label("pt_tails")
    a.movz(19, 0)  # t = 0
    a.label("pt_t_loop")
    a.cmp_reg(19, 22)
    a.b_cond(COND_CS, "do_decomp")

    a.ldr_x(0, 28, CTX_X_IN)
    a.mul(4, 19, 20)
    a.add_reg(0, 0, 4, lsl=3)  # xt_raw
    a.ldr_x(1, 28, CTX_PERM)
    a.ldr_x(2, 28, CTX_PERM_TMP)
    a.mov_reg(3, 20)
    a.bl("fn_argsort")

    # Permute xt_raw -> x_s[t], w_in -> wx_s[t], psu_in -> psux_s[t]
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
    # x_bounds + t*(N+1)*4
    a.add_imm(4, 20, 1)
    a.mul(4, 4, 19)
    a.ldr_x(2, 28, CTX_X_BOUNDS)
    a.add_reg(2, 2, 4, lsl=2)
    a.mov_reg(0, 6)  # xs
    a.mov_reg(1, 20)
    a.bl("fn_build_tie_groups")
    a.add_imm(5, 28, CTX_X_NGROUPS)
    a.str_x_reg(0, 5, 19)  # x_ngroups[t]

    # Midranks for expenditure t (use wb_buf as temp dx, wd_buf for wx*dx)
    a.mov_reg(2, 0)        # n_groups
    a.mul(4, 19, 20)
    a.ldr_x(0, 28, CTX_WX_S)
    a.add_reg(0, 0, 4, lsl=3)
    a.add_imm(5, 20, 1)
    a.mul(5, 5, 19)
    a.ldr_x(1, 28, CTX_X_BOUNDS)
    a.add_reg(1, 1, 5, lsl=2)
    a.ldr_x(3, 28, CTX_WB_BUF)
    a.ldr_d(0, 28, CTX_TOTAL_W)
    a.bl("fn_centered_midrank")

    a.mul(4, 19, 20)
    a.ldr_x(0, 28, CTX_WX_S)
    a.add_reg(0, 0, 4, lsl=3)
    a.ldr_x(1, 28, CTX_WB_BUF)
    a.ldr_x(2, 28, CTX_WD_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

    a.mul(4, 19, 20)
    a.ldr_x(0, 28, CTX_WX_S)
    a.add_reg(0, 0, 4, lsl=3)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.ldr_x(2, 28, CTX_X_S)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")  # d0=sum_wx, d1=sum_wxd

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

    # trow = out_buf + 72 + M*104 + t*232 (29*8 = 232)
    a.ldr_x(7, 28, CTX_OUT_BUF)
    a.add_imm(7, 7, 72)
    a.movz(8, 104)
    a.madd(7, 21, 8, 7)
    a.movz(8, 232)
    a.madd(7, 19, 8, 7)
    a.str_d(3, 7, 0)  # mu_x
    a.str_d(4, 7, 8)  # Gini

    # Find Q90, Q95, Q99 indices
    a.mul(4, 19, 20)
    a.ldr_x(0, 28, CTX_WX_S)
    a.add_reg(0, 0, 4, lsl=3)
    a.mov_reg(1, 20)
    a.ldr_d(0, 28, CTX_TOTAL_W)
    a.bl("fn_find_3_quantiles")

    # Compute Q_a and ES_a for a = 0, 1, 2 (0.90, 0.95, 0.99)
    for ai, one_minus_lbl in enumerate(("const_010", "const_005", "const_001")):
        a.ldr_x(5, 28, CTX_Q_IDX + 8 * ai)
        a.mul(4, 19, 20)
        a.ldr_x(6, 28, CTX_X_S)
        a.add_reg(6, 6, 4, lsl=3)
        a.ldr_d_reg(0, 6, 5)  # qv
        a.str_d(0, 7, (5 + 4 * ai) * 8)  # trow[5 + 4*a] = qv
        a.ldr_x(8, 28, CTX_WX_S)
        a.add_reg(8, 8, 4, lsl=3)
        a.add_reg(0, 8, 5, lsl=3)  # w_start
        a.add_reg(1, 6, 5, lsl=3)  # x_start
        a.sub_reg(2, 20, 5)        # count = N - q_idx
        a.bl("fn_neon_tail_es")    # d0 = exc
        a.ldr_d(1, 28, CTX_TOTAL_W)
        a.ldr_d_lit(2, one_minus_lbl)
        a.fmul_d(1, 1, 2)
        a.fdiv_d(0, 0, 1)
        a.ldr_d(3, 7, (5 + 4 * ai) * 8)  # qv
        a.fadd_d(0, 3, 0)
        a.str_d(0, 7, (17 + 4 * ai) * 8)  # trow[17 + 4*a] = ES

    a.add_imm(19, 19, 1)
    a.b("pt_t_loop")

    # ==================================================================
    # 4. Wagstaff-van Doorslaer-Watanabe (2003) Linear Decomposition of y[0]
    # ==================================================================
    a.label("do_decomp")
    # Recompute wd_buf = w_s * d_buf (since tail loop reused wd_buf)
    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_D_BUF)
    a.ldr_x(2, 28, CTX_WD_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

    a.add_imm(19, 23, 1)         # pdim = K + 1
    a.ldr_x(5, 28, CTX_A_MAT)
    a.ldr_x(6, 28, CTX_B_VEC)
    a.ldr_d(0, 28, CTX_TOTAL_W)
    a.str_d(0, 5, 0)             # a_mat[0] = total_w
    a.ldr_x(7, 28, CTX_SUM_WY)
    a.ldr_d(0, 7, 0)
    a.str_d(0, 6, 0)             # b_vec[0] = sum_wy[0]

    # Build symmetric normal matrix A = Z^T W Z and rhs b = Z^T W y_0 using NEON .2d!
    a.movz(7, 0)  # k1 = 0
    a.label("dec_k1")
    a.cmp_reg(7, 23)
    a.b_cond(COND_CS, "dec_solve")
    # Precompute wb_buf[i] = w_s[i] * z_s[k1, i] via fn_neon_wd!
    a.ldr_x(0, 28, CTX_W_S)
    a.mul(8, 7, 20)
    a.ldr_x(1, 28, CTX_Z_S)
    a.add_reg(1, 1, 8, lsl=3)
    a.ldr_x(2, 28, CTX_WB_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

    # swz = sum(wb_buf)
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mov_reg(1, 20)
    a.bl("fn_neon_sum")
    a.ldr_x(5, 28, CTX_A_MAT)
    a.add_imm(8, 7, 1)           # k1 + 1
    a.mul(9, 8, 19)              # (k1+1)*pdim
    a.str_d_reg(0, 5, 9)         # a_mat[(k1+1)*pdim + 0]
    a.str_d_reg(0, 5, 8)         # a_mat[0*pdim + (k1+1)]

    # swzy = dot(wb_buf, y0) via fn_neon_conc_dot(wb_buf, wb_buf, y0, N) -> d0!
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mov_reg(1, 0)
    a.ldr_x(2, 28, CTX_Y_S)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")
    a.ldr_x(6, 28, CTX_B_VEC)
    a.add_imm(8, 7, 1)
    a.str_d_reg(0, 6, 8)         # b_vec[k1+1]

    # Inner loop k2 = 0..k1: s = dot(wb_buf, z_s[k2])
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
    a.bl("fn_neon_conc_dot")     # d0 = dot(w*z[k1], z[k2])
    a.ldr_x(5, 28, CTX_A_MAT)
    a.add_imm(8, 7, 1)           # r = k1+1
    a.add_imm(10, 9, 1)          # c = k2+1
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
    a.mov_reg(3, 19)             # pdim = K + 1
    a.bl("fn_cholesky")
    a.cbz(0, "dec_post")
    a.movz(0, EXIT_SINGULAR_X)
    a.b("fn_exit")

    # Compute residual GC_eps and per-covariate (beta_k, xbar_k, elast_k, C_k, contrib_k)
    a.label("dec_post")
    # out_decomp_hdr = out_buf + 72 + M*104 + T*232
    a.ldr_x(19, 28, CTX_OUT_BUF)
    a.add_imm(19, 19, 72)
    a.movz(8, 104)
    a.madd(19, 21, 8, 19)
    a.movz(8, 232)
    a.madd(19, 22, 8, 19)  # x19 = out_decomp_hdr

    # Compute sum_wdr = sum_i wd_buf[i] * (y0[i] - beta[0] - sum_k beta[k+1]*z[k,i])
    a.ldr_x(5, 28, CTX_BETA)
    a.ldr_d(7, 5, 0)             # d7 = beta[0]
    a.str_d(7, 19, 0)            # out_decomp_hdr[0] = beta_0
    a.ldr_x(6, 28, CTX_Y_S)      # y0
    a.ldr_x(7, 28, CTX_Z_S)      # z_s
    a.ldr_x(8, 28, CTX_WD_BUF)   # wd_buf
    a.fmov_d_x(0, XZR)           # sum_wdr = 0.0
    a.movz(9, 0)                 # i = 0
    a.label("dec_res_i")
    a.cmp_reg(9, 20)
    a.b_cond(COND_CS, "dec_res_done")
    a.fmov_d_d(1, 7)             # pred = beta[0]
    a.movz(10, 0)                # k = 0
    a.label("dec_res_k")
    a.cmp_reg(10, 23)
    a.b_cond(COND_CS, "dec_res_acc")
    a.add_imm(11, 10, 1)
    a.ldr_d_reg(2, 5, 11)        # beta[k+1]
    a.mul(12, 10, 20)
    a.add_reg(12, 12, 9)
    a.ldr_d_reg(3, 7, 12)        # z_s[k*N + i]
    a.fmadd_d(1, 2, 3, 1)
    a.add_imm(10, 10, 1)
    a.b("dec_res_k")
    a.label("dec_res_acc")
    a.ldr_d_reg(2, 6, 9)         # y0[i]
    a.fsub_d(2, 2, 1)            # resid_i
    a.ldr_d_reg(3, 8, 9)         # wd[i]
    a.fmadd_d(0, 3, 2, 0)
    a.add_imm(9, 9, 1)
    a.b("dec_res_i")

    a.label("dec_res_done")
    a.ldr_d_lit(1, "const_two")
    a.fmul_d(0, 0, 1)
    a.ldr_d(2, 28, CTX_TOTAL_W)
    a.fdiv_d(0, 0, 2)            # gc_resid
    a.str_d(0, 19, 8)
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.ldr_d(3, 5, 72)            # mu_0 = out_outcomes[0]
    a.fdiv_d(1, 0, 3)            # resid_contrib = gc_resid / mu_0
    a.str_d(1, 19, 16)

    # Per-covariate decomposition rows (out_decomp = out_decomp_hdr + 24)
    a.add_imm(19, 19, 24)
    a.movz(9, 0)  # k = 0
    a.label("dec_cov_loop")
    a.cmp_reg(9, 23)
    a.b_cond(COND_CS, "do_bootstrap")
    a.ldr_x(0, 28, CTX_W_S)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.mul(4, 9, 20)
    a.ldr_x(2, 28, CTX_Z_S)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")     # d0 = swz, d1 = swzd

    a.ldr_x(5, 28, CTX_BETA)
    a.add_imm(6, 9, 1)
    a.ldr_d_reg(2, 5, 6)         # d2 = bk
    a.ldr_d(3, 28, CTX_TOTAL_W)  # d3 = W
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.ldr_d(4, 5, 72)            # d4 = mu_0

    a.fdiv_d(5, 0, 3)            # d5 = xbar_k = swz / W
    a.fmul_d(6, 2, 5)
    a.fdiv_d(6, 6, 4)            # d6 = elast_k = bk * xbar_k / mu_0

    # ck = (xbar_k != 0) ? (2 * swzd / swz) : 0
    a.fmov_d_x(7, XZR)
    a.fcmp_d_zero(5)
    a.b_cond(COND_EQ, "dec_ck_zero")
    a.ldr_d_lit(7, "const_two")
    a.fmul_d(7, 7, 1)
    a.fdiv_d(7, 7, 0)
    a.label("dec_ck_zero")

    # contrib_k = (2 * bk * swzd) / (W * mu_0)
    a.ldr_d_lit(16, "const_two")
    a.fmul_d(16, 16, 2)
    a.fmul_d(16, 16, 1)
    a.fmul_d(17, 3, 4)
    a.fdiv_d(16, 16, 17)

    a.movz(7, 40)  # 5 * 8
    a.madd(8, 9, 7, 19)
    a.str_d(2, 8, 0)   # beta_k
    a.str_d(5, 8, 8)   # xbar_k
    a.str_d(6, 8, 16)  # elast_k
    a.str_d(7, 8, 24)  # C_k
    a.str_d(16, 8, 32) # contrib_k

    a.add_imm(9, 9, 1)
    a.b("dec_cov_loop")

    # ==================================================================
    # 5. Stratified-Cluster Rao-Wu-Yue PSU Reweighted Bootstrap (NO re-sorting!)
    # ==================================================================
    a.label("do_bootstrap")
    a.movz(0, 0)
    a.str_x(0, 28, CTX_VALID_DRAWS)
    a.cmp_imm(26, 2)
    a.b_cond(COND_CC, "compute_done")

    # Keep rng_state in x19, draw index b in x29!
    a.ldr_x(19, 28, CTX_SEED)
    a.movz(29, 0)  # b = 0
    a.label("boot_draw_loop")
    a.cmp_reg(29, 26)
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
    a.movz(4, 0)  # h = 0
    a.label("bm_h_loop")
    a.cmp_reg(4, 24)
    a.b_cond(COND_CS, "boot_inc_pass")
    a.ldr_w_reg(5, 2, 4)   # s0 = s_start[h]
    a.ldr_w_reg(6, 3, 4)   # nh = s_npsu[h]
    a.sub_imm(7, 6, 1)     # nh - 1
    a.ucvtf_d_x(0, 6)
    a.ucvtf_d_x(1, 7)
    a.fdiv_d(0, 0, 1)      # d0 = scale = nh / (nh - 1)
    a.mov_reg(8, 7)        # rem = nh - 1
    a.label("bm_r_loop")
    a.add_reg(19, 19, 12)       # state += 0x9E3779B97F4A7C15
    a.eor_reg(9, 19, 19, lsr=30)
    a.mul(9, 9, 13)
    a.eor_reg(9, 9, 9, lsr=27)
    a.mul(9, 9, 14)
    a.eor_reg(9, 9, 9, lsr=31)  # z = SplitMix64 output
    a.umulh(10, 9, 6)           # pick = (z * nh) >> 64 (exact UMULH!)
    a.add_reg(10, 10, 5)        # s0 + pick
    a.ldr_d_reg(1, 1, 10)
    a.fadd_d(1, 1, 0)
    a.str_d_reg(1, 1, 10)
    a.sub_imm(8, 8, 1)
    a.cbnz(8, "bm_r_loop")
    a.add_imm(4, 4, 1)
    a.b("bm_h_loop")

    # Income-ranked pass (O(N), no re-sort!)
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
    a.fmov_d_d(8, 0)  # d8 = tot_wb (preserved across centered_midrank/wd/conc_dot!)
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_INC_BOUNDS)
    a.ldr_x(2, 28, CTX_INC_NG)
    a.ldr_x(3, 28, CTX_D_BUF)
    a.bl("fn_centered_midrank")

    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_D_BUF)
    a.ldr_x(2, 28, CTX_WD_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

    # Accumulate all M outcomes via 4x-unrolled NEON .2d kernel
    a.movz(15, 0)  # m = 0 (use x15? Wait: x15 is caller-saved, so store loop idx in x30? No, use stack slot or callee-saved? We only have x19/x29 in use! Save m on stack or use CTX_Q_IDX!)
    # Even cleaner: save m at [sp, #704] (free area inside 768-byte frame!)
    a.str_x(15, 28, 704)
    a.label("bip_m_loop")
    a.ldr_x(15, 28, 704)
    a.cmp_reg(15, 21)
    a.b_cond(COND_CS, "boot_tail_pass")
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.mul(4, 15, 20)
    a.ldr_x(2, 28, CTX_Y_S)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")  # d0=sum_wy, d1=sum_wyd

    a.fcmp_d_zero(0)
    a.b_cond(COND_EQ, "err_sparse_boot")
    a.fdiv_d(2, 0, 8)         # d2 = mu_b = sum_wy / tot_wb
    a.ldr_d_lit(3, "const_two")
    a.fmul_d(3, 3, 1)
    a.fdiv_d(3, 3, 0)         # d3 = cb = 2 * sum_wyd / sum_wy

    a.ldr_x(15, 28, 704)
    # Check is_bin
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
    a.fdiv_d(4, 3, 4)         # d4 = W_C_b
    a.ldr_d_lit(5, "const_eight")
    a.fmul_d(5, 5, 1)
    a.fdiv_d(5, 5, 8)         # d5 = E_C_b
    a.b("bip_store")
    a.label("bip_nonbin")
    a.fmov_d_x(4, XZR)
    a.fmov_d_x(5, XZR)

    a.label("bip_store")
    # series indices: 3*m + 0, 3*m + 1, 3*m + 2; offset = series * B + b
    a.movz(6, 3)
    a.mul(6, 15, 6)
    a.mul(7, 6, 26)
    a.add_reg(7, 7, 29)
    a.ldr_x(9, 28, CTX_BOOT_STORE)
    a.str_d_reg(3, 9, 7)
    a.add_reg(7, 7, 26)
    a.str_d_reg(4, 9, 7)
    a.add_reg(7, 7, 26)
    a.str_d_reg(5, 9, 7)

    a.add_imm(15, 15, 1)
    a.str_x(15, 28, 704)
    a.b("bip_m_loop")

    # Expenditure-ranked tail pass (O(N), no re-sort!)
    a.label("boot_tail_pass")
    a.movz(15, 0)
    a.str_x(15, 28, 704)  # t = 0
    a.label("btp_t_loop")
    a.ldr_x(15, 28, 704)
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

    a.ldr_x(15, 28, 704)
    a.add_imm(4, 20, 1)
    a.mul(4, 4, 15)
    a.ldr_x(1, 28, CTX_X_BOUNDS)
    a.add_reg(1, 1, 4, lsl=2)
    a.add_imm(5, 28, CTX_X_NGROUPS)
    a.ldr_x_reg(2, 5, 15)
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(3, 28, CTX_D_BUF)
    a.bl("fn_centered_midrank")

    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_D_BUF)
    a.ldr_x(2, 28, CTX_WD_BUF)
    a.mov_reg(3, 20)
    a.bl("fn_neon_wd")

    a.ldr_x(15, 28, 704)
    a.mul(4, 15, 20)
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.ldr_x(1, 28, CTX_WD_BUF)
    a.ldr_x(2, 28, CTX_X_S)
    a.add_reg(2, 2, 4, lsl=3)
    a.mov_reg(3, 20)
    a.bl("fn_neon_conc_dot")  # d0=sum_wx, d1=sum_wxd
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "err_sparse_boot")
    a.ldr_d_lit(2, "const_two")
    a.fmul_d(2, 2, 1)
    a.fdiv_d(2, 2, 0)         # Gini_b

    # base = 3*M + 7*t
    a.ldr_x(15, 28, 704)
    a.movz(5, 3)
    a.mul(6, 21, 5)
    a.movz(5, 7)
    a.madd(6, 15, 5, 6)       # base series index
    a.str_x(6, 28, 712)
    a.mul(7, 6, 26)
    a.add_reg(7, 7, 29)
    a.ldr_x(9, 28, CTX_BOOT_STORE)
    a.str_d_reg(2, 9, 7)      # store Gini_b

    # Find Q90, Q95, Q99 on wb_buf
    a.ldr_x(0, 28, CTX_WB_BUF)
    a.mov_reg(1, 20)
    a.fmov_d_d(0, 8)
    a.bl("fn_find_3_quantiles")

    # Compute Q_a and ES_a for a = 0, 1, 2
    for ai, one_minus_lbl in enumerate(("const_010", "const_005", "const_001")):
        a.ldr_x(15, 28, 704)
        a.mul(4, 15, 20)
        a.ldr_x(5, 28, CTX_Q_IDX + 8 * ai)
        a.ldr_x(6, 28, CTX_X_S)
        a.add_reg(6, 6, 4, lsl=3)
        a.ldr_d_reg(0, 6, 5)        # qv
        a.fmov_d_d(9, 0)            # save qv in d9
        a.ldr_x(7, 28, 712)         # base series
        a.add_imm(7, 7, 1 + ai)
        a.mul(7, 7, 26)
        a.add_reg(7, 7, 29)
        a.ldr_x(10, 28, CTX_BOOT_STORE)
        a.str_d_reg(0, 10, 7)       # store Q_a

        a.ldr_x(11, 28, CTX_WB_BUF)
        a.add_reg(0, 11, 5, lsl=3)  # w_start
        a.add_reg(1, 6, 5, lsl=3)   # x_start
        a.sub_reg(2, 20, 5)         # count = N - q_idx
        a.bl("fn_neon_tail_es")     # d0 = exc
        a.ldr_d_lit(1, one_minus_lbl)
        a.fmul_d(1, 8, 1)           # tot_wbx * (1 - alpha)
        a.fdiv_d(0, 0, 1)
        a.fadd_d(0, 9, 0)           # ES_a
        a.ldr_x(7, 28, 712)
        a.add_imm(7, 7, 4 + ai)
        a.mul(7, 7, 26)
        a.add_reg(7, 7, 29)
        a.ldr_x(10, 28, CTX_BOOT_STORE)
        a.str_d_reg(0, 10, 7)       # store ES_a

    a.ldr_x(15, 28, 704)
    a.add_imm(15, 15, 1)
    a.str_x(15, 28, 704)
    a.b("btp_t_loop")

    a.label("boot_next_draw")
    a.add_imm(29, 29, 1)
    a.b("boot_draw_loop")

    # Summarize bootstrap SEs & 95% CIs for all M outcomes and T tail variables
    a.label("boot_summarize")
    a.str_x(29, 28, CTX_VALID_DRAWS)

    a.movz(19, 0)  # m = 0
    a.label("bsum_m_loop")
    a.cmp_reg(19, 21)
    a.b_cond(COND_CS, "bsum_tails")
    # row = out_buf + 72 + m*104
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.add_imm(5, 5, 72)
    a.movz(6, 104)
    a.madd(5, 19, 6, 5)
    a.str_x(5, 28, 712)

    # C SE & CI (series 3*m + 0)
    a.movz(6, 3)
    a.mul(6, 19, 6)
    a.mul(7, 6, 26)
    a.ldr_x(0, 28, CTX_BOOT_STORE)
    a.add_reg(0, 0, 7, lsl=3)
    a.ldr_x(1, 28, CTX_BOOT_TMP)
    a.mov_reg(2, 26)
    a.bl("fn_boot_se_ci")
    a.ldr_x(5, 28, 712)
    a.str_d(0, 5, 32)  # row[4]
    a.str_d(1, 5, 40)  # row[5]
    a.str_d(2, 5, 48)  # row[6]

    # If binary: W_C and E_C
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

    # W_C (series 3*m + 1)
    a.movz(6, 3)
    a.mul(6, 19, 6)
    a.add_imm(6, 6, 1)
    a.mul(7, 6, 26)
    a.ldr_x(0, 28, CTX_BOOT_STORE)
    a.add_reg(0, 0, 7, lsl=3)
    a.ldr_x(1, 28, CTX_BOOT_TMP)
    a.mov_reg(2, 26)
    a.bl("fn_boot_se_ci")
    a.ldr_x(5, 28, 712)
    a.str_d(0, 5, 56)  # row[7]
    a.str_d(1, 5, 64)  # row[8]
    a.str_d(2, 5, 72)  # row[9]

    # E_C (series 3*m + 2)
    a.movz(6, 3)
    a.mul(6, 19, 6)
    a.add_imm(6, 6, 2)
    a.mul(7, 6, 26)
    a.ldr_x(0, 28, CTX_BOOT_STORE)
    a.add_reg(0, 0, 7, lsl=3)
    a.ldr_x(1, 28, CTX_BOOT_TMP)
    a.mov_reg(2, 26)
    a.bl("fn_boot_se_ci")
    a.ldr_x(5, 28, 712)
    a.str_d(0, 5, 80)  # row[10]
    a.str_d(1, 5, 88)  # row[11]
    a.str_d(2, 5, 96)  # row[12]

    a.label("bsum_m_next")
    a.add_imm(19, 19, 1)
    a.b("bsum_m_loop")

    # Tail variables SE & CI
    a.label("bsum_tails")
    a.movz(19, 0)  # t = 0
    a.label("bsum_t_loop")
    a.cmp_reg(19, 22)
    a.b_cond(COND_CS, "compute_done")
    # trow = out_buf + 72 + M*104 + t*232
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.add_imm(5, 5, 72)
    a.movz(6, 104)
    a.madd(5, 21, 6, 5)
    a.movz(6, 232)
    a.madd(5, 19, 6, 5)
    a.str_x(5, 28, 712)

    a.movz(6, 3)
    a.mul(7, 21, 6)
    a.movz(6, 7)
    a.madd(7, 19, 6, 7)  # base series = 3*M + 7*t
    a.str_x(7, 28, 720)

    # 7 series -> output offsets in trow:
    # 0 (Gini): [2,3,4], 1..3 (Q90/95/99): [6,7,8],[10,11,12],[14,15,16], 4..6 (ES): [18,19,20],[22,23,24],[26,27,28]
    tail_out_slots = [2, 6, 10, 14, 18, 22, 26]
    for s_off, out_slot in enumerate(tail_out_slots):
        a.ldr_x(7, 28, 720)
        if s_off > 0:
            a.add_imm(7, 7, s_off)
        a.mul(8, 7, 26)
        a.ldr_x(0, 28, CTX_BOOT_STORE)
        a.add_reg(0, 0, 8, lsl=3)
        a.ldr_x(1, 28, CTX_BOOT_TMP)
        a.mov_reg(2, 26)
        a.bl("fn_boot_se_ci")
        a.ldr_x(5, 28, 712)
        a.str_d(0, 5, out_slot * 8)
        a.str_d(1, 5, (out_slot + 1) * 8)
        a.str_d(2, 5, (out_slot + 2) * 8)

    a.add_imm(19, 19, 1)
    a.b("bsum_t_loop")

    # ==================================================================
    # COMPUTE KERNEL END -> FINITENESS GUARD -> SAFE ALIAS-CHECKED WRITE
    # ==================================================================
    a.label("compute_done")
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 28, CTX_T_COMP_END)

    # Strict finiteness guard on EVERY computed output double
    a.ldr_x(0, 28, CTX_OUT_BUF)
    a.add_imm(0, 0, 64)
    a.ldr_x(1, 28, CTX_N_OUT_DOUBLES)
    a.bl("fn_check_finite")
    a.cbz(0, "open_out")
    a.movz(0, EXIT_NONFINITE_OUTPUT)
    a.b("fn_exit")

    # Open output WITHOUT O_TRUNC: open(argv[2], O_WRONLY | O_CREAT, 0644)
    a.label("open_out")
    a.ldr_x(1, 28, CTX_ARGV)
    a.ldr_x(0, 1, 16)  # argv[2]
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CC, "open_out_ok")
    a.movz(0, EXIT_OPEN_OUT)
    a.b("fn_exit")

    a.label("open_out_ok")
    a.mov_reg(19, 0)  # fd_out

    # fstat64(fd_out, &stat_buf) and check (st_dev, st_ino) aliasing BEFORE ftruncate!
    a.add_imm(1, 28, CTX_STAT_BUF)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_alias_out")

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

    # ftruncate(fd_out, 0)
    a.label("trunc_out")
    a.mov_reg(0, 19)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_write_out")

    # Populate 64-byte CONOUT01 header
    a.isb()
    a.mrs_cntvct(4)  # t_total_end
    a.ldr_x(5, 28, CTX_OUT_BUF)
    a.mov_imm64(0, MAGIC_OUT_U64)
    a.str_x(0, 5, 0)
    a.str_w(20, 5, 8)   # N
    a.str_w(21, 5, 12)  # M
    a.str_w(22, 5, 16)  # T
    a.str_w(23, 5, 20)  # K
    a.str_w(26, 5, 24)  # B
    a.str_w(27, 5, 28)  # binary_mask
    a.ldr_x(0, 28, CTX_CNTFRQ)
    a.str_x(0, 5, 32)
    a.ldr_x(0, 28, CTX_T_COMP_END)
    a.ldr_x(1, 28, CTX_T_COMP_START)
    a.sub_reg(0, 0, 1)
    a.str_x(0, 5, 40)   # compute_ticks
    a.ldr_x(1, 28, CTX_T_TOTAL_START)
    a.sub_reg(4, 4, 1)
    a.str_x(4, 5, 48)   # total_ticks
    a.ldr_x(0, 28, CTX_VALID_DRAWS)
    a.str_x(0, 5, 56)

    # write_all(fd_out, out_buf, out_size)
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

    a.label("close_and_exit")
    a.mov_reg(0, 19)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.ldr_x(0, 28, CTX_FD_IN)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.movz(0, EXIT_OK)
    a.b("fn_exit")

    # Emit helper functions after _main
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
