"""Raw Apple Silicon AArch64 + NEON (.2d) instruction encoder.

Strictly enforces register hygiene:
- Prohibits Darwin platform register x18 across all integer instructions.
- Separates SP (31) from XZR (31) via explicit *_sp helpers vs GPR bounds (0..30).
- Resolves all forward/backward PC-relative branches and ADR constants cleanly.
"""

from __future__ import annotations

import struct

XZR = 31
SP = 31

COND_EQ = 0x0
COND_NE = 0x1
COND_CS = 0x2  # unsigned >= / carry set
COND_CC = 0x3  # unsigned <  / carry clear
COND_MI = 0x4
COND_PL = 0x5
COND_VS = 0x6  # FP unordered (NaN)
COND_VC = 0x7  # FP ordered
COND_HI = 0x8  # unsigned >
COND_LS = 0x9  # unsigned <=
COND_GE = 0xA  # signed >= (FP >=)
COND_LT = 0xB  # signed <  (FP <)
COND_GT = 0xC  # signed >  (FP >)
COND_LE = 0xD  # signed <= (FP <=)


def _chk_gpr(r: int, *, allow_zr: bool = False) -> int:
    if r == 18:
        raise ValueError("x18 is reserved on Apple Darwin ARM64 and must never be used")
    if r == 31:
        if not allow_zr:
            raise ValueError("reg 31 (SP/XZR) not allowed here; use explicit *_sp or XZR")
        return 31
    if not (0 <= r <= 30):
        raise ValueError(f"Invalid GPR x{r}")
    return r


def _chk_v(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid SIMD/FP register v{v}")
    return v


class Arm64Asm:
    """Minimal, auditable AArch64 + NEON (.2d) assembler emitting little-endian 32-bit words."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.rodata = bytearray()
        self.rodata_labels: dict[str, int] = {}

    @property
    def pc(self) -> int:
        return len(self.words) * 4

    def emit(self, insn: int) -> None:
        self.words.append(insn & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc

    def add_f64_const(self, name: str, value: float) -> int:
        while len(self.rodata) % 8 != 0:
            self.rodata.append(0)
        off = len(self.rodata)
        self.rodata_labels[name] = off
        self.rodata.extend(struct.pack("<d", value))
        return off

    def add_u64_const(self, name: str, value: int) -> int:
        while len(self.rodata) % 8 != 0:
            self.rodata.append(0)
        off = len(self.rodata)
        self.rodata_labels[name] = off
        self.rodata.extend(struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF))
        return off

    # --- System & Control ---
    def nop(self) -> None:
        self.emit(0xD503201F)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def ret(self, rn: int = 30) -> None:
        self.emit(0xD65F0000 | (_chk_gpr(rn) << 5))

    def mrs_cntfrq(self, rt: int) -> None:
        self.emit(0xD53BE000 | _chk_gpr(rt))

    def mrs_cntvct(self, rt: int) -> None:
        self.emit(0xD53BE040 | _chk_gpr(rt))

    # --- Branches & PC-relative ---
    def b(self, target: str) -> None:
        self.fixups.append((len(self.words), "b26", target))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.words), "bl26", target))
        self.emit(0x94000000)

    def b_cond(self, cond: int, target: str) -> None:
        self.fixups.append((len(self.words), f"bcond:{cond}", target))
        self.emit(0x54000000 | (cond & 0xF))

    def cbz(self, rt: int, target: str) -> None:
        self.fixups.append((len(self.words), f"cbz:{_chk_gpr(rt)}", target))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, target: str) -> None:
        self.fixups.append((len(self.words), f"cbnz:{_chk_gpr(rt)}", target))
        self.emit(0xB5000000 | rt)

    def adr(self, rd: int, target: str) -> None:
        self.fixups.append((len(self.words), f"adr:{_chk_gpr(rd)}", target))
        self.emit(0x10000000 | rd)

    def ldr_d_lit(self, vt: int, target: str) -> None:
        """LDR Dt, label (PC-relative 64-bit FP literal load)."""
        self.fixups.append((len(self.words), f"ldr_d_lit:{_chk_v(vt)}", target))
        self.emit(0x5C000000 | vt)

    def ldr_x_lit(self, rt: int, target: str) -> None:
        """LDR Xt, label (PC-relative 64-bit integer literal load)."""
        self.fixups.append((len(self.words), f"ldr_x_lit:{_chk_gpr(rt)}", target))
        self.emit(0x58000000 | rt)

    # --- Moves & Immediates ---
    def mov_reg(self, rd: int, rm: int) -> None:
        # ORR Xd, XZR, Xm
        self.emit(0xAA0003E0 | (_chk_gpr(rm) << 16) | _chk_gpr(rd))

    def mov_from_sp(self, rd: int) -> None:
        # ADD Xd, SP, #0
        self.emit(0x910003E0 | _chk_gpr(rd))

    def mov_to_sp(self, rn: int) -> None:
        # ADD SP, Xn, #0
        self.emit(0x9100001F | (_chk_gpr(rn) << 5))

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        if shift not in (0, 16, 32, 48):
            raise ValueError(f"Invalid movz shift {shift}")
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        if shift not in (0, 16, 32, 48):
            raise ValueError(f"Invalid movk shift {shift}")
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        if shift not in (0, 16, 32, 48):
            raise ValueError(f"Invalid movn shift {shift}")
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gpr(rd)
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0:
            self.movz(rd, 0, 0)
            return
        # Negative small immediate -> MOVN
        if (u >> 16) == 0xFFFFFFFFFFFF:
            self.movn(rd, (~u) & 0xFFFF, 0)
            return
        chunks = [(u >> (16 * i)) & 0xFFFF for i in range(4)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0 or (first and i == 3):
                if first:
                    self.movz(rd, c, 16 * i)
                    first = False
                else:
                    self.movk(rd, c, 16 * i)

    # --- Integer Arithmetic & Logic ---
    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        if not (0 <= imm12 <= 0xFFF):
            raise ValueError(f"imm12 out of range: {imm12}")
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        if not (0 <= imm12 <= 0xFFF):
            raise ValueError(f"imm12 out of range: {imm12}")
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def add_sp_imm(self, imm12: int, rd: int = SP) -> None:
        if not (0 <= imm12 <= 0xFFF):
            raise ValueError(f"sp imm12 out of range: {imm12}")
        rd_enc = 31 if rd == SP else _chk_gpr(rd)
        self.emit(0x91000000 | (imm12 << 10) | (31 << 5) | rd_enc)

    def sub_sp_imm(self, imm12: int, rd: int = SP) -> None:
        if not (0 <= imm12 <= 0xFFF):
            raise ValueError(f"sp imm12 out of range: {imm12}")
        rd_enc = 31 if rd == SP else _chk_gpr(rd)
        self.emit(0xD1000000 | (imm12 << 10) | (31 << 5) | rd_enc)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        if not (0 <= lsl <= 63):
            raise ValueError(f"Invalid lsl {lsl}")
        self.emit(
            0x8B000000
            | (_chk_gpr(rm) << 16)
            | (lsl << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rd)
        )

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        if not (0 <= lsl <= 63):
            raise ValueError(f"Invalid lsl {lsl}")
        self.emit(
            0xCB000000
            | (_chk_gpr(rm) << 16)
            | (lsl << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rd)
        )

    def mul(self, rd: int, rn: int, rm: int) -> None:
        # MADD Xd, Xn, Xm, XZR
        self.emit(
            0x9B007C00 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd)
        )

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(
            0x9B000000
            | (_chk_gpr(rm) << 16)
            | (_chk_gpr(ra) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rd)
        )

    def umulh(self, rd: int, rn: int, rm: int) -> None:
        self.emit(
            0x9BC07C00 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd)
        )

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(
            0x9AC00800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd)
        )

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        if not (1 <= shift <= 63):
            raise ValueError(f"Invalid lsl shift {shift}")
        immr = (64 - shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        if not (1 <= shift <= 63):
            raise ValueError(f"Invalid lsr shift {shift}")
        self.emit(0xD340FC00 | (shift << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xAA000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def eor_reg(self, rd: int, rn: int, rm: int, lsr: int = 0) -> None:
        if not (0 <= lsr <= 63):
            raise ValueError(f"Invalid eor lsr {lsr}")
        shift_type = 1 if lsr > 0 else 0  # LSR = 01
        self.emit(
            0xCA000000
            | (shift_type << 22)
            | (_chk_gpr(rm) << 16)
            | (lsr << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rd)
        )

    def tst_reg(self, rn: int, rm: int) -> None:
        # ANDS XZR, Xn, Xm
        self.emit(0xEA00001F | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5))

    def cmp_reg(self, rn: int, rm: int) -> None:
        # SUBS XZR, Xn, Xm
        self.emit(0xEB00001F | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        if not (0 <= imm12 <= 0xFFF):
            raise ValueError(f"cmp imm12 out of range: {imm12}")
        self.emit(0xF100001F | (imm12 << 10) | (_chk_gpr(rn) << 5))

    def cmn_imm(self, rn: int, imm12: int) -> None:
        if not (0 <= imm12 <= 0xFFF):
            raise ValueError(f"cmn imm12 out of range: {imm12}")
        self.emit(0xB100001F | (imm12 << 10) | (_chk_gpr(rn) << 5))

    def csel(self, rd: int, rn: int, rm: int, cond: int) -> None:
        self.emit(
            0x9A800000
            | (_chk_gpr(rm) << 16)
            | ((cond & 0xF) << 12)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rd)
        )

    # --- Loads & Stores (64-bit & 32-bit GPR) ---
    def ldr_x(self, rt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid ldr_x offset {byte_off}")
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def str_x(self, rt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid str_x offset {byte_off}")
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def ldr_x_sp(self, rt: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid ldr_x_sp offset {byte_off}")
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | (31 << 5) | _chk_gpr(rt))

    def str_x_sp(self, rt: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid str_x_sp offset {byte_off}")
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | (31 << 5) | _chk_gpr(rt))

    def ldr_w(self, rt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 4 != 0 or (byte_off // 4) > 0xFFF:
            raise ValueError(f"Invalid ldr_w offset {byte_off}")
        self.emit(0xB9400000 | ((byte_off // 4) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def str_w(self, rt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 4 != 0 or (byte_off // 4) > 0xFFF:
            raise ValueError(f"Invalid str_w offset {byte_off}")
        self.emit(0xB9000000 | ((byte_off // 4) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def ldr_w_sp(self, rt: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 4 != 0 or (byte_off // 4) > 0xFFF:
            raise ValueError(f"Invalid ldr_w_sp offset {byte_off}")
        self.emit(0xB9400000 | ((byte_off // 4) << 10) | (31 << 5) | _chk_gpr(rt))

    def ldr_h_sp(self, rt: int, byte_off: int = 0) -> None:
        """LDRH Wt, [SP, #byte_off] (16-bit unsigned load, e.g. stat64.st_mode)."""
        if byte_off < 0 or byte_off % 2 != 0 or (byte_off // 2) > 0xFFF:
            raise ValueError(f"Invalid ldr_h_sp offset {byte_off}")
        self.emit(0x79400000 | ((byte_off // 2) << 10) | (31 << 5) | _chk_gpr(rt))

    def ldr_w_reg(self, rt: int, rn: int, rm: int, scaled: bool = True) -> None:
        """LDR Wt, [Xn, Xm, LSL #2] if scaled else [Xn, Xm]."""
        s = 1 if scaled else 0
        self.emit(0xB8606800 | (_chk_gpr(rm) << 16) | (s << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def str_w_reg(self, rt: int, rn: int, rm: int, scaled: bool = True) -> None:
        """STR Wt, [Xn, Xm, LSL #2] if scaled else [Xn, Xm]."""
        s = 1 if scaled else 0
        self.emit(0xB8206800 | (_chk_gpr(rm) << 16) | (s << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def ldr_x_reg(self, rt: int, rn: int, rm: int, scaled: bool = True) -> None:
        """LDR Xt, [Xn, Xm, LSL #3] if scaled else [Xn, Xm]."""
        s = 1 if scaled else 0
        self.emit(0xF8606800 | (_chk_gpr(rm) << 16) | (s << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def str_x_reg(self, rt: int, rn: int, rm: int, scaled: bool = True) -> None:
        """STR Xt, [Xn, Xm, LSL #3] if scaled else [Xn, Xm]."""
        s = 1 if scaled else 0
        self.emit(0xF8206800 | (_chk_gpr(rm) << 16) | (s << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def stp_sp(self, rt1: int, rt2: int, byte_off: int) -> None:
        if byte_off % 8 != 0 or not (-512 <= byte_off <= 504):
            raise ValueError(f"Invalid stp_sp offset {byte_off}")
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (31 << 5) | _chk_gpr(rt1))

    def ldp_sp(self, rt1: int, rt2: int, byte_off: int) -> None:
        if byte_off % 8 != 0 or not (-512 <= byte_off <= 504):
            raise ValueError(f"Invalid ldp_sp offset {byte_off}")
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (31 << 5) | _chk_gpr(rt1))

    def stp_pre_sp(self, rt1: int, rt2: int, byte_off: int) -> None:
        if byte_off % 8 != 0 or not (-512 <= byte_off <= 504):
            raise ValueError(f"Invalid stp_pre_sp offset {byte_off}")
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (31 << 5) | _chk_gpr(rt1))

    def ldp_post_sp(self, rt1: int, rt2: int, byte_off: int) -> None:
        if byte_off % 8 != 0 or not (-512 <= byte_off <= 504):
            raise ValueError(f"Invalid ldp_post_sp offset {byte_off}")
        imm7 = (byte_off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (_chk_gpr(rt2) << 10) | (31 << 5) | _chk_gpr(rt1))

    def ldr_w_post(self, rt: int, rn: int, byte_off: int) -> None:
        """LDR Wt, [Xn], #simm9."""
        if not (-256 <= byte_off <= 255):
            raise ValueError(f"Invalid ldr_w_post offset {byte_off}")
        self.emit(0xB8400400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def ldp_w_post(self, rt1: int, rt2: int, rn: int, byte_off: int) -> None:
        """LDP Wt1, Wt2, [Xn], #imm."""
        if byte_off % 4 != 0 or not (-256 <= byte_off <= 252):
            raise ValueError(f"Invalid ldp_w_post offset {byte_off}")
        imm7 = (byte_off // 4) & 0x7F
        self.emit(
            0x28C00000
            | (imm7 << 15)
            | (_chk_gpr(rt2) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rt1)
        )

    def ldp_d_post(self, vt1: int, vt2: int, rn: int, byte_off: int) -> None:
        """LDP Dt1, Dt2, [Xn], #imm."""
        if byte_off % 8 != 0 or not (-512 <= byte_off <= 504):
            raise ValueError(f"Invalid ldp_d_post offset {byte_off}")
        imm7 = (byte_off // 8) & 0x7F
        self.emit(
            0x6CC00000
            | (imm7 << 15)
            | (_chk_v(vt2) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_v(vt1)
        )

    def stp_d_post(self, vt1: int, vt2: int, rn: int, byte_off: int) -> None:
        """STP Dt1, Dt2, [Xn], #imm."""
        if byte_off % 8 != 0 or not (-512 <= byte_off <= 504):
            raise ValueError(f"Invalid stp_d_post offset {byte_off}")
        imm7 = (byte_off // 8) & 0x7F
        self.emit(
            0x6C800000
            | (imm7 << 15)
            | (_chk_v(vt2) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_v(vt1)
        )

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, byte_off: int) -> None:
        """LDP Qt1, Qt2, [Xn], #imm."""
        if byte_off % 16 != 0 or not (-1024 <= byte_off <= 1008):
            raise ValueError(f"Invalid ldp_q_post offset {byte_off}")
        imm7 = (byte_off // 16) & 0x7F
        self.emit(
            0xACC00000
            | (imm7 << 15)
            | (_chk_v(vt2) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_v(vt1)
        )

    def stp_q_post(self, vt1: int, vt2: int, rn: int, byte_off: int) -> None:
        """STP Qt1, Qt2, [Xn], #imm."""
        if byte_off % 16 != 0 or not (-1024 <= byte_off <= 1008):
            raise ValueError(f"Invalid stp_q_post offset {byte_off}")
        imm7 = (byte_off // 16) & 0x7F
        self.emit(
            0xAC800000
            | (imm7 << 15)
            | (_chk_v(vt2) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_v(vt1)
        )

    def ldr_d_post(self, vt: int, rn: int, byte_off: int) -> None:
        """LDR Dt, [Xn], #simm9."""
        if not (-256 <= byte_off <= 255):
            raise ValueError(f"Invalid ldr_d_post offset {byte_off}")
        self.emit(0xFC400400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def str_d_post(self, vt: int, rn: int, byte_off: int) -> None:
        """STR Dt, [Xn], #simm9."""
        if not (-256 <= byte_off <= 255):
            raise ValueError(f"Invalid str_d_post offset {byte_off}")
        self.emit(0xFC000400 | ((byte_off & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def str_b(self, rt: int, rn: int, byte_off: int = 0) -> None:
        """STRB Wt, [Xn, #byte_off]."""
        if not (0 <= byte_off <= 0xFFF):
            raise ValueError(f"Invalid str_b offset {byte_off}")
        self.emit(0x39000000 | (byte_off << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    # --- Scalar Double-Precision FP (d0..d31) ---
    def ldr_d(self, vt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid ldr_d offset {byte_off}")
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def str_d(self, vt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid str_d offset {byte_off}")
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def ldr_d_sp(self, vt: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid ldr_d_sp offset {byte_off}")
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | (31 << 5) | _chk_v(vt))

    def str_d_sp(self, vt: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 8 != 0 or (byte_off // 8) > 0xFFF:
            raise ValueError(f"Invalid str_d_sp offset {byte_off}")
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | (31 << 5) | _chk_v(vt))

    def ldr_d_reg(self, vt: int, rn: int, rm: int, scaled: bool = True) -> None:
        s = 1 if scaled else 0
        self.emit(0xFC606800 | (_chk_gpr(rm) << 16) | (s << 12) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def str_d_reg(self, vt: int, rn: int, rm: int, scaled: bool = True) -> None:
        s = 1 if scaled else 0
        self.emit(0xFC206800 | (_chk_gpr(rm) << 16) | (s << 12) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_v(vd))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_chk_v(vn) << 5) | _chk_gpr(rd))

    def fmov_d_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_chk_gpr(rn) << 5) | _chk_v(vd))

    def scvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E620000 | (_chk_gpr(rn) << 5) | _chk_v(vd))

    def fcvtzs_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E780000 | (_chk_v(vn) << 5) | _chk_gpr(rd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(
            0x1F400000
            | (_chk_v(vm) << 16)
            | (_chk_v(va) << 10)
            | (_chk_v(vn) << 5)
            | _chk_v(vd)
        )

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(
            0x1F408000
            | (_chk_v(vm) << 16)
            | (_chk_v(va) << 10)
            | (_chk_v(vn) << 5)
            | _chk_v(vd)
        )

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E604800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_chk_v(vn) << 5))

    # --- NEON 128-bit Vector FP (.2d) ---
    def ldr_q(self, vt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 16 != 0 or (byte_off // 16) > 0xFFF:
            raise ValueError(f"Invalid ldr_q offset {byte_off}")
        self.emit(0x3DC00000 | ((byte_off // 16) << 10) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def str_q(self, vt: int, rn: int, byte_off: int = 0) -> None:
        if byte_off < 0 or byte_off % 16 != 0 or (byte_off // 16) > 0xFFF:
            raise ValueError(f"Invalid str_q offset {byte_off}")
        self.emit(0x3D800000 | ((byte_off // 16) << 10) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def ldr_q_reg(self, vt: int, rn: int, rm: int) -> None:
        """LDR Qt, [Xn, Xm] (unscaled byte offset in Xm)."""
        self.emit(0x3CE06800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def str_q_reg(self, vt: int, rn: int, rm: int) -> None:
        """STR Qt, [Xn, Xm] (unscaled byte offset in Xm)."""
        self.emit(0x3CA06800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_v(vt))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        """DUP Vd.2D, Vn.D[0]."""
        self.emit(0x4E080400 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        """FADDP Dd, Vn.2D (horizontal sum of 2 float64 lanes into scalar Dd)."""
        self.emit(0x7E70D800 | (_chk_v(vn) << 5) | _chk_v(vd))

    # --- Link / Resolve ---
    def finalize(self) -> tuple[bytes, int]:
        """Resolve all label fixups and return (code + aligned rodata, code_len)."""
        while (len(self.words) * 4) % 16 != 0:
            self.nop()
        code_len = len(self.words) * 4

        all_targets: dict[str, int] = dict(self.labels)
        for rname, roff in self.rodata_labels.items():
            if rname in all_targets:
                raise ValueError(f"Label collision between code and rodata: {rname}")
            all_targets[rname] = code_len + roff

        resolved = list(self.words)
        for idx, kind, target in self.fixups:
            if target not in all_targets:
                raise ValueError(f"Undefined label: {target}")
            src_pc = idx * 4
            dst_pc = all_targets[target]
            delta = dst_pc - src_pc
            if kind in ("b26", "bl26"):
                imm26 = delta // 4
                if not (-(1 << 25) <= imm26 < (1 << 25)):
                    raise ValueError(f"{kind} out of range to {target}: {delta}")
                base = 0x14000000 if kind == "b26" else 0x94000000
                resolved[idx] = base | (imm26 & 0x03FFFFFF)
            elif kind.startswith("bcond:"):
                cond = int(kind.split(":")[1])
                imm19 = delta // 4
                if not (-(1 << 18) <= imm19 < (1 << 18)):
                    raise ValueError(f"b.cond out of range to {target}: {delta}")
                resolved[idx] = 0x54000000 | ((imm19 & 0x7FFFF) << 5) | cond
            elif kind.startswith(("cbz:", "cbnz:")):
                op, rt_s = kind.split(":")
                rt = int(rt_s)
                imm19 = delta // 4
                if not (-(1 << 18) <= imm19 < (1 << 18)):
                    raise ValueError(f"{op} out of range to {target}: {delta}")
                base = 0xB4000000 if op == "cbz" else 0xB5000000
                resolved[idx] = base | ((imm19 & 0x7FFFF) << 5) | rt
            elif kind.startswith("adr:"):
                rd = int(kind.split(":")[1])
                if not (-(1 << 20) <= delta < (1 << 20)):
                    raise ValueError(f"adr out of range to {target}: {delta}")
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                resolved[idx] = 0x10000000 | (immlo << 29) | (immhi << 5) | rd
            elif kind.startswith(("ldr_d_lit:", "ldr_x_lit:")):
                op, reg_s = kind.split(":")
                reg = int(reg_s)
                imm19 = delta // 4
                if not (-(1 << 18) <= imm19 < (1 << 18)):
                    raise ValueError(f"{op} out of range to {target}: {delta}")
                base = 0x5C000000 if op == "ldr_d_lit" else 0x58000000
                resolved[idx] = base | ((imm19 & 0x7FFFF) << 5) | reg
            else:
                raise ValueError(f"Unknown fixup kind {kind}")

        code_bytes = struct.pack(f"<{len(resolved)}I", *resolved)
        return code_bytes + bytes(self.rodata), code_len
