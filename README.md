![conindex-silicon](assets/header.jpg)

# conindex-silicon

**Raw Apple Silicon ARM64+NEON Income-Related Health Inequality & Catastrophic Spending Tail Engine**

A standalone **16,635-byte** macOS ARM64 Mach-O executable (`dist/conindex_arm64`) emitted directly from Python with **zero `clang`, zero assembler, zero linker, and zero imported `libc`/`libm` symbols** (`nm -u` empty; retains only the minimal `/usr/lib/libSystem.B.dylib` `LC_LOAD_DYLIB` command required by macOS `dyld` at process launch while executing all I/O, memory, and exit calls via direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`, and 68 genuine NEON `.2d` vector instructions). Implements the full health-economics inequality stack — `Stata conindex` / `R rineq` / `R convey` — evaluated on the primary-source **AHRQ MEPS 2024 Full-Year Consolidated Public Use File (HC-256)** (`N = 18,634` persons, 105 variance strata, 264 PSUs, `B = 2,000` Rao-Wu PSU bootstrap replicates).

![Benchmark and MEPS 2024 Empirical Results](assets/conindex_benchmark.png)

---

## Key Empirical Findings (AHRQ MEPS 2024 HC-256)

Analytic sample: **18,634** U.S. civilian noninstitutionalized persons with positive full-year weight (`PERWT24F > 0`, weighted population **338,864,218.9**) and valid perceived health status (`RTHLTH53`/`42`/`31`), ranked by continuous family poverty ratio (`POVLEV24`, 7,185 unique values including 583 ties at `0.0` and 10 negative family incomes). All standard errors and 95% confidence intervals come from **2,000 stratified-cluster Rao-Wu-Yue (1992) PSU bootstrap draws** across all 105 `VARSTR` strata and 264 `(VARSTR, VARPSU)` clusters without re-sorting.

### 1. Concentration Index Family & Wagstaff vs. Erreygers Comparison

| Outcome (ranked by `POVLEV24`) | Weighted Mean | Kakwani/O'Donnell `C` (SE) | 95% Rao-Wu CI for `C` | Wagstaff `W_C` (SE) | Erreygers `E_C` (SE) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fair/Poor Health** (`RTHLTH ∈ {4,5}`) | `11.04%` | `-0.2384` (`0.0130`) | `[-0.2642, -0.2133]` | `-0.2681` (`0.0146`) | **`-0.1053`** (`0.0063`) |
| **Uninsured All Year** (`INSCOV24 = 3`) | `6.43%` | `-0.2685` (`0.0232`) | `[-0.3138, -0.2236]` | **`-0.2869`** (`0.0245`) | `-0.0691` (`0.0065`) |
| **Any ER Visit** (`ERTOT24 > 0`) | `14.00%` | `-0.1216` (`0.0129`) | `[-0.1476, -0.0969]` | `-0.1414` (`0.0149`) | `-0.0681` (`0.0071`) |
| **Any Diagnosed Chronic Cond.**\* | `44.54%` | `-0.0007` (`0.0066`) | `[-0.0133, +0.0124]` | `-0.0013` (`0.0120`) | `-0.0013` (`0.0118`) |
| **Total Healthcare Exp.** (`TOTEXP24`) | `$8,348.82` | `+0.0474` (`0.0138`) | `[+0.0207, +0.0749]` | — | — |
| **Out-of-Pocket Exp.** (`TOTSLF24`) | `$1,118.22` | `+0.2300` (`0.0164`) | `[+0.1983, +0.2616]` | — | — |

\* *Chronic-condition coding disclosure:* Four of the six MEPS HC-256 priority condition flags (`HIBPDX`, `ARTHDX`, `CHDDX`, `CANCERDX`) are adult-only (`AGELAST >= 18`) and inapplicable for under-18s (`3,556` children, `21.43%` of survey weight); `21` retained respondents across all ages had no valid yes/no response on any of the six flags and are coded `0`. Restricting to adults `18+` (`N = 15,078`) raises prevalence from `44.54%` (`10.20%` under 18) to **`53.90%`** and shifts inequality to **`C = -0.0227`**, **`W_C = -0.0492`**, **`E_C = -0.0489`** (mild concentration among lower-income adults; see Limitations).

- **Wagstaff vs. Erreygers Point-Estimate Reversal & Paired Bootstrap Inference:** Under **Wagstaff (`W_C = C / (1 - μ)`)**, the scaling factor `1 / (1 - μ)` is actually *larger* at `μ = 11.04%` (`1.124`) than at `μ = 6.43%` (`1.069`), so `uninsured` (`-0.2869`, 95% CI `[-0.3340, -0.2392]`) ranks more concentrated among the poor than `fair_poor_health` (`-0.2681`, 95% CI `[-0.2968, -0.2400]`) solely because its raw `C` is larger in magnitude (`-0.2685` vs. `-0.2384`). The paired Rao-Wu bootstrap difference `W_C(uninsured) - W_C(fair_poor_health)` is `-0.0189` (`SE = 0.0282`, 95% CI **`[-0.0731, +0.0351]`**), spanning zero — so the Wagstaff ordering is a **descriptive point estimate**, not a statistically separated gap. Under **Erreygers (`E_C = 4 μ C`)**, by contrast, `fair_poor_health` (`-0.1053`, 95% CI `[-0.1175, -0.0930]`) is **52% more concentrated among the poor** than `uninsured` (`-0.0691`, 95% CI `[-0.0815, -0.0562]`), with cleanly separated intervals and a paired bootstrap difference of **`-0.0362`** (`SE = 0.0094`, 95% CI **`[-0.0541, -0.0181]`**).
- **Spending Gradient:** Total healthcare spending (`TOTEXP24`) is mildly concentrated among higher-income persons (`C = +0.0474`), whereas out-of-pocket spending (`TOTSLF24`) is strongly concentrated among higher-income persons (`C = +0.2300`), reflecting Medicaid/public cost-sharing protection at the bottom of the income distribution alongside commercial deductibles and discretionary spending at the top.

### 2. Weighted Expenditure Gini & Catastrophic Spending Tail (`Q_α`, `ES_α`)

| Expenditure Variable | Mean | Weighted Gini `G` (SE) | `Q_90` / `ES_90` | `Q_95` (SE) | `ES_95` (SE) | `Q_99` / `ES_99` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total (`TOTEXP24`)** | `$8,348.82` | `0.7845` (`0.0049`) | `$19,908` / `$54,789` | `$36,588` (`$991`) | `$82,965` (`$3,397`) | `$100,449` / `$187,237` |
| **Out-of-Pocket (`TOTSLF24`)** | `$1,118.22` | `0.8011` (`0.0056`) | `$2,712` / `$7,390` | `$4,722` (`$160`) | `$11,236` (`$535`) | `$11,912` / `$28,071` |

The 99th percentile of total spending is `$100,449`, with Rockafellar–Uryasev Expected Shortfall **`ES_99 = $187,237`** (`22.4x` the population mean; includes fractional cutoff mass at `$100,449`, whereas the weighted mean of observations strictly exceeding `$100,449` is **`$187,442`**). Out-of-pocket spending is even more concentrated (`G = 0.8011`, 95% CI `[0.7901, 0.8118]`) than total expenditure (`G = 0.7845`, 95% CI `[0.7746, 0.7934]`).

### 3. Wagstaff–van Doorslaer–Watanabe (2003) Linear Decomposition of Fair/Poor Health

Exact WLS decomposition of `fair_poor_health` (`C = -0.23844943`, intercept `β_0 = +0.04156`): the linear accounting identity residual `|Σ_k (β_k x̄_k / μ) C_k + GC_ε / μ - C| = 1.05e-15` verifies exact arithmetic closure (which holds for any `β`), while the WLS regression coefficients `β_k` themselves are independently verified against SciPy `cho_factor`/`cho_solve` (`max abs error = 3.06e-13`). Note that Rao-Wu bootstrap SEs are reported for the concentration indices, Ginis, quantiles, and Expected Shortfalls, not for the WDW decomposition shares below.

| Covariate | WLS `β_k` | Mean `x̄_k` | Elasticity `η_k` | Covariate `C_k` | Contribution `η_k C_k` | Share of `C` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ln_pov_pos` (`log1p(max(POVLEV24,0)/100)`) | `-0.05805` | `1.5153` | `-0.7966` | `+0.2437` | `-0.19412` | **`+81.4%`** |
| `public_only_ins` (`INSCOV24 = 2`) | `+0.06150` | `0.2877` | `+0.1602` | `-0.3944` | `-0.06318` | **`+26.5%`** |
| `age_decades` (`AGELAST / 10`) | `+0.03881` | `3.9965` | `+1.4047` | `+0.0316` | `+0.04437` | `-18.6%` |
| `age_decades_sq` (`(AGELAST / 10)²`) | `-0.00304` | `21.4185` | `-0.5888` | `+0.0324` | `-0.01908` | `+8.0%` |
| `uninsured` (`INSCOV24 = 3`) | `+0.00739` | `0.0643` | `+0.0043` | `-0.2685` | `-0.00116` | `+0.5%` |
| `female` (`SEX = 2`) | `+0.00392` | `0.5075` | `+0.0180` | `-0.0304` | `-0.00055` | `+0.2%` |
| `any_chronic` (6 diagnosed conditions\*) | `+0.10459` | `0.4454` | `+0.4218` | `-0.0007` | `-0.00030` | `+0.1%` |
| **Residual (`GC_ε / μ`)** | — | — | — | — | `-0.00443` | **`+1.9%`** |

---

## Performance & Class A Accuracy

Measured on **Apple M4** (`macOS 26.7.5`, `Apple clang 21.0.0`, Python `3.12.13`, NumPy `2.5.5`), 2 warmup reps + 11 interleaved measured reps (rotating execution order each rep) for compiled binaries and 5 reps for the NumPy/SciPy reference oracle. All three compiled binaries pre-touch their allocated workspace identically before starting the compute timer and record live hardware `CNTVCT_EL0` divided by per-binary live `CNTFRQ_EL0` with overflow-safe integer nanosecond conversion. Both C baselines compile with `-O3 -mcpu=native -Wall -Wextra -Werror` (strict IEEE-754, zero `-ffast-math`, zero inline compute asm), and `NEON-C` implements the exact same three algorithmic fusions as `dist/conindex_arm64`.

| Engine | Binary Size | Live `CNTFRQ_EL0` | Median Compute | IQR | Speedup vs. Python | Max Abs Error (Indices / Gini) | Max Abs Error (Decomp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON** (`dist/conindex_arm64`) | **16,635 B** | `24,000,000 Hz` | **`142.69 ms`** | `9.39 ms` | **`9.11x`** (`3.90x` vs Scalar-C, `0.97x` vs NEON-C) | `1.30e-15` / `3.77e-15` | `3.06e-13` |
| **NEON-C** (`clang -O3 -mcpu=native`, algorithm-matched) | 34,480 B | `1,000,000,000 Hz` | **`137.72 ms`** | `16.72 ms` | **`9.44x`** (`4.04x` vs Scalar-C) | `1.32e-15` / `3.77e-15` | `3.06e-13` |
| **Scalar-C** (`clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 34,200 B | `1,000,000,000 Hz` | `556.07 ms` | `86.81 ms` | `2.34x` | `8.63e-15` / `8.88e-15` | `1.24e-13` |
| **Python Reference Oracle** (`numpy`/`scipy`) | — | — | `1,300.43 ms` | `18.06 ms` | `1.00x` | Reference | Reference |

> **Historical Pre-Remediation Baseline Transparency (M4):** Before the Track-5 fair-C remediation added `-mcpu=native` and ported the three algorithmic fusions into `baselines/c/conindex_c_simd.c`, the original unfused `NEON-C` (`clang -O3` without `-mcpu=native`) ran in `247.66 ms` vs. `136.59 ms` for `dist/conindex_arm64` (`1.81x`), `537.14 ms` for `Scalar-C` (`3.93x`), and `1,337.75 ms` for Python (`9.79x`). Removing those four handicaps eliminated the entire `1.81x` gap and flipped the ratio to `0.97x` on Apple M4 (`137.72 ms` vs. `142.69 ms`; quiet-run samples `132.9–134.8 ms` vs. `136.8–136.9 ms`) and `0.971x` on Apple M5 Max (`112.45 ms` vs. `115.78 ms`).

> **Apple M4 `CNTFRQ_EL0` Note:** On macOS 26 (Apple M4), XNU scales `CNTFRQ_EL0`/`CNTVCT_EL0` based on each binary's `LC_BUILD_VERSION` SDK target: `dist/conindex_arm64` (macOS 14.0 target) reads `24 MHz` while `clang`-compiled binaries (macOS 26 SDK) read `1 GHz`. Recording live `CNTFRQ_EL0` inside every binary's output header yields exact cross-binary agreement (`143.48 ms` total internal vs. `146.37 ms` process wall time for `conindex_arm64`).

---

## Core Mathematical Specification

1. **Single-Sort Tie-Averaged Fractional Midrank (`R_i`):**
   Sorts all $N$ observations once in ascending socioeconomic rank $s_i$ using a deterministic bottom-up stable mergesort (`O(N log N)`), grouping exact IEEE-754 ties $[a, b)$ with cumulative weight below $W_{\text{below}}$ and tie-group weight $W_{\text{tie}}$:
   $$R_i = \frac{W_{\text{below}} + 0.5\,W_{\text{tie}}}{W}, \qquad d_i = R_i - 0.5, \qquad \sum_{i=0}^{N-1} w_i d_i = 0.$$
2. **Concentration Indices (O'Donnell et al. 2016 `conindex`, Wagstaff 2005, Erreygers 2009):**
   $$C = \frac{2}{W \mu} \sum_{i=0}^{N-1} w_i y_i d_i, \qquad W_C = \frac{C}{1 - \mu}, \qquad E_C = 4 \mu C = \frac{8}{W} \sum_{i=0}^{N-1} w_i y_i d_i.$$
3. **Weighted Expenditure Gini & Rockafellar–Uryasev (2000) Expected Shortfall:**
   Pre-sorting each non-negative expenditure variable $x_i$ once yields self-ranked midranks $d_i^{(x)}$, exact weighted Gini $G = \frac{2}{W\mu_x} \sum w_i x_i d_i^{(x)}$, empirical weighted quantiles $Q_\alpha = \inf\{x : W^{-1}\sum_{x_i \le x} w_i \ge \alpha\}$ for $\alpha \in \{0.90, 0.95, 0.99\}$, and coherent tail conditional expectation:
   $$ES_\alpha = Q_\alpha + \frac{1}{W(1 - \alpha)} \sum_{i=0}^{N-1} w_i \max(x_i - Q_\alpha, 0).$$
4. **Wagstaff–van Doorslaer–Watanabe (2003) Linear Decomposition:**
   Solves WLS $(Z^\top \operatorname{diag}(w) Z)\hat{\beta} = Z^\top \operatorname{diag}(w) y_0$ via lower Cholesky factorization (with relative pivot guard `max(1e-12 * diag, 1e-15)`), decomposing:
   $$C = \sum_{k=1}^{K} \left(\frac{\hat{\beta}_k \bar{z}_k}{\mu_0}\right) C_k + \frac{GC_\varepsilon}{\mu_0}.$$
5. **Stratified-Cluster Rao–Wu–Yue (1992) PSU Bootstrap Without Re-Sorting (`B = 2,000`):**
   In each stratum $h$ with $n_h \ge 2$ PSUs, draws $m_h = n_h - 1$ PSUs with replacement using SplitMix64 + ARM64 `UMULH` near-unbiased range reduction (modulo bias $< 5 / 2^{64}$ for $n_h \le 5$), setting non-negative rescaling multiplier $\gamma_{h,j} = \frac{n_h}{n_h - 1} m^*_{h,j}$. Reweighting the pre-sorted income and expenditure arrays computes tie-averaged midranks, all 6 outcomes (`C`, `W_C`, `E_C`), Gini, `Q_90/95/99`, and `ES_90/95/99` in **`O(N)` per draw without ever re-sorting**.

---

## Architecture & Hardened Verification

- **Raw Mach-O Emitter (`silicon/macho.py`, `silicon/arm64.py`, `silicon/codegen.py`):** 2,208 instructions (`8,832 B` `__TEXT,__text`, `136 B` `__TEXT,__const`, `251 B` inline SHA-256 `LC_CODE_SIGNATURE`, total `16,635 B`). Retains only the required `/usr/lib/libSystem.B.dylib` `LC_LOAD_DYLIB` entry with zero imported symbols (`nm -u` empty). Enforces strict Apple Darwin ARM64 ABI hygiene: `x18`/`w18` forbidden, `x29` reserved exclusively as frame pointer in function prologues/epilogues, `SP` strictly separated from `XZR`, and 68 genuine NEON `.2d` opcodes (`fadd.2d`, `fsub.2d`, `fmul.2d`, `fmla.2d`, `fmax.2d`, `dup.2d`, `faddp.2d`) paired with post-index `LDP`/`STP`.
- **I/O, Safety & Numerical Hardening:**
  - Private input copy via `read()` into anonymous `mmap` (zero mutable `mmap` TOCTOU).
  - 64-bit strata PSU cursor with strict pre-addition overflow guard (`nh > P - cursor`) across ARM64, NEON-C, and Scalar-C.
  - Summation-order-immune Wagstaff binary endpoint guard (verifies exact weighted `y < 1` when `1 - μ <= 1e-12`).
  - Output opened **without `O_TRUNC`**, checked via `fstat64` (stat failure exits `10`; `(st_dev, st_ino)` alias against input exits `9` on same path, symlink, and hardlink while leaving input byte-for-byte intact) before calling `ftruncate`, with checked `write()` and checked `close()` return codes (`10` on error).
  - Explicit IEEE-754 exponent-mask finiteness guard (`0x7FF0000000000000`) rejecting both `NaN` and `±Inf` on every input double (`11`) and every computed output double (`18`).
  - Deterministic exit codes across all three binaries (`conindex_arm64`, `conindex_c_simd`, `conindex_c`):
    - **Verified by pytest across all three binaries:** `0` OK, `2` usage, `3` open input, `4` stat/regular/short input, `5` magic/dims/size mismatch, `8` open output, `9` output aliases input (same path, symlink, hardlink), `10` output stat/truncate/write/close error, `11` non-finite/domain violation, `12` zero mean (continuous or all-0 binary), `13` degenerate all-1 binary (`μ = 1`), `14` all-equal income, `15` invalid/sparse/overflowing strata, `16` sparse bootstrap draw, `17` singular WLS design matrix, `18` non-finite output.
    - **OS-level fault codes (implemented identically, not fault-injected in pytest):** `6` allocation failure (`mmap`/`malloc`), `7` input `read()` error/unexpected EOF.

---

## Scope, Limitations & Where We Lose

1. **Wagstaff vs. Erreygers Normative Value Judgments:** For bounded binary health variables, `W_C` and `E_C` embed different invariance axioms (relative vs. absolute inequality under equi-proportionate or equal-addition shifts, Kjellsson & Gerdtham 2013). On MEPS 2024, `E_C` cleanly separates `fair_poor_health` above `uninsured` (paired 95% CI `[-0.0541, -0.0181]`), whereas `W_C` places `uninsured` first only as a non-separated point estimate (paired 95% CI `[-0.0731, +0.0351]`). Reporting only one index is misleading; this engine always outputs both alongside raw `C` and prevalence `μ`.
2. **`any_chronic` Age-Applicability & Missing Coding:** Under AHRQ HC-256, `HIBPDX`, `ARTHDX`, `CHDDX`, and `CANCERDX` are asked only of adults (`AGELAST >= 18`), while `DIABDX_M18` and `ASTHDX` cover all ages. In the full-population pack, inapplicable/missing codes (`< 0`) are coded `0` (`3,164` of `3,556` under-18s and `21` respondents across all ages with no valid yes/no flag across all six questions). Because children carry `21.43%` of survey weight and lower poverty ratios on average, the all-ages `any_chronic` index (`C = -0.0007`) blends two age definitions; restricting to adults `18+` (`N = 15,078`) yields `53.90%` prevalence and `C = -0.0227` (`W_C = -0.0492`, `E_C = -0.0489`). Because `any_chronic` also enters the WDW regression of `fair_poor_health`, its `+0.1%` all-ages share reflects this blended covariate definition.
3. **Midrank Ties & Zero/Negative Incomes:** MEPS 2024 `POVLEV24` contains 583 persons tied at `0.0` and 10 persons with negative family income (business/farm losses). Fractional midranks assign exact tie-averaged ranks without arbitrary tie-breaking, and `ln_pov_pos = log1p(max(POVLEV24, 0)/100)` floors negative poverty ratios at zero in the decomposition covariate while preserving the true continuous negative ordering in `R_i`. Negative-income households with substantial net wealth are ranked at the very bottom — a known limitation of annual income vs. wealth/consumption rankings.
4. **MEPS Survey Scope:** AHRQ MEPS HC-256 covers the U.S. **civilian noninstitutionalized population** only; it excludes nursing-home residents, long-term care institutional populations, active-duty military, and incarcerated individuals (populations with disproportionately high catastrophic spending and poor health). Complete-case filtering drops 49 positive-weight respondents lacking valid `RTHLTH53`/`42`/`31` (0.26% of `PERWT24F > 0`).
5. **Associative Decomposition, Not Causal Mediation:** The Wagstaff–van Doorslaer–Watanabe (2003) linear decomposition is an exact descriptive accounting identity built on weighted OLS (`LPM`). For example, `public_only_ins` accounts for `+26.5%` of `fair_poor_health` inequality largely due to Medicaid/Medicare disability eligibility and adverse selection — not because public insurance causes worse health. Causal mediation requires quasi-experimental identification, not WLS decomposition.
6. **Where We Lose & Fair-C Attribution vs. NEON-C:**
   - **Platform lock-in:** `dist/conindex_arm64` targets macOS Apple Silicon (`arm64` Mach-O) only; `baselines/c/conindex_c*.c` provide portable C fallback via `#if defined(__aarch64__)`.
   - **Single-threaded & fixed-width:** Both `conindex_arm64` and `conindex_c_simd` run single-threaded (`N = 18,634, B = 2,000` finishes in `~138–143 ms` on M4 and `~112–116 ms` on M5 Max). For `N > 10^6` or `B > 20,000`, multi-threaded C/Rust parallelizing independent bootstrap draws across Apple Silicon P-cores (using pre-seeded SplitMix64 streams per thread) would outrun our single-core kernel by ~4–8x.
   - **Fair-C Parity Resolution (`1.81x` → `0.97x` M4 / `0.971x` M5 Max):** The earlier `1.81x` gap (`136.59 ms` vs. `247.66 ms` on M4; `115.78 ms` vs. `209.99 ms` on M5 Max) came from four handicaps in the original C baseline: missing `-mcpu=native` in `scripts/verify.sh` plus three algorithmic fusions implemented only in `dist/conindex_arm64` — (a) fusing `wd = w * d` directly into tie-averaged midrank (`compute_centered_midrank_wd_neon`, zero `d_buf`), (b) fusing single-pass tie-group expenditure Gini + `Q_90/95/99` (`tail_gini_and_q_neon`, zero `d`/`wd` writes), and (c) blocking 3 outcomes simultaneously across 12 independent FP64 NEON accumulators (`neon_conc_dot_3`, cutting `wb`/`wd` loads by 3x). Porting those exact three fusions into `baselines/c/conindex_c_simd.c` with `clang -O3 -mcpu=native` (strict IEEE-754) flipped the benchmark to parity / slight LLVM win (**`0.97x`** on M4, **`0.971x`** on M5 Max) with identical Class-A parity (`max_abs = 1.16e-10`, `max_rel = 4.37e-14` vs. `dist/conindex_arm64` across all 175 output doubles).

---

## Reproducing & Running Verification

```bash
# 1. On a fresh clone (raw AHRQ MEPS files are gitignored), download from meps.ahrq.gov,
#    rebuild the binary pack, and verify fail-closed against committed data/manifest.json:
python3 scripts/fetch_data.py --refresh

#    Or, once data files are present, run offline read-only exact-set manifest verification:
python3 scripts/fetch_data.py --verify
#    (Updating data/manifest.json pins after an intentional upstream change requires --repin)

# 2. Run all 6 verification gates (hygiene + LF, manifest, rebuild, codesign/nm/otool, ruff + pytest, receipt + README sync)
bash scripts/verify.sh

# 3. Re-run interleaved benchmarks & regenerate figures from data/benchmark_results.json
.venv/bin/python scripts/benchmark.py
.venv/bin/python scripts/generate_charts.py
```

---

## References

- AHRQ (2026). *MEPS HC-256: 2024 Full Year Consolidated Data File*. Agency for Healthcare Research and Quality.
- Erreygers, G. (2009). Correcting the Concentration Index. *Journal of Health Economics*, 28(2), 504–515.
- Kjellsson, G., & Gerdtham, U.-G. (2013). On correcting the concentration index for binary variables. *Journal of Health Economics*, 32(3), 659–670.
- O'Donnell, O., O'Neill, S., Van Ourti, T., & Walsh, B. (2016). `conindex`: Estimation of concentration indices. *The Stata Journal*, 16(1), 112–138.
- Rao, J. N. K., Wu, C. F. J., & Yue, K. (1992). Some recent work on resampling methods for complex surveys. *Survey Methodology*, 18(2), 209–217.
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–42.
- Wagstaff, A. (2005). The bounds of the concentration index when the variable of interest is binary, with an application to immunization inequality. *Health Economics*, 14(4), 429–432.
- Wagstaff, A., van Doorslaer, E., & Watanabe, N. (2003). On decomposing the causes of health sector inequalities with an application to malnutrition inequalities in Vietnam. *Journal of Econometrics*, 112(1), 207–223.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (`conindex-silicon` — `RECLASSIFIED_PARITY`):** **No for raw compute throughput once C uses the same algorithm and `-mcpu=native` (`0.971×` on M5 Max, `0.97×` on M4 — LLVM/C slightly beats hand-emitted ARM64 by ~3%); yes only as a zero-dependency 16.6 KB raw Mach-O artifact study.** The original published **`1.81×`** lead (`136.59 ms` vs. `247.66 ms` on M4; `115.78 ms` vs. `209.99 ms` on M5 Max) was an **algorithmic fusion + compiler-flag asymmetry**, not an LLVM register-spill limitation (and the earlier suite note claiming "4-replicate accumulation" was incorrect: `silicon/codegen.py:2132` processes 1 bootstrap draw per iteration, not 4). Specifically, four stacked handicaps slowed the original C baseline: (1) `scripts/verify.sh` omitted `-mcpu=native`; (2) unfused 2-pass `compute_centered_midrank_neon` + `neon_precompute_wd` wrote and re-read `d_buf[N]` instead of fusing into 1 pass (`fn_centered_midrank_wd`); (3) 1-outcome dot accumulation reloaded `wb_buf`/`wd_buf` `M = 6` times per draw instead of 3-outcome register blocking (`fn_neon_conc_dot_3`, 12 NEON accumulators); and (4) 4 separate passes for tail Gini + `Q_90/95/99` instead of 1 tie-group pass (`fn_tail_gini_and_q`). Fixing all four in strict IEEE-754 C (`clang -O3 -mcpu=native -Wall -Wextra -Werror`, zero `-ffast-math`, zero inline compute asm) brings C to **`112.45 ms` vs. `115.78 ms` (`0.971×`)** on Apple M5 Max and **`137.72 ms` vs. `142.69 ms` (`0.97×`)** on Apple M4 with identical parity vs. `dist/conindex_arm64` (`max_abs = 1.16e-10`, `max_rel = 4.37e-14` across 175 output doubles). For production, cross-platform (`x86_64`/Linux), or multi-threaded deployments, C (`<arm_neon.h>`) or Rust (`std::arch::aarch64`) is strictly preferable.

| Comparison Dimension | Raw ARM64+NEON (`dist/conindex_arm64`) | Fair Algorithm-Matched NEON-C (`-O3 -mcpu=native`) | Original Published Unfused NEON-C (`-O3`, no `-mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Live Apple M4** (`meps2024_b2000`, 11 reps, current receipt) | `142.69 ms` (`1.00×`) | **`137.72 ms`** (**`0.97×`** — C faster by 3.5%) | `247.66 ms` (`1.81×` vs. `136.59 ms` pre-remediation M4) | `556.07 ms` (`3.90×`) | `1,300.43 ms` (`9.11×` vs. Python NumPy/SciPy) |
| **Verified Apple M5 Max Fair-C Re-Audit** (`meps2024_b2000`, 7 reps, Track 5) | `115.78 ms` (`1.00×`) | **`112.45 ms`** (**`0.971×`** — **`RECLASSIFIED_PARITY`**; `max_abs = 1.16e-10`, `max_rel = 4.37e-14`, 175 doubles) | `209.99 ms` (`1.814×` live unpatched `orig_c_simd`) | — | — |
| **Binary Footprint & Imports** | **`16,635 B`**, `68` NEON `.2d` ops, **`0` libc/libm imports** | `34,480 B` (`clang`/LLVM; same backend as `rustc`) | `34,400 B` (`clang`/LLVM) | `34,200 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), strict IEEE-754, trivial `rayon`/`pthread` | Cross-platform; unfused baseline | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` matched NEON-C baselines):* after live Track-5 algorithmic fair-C re-auditing of all 9 previously published `ARM64_CLEAR_WIN` (`>= 1.20×`) repos on Apple M5 Max (`clang -O3 -mcpu=native`, strict IEEE-754), **`0 / 9` clear wins survive above `1.05×`** — shifting the suite median from `1.005×` → **`0.990×`**, geometric mean from `1.025×` → **`0.957×`**, IQR from `[0.925×, 1.113×]` → **`[0.910×, 1.030×]`**, `>= 1.20×` clear wins from `9` → **`0`**, modest wins `1.10×–1.19×` = `10`, ties `0.95×–1.09×` = `28`, and LLVM wins `< 0.95×` = `24`. Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, fusing passes, and writing explicit 128-bit NEON vectorization** — all of which standard C or Rust captures with full portability and parity (or better) against hand-emitted ARM64 machine code.
