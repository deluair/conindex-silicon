![conindex-silicon](assets/header.jpg)

# conindex-silicon

**Raw Apple Silicon ARM64+NEON Income-Related Health Inequality & Catastrophic Spending Tail Engine**

A standalone **16,635-byte** macOS ARM64 Mach-O executable (`dist/conindex_arm64`) emitted directly from Python with **zero `clang`, zero assembler, zero linker, and zero `libc`/`libm` imports** (direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`, 33 genuine NEON `.2d` vector instructions). Implements the full health-economics inequality stack — `Stata conindex` / `R rineq` / `R convey` — evaluated on the primary-source **AHRQ MEPS 2024 Full-Year Consolidated Public Use File (HC-256)** (`N = 18,634` persons, 105 variance strata, 264 PSUs, `B = 2,000` Rao-Wu PSU bootstrap replicates).

![Benchmark and MEPS 2024 Empirical Results](assets/conindex_benchmark.png)

---

## Key Empirical Findings (AHRQ MEPS 2024 HC-256)

Analytic sample: **18,634** U.S. civilian noninstitutionalized persons with positive full-year weight (`PERWT24F > 0`, weighted population **338,864,218.9**) and valid perceived health status (`RTHLTH53`/`42`/`31`), ranked by continuous family poverty ratio (`POVLEV24`, 7,185 unique values including 583 ties at `0.0` and 10 negative family incomes). All standard errors and 95% confidence intervals come from **2,000 stratified-cluster Rao-Wu-Yue (1992) PSU bootstrap draws** across all 105 `VARSTR` strata and 264 `(VARSTR, VARPSU)` clusters without re-sorting.

### 1. Concentration Index Family & Wagstaff vs. Erreygers Ranking Reversal

| Outcome (ranked by `POVLEV24`) | Weighted Mean | Kakwani/O'Donnell `C` (SE) | 95% Rao-Wu CI for `C` | Wagstaff `W_C` (SE) | Erreygers `E_C` (SE) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fair/Poor Health** (`RTHLTH ∈ {4,5}`) | `11.04%` | `-0.2384` (`0.0130`) | `[-0.2642, -0.2133]` | `-0.2681` (`0.0146`) | **`-0.1053`** (`0.0063`) |
| **Uninsured All Year** (`INSCOV24 = 3`) | `6.43%` | `-0.2685` (`0.0232`) | `[-0.3138, -0.2236]` | **`-0.2869`** (`0.0245`) | `-0.0691` (`0.0065`) |
| **Any ER Visit** (`ERTOT24 > 0`) | `14.00%` | `-0.1216` (`0.0129`) | `[-0.1476, -0.0969]` | `-0.1414` (`0.0149`) | `-0.0681` (`0.0071`) |
| **Any Diagnosed Chronic Cond.** | `44.54%` | `-0.0007` (`0.0066`) | `[-0.0133, +0.0124]` | `-0.0013` (`0.0120`) | `-0.0013` (`0.0118`) |
| **Total Healthcare Exp.** (`TOTEXP24`) | `$8,348.82` | `+0.0474` (`0.0138`) | `[+0.0207, +0.0749]` | — | — |
| **Out-of-Pocket Exp.** (`TOTSLF24`) | `$1,118.22` | `+0.2300` (`0.0164`) | `[+0.1983, +0.2616]` | — | — |

- **Live Wagstaff vs. Erreygers Reversal:** Under **Wagstaff (`W_C = C / (1 - μ)`)**, `uninsured` (`-0.2869`) ranks *more* pro-poor concentrated than `fair_poor_health` (`-0.2681`). Under **Erreygers (`E_C = 4 μ C`)**, `fair_poor_health` (`-0.1053`, 95% CI `[-0.1175, -0.0930]`) is **52% more unequal** than `uninsured` (`-0.0691`, 95% CI `[-0.0815, -0.0562]`) because Erreygers weights absolute prevalence differences maximally at `μ = 0.5` whereas Wagstaff amplifies relative disparities at low prevalence (`μ = 6.43%`).
- **Spending Gradient:** Total healthcare spending (`TOTEXP24`) is mildly pro-rich (`C = +0.0474`), whereas out-of-pocket spending (`TOTSLF24`) is strongly pro-rich (`C = +0.2300`), reflecting Medicaid/public cost-sharing protection at the bottom of the income distribution alongside commercial deductibles and discretionary spending at the top.

### 2. Weighted Expenditure Gini & Catastrophic Spending Tail (`Q_α`, `ES_α`)

| Expenditure Variable | Mean | Weighted Gini `G` (SE) | `Q_90` / `ES_90` | `Q_95` (SE) | `ES_95` (SE) | `Q_99` / `ES_99` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total (`TOTEXP24`)** | `$8,348.82` | `0.7845` (`0.0049`) | `$19,908` / `$54,789` | `$36,588` (`$991`) | `$82,965` (`$3,397`) | `$100,449` / `$187,237` |
| **Out-of-Pocket (`TOTSLF24`)** | `$1,118.22` | `0.8011` (`0.0056`) | `$2,712` / `$7,390` | `$4,722` (`$160`) | `$11,236` (`$535`) | `$11,912` / `$28,071` |

The top 1% of total spenders exceed `$100,449` and average **`$187,237`** (`22.4x` the population mean). Out-of-pocket spending is even more concentrated (`G = 0.8011`, 95% CI `[0.7901, 0.8118]`) than total expenditure (`G = 0.7845`, 95% CI `[0.7746, 0.7934]`).

### 3. Wagstaff–van Doorslaer–Watanabe (2003) Linear Decomposition of Fair/Poor Health

Exact WLS decomposition of `fair_poor_health` (`C = -0.23844943`, intercept `β_0 = +0.04156`): accounting identity error `|Σ_k (β_k x̄_k / μ) C_k + GC_ε / μ - C| = 1.05e-15`.

| Covariate | WLS `β_k` | Mean `x̄_k` | Elasticity `η_k` | Covariate `C_k` | Contribution `η_k C_k` | Share of `C` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ln_pov_pos` (`log1p(max(POVLEV24,0)/100)`) | `-0.05805` | `1.5153` | `-0.7966` | `+0.2437` | `-0.19412` | **`+81.4%`** |
| `public_only_ins` (`INSCOV24 = 2`) | `+0.06150` | `0.2877` | `+0.1602` | `-0.3944` | `-0.06318` | **`+26.5%`** |
| `age_decades` (`AGELAST / 10`) | `+0.03881` | `3.9965` | `+1.4047` | `+0.0316` | `+0.04437` | `-18.6%` |
| `age_decades_sq` (`(AGELAST / 10)²`) | `-0.00304` | `21.4185` | `-0.5888` | `+0.0324` | `-0.01908` | `+8.0%` |
| `uninsured` (`INSCOV24 = 3`) | `+0.00739` | `0.0643` | `+0.0043` | `-0.2685` | `-0.00116` | `+0.5%` |
| `female` (`SEX = 2`) | `+0.00392` | `0.5075` | `+0.0180` | `-0.0304` | `-0.00055` | `+0.2%` |
| `any_chronic` (6 diagnosed conditions) | `+0.10459` | `0.4454` | `+0.4218` | `-0.0007` | `-0.00030` | `+0.1%` |
| **Residual (`GC_ε / μ`)** | — | — | — | — | `-0.00443` | **`+1.9%`** |

---

## Performance & Class A Accuracy

Measured on **Apple M4** (`macOS 26.7.5`, `Apple clang 21.0.0`, Python `3.14.11`, NumPy `2.5.5`), 2 warmup reps + 11 interleaved measured reps (rotating execution order each rep) for compiled binaries and 5 reps for the NumPy/SciPy reference oracle. Timings use live hardware `CNTVCT_EL0` divided by per-binary live `CNTFRQ_EL0` with overflow-safe integer nanosecond conversion.

| Engine | Binary Size | Live `CNTFRQ_EL0` | Median Compute | IQR | Speedup vs. Python | Max Abs Error (Indices / Gini) | Max Abs Error (Decomp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON** (`dist/conindex_arm64`) | **16,635 B** | `24,000,000 Hz` | **`285.89 ms`** | `0.56 ms` | **`4.61x`** (`1.87x` vs Scalar-C, `1.35x` vs NEON-C) | `2.03e-15` / `4.22e-15` | `3.06e-13` |
| **NEON-C** (`clang -O3`, `<arm_neon.h>`) | 34,304 B | `1,000,000,000 Hz` | `386.70 ms` | `0.68 ms` | `3.41x` (`1.39x` vs Scalar-C) | `1.50e-15` / `2.66e-15` | `9.77e-13` |
| **Scalar-C** (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) | 34,200 B | `1,000,000,000 Hz` | `536.04 ms` | `2.38 ms` | `2.46x` | `8.63e-15` / `8.88e-15` | `1.24e-13` |
| **Python Reference Oracle** (`numpy`/`scipy`) | — | — | `1,318.54 ms` | `2.20 ms` | `1.00x` | Reference | Reference |

> **Apple M4 `CNTFRQ_EL0` Note:** On macOS 26 (Apple M4), XNU scales `CNTFRQ_EL0`/`CNTVCT_EL0` based on each binary's `LC_BUILD_VERSION` SDK target: `dist/conindex_arm64` (macOS 14.0 target) reads `24 MHz` while `clang`-compiled binaries (macOS 26 SDK) read `1 GHz`. Recording live `CNTFRQ_EL0` inside every binary's output header yields exact cross-binary agreement (`286.44 ms` total internal vs `289.52 ms` process wall time for `conindex_arm64`).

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
   In each stratum $h$ with $n_h \ge 2$ PSUs, draws $m_h = n_h - 1$ PSUs with replacement using SplitMix64 + ARM64 `UMULH` unbiased range reduction, setting non-negative rescaling multiplier $\gamma_{h,j} = \frac{n_h}{n_h - 1} m^*_{h,j}$. Reweighting the pre-sorted income and expenditure arrays computes tie-averaged midranks, all 6 outcomes (`C`, `W_C`, `E_C`), Gini, `Q_90/95/99`, and `ES_90/95/99` in **`O(N)` per draw without ever re-sorting**.

---

## Architecture & Hardened Verification

- **Raw Mach-O Emitter (`silicon/macho.py`, `silicon/arm64.py`, `silicon/codegen.py`):** 2,052 instructions (`8,208 B` `__TEXT,__text`, `136 B` `__TEXT,__const`, `251 B` inline SHA-256 `LC_CODE_SIGNATURE`, total `16,635 B`). Strict register hygiene prohibits `x18`/`w18`, separates `SP` from `XZR`, and emits 33 verified NEON `.2d` opcodes (`fadd.2d`, `fsub.2d`, `fmul.2d`, `fmla.2d`, `fmax.2d`, `dup.2d`, `faddp.2d`).
- **I/O & Numerical Hardening:**
  - Private input copy via `read()` into anonymous `mmap` (zero mutable `mmap` TOCTOU).
  - Output opened **without `O_TRUNC`**, checked via `fstat64` `(st_dev, st_ino)` aliasing against input before calling `ftruncate` (rejects self-overwrite and symlink/hardlink aliases with exit code `9` while leaving input byte-for-byte intact).
  - Explicit IEEE-754 exponent-mask finiteness guard (`0x7FF0000000000000`) rejecting both `NaN` and `±Inf` on every input double (`11`) and every computed output double (`18`).
  - Deterministic exit codes verified across all three binaries (`conindex_arm64`, `conindex_c_simd`, `conindex_c`): `0` OK, `2` usage, `3` open input, `4` stat/regular/short input, `5` magic/dims/size mismatch, `8` open output, `9` output aliases input, `11` non-finite/domain violation, `12` zero mean, `13` degenerate binary (`μ ∈ {0, 1}`), `14` all-equal income, `15` sparse strata (`n_h < 2`), `16` sparse bootstrap draw, `17` singular WLS design matrix, `18` non-finite output.

---

## Scope, Limitations & Where We Lose

1. **Wagstaff vs. Erreygers Normative Value Judgments:** For bounded binary health variables, `W_C` and `E_C` embed fundamentally different invariance axioms (relative vs. absolute inequality under equi-proportionate or equal-addition shifts, Kjellsson & Gerdtham 2013). As shown on MEPS 2024 above, they reverse the inequality ranking between `uninsured` and `fair_poor_health`. Reporting only one index is misleading; this engine always outputs both alongside raw `C` and prevalence `μ`.
2. **Midrank Ties & Zero/Negative Incomes:** MEPS 2024 `POVLEV24` contains 583 persons tied at `0.0` and 10 persons with negative family income (business/farm losses). Fractional midranks assign exact tie-averaged ranks without arbitrary tie-breaking, and `ln_pov_pos = log1p(max(POVLEV24, 0)/100)` floors negative poverty ratios at zero in the decomposition covariate while preserving the true continuous negative ordering in `R_i`. Negative-income households with substantial net wealth are ranked at the very bottom — a known limitation of annual income vs. wealth/consumption rankings.
3. **MEPS Survey Scope:** AHRQ MEPS HC-256 covers the U.S. **civilian noninstitutionalized population** only; it excludes nursing-home residents, long-term care institutional populations, active-duty military, and incarcerated individuals (populations with disproportionately high catastrophic spending and poor health). Complete-case filtering drops 49 positive-weight respondents lacking valid `RTHLTH53`/`42`/`31` (0.26% of `PERWT24F > 0`).
4. **Associative Decomposition, Not Causal Mediation:** The Wagstaff–van Doorslaer–Watanabe (2003) linear decomposition is an exact descriptive accounting identity built on weighted OLS (`LPM`). For example, `public_only_ins` accounts for `+26.5%` of `fair_poor_health` inequality largely due to Medicaid/Medicare disability eligibility and adverse selection — not because public insurance causes worse health. Causal mediation requires quasi-experimental identification, not WLS decomposition.
5. **Where We Lose vs. NEON-C / General Toolchains:**
   - **Platform lock-in:** `dist/conindex_arm64` targets macOS Apple Silicon (`arm64` Mach-O) only; `baselines/c/conindex_c*.c` provide portable C fallback via `#if defined(__aarch64__)`.
   - **Single-threaded & fixed-width:** Both `conindex_arm64` and `conindex_c_simd` run single-threaded (`N = 18,634, B = 2,000` finishes in `286 ms`). For `N > 10^6` or `B > 20,000`, multi-threaded C/Rust parallelizing independent bootstrap draws across Apple Silicon P-cores (using pre-seeded SplitMix64 streams per thread) would outrun our single-core kernel by ~4–8x.
   - **Why `conindex_arm64` (`285.9 ms`) beat `NEON-C` (`386.7 ms`) here:** Our ARM64 kernel fuses `wb[i] = w[i] * mult[psu[i]]` with total-weight accumulation, precomputes `wd[i] = wb[i] * d[i]` once in 4x-unrolled NEON `.2d`, and runs a register-resident 4x-unrolled `FMLA.2D` inner loop per outcome without stack spills; a hand-tuned C version using the exact same loop fission and 4x unrolling would match `~285 ms`.

---

## Reproducing & Running Verification

```bash
# 1. Verify pinned primary-source AHRQ MEPS 2024 HC-256 manifest (read-only)
python3 scripts/fetch_data.py --verify
# (Use --refresh only if redownloading directly from meps.ahrq.gov)

# 2. Run all 6 verification gates (hygiene, manifest, rebuild, codesign/nm/otool, ruff + pytest, receipt SHA)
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
