/*
 * conindex_c_simd.c - Matched NEON-C baseline for conindex-silicon.
 * Compile with: clang -O3 -Wall -Wextra -Werror
 *
 * Uses explicit ARM64 NEON float64x2_t intrinsics (guarded by #if defined(__aarch64__))
 * with loop fission, 4x unrolling, register-resident NEON accumulators, pre-touched
 * workspace, identical timer boundaries, I/O format, TOCTOU guards, IEEE-754 finiteness
 * checks, and deterministic exit codes as dist/conindex_arm64 and Scalar-C.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <time.h>
#endif

enum {
    EXIT_OK = 0,
    EXIT_USAGE = 2,
    EXIT_OPEN_IN = 3,
    EXIT_STAT_IN = 4,
    EXIT_MAGIC_OR_DIMS = 5,
    EXIT_ALLOC = 6,
    EXIT_READ_IN = 7,
    EXIT_OPEN_OUT = 8,
    EXIT_ALIAS_OUT = 9,
    EXIT_TRUNC_OR_WRITE_OUT = 10,
    EXIT_NONFINITE_INPUT = 11,
    EXIT_ZERO_MEAN = 12,
    EXIT_DEGENERATE_BINARY = 13,
    EXIT_EQUAL_INCOME = 14,
    EXIT_SPARSE_STRATA = 15,
    EXIT_SPARSE_BOOT = 16,
    EXIT_SINGULAR_X = 17,
    EXIT_NONFINITE_OUTPUT = 18
};

#define MAX_M 8U
#define MAX_T 4U
#define MAX_K 16U

typedef struct {
    char magic[8];
    uint32_t n;
    uint32_t m;
    uint32_t t;
    uint32_t k;
    uint32_t h;
    uint32_t p;
    uint32_t boot_reps;
    uint32_t binary_mask;
    uint64_t seed;
    uint64_t reserved[2];
} InHeader;

typedef struct {
    char magic[8];
    uint32_t n;
    uint32_t m;
    uint32_t t;
    uint32_t k;
    uint32_t boot_reps;
    uint32_t binary_mask;
    uint64_t cntfrq_hz;
    uint64_t compute_ticks;
    uint64_t total_ticks;
    uint64_t valid_boot_draws;
} OutHeader;

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static void pretouch_buf(void *ptr, size_t nbytes) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t off = 0; off < nbytes; off += 4096) {
        p[off] = 0;
    }
    if (nbytes > 0) p[nbytes - 1] = 0;
}

static int binary_is_all_one_weighted(const double *w, const double *y, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        if (w[i] > 0.0 && y[i] < 1.0) return 0;
    }
    return 1;
}

static int read_all(int fd, void *buf, size_t nbytes) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = read(fd, p + got, nbytes - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < nbytes) {
        ssize_t w = write(fd, p + sent, nbytes - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        sent += (size_t)w;
    }
    return 0;
}

static void stable_argsort_f64(const double *keys, uint32_t *perm, uint32_t *tmp, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) perm[i] = i;
    for (uint32_t width = 1; width < n; width <<= 1) {
        for (uint32_t left = 0; left < n; left += (width << 1)) {
            uint32_t mid = left + width;
            if (mid > n) mid = n;
            uint32_t right = left + (width << 1);
            if (right > n) right = n;
            uint32_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (keys[perm[i]] <= keys[perm[j]]) {
                    tmp[k++] = perm[i++];
                } else {
                    tmp[k++] = perm[j++];
                }
            }
            while (i < mid) tmp[k++] = perm[i++];
            while (j < right) tmp[k++] = perm[j++];
        }
        memcpy(perm, tmp, (size_t)n * sizeof(uint32_t));
    }
}

static void mergesort_f64(double *vals, double *tmp, uint32_t n) {
    for (uint32_t width = 1; width < n; width <<= 1) {
        for (uint32_t left = 0; left < n; left += (width << 1)) {
            uint32_t mid = left + width;
            if (mid > n) mid = n;
            uint32_t right = left + (width << 1);
            if (right > n) right = n;
            uint32_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (vals[i] <= vals[j]) {
                    tmp[k++] = vals[i++];
                } else {
                    tmp[k++] = vals[j++];
                }
            }
            while (i < mid) tmp[k++] = vals[i++];
            while (j < right) tmp[k++] = vals[j++];
        }
        memcpy(vals, tmp, (size_t)n * sizeof(double));
    }
}

static uint32_t build_tie_groups(const double *sorted_vals, uint32_t n, uint32_t *bounds) {
    uint32_t g = 0;
    bounds[0] = 0;
    for (uint32_t i = 1; i < n; i++) {
        if (sorted_vals[i] != sorted_vals[i - 1]) {
            bounds[++g] = i;
        }
    }
    bounds[++g] = n;
    return g;
}

static double neon_sum_f64(const double *a, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        acc0 = vaddq_f64(acc0, vld1q_f64(a + i));
        acc1 = vaddq_f64(acc1, vld1q_f64(a + i + 2));
    }
    acc0 = vaddq_f64(acc0, acc1);
    double s = vaddvq_f64(acc0);
#else
    double s = 0.0;
#endif
    for (; i < n; i++) s += a[i];
    return s;
}

static double neon_gather_reweight(
    const double *restrict w_src,
    const uint32_t *restrict psu_src,
    const double *restrict mult,
    double *restrict wb_dst,
    uint32_t n
) {
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    uint32_t i = 0;
    for (; i + 3 < n; i += 4) {
        double v0 = w_src[i] * mult[psu_src[i]];
        double v1 = w_src[i + 1] * mult[psu_src[i + 1]];
        double v2 = w_src[i + 2] * mult[psu_src[i + 2]];
        double v3 = w_src[i + 3] * mult[psu_src[i + 3]];
        wb_dst[i] = v0;
        wb_dst[i + 1] = v1;
        wb_dst[i + 2] = v2;
        wb_dst[i + 3] = v3;
        acc0 += v0;
        acc1 += v1;
        acc2 += v2;
        acc3 += v3;
    }
    double tot = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; i++) {
        double v = w_src[i] * mult[psu_src[i]];
        wb_dst[i] = v;
        tot += v;
    }
    return tot;
}

static void compute_centered_midrank_neon(
    const double *restrict w,
    const uint32_t *restrict bounds,
    uint32_t n_groups,
    double *restrict d_out,
    double total_w
) {
    double inv_w = 1.0 / total_w;
    double w_below = 0.0;
    for (uint32_t g = 0; g < n_groups; g++) {
        uint32_t a = bounds[g];
        uint32_t b = bounds[g + 1];
        uint32_t len = b - a;
        if (len == 1) {
            double wt = w[a];
            d_out[a] = (w_below + 0.5 * wt) * inv_w - 0.5;
            w_below += wt;
        } else {
            double w_tie = neon_sum_f64(w + a, len);
            double d_val = (w_below + 0.5 * w_tie) * inv_w - 0.5;
            uint32_t i = a;
#if defined(__aarch64__)
            float64x2_t dv = vdupq_n_f64(d_val);
            for (; i + 3 < b; i += 4) {
                vst1q_f64(d_out + i, dv);
                vst1q_f64(d_out + i + 2, dv);
            }
            for (; i + 1 < b; i += 2) vst1q_f64(d_out + i, dv);
#endif
            for (; i < b; i++) d_out[i] = d_val;
            w_below += w_tie;
        }
    }
}

static void neon_precompute_wd(
    const double *restrict w,
    const double *restrict d,
    double *restrict wd,
    uint32_t n
) {
    uint32_t i = 0;
#if defined(__aarch64__)
    for (; i + 3 < n; i += 4) {
        vst1q_f64(wd + i, vmulq_f64(vld1q_f64(w + i), vld1q_f64(d + i)));
        vst1q_f64(wd + i + 2, vmulq_f64(vld1q_f64(w + i + 2), vld1q_f64(d + i + 2)));
    }
#endif
    for (; i < n; i++) wd[i] = w[i] * d[i];
}

/* Loop-fissioned, 4x-unrolled, register-resident NEON dot pair: (w . y, wd . y) */
static void neon_conc_dot_pair(
    const double *restrict w,
    const double *restrict wd,
    const double *restrict y,
    uint32_t n,
    double *restrict sum_wy_out,
    double *restrict sum_wyd_out
) {
    uint32_t i = 0;
#if defined(__aarch64__)
    float64x2_t wy0 = vdupq_n_f64(0.0);
    float64x2_t wy1 = vdupq_n_f64(0.0);
    float64x2_t wyd0 = vdupq_n_f64(0.0);
    float64x2_t wyd1 = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        float64x2_t vw0 = vld1q_f64(w + i);
        float64x2_t vw1 = vld1q_f64(w + i + 2);
        float64x2_t vwd0 = vld1q_f64(wd + i);
        float64x2_t vwd1 = vld1q_f64(wd + i + 2);
        float64x2_t vy0 = vld1q_f64(y + i);
        float64x2_t vy1 = vld1q_f64(y + i + 2);
        wy0 = vfmaq_f64(wy0, vw0, vy0);
        wy1 = vfmaq_f64(wy1, vw1, vy1);
        wyd0 = vfmaq_f64(wyd0, vwd0, vy0);
        wyd1 = vfmaq_f64(wyd1, vwd1, vy1);
    }
    double swy = vaddvq_f64(vaddq_f64(wy0, wy1));
    double swyd = vaddvq_f64(vaddq_f64(wyd0, wyd1));
#else
    double swy = 0.0;
    double swyd = 0.0;
#endif
    for (; i < n; i++) {
        swy += w[i] * y[i];
        swyd += wd[i] * y[i];
    }
    *sum_wy_out = swy;
    *sum_wyd_out = swyd;
}

static void neon_tail_es_accum(
    const double *restrict w,
    const double *restrict x,
    uint32_t start,
    uint32_t n,
    double qv,
    double *restrict exc_out
) {
    uint32_t i = start;
#if defined(__aarch64__)
    float64x2_t vq = vdupq_n_f64(qv);
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        float64x2_t vx0 = vld1q_f64(x + i);
        float64x2_t vx1 = vld1q_f64(x + i + 2);
        float64x2_t vw0 = vld1q_f64(w + i);
        float64x2_t vw1 = vld1q_f64(w + i + 2);
        float64x2_t d0 = vmaxq_f64(vsubq_f64(vx0, vq), vzero);
        float64x2_t d1 = vmaxq_f64(vsubq_f64(vx1, vq), vzero);
        acc0 = vfmaq_f64(acc0, vw0, d0);
        acc1 = vfmaq_f64(acc1, vw1, d1);
    }
    double exc = vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double exc = 0.0;
#endif
    for (; i < n; i++) {
        double diff = x[i] - qv;
        if (diff > 0.0) exc += w[i] * diff;
    }
    *exc_out = exc;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint32_t umulh_range(uint64_t rnd, uint32_t bound) {
    return (uint32_t)(((__uint128_t)rnd * (__uint128_t)bound) >> 64);
}

static void boot_se_ci(double *samples, double *tmp, uint32_t b, double *se_out, double *lo_out, double *hi_out) {
    if (b < 2) {
        *se_out = 0.0;
        *lo_out = 0.0;
        *hi_out = 0.0;
        return;
    }
    double mean = neon_sum_f64(samples, b) / (double)b;
    uint32_t i = 0;
#if defined(__aarch64__)
    float64x2_t vm = vdupq_n_f64(mean);
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 3 < b; i += 4) {
        float64x2_t d0 = vsubq_f64(vld1q_f64(samples + i), vm);
        float64x2_t d1 = vsubq_f64(vld1q_f64(samples + i + 2), vm);
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
    }
    double ss = vaddvq_f64(vaddq_f64(acc0, acc1));
#else
    double ss = 0.0;
#endif
    for (; i < b; i++) {
        double diff = samples[i] - mean;
        ss += diff * diff;
    }
    *se_out = sqrt(ss / (double)(b - 1));

    mergesort_f64(samples, tmp, b);
    double pos_lo = 0.025 * (double)(b - 1);
    uint32_t i_lo = (uint32_t)pos_lo;
    uint32_t i_lo1 = (i_lo + 1 < b) ? (i_lo + 1) : (b - 1);
    double f_lo = pos_lo - (double)i_lo;
    *lo_out = samples[i_lo] + f_lo * (samples[i_lo1] - samples[i_lo]);

    double pos_hi = 0.975 * (double)(b - 1);
    uint32_t i_hi = (uint32_t)pos_hi;
    uint32_t i_hi1 = (i_hi + 1 < b) ? (i_hi + 1) : (b - 1);
    double f_hi = pos_hi - (double)i_hi;
    *hi_out = samples[i_hi] + f_hi * (samples[i_hi1] - samples[i_hi]);
}

static int cholesky_solve(double *a, const double *rhs, double *sol, uint32_t p) {
    for (uint32_t i = 0; i < p; i++) {
        for (uint32_t j = 0; j <= i; j++) {
            double diag_orig = a[i * p + j];
            double s = diag_orig;
            for (uint32_t c = 0; c < j; c++) {
                s -= a[i * p + c] * a[j * p + c];
            }
            if (i == j) {
                double tol = diag_orig * 1e-12;
                if (tol < 1e-15) tol = 1e-15;
                if (s <= tol || !is_finite_f64(s)) return -1;
                a[i * p + j] = sqrt(s);
            } else {
                a[i * p + j] = s / a[j * p + j];
            }
        }
    }
    for (uint32_t i = 0; i < p; i++) {
        double s = rhs[i];
        for (uint32_t c = 0; c < i; c++) s -= a[i * p + c] * sol[c];
        sol[i] = s / a[i * p + i];
    }
    for (int i = (int)p - 1; i >= 0; i--) {
        double s = sol[i];
        for (uint32_t c = (uint32_t)i + 1; c < p; c++) s -= a[c * p + (uint32_t)i] * sol[c];
        sol[i] = s / a[(uint32_t)i * p + (uint32_t)i];
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_USAGE;

    uint64_t cntfrq = read_cntfrq();
    uint64_t t_total_start = read_cntvct();

    int fd_in = open(argv[1], O_RDONLY);
    if (fd_in < 0) return EXIT_OPEN_IN;

    struct stat st_in;
    if (fstat(fd_in, &st_in) != 0 || !S_ISREG(st_in.st_mode) || st_in.st_size < (off_t)sizeof(InHeader)) {
        close(fd_in);
        return EXIT_STAT_IN;
    }

    size_t in_size = (size_t)st_in.st_size;
    uint8_t *in_buf = (uint8_t *)malloc(in_size);
    if (!in_buf) {
        close(fd_in);
        return EXIT_ALLOC;
    }
    if (read_all(fd_in, in_buf, in_size) != 0) {
        free(in_buf);
        close(fd_in);
        return EXIT_READ_IN;
    }

    InHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (memcmp(hdr.magic, "CONIDX01", 8) != 0 || hdr.reserved[0] != 0 || hdr.reserved[1] != 0) {
        free(in_buf);
        close(fd_in);
        return EXIT_MAGIC_OR_DIMS;
    }
    uint32_t N = hdr.n, M = hdr.m, T = hdr.t, K = hdr.k, H = hdr.h, P = hdr.p, B = hdr.boot_reps;
    if (N < 2 || M < 1 || M > MAX_M || T < 1 || T > MAX_T || K < 1 || K > MAX_K || H < 1 || P < 1 || (B == 1)) {
        free(in_buf);
        close(fd_in);
        return EXIT_MAGIC_OR_DIMS;
    }

    uint64_t n_in_doubles = (uint64_t)(2 + M + T + K) * (uint64_t)N;
    uint64_t expected_size = 64ULL + 8ULL * n_in_doubles + 4ULL * (uint64_t)N + 8ULL * (uint64_t)H;
    if (expected_size != (uint64_t)in_size) {
        free(in_buf);
        close(fd_in);
        return EXIT_MAGIC_OR_DIMS;
    }

    const double *raw_doubles = (const double *)(in_buf + 64);
    const double *w_in = raw_doubles;
    const double *rank_in = w_in + N;
    const double *y_in = rank_in + N;
    const double *x_in = y_in + (size_t)M * N;
    const double *z_in = x_in + (size_t)T * N;
    const uint32_t *psu_in = (const uint32_t *)(z_in + (size_t)K * N);
    const uint32_t *s_start = psu_in + N;
    const uint32_t *s_npsu = s_start + H;

    for (uint64_t i = 0; i < n_in_doubles; i++) {
        if (!is_finite_f64(raw_doubles[i])) {
            free(in_buf);
            close(fd_in);
            return EXIT_NONFINITE_INPUT;
        }
    }
    for (uint32_t i = 0; i < N; i++) {
        if (w_in[i] <= 0.0 || psu_in[i] >= P) {
            free(in_buf);
            close(fd_in);
            return EXIT_NONFINITE_INPUT;
        }
    }
    for (uint32_t m = 0; m < M; m++) {
        if ((hdr.binary_mask >> m) & 1U) {
            const double *ym = y_in + (size_t)m * N;
            for (uint32_t i = 0; i < N; i++) {
                if (ym[i] < 0.0 || ym[i] > 1.0) {
                    free(in_buf);
                    close(fd_in);
                    return EXIT_NONFINITE_INPUT;
                }
            }
        }
    }
    for (uint32_t t = 0; t < T; t++) {
        const double *xt = x_in + (size_t)t * N;
        for (uint32_t i = 0; i < N; i++) {
            if (xt[i] < 0.0) {
                free(in_buf);
                close(fd_in);
                return EXIT_NONFINITE_INPUT;
            }
        }
    }

    /* Validate strata structure (64-bit cursor + pre-addition overflow guard) */
    uint64_t cursor = 0;
    for (uint32_t h = 0; h < H; h++) {
        uint32_t nh = s_npsu[h];
        if ((uint64_t)s_start[h] != cursor || nh == 0 || (B >= 2 && nh < 2) ||
            (uint64_t)nh > (uint64_t)P - cursor) {
            free(in_buf);
            close(fd_in);
            return EXIT_SPARSE_STRATA;
        }
        cursor += (uint64_t)nh;
    }
    if (cursor != (uint64_t)P) {
        free(in_buf);
        close(fd_in);
        return EXIT_SPARSE_STRATA;
    }

    uint32_t *perm = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *perm_tmp = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    double *w_s = (double *)malloc((size_t)N * sizeof(double));
    double *rank_s = (double *)malloc((size_t)N * sizeof(double));
    double *y_s = (double *)malloc((size_t)M * N * sizeof(double));
    double *z_s = (double *)malloc((size_t)K * N * sizeof(double));
    uint32_t *psu_s = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *inc_bounds = (uint32_t *)malloc((size_t)(N + 1) * sizeof(uint32_t));
    double *d_buf = (double *)malloc((size_t)N * sizeof(double));
    double *wb_buf = (double *)malloc((size_t)N * sizeof(double));
    double *wd_buf = (double *)malloc((size_t)N * sizeof(double));
    double *x_s = (double *)malloc((size_t)T * N * sizeof(double));
    double *wx_s = (double *)malloc((size_t)T * N * sizeof(double));
    uint32_t *psux_s = (uint32_t *)malloc((size_t)T * N * sizeof(uint32_t));
    uint32_t *x_bounds = (uint32_t *)malloc((size_t)T * (N + 1) * sizeof(uint32_t));
    uint32_t x_ngroups[MAX_T];
    double *mult = (double *)malloc((size_t)P * sizeof(double));

    size_t n_boot_series = (size_t)(3 * M + 7 * T);
    double *boot_store = (B >= 2) ? (double *)malloc(n_boot_series * B * sizeof(double)) : NULL;
    double *boot_tmp = (B >= 2) ? (double *)malloc((size_t)B * sizeof(double)) : NULL;

    size_t n_out_doubles = 1 + (size_t)M * 13 + (size_t)T * 29 + 3 + (size_t)K * 5;
    size_t out_size = 64 + 8 * n_out_doubles;
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);

    if (!perm || !perm_tmp || !w_s || !rank_s || !y_s || !z_s || !psu_s || !inc_bounds ||
        !d_buf || !wb_buf || !wd_buf || !x_s || !wx_s || !psux_s || !x_bounds || !mult || !out_buf ||
        (B >= 2 && (!boot_store || !boot_tmp))) {
        return EXIT_ALLOC;
    }

    /* Pre-touch workspace identically across all 3 binaries before compute timer */
    pretouch_buf(perm, (size_t)N * sizeof(uint32_t));
    pretouch_buf(perm_tmp, (size_t)N * sizeof(uint32_t));
    pretouch_buf(w_s, (size_t)N * sizeof(double));
    pretouch_buf(rank_s, (size_t)N * sizeof(double));
    pretouch_buf(y_s, (size_t)M * N * sizeof(double));
    pretouch_buf(z_s, (size_t)K * N * sizeof(double));
    pretouch_buf(psu_s, (size_t)N * sizeof(uint32_t));
    pretouch_buf(inc_bounds, (size_t)(N + 1) * sizeof(uint32_t));
    pretouch_buf(d_buf, (size_t)N * sizeof(double));
    pretouch_buf(wb_buf, (size_t)N * sizeof(double));
    pretouch_buf(wd_buf, (size_t)N * sizeof(double));
    pretouch_buf(x_s, (size_t)T * N * sizeof(double));
    pretouch_buf(wx_s, (size_t)T * N * sizeof(double));
    pretouch_buf(psux_s, (size_t)T * N * sizeof(uint32_t));
    pretouch_buf(x_bounds, (size_t)T * (N + 1) * sizeof(uint32_t));
    pretouch_buf(mult, (size_t)P * sizeof(double));
    if (B >= 2) {
        pretouch_buf(boot_store, n_boot_series * B * sizeof(double));
        pretouch_buf(boot_tmp, (size_t)B * sizeof(double));
    }
    pretouch_buf(out_buf, out_size);

    int rc = EXIT_OK;
    double *out_vals = (double *)(out_buf + 64);
    double *out_outcomes = out_vals + 1;
    double *out_tails = out_outcomes + (size_t)M * 13;
    double *out_decomp_hdr = out_tails + (size_t)T * 29;
    double *out_decomp = out_decomp_hdr + 3;

    uint64_t t_comp_start = read_cntvct();

    /* 1. Single sort by rank_var */
    stable_argsort_f64(rank_in, perm, perm_tmp, N);
    for (uint32_t i = 0; i < N; i++) {
        uint32_t p_idx = perm[i];
        w_s[i] = w_in[p_idx];
        rank_s[i] = rank_in[p_idx];
        psu_s[i] = psu_in[p_idx];
    }
    if (rank_s[0] == rank_s[N - 1]) {
        rc = EXIT_EQUAL_INCOME;
        goto cleanup;
    }
    for (uint32_t m = 0; m < M; m++) {
        const double *src = y_in + (size_t)m * N;
        double *dst = y_s + (size_t)m * N;
        for (uint32_t i = 0; i < N; i++) dst[i] = src[perm[i]];
    }
    for (uint32_t k = 0; k < K; k++) {
        const double *src = z_in + (size_t)k * N;
        double *dst = z_s + (size_t)k * N;
        for (uint32_t i = 0; i < N; i++) dst[i] = src[perm[i]];
    }

    uint32_t inc_ng = build_tie_groups(rank_s, N, inc_bounds);
    double total_w = neon_sum_f64(w_s, N);
    compute_centered_midrank_neon(w_s, inc_bounds, inc_ng, d_buf, total_w);
    neon_precompute_wd(w_s, d_buf, wd_buf, N);
    out_vals[0] = total_w;

    /* 2. Point estimates for M outcomes (register-resident 4x-unrolled NEON) */
    double sum_wy_arr[MAX_M];
    for (uint32_t m = 0; m < M; m++) {
        const double *ym = y_s + (size_t)m * N;
        double swy = 0.0, swyd = 0.0;
        neon_conc_dot_pair(w_s, wd_buf, ym, N, &swy, &swyd);
        sum_wy_arr[m] = swy;
        double mu = swy / total_w;
        if (mu == 0.0) {
            rc = EXIT_ZERO_MEAN;
            goto cleanup;
        }
        int is_bin = (int)((hdr.binary_mask >> m) & 1U);
        if (is_bin &&
            (mu <= 0.0 || mu >= 1.0 || ((1.0 - mu) <= 1e-12 && binary_is_all_one_weighted(w_s, ym, N)))) {
            rc = EXIT_DEGENERATE_BINARY;
            goto cleanup;
        }
        double c_val = (2.0 * swyd) / swy;
        double w_val = is_bin ? (c_val / (1.0 - mu)) : 0.0;
        double e_val = is_bin ? ((8.0 * swyd) / total_w) : 0.0;
        double *row = out_outcomes + (size_t)m * 13;
        row[0] = mu;
        row[1] = c_val;
        row[2] = w_val;
        row[3] = e_val;
    }

    /* 3. Pre-sort each expenditure tail variable once + Gini, Q_90/95/99, ES_90/95/99 */
    const double alphas[3] = {0.90, 0.95, 0.99};
    for (uint32_t t = 0; t < T; t++) {
        const double *xt_raw = x_in + (size_t)t * N;
        stable_argsort_f64(xt_raw, perm, perm_tmp, N);
        double *xs = x_s + (size_t)t * N;
        double *wx = wx_s + (size_t)t * N;
        uint32_t *psux = psux_s + (size_t)t * N;
        for (uint32_t i = 0; i < N; i++) {
            uint32_t idx = perm[i];
            xs[i] = xt_raw[idx];
            wx[i] = w_in[idx];
            psux[i] = psu_in[idx];
        }
        uint32_t *xb = x_bounds + (size_t)t * (N + 1);
        x_ngroups[t] = build_tie_groups(xs, N, xb);
        double *dx = wb_buf;
        compute_centered_midrank_neon(wx, xb, x_ngroups[t], dx, total_w);
        neon_precompute_wd(wx, dx, wd_buf, N);

        double swx = 0.0, swxd = 0.0;
        neon_conc_dot_pair(wx, wd_buf, xs, N, &swx, &swxd);
        double mu_x = swx / total_w;
        if (mu_x <= 0.0) {
            rc = EXIT_ZERO_MEAN;
            goto cleanup;
        }
        double *trow = out_tails + (size_t)t * 29;
        trow[0] = mu_x;
        trow[1] = (2.0 * swxd) / swx;

        uint32_t q_idx[3] = {N - 1, N - 1, N - 1};
        double thresh[3] = {alphas[0] * total_w, alphas[1] * total_w, alphas[2] * total_w};
        int found = 0;
        double cw = 0.0;
        for (uint32_t i = 0; i < N && found < 3; i++) {
            cw += wx[i];
            while (found < 3 && cw >= thresh[found]) {
                q_idx[found] = i;
                found++;
            }
        }
        for (int a = 0; a < 3; a++) {
            double qv = xs[q_idx[a]];
            double exc = 0.0;
            neon_tail_es_accum(wx, xs, q_idx[a], N, qv, &exc);
            trow[5 + 4 * a] = qv;
            trow[17 + 4 * a] = qv + exc / (total_w * (1.0 - alphas[a]));
        }
    }

    /* 4. Wagstaff-van Doorslaer-Watanabe (2003) Linear Decomposition of y[0] */
    {
        neon_precompute_wd(w_s, d_buf, wd_buf, N);

        uint32_t pdim = K + 1;
        double a_mat[(MAX_K + 1) * (MAX_K + 1)];
        double b_vec[MAX_K + 1];
        double beta[MAX_K + 1];
        memset(a_mat, 0, sizeof(a_mat));
        memset(b_vec, 0, sizeof(b_vec));

        const double *y0 = y_s;
        a_mat[0] = total_w;
        b_vec[0] = sum_wy_arr[0];

        for (uint32_t k1 = 0; k1 < K; k1++) {
            const double *zk1 = z_s + (size_t)k1 * N;
            neon_precompute_wd(w_s, zk1, wb_buf, N);
            double swz = neon_sum_f64(wb_buf, N);
            double swzy = 0.0, dummy = 0.0;
            neon_conc_dot_pair(wb_buf, wb_buf, y0, N, &swzy, &dummy);

            a_mat[(k1 + 1) * pdim + 0] = swz;
            a_mat[0 * pdim + (k1 + 1)] = swz;
            b_vec[k1 + 1] = swzy;

            for (uint32_t k2 = 0; k2 <= k1; k2++) {
                const double *zk2 = z_s + (size_t)k2 * N;
                double s = 0.0;
                neon_conc_dot_pair(wb_buf, wb_buf, zk2, N, &s, &dummy);
                a_mat[(k1 + 1) * pdim + (k2 + 1)] = s;
                a_mat[(k2 + 1) * pdim + (k1 + 1)] = s;
            }
        }

        if (cholesky_solve(a_mat, b_vec, beta, pdim) != 0) {
            rc = EXIT_SINGULAR_X;
            goto cleanup;
        }

        double mu_0 = out_outcomes[0];
        double sum_wdr = 0.0;
        for (uint32_t i = 0; i < N; i++) {
            double pred = beta[0];
            for (uint32_t k = 0; k < K; k++) pred += beta[k + 1] * z_s[(size_t)k * N + i];
            sum_wdr += wd_buf[i] * (y0[i] - pred);
        }
        double gc_resid = (2.0 * sum_wdr) / total_w;
        out_decomp_hdr[0] = beta[0];
        out_decomp_hdr[1] = gc_resid;
        out_decomp_hdr[2] = gc_resid / mu_0;

        for (uint32_t k = 0; k < K; k++) {
            const double *zk = z_s + (size_t)k * N;
            double swz = 0.0, swzd = 0.0;
            neon_conc_dot_pair(w_s, wd_buf, zk, N, &swz, &swzd);
            double bk = beta[k + 1];
            double xbar_k = swz / total_w;
            double elast_k = (bk * xbar_k) / mu_0;
            double ck = (xbar_k != 0.0) ? ((2.0 * swzd) / swz) : 0.0;
            double contrib_k = (2.0 * bk * swzd) / (total_w * mu_0);
            double *drow = out_decomp + (size_t)k * 5;
            drow[0] = bk;
            drow[1] = xbar_k;
            drow[2] = elast_k;
            drow[3] = ck;
            drow[4] = contrib_k;
        }
    }

    /* 5. Stratified-Cluster Rao-Wu-Yue PSU Reweighted Bootstrap WITHOUT re-sorting */
    uint64_t valid_draws = 0;
    if (B >= 2) {
        uint64_t rng_state = hdr.seed;
        for (uint32_t b = 0; b < B; b++) {
            for (uint32_t p = 0; p < P; p++) mult[p] = 0.0;
            for (uint32_t h = 0; h < H; h++) {
                uint32_t s0 = s_start[h];
                uint32_t nh = s_npsu[h];
                double scale = (double)nh / (double)(nh - 1);
                for (uint32_t r = 0; r < nh - 1; r++) {
                    uint64_t rnd = splitmix64_next(&rng_state);
                    uint32_t pick = umulh_range(rnd, nh);
                    mult[s0 + pick] += scale;
                }
            }

            /* Income-ranked pass (O(N), loop-fissioned 4x-unrolled register-resident NEON) */
            double tot_wb = neon_gather_reweight(w_s, psu_s, mult, wb_buf, N);
            if (tot_wb <= 0.0) {
                rc = EXIT_SPARSE_BOOT;
                goto cleanup;
            }
            compute_centered_midrank_neon(wb_buf, inc_bounds, inc_ng, d_buf, tot_wb);
            neon_precompute_wd(wb_buf, d_buf, wd_buf, N);
            for (uint32_t m = 0; m < M; m++) {
                const double *ym = y_s + (size_t)m * N;
                double swy = 0.0, swyd = 0.0;
                neon_conc_dot_pair(wb_buf, wd_buf, ym, N, &swy, &swyd);
                if (swy == 0.0) {
                    rc = EXIT_SPARSE_BOOT;
                    goto cleanup;
                }
                double mu_b = swy / tot_wb;
                int is_bin = (int)((hdr.binary_mask >> m) & 1U);
                if (is_bin &&
                    (mu_b <= 0.0 || mu_b >= 1.0 ||
                     ((1.0 - mu_b) <= 1e-12 && binary_is_all_one_weighted(wb_buf, ym, N)))) {
                    rc = EXIT_SPARSE_BOOT;
                    goto cleanup;
                }
                double cb = (2.0 * swyd) / swy;
                boot_store[(size_t)(3 * m + 0) * B + b] = cb;
                boot_store[(size_t)(3 * m + 1) * B + b] = is_bin ? (cb / (1.0 - mu_b)) : 0.0;
                boot_store[(size_t)(3 * m + 2) * B + b] = is_bin ? ((8.0 * swyd) / tot_wb) : 0.0;
            }

            /* Expenditure-ranked tail pass (O(N), 4x-unrolled register-resident NEON) */
            for (uint32_t t = 0; t < T; t++) {
                const double *xs = x_s + (size_t)t * N;
                const double *wx = wx_s + (size_t)t * N;
                const uint32_t *psux = psux_s + (size_t)t * N;
                const uint32_t *xb = x_bounds + (size_t)t * (N + 1);
                double tot_wbx = neon_gather_reweight(wx, psux, mult, wb_buf, N);
                compute_centered_midrank_neon(wb_buf, xb, x_ngroups[t], d_buf, tot_wbx);
                neon_precompute_wd(wb_buf, d_buf, wd_buf, N);
                double swx = 0.0, swxd = 0.0;
                neon_conc_dot_pair(wb_buf, wd_buf, xs, N, &swx, &swxd);
                if (swx <= 0.0) {
                    rc = EXIT_SPARSE_BOOT;
                    goto cleanup;
                }
                size_t base = (size_t)(3 * M + 7 * t);
                boot_store[(base + 0) * B + b] = (2.0 * swxd) / swx;

                uint32_t q_idx[3] = {N - 1, N - 1, N - 1};
                double thresh[3] = {alphas[0] * tot_wbx, alphas[1] * tot_wbx, alphas[2] * tot_wbx};
                int found = 0;
                double cw = 0.0;
                for (uint32_t i = 0; i < N && found < 3; i++) {
                    cw += wb_buf[i];
                    while (found < 3 && cw >= thresh[found]) {
                        q_idx[found] = i;
                        found++;
                    }
                }
                for (int a = 0; a < 3; a++) {
                    double qv = xs[q_idx[a]];
                    double exc = 0.0;
                    neon_tail_es_accum(wb_buf, xs, q_idx[a], N, qv, &exc);
                    boot_store[(base + 1 + (size_t)a) * B + b] = qv;
                    boot_store[(base + 4 + (size_t)a) * B + b] = qv + exc / (tot_wbx * (1.0 - alphas[a]));
                }
            }
            valid_draws++;
        }

        for (uint32_t m = 0; m < M; m++) {
            double *row = out_outcomes + (size_t)m * 13;
            boot_se_ci(boot_store + (size_t)(3 * m + 0) * B, boot_tmp, B, &row[4], &row[5], &row[6]);
            if ((hdr.binary_mask >> m) & 1U) {
                boot_se_ci(boot_store + (size_t)(3 * m + 1) * B, boot_tmp, B, &row[7], &row[8], &row[9]);
                boot_se_ci(boot_store + (size_t)(3 * m + 2) * B, boot_tmp, B, &row[10], &row[11], &row[12]);
            }
        }
        for (uint32_t t = 0; t < T; t++) {
            double *trow = out_tails + (size_t)t * 29;
            size_t base = (size_t)(3 * M + 7 * t);
            boot_se_ci(boot_store + (base + 0) * B, boot_tmp, B, &trow[2], &trow[3], &trow[4]);
            for (int a = 0; a < 3; a++) {
                boot_se_ci(boot_store + (base + 1 + (size_t)a) * B, boot_tmp, B,
                           &trow[6 + 4 * a], &trow[7 + 4 * a], &trow[8 + 4 * a]);
                boot_se_ci(boot_store + (base + 4 + (size_t)a) * B, boot_tmp, B,
                           &trow[18 + 4 * a], &trow[19 + 4 * a], &trow[20 + 4 * a]);
            }
        }
    }

    uint64_t t_comp_end = read_cntvct();

    for (size_t i = 0; i < n_out_doubles; i++) {
        if (!is_finite_f64(out_vals[i])) {
            rc = EXIT_NONFINITE_OUTPUT;
            goto cleanup;
        }
    }

    int fd_out = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (fd_out < 0) {
        rc = EXIT_OPEN_OUT;
        goto cleanup;
    }
    struct stat st_out;
    if (fstat(fd_out, &st_out) != 0) {
        close(fd_out);
        rc = EXIT_TRUNC_OR_WRITE_OUT;
        goto cleanup;
    }
    if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
        close(fd_out);
        rc = EXIT_ALIAS_OUT;
        goto cleanup;
    }
    if (ftruncate(fd_out, 0) != 0) {
        close(fd_out);
        rc = EXIT_TRUNC_OR_WRITE_OUT;
        goto cleanup;
    }

    uint64_t t_total_end = read_cntvct();
    OutHeader ohdr;
    memcpy(ohdr.magic, "CONOUT01", 8);
    ohdr.n = N;
    ohdr.m = M;
    ohdr.t = T;
    ohdr.k = K;
    ohdr.boot_reps = B;
    ohdr.binary_mask = hdr.binary_mask;
    ohdr.cntfrq_hz = cntfrq;
    ohdr.compute_ticks = t_comp_end - t_comp_start;
    ohdr.total_ticks = t_total_end - t_total_start;
    ohdr.valid_boot_draws = valid_draws;
    memcpy(out_buf, &ohdr, sizeof(ohdr));

    if (write_all(fd_out, out_buf, out_size) != 0) {
        close(fd_out);
        rc = EXIT_TRUNC_OR_WRITE_OUT;
        goto cleanup;
    }
    if (close(fd_out) != 0) {
        rc = EXIT_TRUNC_OR_WRITE_OUT;
        goto cleanup;
    }

cleanup:
    free(out_buf);
    free(boot_tmp);
    free(boot_store);
    free(mult);
    free(x_bounds);
    free(psux_s);
    free(wx_s);
    free(x_s);
    free(wd_buf);
    free(wb_buf);
    free(d_buf);
    free(inc_bounds);
    free(psu_s);
    free(z_s);
    free(y_s);
    free(rank_s);
    free(w_s);
    free(perm_tmp);
    free(perm);
    free(in_buf);
    close(fd_in);
    return rc;
}
