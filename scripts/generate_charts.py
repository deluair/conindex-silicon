#!/usr/bin/env python3
"""Generate dark-mode benchmark/empirical figure and clean hero banner from benchmark_results.json.

Every plotted value and annotation is read directly from `data/benchmark_results.json`.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data" / "benchmark_results.json"
ASSETS_DIR = REPO_ROOT / "assets"

BG = "#0B0F17"
PANEL = "#121826"
GRID = "#222B3E"
TEXT = "#E6EDF7"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#FB7185"
VIOLET = "#A78BFA"


def build_benchmark_chart(data: dict) -> pathlib.Path:
    fig = plt.figure(figsize=(16.5, 5.8), dpi=220, facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.15], wspace=0.28)

    # Panel A: Interleaved Compute Latency
    ax0 = fig.add_subplot(gs[0, 0], facecolor=PANEL)
    t = data["timings"]
    arm_kb = data["binaries"]["arm64_neon"]["bytes"] / 1000.0
    labels = [
        f"Raw ARM64\n+ NEON\n({arm_kb:.1f} KB)",
        "NEON-C\n(-O3,\n-mcpu=native)",
        "Scalar-C\n(-O3 no-vec)",
        "Python\nNumPy/SciPy",
    ]
    vals = [
        t["arm64_neon"]["compute"]["median_ms"],
        t["neon_c"]["compute"]["median_ms"],
        t["scalar_c"]["compute"]["median_ms"],
        t["python_oracle"]["compute"]["median_ms"],
    ]
    colors = [CYAN, EMERALD, AMBER, ROSE]
    y_pos = np.arange(len(labels))
    bars = ax0.barh(y_pos, vals, color=colors, height=0.58, edgecolor="none")
    ax0.invert_yaxis()
    ax0.set_yticks(y_pos, labels, color=TEXT, fontsize=9.5, fontweight="bold")
    ax0.set_xlabel("Median Compute Latency (ms, lower is better)", color=MUTED, fontsize=9)
    ax0.set_title(
        "A. Kernel Latency (MEPS 2024, B = 2,000 PSU Boot)",
        color=TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax0.grid(axis="x", color=GRID, linewidth=0.7, linestyle="--")
    ax0.set_axisbelow(True)
    ax0.set_xlim(0, max(vals) * 1.44)
    ax0.tick_params(colors=MUTED, labelsize=8.5)
    for spine in ax0.spines.values():
        spine.set_color(GRID)

    base = vals[0]
    for bar, v in zip(bars, vals):
        ratio = v / base
        tag = f"{v:.1f} ms (1.00x)" if v == base else f"{v:.1f} ms ({ratio:.2f}x)"
        ax0.text(
            v + max(vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            tag,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel B: Wagstaff vs Erreygers Ranking Reversal (MEPS 2024 binary outcomes)
    ax1 = fig.add_subplot(gs[0, 1], facecolor=PANEL)
    bin_outs = [o for o in data["meps2024_results"]["outcomes"] if o["is_binary"]]
    nice_names = {
        "fair_poor_health": "Fair/Poor\nHealth",
        "any_er_visit": "Any ER\nVisit",
        "uninsured": "Uninsured\nAll Year",
        "any_chronic": "Any Chronic\nCondition",
    }
    x = np.arange(len(bin_outs))
    w_vals = [o["W_C"] for o in bin_outs]
    e_vals = [o["E_C"] for o in bin_outs]
    w_err = [
        [o["W_C"] - o["ci_lo_W"] for o in bin_outs],
        [o["ci_hi_W"] - o["W_C"] for o in bin_outs],
    ]
    e_err = [
        [o["E_C"] - o["ci_lo_E"] for o in bin_outs],
        [o["ci_hi_E"] - o["E_C"] for o in bin_outs],
    ]
    width = 0.34
    ax1.bar(
        x - width / 2,
        w_vals,
        width=width,
        color=CYAN,
        label="Wagstaff W_C",
        yerr=w_err,
        capsize=3,
        error_kw={"ecolor": TEXT, "elinewidth": 1.0},
    )
    ax1.bar(
        x + width / 2,
        e_vals,
        width=width,
        color=VIOLET,
        label="Erreygers E_C",
        yerr=e_err,
        capsize=3,
        error_kw={"ecolor": TEXT, "elinewidth": 1.0},
    )
    ax1.axhline(0.0, color=MUTED, linewidth=0.9)
    ax1.set_xticks(x, [nice_names[o["name"]] for o in bin_outs], color=TEXT, fontsize=8.8)
    ax1.set_ylabel("Concentration Index (< 0 = concentrated among poor)", color=MUTED, fontsize=8.5)
    ax1.set_title(
        "B. Wagstaff vs Erreygers (95% Rao-Wu CI)",
        color=TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax1.grid(axis="y", color=GRID, linewidth=0.7, linestyle="--")
    ax1.set_axisbelow(True)
    ax1.tick_params(colors=MUTED, labelsize=8.5)
    ax1.legend(
        frameon=True,
        facecolor=BG,
        edgecolor=GRID,
        labelcolor=TEXT,
        fontsize=8.5,
        loc="lower right",
    )
    for spine in ax1.spines.values():
        spine.set_color(GRID)

    # Panel C: Wagstaff-van Doorslaer-Watanabe Decomposition of Fair/Poor Health
    ax2 = fig.add_subplot(gs[0, 2], facecolor=PANEL)
    dec = data["meps2024_results"]["decomposition"]
    cov_labels = {
        "ln_pov_pos": "Log Poverty Ratio",
        "public_only_ins": "Public-Only Ins.",
        "age_decades": "Age (linear)",
        "age_decades_sq": "Age Squared",
        "uninsured": "Uninsured",
        "female": "Female",
        "any_chronic": "Chronic Cond.",
    }
    items = [(cov_labels[r["covariate"]], r["share_pct"]) for r in dec["covariates"]]
    items.append(("Residual (GC_eps/mu)", dec["resid_share_pct"]))
    items.sort(key=lambda kv: abs(kv[1]), reverse=True)
    c_lbls = [k for k, _ in items]
    c_sh = [v for _, v in items]
    c_cols = [ROSE if v > 0 else EMERALD for v in c_sh]
    yc = np.arange(len(c_lbls))
    bars2 = ax2.barh(yc, c_sh, color=c_cols, height=0.60)
    ax2.invert_yaxis()
    ax2.axvline(0.0, color=MUTED, linewidth=0.9)
    ax2.set_yticks(yc, c_lbls, color=TEXT, fontsize=8.5)
    ax2.set_xlabel(
        f"% Share of Concentration Among Poor (C = {dec['total_C']:.4f})",
        color=MUTED,
        fontsize=8.5,
    )
    ax2.set_title(
        "C. WDW (2003) Decomposition of Fair/Poor Health",
        color=TEXT,
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax2.grid(axis="x", color=GRID, linewidth=0.7, linestyle="--")
    ax2.set_axisbelow(True)
    ax2.set_xlim(min(c_sh) - 18, max(c_sh) + 22)
    ax2.tick_params(colors=MUTED, labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color(GRID)
    for bar, v in zip(bars2, c_sh):
        ha = "left" if v >= 0 else "right"
        dx = 2.0 if v >= 0 else -2.0
        ax2.text(
            v + dx,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.1f}%",
            va="center",
            ha=ha,
            color=TEXT,
            fontsize=8.0,
            fontweight="bold",
        )

    ds = data["dataset"]
    env = data["environment"]
    tot_t = data["meps2024_results"]["tails"][0]
    fig.suptitle(
        f"conindex-silicon | {env['cpu']} | AHRQ MEPS 2024 HC-256 (N = {ds['n']:,}, "
        f"{ds['strata']} Strata, {ds['psus']} PSUs) | TOTEXP24 Gini = {tot_t['gini']:.4f}, "
        f"Q95 = \\${tot_t['Q95']:,.0f}, ES95 = \\${tot_t['ES95']:,.0f}",
        color=TEXT,
        fontsize=11,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.14)
    out = ASSETS_DIR / "conindex_benchmark.png"
    fig.savefig(out, facecolor=BG, dpi=220)
    plt.close(fig)
    return out


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    if bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
        ] + candidates
    for p in candidates:
        if pathlib.Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_header_banner(data: dict) -> pathlib.Path:
    w, h = 1400, 420
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    # Subtle geometric grid accent
    for gx in range(0, w, 56):
        draw.line([(gx, 0), (gx, h)], fill="#111827", width=1)
    for gy in range(0, h, 56):
        draw.line([(0, gy), (w, gy)], fill="#111827", width=1)

    # Empirical MEPS 2024 Lorenz & Concentration Curves read straight from benchmark_results.json
    x0, y0, pw, ph = 920, 65, 420, 290
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill="#121826", outline="#26324A", width=2)
    draw.line([(x0 + 24, y0 + ph - 36), (x0 + pw - 24, y0 + 30)], fill="#475569", width=2)
    curves = data["meps2024_results"]["empirical_curves"]
    hp = curves["fair_poor_health_concentration"]["p"]
    hl = curves["fair_poor_health_concentration"]["L"]
    sp_p = curves["totexp_lorenz"]["p"]
    sp_l = curves["totexp_lorenz"]["L"]
    pts_health = [
        (x0 + 24 + u * (pw - 48), y0 + ph - 36 - yv * (ph - 66))
        for u, yv in zip(hp, hl)
    ]
    pts_spend = [
        (x0 + 24 + u * (pw - 48), y0 + ph - 36 - yv * (ph - 66))
        for u, yv in zip(sp_p, sp_l)
    ]
    draw.line(pts_health, fill=CYAN, width=4)
    draw.line(pts_spend, fill=ROSE, width=4)

    f_title = _load_font(56, bold=True)
    f_sub = _load_font(22, bold=False)
    f_pill = _load_font(17, bold=True)
    f_small = _load_font(15, bold=False)

    draw.text((64, 58), "conindex-silicon", fill=TEXT, font=f_title)
    draw.text(
        (64, 134),
        "Raw Apple Silicon ARM64+NEON Income-Related Health Inequality",
        fill=CYAN,
        font=f_sub,
    )
    draw.text(
        (64, 166),
        "& Catastrophic Spending Tail Engine (MEPS 2024 HC-256)",
        fill=MUTED,
        font=f_sub,
    )

    arm_info = data["binaries"]["arm64_neon"]
    sp = data["speedups"]
    arm_ms = data["timings"]["arm64_neon"]["compute"]["median_ms"]
    ds = data["dataset"]

    pills = [
        (f"{arm_info['bytes']:,} B Mach-O | 0 imports", CYAN),
        (f"{arm_info['neon_2d_opcodes']} NEON .2d Ops", EMERALD),
        (f"{arm_ms:.1f} ms ({sp['arm64_vs_python']:.2f}x vs NumPy)", AMBER),
        (f"N={ds['n']:,} | B={ds['bootstrap_reps']:,} PSU Boot", VIOLET),
    ]
    px = 64
    py = 238
    for idx, (label, col) in enumerate(pills):
        if idx == 2:
            px = 64
            py = 294
        bbox = draw.textbbox((0, 0), label, font=f_pill)
        tw = bbox[2] - bbox[0]
        draw.rounded_rectangle([px, py, px + tw + 28, py + 40], radius=8, fill="#162033", outline=col, width=2)
        draw.text((px + 14, py + 10), label, fill=TEXT, font=f_pill)
        px += tw + 44

    tot_gini = data["meps2024_results"]["tails"][0]["gini"]
    fp_c = data["meps2024_results"]["outcomes"][0]["C"]
    draw.text((x0 + 24, y0 + 16), f"Fair/Poor Health C={fp_c:.3f}", fill=CYAN, font=f_small)
    draw.text((x0 + 150, y0 + ph - 22), f"TOTEXP24 Lorenz (G={tot_gini:.3f})", fill=ROSE, font=f_small)
    draw.text(
        (64, 366),
        "Kakwani/O'Donnell C  |  Wagstaff W_C  |  Erreygers E_C  |  WDW Decomposition  |  Gini & Expected Shortfall",
        fill=MUTED,
        font=f_small,
    )

    out = ASSETS_DIR / "header.jpg"
    img.save(out, format="JPEG", quality=94)
    return out


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    p1 = build_benchmark_chart(data)
    p2 = build_header_banner(data)
    print(f"Generated {p1.relative_to(REPO_ROOT)} ({p1.stat().st_size:,} B)")
    print(f"Generated {p2.relative_to(REPO_ROOT)} ({p2.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
