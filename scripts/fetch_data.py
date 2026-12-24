#!/usr/bin/env python3
"""Fetch, parse, pack, and verify AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256).

Default mode is read-only `--verify`, which enforces the exact required file inventory
and SHA-256 integrity against `data/manifest.json` without touching the network or
modifying files. Use `--refresh` to download raw primary-source files from meps.ahrq.gov,
rebuild the binary kernel input pack, and fail closed against the committed manifest pins.
Updating `data/manifest.json` pins requires explicit `--repin`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys
import urllib.request
import zipfile
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MEPS_SOURCES = {
    "h256dat.zip": "https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dat.zip",
    "h256stu.txt": "https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h256/h256stu.txt",
}

BIN_PATH = PROC_DIR / "meps2024_conindex.bin"
SUMMARY_PATH = PROC_DIR / "meps2024_summary.json"

REQUIRED_MANIFEST_FILES = frozenset(
    {
        "data/raw/h256dat.zip",
        "data/raw/h256stu.txt",
        "data/processed/meps2024_conindex.bin",
        "data/processed/meps2024_summary.json",
    }
)

# Fixed-width 1-indexed column positions verified directly against AHRQ h256stu.txt
COL_SPECS = {
    "AGELAST": (194, 195),
    "SEX": (202, 202),
    "HIBPDX": (300, 301),
    "CHDDX": (306, 307),
    "CANCERDX": (338, 340),
    "DIABDX_M18": (365, 366),
    "ARTHDX": (371, 372),
    "ASTHDX": (378, 379),
    "RTHLTH31": (438, 439),
    "RTHLTH42": (440, 441),
    "RTHLTH53": (442, 443),
    "FAMINC24": (2030, 2036),
    "POVLEV24": (2038, 2044),
    "INSCOV24": (2805, 2805),
    "TOTEXP24": (3195, 3201),
    "TOTSLF24": (3202, 3207),
    "ERTOT24": (3783, 3784),
    "PERWT24F": (4599, 4610),
    "VARSTR": (4635, 4638),
    "VARPSU": (4639, 4639),
}

OUTCOME_NAMES = [
    "fair_poor_health",
    "any_er_visit",
    "uninsured",
    "any_chronic",
    "totexp",
    "totslf",
]
OUTCOME_BINARY_MASK = 0b001111  # first 4 are binary [0, 1]

TAIL_NAMES = ["totexp", "totslf"]

COVARIATE_NAMES = [
    "ln_pov_pos",
    "age_decades",
    "age_decades_sq",
    "female",
    "public_only_ins",
    "uninsured",
    "any_chronic",
]

DEFAULT_BOOT_REPS = 2000
DEFAULT_SEED = 0x20240256C01D1E55


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "conindex-silicon/0.1 (AHRQ MEPS PUF)"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


def _slice(line: str, name: str) -> str:
    start, end = COL_SPECS[name]
    return line[start - 1 : end].strip()


def pack_conindex_input(
    *,
    w: np.ndarray,
    rank_var: np.ndarray,
    y: np.ndarray,
    x_tail: np.ndarray,
    z: np.ndarray,
    psu_id: np.ndarray,
    stratum_start: np.ndarray,
    stratum_npsu: np.ndarray,
    binary_mask: int,
    boot_reps: int,
    seed: int,
) -> bytes:
    """Serialize inputs into the exact CONIDX01 binary contract."""
    w = np.ascontiguousarray(w, dtype="<f8")
    rank_var = np.ascontiguousarray(rank_var, dtype="<f8")
    y = np.ascontiguousarray(y, dtype="<f8")
    x_tail = np.ascontiguousarray(x_tail, dtype="<f8")
    z = np.ascontiguousarray(z, dtype="<f8")
    psu_id = np.ascontiguousarray(psu_id, dtype="<u4")
    stratum_start = np.ascontiguousarray(stratum_start, dtype="<u4")
    stratum_npsu = np.ascontiguousarray(stratum_npsu, dtype="<u4")

    n = int(w.shape[0])
    m = int(y.shape[0])
    t = int(x_tail.shape[0])
    k = int(z.shape[0])
    h = int(stratum_start.shape[0])
    p = int(stratum_npsu.sum())

    assert rank_var.shape == (n,)
    assert y.shape == (m, n)
    assert x_tail.shape == (t, n)
    assert z.shape == (k, n)
    assert psu_id.shape == (n,)
    assert stratum_npsu.shape == (h,)

    header = struct.pack(
        "<8sIIIIIIIIQQQ",
        b"CONIDX01",
        n,
        m,
        t,
        k,
        h,
        p,
        boot_reps,
        binary_mask,
        seed,
        0,
        0,
    )
    assert len(header) == 64
    return b"".join(
        [
            header,
            w.tobytes(),
            rank_var.tobytes(),
            y.tobytes(),
            x_tail.tobytes(),
            z.tobytes(),
            psu_id.tobytes(),
            stratum_start.tobytes(),
            stratum_npsu.tobytes(),
        ]
    )


def build_meps_pack(zip_path: pathlib.Path, stu_path: pathlib.Path) -> dict:
    """Parse MEPS HC-256 ASCII file and emit CONIDX01 binary input + metadata summary."""
    # Cross-check column offsets directly against h256stu.txt so positions are never stale
    stu_text = stu_path.read_text(encoding="latin-1")
    for var, (s_pos, e_pos) in COL_SPECS.items():
        token = f"{var} {s_pos}-{e_pos}"
        if token not in stu_text:
            raise ValueError(f"Column spec mismatch for {var}: '{token}' not found in h256stu.txt")

    with zipfile.ZipFile(zip_path, "r") as zf:
        dat_info = zf.getinfo("h256.dat")
        dat_date = f"{dat_info.date_time[0]:04d}-{dat_info.date_time[1]:02d}-{dat_info.date_time[2]:02d}"
        with zf.open("h256.dat") as f:
            raw_lines = [ln.decode("ascii") for ln in f]

    total_rows = len(raw_lines)
    pos_weight_rows = 0

    w_list: list[float] = []
    pov_list: list[float] = []
    fam_list: list[float] = []
    y_rows: list[list[float]] = [[] for _ in OUTCOME_NAMES]
    x_rows: list[list[float]] = [[] for _ in TAIL_NAMES]
    z_rows: list[list[float]] = [[] for _ in COVARIATE_NAMES]
    stratum_psu_raw: list[tuple[int, int]] = []

    for ln in raw_lines:
        w = float(_slice(ln, "PERWT24F"))
        if w <= 0.0:
            continue
        pos_weight_rows += 1

        r53 = int(_slice(ln, "RTHLTH53"))
        r42 = int(_slice(ln, "RTHLTH42"))
        r31 = int(_slice(ln, "RTHLTH31"))
        rth = r53 if r53 in (1, 2, 3, 4, 5) else (
            r42 if r42 in (1, 2, 3, 4, 5) else (r31 if r31 in (1, 2, 3, 4, 5) else -1)
        )
        if rth < 0:
            continue

        pov = float(_slice(ln, "POVLEV24"))
        fam = float(_slice(ln, "FAMINC24"))
        tot = float(_slice(ln, "TOTEXP24"))
        slf = float(_slice(ln, "TOTSLF24"))
        er = int(_slice(ln, "ERTOT24"))
        ins = int(_slice(ln, "INSCOV24"))
        age = int(_slice(ln, "AGELAST"))
        sex = int(_slice(ln, "SEX"))
        vstr = int(_slice(ln, "VARSTR"))
        vpsu = int(_slice(ln, "VARPSU"))

        if age < 0 or sex not in (1, 2) or ins not in (1, 2, 3) or tot < 0 or slf < 0 or er < 0:
            continue

        chronic_flags = (
            int(_slice(ln, "DIABDX_M18")),
            int(_slice(ln, "HIBPDX")),
            int(_slice(ln, "ASTHDX")),
            int(_slice(ln, "ARTHDX")),
            int(_slice(ln, "CHDDX")),
            int(_slice(ln, "CANCERDX")),
        )
        any_chronic = 1.0 if 1 in chronic_flags else 0.0
        fair_poor = 1.0 if rth in (4, 5) else 0.0
        any_er = 1.0 if er > 0 else 0.0
        unins = 1.0 if ins == 3 else 0.0
        pub_ins = 1.0 if ins == 2 else 0.0
        female = 1.0 if sex == 2 else 0.0
        age_dec = age / 10.0
        ln_pov = math.log1p(max(pov, 0.0) / 100.0)

        w_list.append(w)
        pov_list.append(pov)
        fam_list.append(fam)

        y_vals = [fair_poor, any_er, unins, any_chronic, tot, slf]
        for idx, val in enumerate(y_vals):
            y_rows[idx].append(val)

        x_rows[0].append(tot)
        x_rows[1].append(slf)

        z_vals = [ln_pov, age_dec, age_dec * age_dec, female, pub_ins, unins, any_chronic]
        for idx, val in enumerate(z_vals):
            z_rows[idx].append(val)

        stratum_psu_raw.append((vstr, vpsu))

    # Build contiguous sorted stratum -> PSU mapping
    strata_map: dict[int, set[int]] = defaultdict(set)
    for vstr, vpsu in stratum_psu_raw:
        strata_map[vstr].add(vpsu)

    sorted_strata = sorted(strata_map.keys())
    stratum_start_list: list[int] = []
    stratum_npsu_list: list[int] = []
    psu_lookup: dict[tuple[int, int], int] = {}
    cursor = 0
    for s_code in sorted_strata:
        psus = sorted(strata_map[s_code])
        if len(psus) < 2:
            raise ValueError(f"Stratum {s_code} has < 2 PSUs ({len(psus)})")
        stratum_start_list.append(cursor)
        stratum_npsu_list.append(len(psus))
        for p_code in psus:
            psu_lookup[(s_code, p_code)] = cursor
            cursor += 1

    psu_ids = np.array([psu_lookup[pair] for pair in stratum_psu_raw], dtype="<u4")
    w_arr = np.array(w_list, dtype="<f8")
    pov_arr = np.array(pov_list, dtype="<f8")
    y_arr = np.array(y_rows, dtype="<f8")
    x_arr = np.array(x_rows, dtype="<f8")
    z_arr = np.array(z_rows, dtype="<f8")
    s_start = np.array(stratum_start_list, dtype="<u4")
    s_npsu = np.array(stratum_npsu_list, dtype="<u4")

    payload = pack_conindex_input(
        w=w_arr,
        rank_var=pov_arr,
        y=y_arr,
        x_tail=x_arr,
        z=z_arr,
        psu_id=psu_ids,
        stratum_start=s_start,
        stratum_npsu=s_npsu,
        binary_mask=OUTCOME_BINARY_MASK,
        boot_reps=DEFAULT_BOOT_REPS,
        seed=DEFAULT_SEED,
    )
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    BIN_PATH.write_bytes(payload)

    summary = {
        "dataset": "AHRQ MEPS 2024 Full-Year Consolidated Public Use File (HC-256)",
        "source_url": "https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-256",
        "release_vintage": f"AHRQ MEPS 2024 HC-256 (h256.dat archive date {dat_date})",
        "raw_total_records": total_rows,
        "positive_weight_records": pos_weight_rows,
        "analytic_n": len(w_list),
        "dropped_missing_rthlth": pos_weight_rows - len(w_list),
        "weighted_population": float(w_arr.sum()),
        "rank_variable": "POVLEV24",
        "rank_unique_values": len(np.unique(pov_arr)),
        "rank_zero_count": int(np.sum(pov_arr == 0.0)),
        "rank_negative_count": int(np.sum(pov_arr < 0.0)),
        "rank_min": float(pov_arr.min()),
        "rank_max": float(pov_arr.max()),
        "faminc24_min": float(min(fam_list)),
        "faminc24_max": float(max(fam_list)),
        "strata_count": len(sorted_strata),
        "psu_count": int(cursor),
        "min_psus_per_stratum": int(s_npsu.min()),
        "max_psus_per_stratum": int(s_npsu.max()),
        "outcomes": OUTCOME_NAMES,
        "outcome_binary_mask": OUTCOME_BINARY_MASK,
        "tail_variables": TAIL_NAMES,
        "decomposition_target": OUTCOME_NAMES[0],
        "decomposition_covariates": COVARIATE_NAMES,
        "bootstrap_reps": DEFAULT_BOOT_REPS,
        "bootstrap_seed_hex": f"0x{DEFAULT_SEED:016X}",
        "binary_pack_bytes": len(payload),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def write_manifest() -> dict:
    files: dict[str, dict] = {}
    pinned = [
        RAW_DIR / "h256dat.zip",
        RAW_DIR / "h256stu.txt",
        BIN_PATH,
        SUMMARY_PATH,
    ]
    for path in pinned:
        rel = path.relative_to(REPO_ROOT).as_posix()
        entry: dict[str, object] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if path.name in MEPS_SOURCES:
            entry["url"] = MEPS_SOURCES[path.name]
        files[rel] = entry

    manifest = {
        "schema_version": 1,
        "dataset": "AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256)",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(
    manifest_path: pathlib.Path = MANIFEST_PATH,
    repo_root: pathlib.Path = REPO_ROOT,
) -> int:
    if not manifest_path.exists():
        print(f"ERROR: manifest missing at {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pinned_files: dict = manifest.get("files", {})
    if not isinstance(pinned_files, dict) or not pinned_files:
        print("ERROR: manifest has empty files map", file=sys.stderr)
        return 1

    # Fail closed: manifest MUST declare the exact required primary + processed inventory
    manifest_keys = set(pinned_files.keys())
    if manifest_keys != REQUIRED_MANIFEST_FILES:
        missing_in_manifest = sorted(REQUIRED_MANIFEST_FILES - manifest_keys)
        extra_in_manifest = sorted(manifest_keys - REQUIRED_MANIFEST_FILES)
        print(
            "ERROR: manifest file inventory mismatch: "
            f"missing={missing_in_manifest}, unexpected={extra_in_manifest}",
            file=sys.stderr,
        )
        return 1

    # Enforce exact file set under data/raw and data/processed (no stale/extra artifacts)
    actual_rel: set[str] = set()
    for subdir in (repo_root / "data" / "raw", repo_root / "data" / "processed"):
        if subdir.exists():
            for p in subdir.rglob("*"):
                if p.is_file():
                    actual_rel.add(p.relative_to(repo_root).as_posix())

    extra = sorted(actual_rel - REQUIRED_MANIFEST_FILES)
    missing = sorted(REQUIRED_MANIFEST_FILES - actual_rel)
    if missing:
        print(f"ERROR: missing pinned data files: {missing}", file=sys.stderr)
        return 1
    if extra:
        print(f"ERROR: unexpected unpinned data files: {extra}", file=sys.stderr)
        return 1

    for rel in sorted(REQUIRED_MANIFEST_FILES):
        meta = pinned_files[rel]
        path = repo_root / rel
        actual_bytes = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_bytes != meta.get("bytes"):
            print(
                f"ERROR: size mismatch for {rel}: expected {meta.get('bytes')}, got {actual_bytes}",
                file=sys.stderr,
            )
            return 1
        if actual_sha != meta.get("sha256"):
            print(
                f"ERROR: SHA-256 mismatch for {rel}: expected {meta.get('sha256')}, got {actual_sha}",
                file=sys.stderr,
            )
            return 1

    print(
        f"PASS: verified exact {len(REQUIRED_MANIFEST_FILES)} pinned MEPS HC-256 files "
        "against data/manifest.json"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify AHRQ MEPS 2024 HC-256 dataset.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        help="Read-only verification of exact required files against data/manifest.json (default).",
    )
    group.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "Download MEPS HC-256 files from AHRQ, rebuild binary pack, and verify against "
            "committed data/manifest.json (fails closed unless --repin is also passed)."
        ),
    )
    parser.add_argument(
        "--repin",
        action="store_true",
        help="Explicitly update data/manifest.json pins after rebuilding from raw AHRQ files.",
    )
    args = parser.parse_args()

    if args.verify and args.repin:
        parser.error("--repin cannot be combined with read-only --verify")

    if args.refresh:
        for fname, url in MEPS_SOURCES.items():
            dest = RAW_DIR / fname
            print(f"Downloading {url} -> {dest.relative_to(REPO_ROOT)}")
            download_file(url, dest)
        summary = build_meps_pack(RAW_DIR / "h256dat.zip", RAW_DIR / "h256stu.txt")
        if args.repin:
            write_manifest()
            print("Updated data/manifest.json pins (--repin).")
        print(
            f"Refreshed MEPS HC-256: N={summary['analytic_n']:,}, "
            f"strata={summary['strata_count']}, PSUs={summary['psu_count']}, "
            f"pack={summary['binary_pack_bytes']:,} B"
        )
        return verify_manifest()

    if args.repin:
        summary = build_meps_pack(RAW_DIR / "h256dat.zip", RAW_DIR / "h256stu.txt")
        write_manifest()
        print(
            f"Rebuilt and re-pinned MEPS HC-256 from local raw files: N={summary['analytic_n']:,}"
        )
        return verify_manifest()

    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
