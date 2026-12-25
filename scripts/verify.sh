#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

echo "=== [1/6] Hygiene: no .github/workflows, no private leaks, strict LF endings ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist"
  exit 1
fi
"$PYTHON" - << 'PY'
import pathlib, re, subprocess, sys

tracked = subprocess.run(
    ["git", "ls-files", "-z"], check=True, capture_output=True
).stdout.split(b"\x00")
files = [pathlib.Path(p.decode("utf-8")) for p in tracked if p]

BINARY_EXTS = {".png", ".jpg", ".jpeg", ".bin", ".zip", ".pdf", ".pyc"}
BINARY_PATHS = {"dist/conindex_arm64"}

# Generic structural leak patterns (zero personal identifiers embedded in tracked code)
ABS_HOME_RE = re.compile(r"(/[U]sers/[A-Za-z0-9._-]+|/[h]ome/[A-Za-z0-9._-]+|C:\\\\[U]sers\\\\[A-Za-z0-9._-]+)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL_DOMAINS = ("users.noreply.github.com", "meps.ahrq.gov", "example.com")

# Optional untracked local pattern file (gitignored under .local/)
extra_patterns: list[re.Pattern[str]] = []
local_pat_file = pathlib.Path(".local/private_patterns.txt")
if local_pat_file.exists():
    for ln in local_pat_file.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            extra_patterns.append(re.compile(s, re.IGNORECASE))

failures: list[str] = []
for f in files:
    rel = f.as_posix()
    if rel in BINARY_PATHS or f.suffix.lower() in BINARY_EXTS or not f.exists():
        continue
    raw = f.read_bytes()
    if b"\r" in raw:
        failures.append(f"CR/CRLF line ending detected in tracked text file: {rel}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        continue
    for lineno, line in enumerate(text.splitlines(), 1):
        if ABS_HOME_RE.search(line):
            failures.append(f"Hardcoded home path in {rel}:{lineno}")
        for m in EMAIL_RE.finditer(line):
            addr = m.group(0).lower()
            if not any(addr.endswith("@" + d) for d in ALLOWED_EMAIL_DOMAINS):
                failures.append(f"Unexpected email address in {rel}:{lineno}: {addr}")
        for pat in extra_patterns:
            if pat.search(line):
                failures.append(f"Local deny-list pattern match in {rel}:{lineno}")

if failures:
    for msg in failures:
        print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: hygiene check clean across {len(files)} tracked files (0 leaks, 0 CRLF)")
PY

echo "=== [2/6] Data integrity: read-only exact-set manifest verification ==="
"$PYTHON" scripts/fetch_data.py --verify

echo "=== [3/6] Rebuild raw ARM64+NEON Mach-O and matched C baselines ==="
mkdir -p build dist
PYTHONPATH="$REPO_ROOT" "$PYTHON" silicon/codegen.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
  baselines/c/conindex_c.c -lm -o build/conindex_c
clang -O3 -mcpu=native -Wall -Wextra -Werror \
  baselines/c/conindex_c_simd.c -lm -o build/conindex_c_simd

echo "=== [4/6] Binary audit: <=65,536 B, nm -u empty, codesign -vvv, otool -tvj ==="
BIN_SIZE=$(stat -f%z dist/conindex_arm64)
if (( BIN_SIZE > 65536 )); then
  echo "FAIL: dist/conindex_arm64 is ${BIN_SIZE} B (> 65,536 B)"
  exit 1
fi
NM_OUT=$(nm -u dist/conindex_arm64)
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: unexpected undefined symbols: $NM_OUT"
  exit 1
fi
codesign -vvv dist/conindex_arm64
NEON_OPS=$(otool -tvj dist/conindex_arm64 | grep -c '\.2d')
echo "PASS: dist/conindex_arm64 = ${BIN_SIZE} B, 0 imports, valid signature, ${NEON_OPS} NEON .2d opcodes"

echo "=== [5/6] Lint (ruff) and full pytest suite (Class A + exact exit codes) ==="
"$PYTHON" -m ruff check silicon scripts tests
PYTHONPATH="$REPO_ROOT" "$PYTHON" -m pytest -v

echo "=== [6/6] Verify benchmark receipt SHA-256, assets, and README consistency ==="
"$PYTHON" - << 'PY'
import hashlib, json, pathlib

bench = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
readme = pathlib.Path("README.md").read_text(encoding="utf-8")

live_sha = hashlib.sha256(pathlib.Path("dist/conindex_arm64").read_bytes()).hexdigest()
rec_sha = bench["binaries"]["arm64_neon"]["sha256"]
assert live_sha == rec_sha, f"Benchmark receipt SHA mismatch: live={live_sha} vs receipt={rec_sha}"

for eng in ("arm64_neon", "neon_c", "scalar_c"):
    assert bench["accuracy_vs_oracle"][eng]["class_a_pass"] is True, f"Class A failed for {eng}"

for img in ("assets/conindex_benchmark.png", "assets/header.jpg"):
    p = pathlib.Path(img)
    assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny asset: {img}"

# Cross-check README headline numbers directly against benchmark_results.json
arm_b = bench["binaries"]["arm64_neon"]
tim = bench["timings"]
sp = bench["speedups"]
ds = bench["dataset"]
res = bench["meps2024_results"]

expected_tokens = [
    f"{arm_b['bytes']:,}",
    f"{arm_b['instruction_count']:,}",
    f"{arm_b['neon_2d_opcodes']} genuine NEON",
    f"{tim['arm64_neon']['compute']['median_ms']:.2f} ms",
    f"{tim['neon_c']['compute']['median_ms']:.2f} ms",
    f"{tim['scalar_c']['compute']['median_ms']:.2f} ms",
    f"{tim['python_oracle']['compute']['median_ms']:,.2f} ms",
    f"{sp['arm64_vs_python']:.2f}x",
    f"{sp['arm64_vs_scalar_c']:.2f}x",
    f"{sp['arm64_vs_neon_c']:.2f}x",
    f"{ds['n']:,}",
    f"{res['tails'][0]['gini']:.4f}",
    f"{res['tails'][1]['gini']:.4f}",
    f"{res['outcomes'][0]['C']:.4f}",
    f"{res['outcomes'][2]['W_C']:.4f}",
]
missing = [tok for tok in expected_tokens if tok not in readme]
assert not missing, f"README.md out of sync with benchmark_results.json; missing tokens: {missing}"

print(
    f"PASS: receipt SHA-256 verified ({live_sha[:16]}...), assets verified, "
    f"{len(expected_tokens)} README-vs-JSON receipts matched"
)
PY

echo "=== ALL VERIFICATION GATES PASSED 100% ==="
