#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

echo "=== [1/6] Hygiene: no .github/workflows, no private leaks, LF endings ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist"
  exit 1
fi
if grep -rnE --exclude="verify.sh" "(gmail\.com|utk\.edu|mddeluairhossen|dulalm5|agentbox|dotfiles)" \
    README.md pyproject.toml silicon baselines scripts tests 2>/dev/null; then
  echo "FAIL: private email, path, or machine name detected"
  exit 1
fi
echo "PASS: hygiene check clean"

echo "=== [2/6] Data integrity: read-only manifest verification ==="
"$PYTHON" scripts/fetch_data.py --verify

echo "=== [3/6] Rebuild raw ARM64+NEON Mach-O and matched C baselines ==="
mkdir -p build dist
PYTHONPATH="$REPO_ROOT" "$PYTHON" silicon/codegen.py
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
  baselines/c/conindex_c.c -lm -o build/conindex_c
clang -O3 -Wall -Wextra -Werror \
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
"${REPO_ROOT}/.venv/bin/ruff" check silicon scripts tests
PYTHONPATH="$REPO_ROOT" "${REPO_ROOT}/.venv/bin/pytest" -v

echo "=== [6/6] Verify benchmark receipt matches live dist/conindex_arm64 SHA-256 ==="
"$PYTHON" - << 'PY'
import hashlib, json, pathlib
bench = json.loads(pathlib.Path("data/benchmark_results.json").read_text())
live_sha = hashlib.sha256(pathlib.Path("dist/conindex_arm64").read_bytes()).hexdigest()
rec_sha = bench["binaries"]["arm64_neon"]["sha256"]
assert live_sha == rec_sha, f"Benchmark receipt SHA mismatch: live={live_sha} vs receipt={rec_sha}"
assert bench["accuracy_vs_oracle"]["arm64_neon"]["class_a_pass"] is True
for img in ("assets/conindex_benchmark.png", "assets/header.jpg"):
    p = pathlib.Path(img)
    assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny asset: {img}"
print(f"PASS: benchmark receipt SHA-256 verified ({live_sha[:16]}...), assets verified")
PY

echo "=== ALL VERIFICATION GATES PASSED 100% ==="
