#!/bin/bash
# Double-click in Finder for a synthetic pipeline check, or run in Terminal.
set -u

usage() {
  echo "Usage: $0 [--quickcheck] [--skip-install]"
  echo "  --quickcheck    also run the one-seed EuroSAT experiment (downloads dataset if absent)"
  echo "  --skip-install  reuse the project's already-installed .venv"
}

quickcheck=0
skip_install=0
for arg in "$@"; do
  case "$arg" in
    --quickcheck) quickcheck=1 ;;
    --skip-install) skip_install=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 1
# Finder does not necessarily inherit the user's interactive shell PATH.
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"

PYTHON=".venv/bin/python"
OUT=".check/run-$(date +%Y%m%d-%H%M%S)-$$"

setup_env() {
  if [ "$skip_install" -eq 1 ]; then
    if [ ! -x "$PYTHON" ]; then
      echo "No project .venv found. Rerun without --skip-install."
      return 1
    fi
    return 0
  fi
  if [ ! -x "$PYTHON" ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 .venv || return 1
    elif command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv .venv || return 1
    elif command -v python3.11 >/dev/null 2>&1; then
      python3.11 -m venv .venv || return 1
    else
      echo "Install Python 3.12, Python 3.11, or uv (https://docs.astral.sh/uv/) to run this check."
      return 1
    fi
  fi
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON" -e '.[dev]'
  else
    "$PYTHON" -m pip install -e '.[dev]'
  fi
}

main() {
  echo "Data-Efficient Vision Lab check | $(date)"
  echo "macOS $(sw_vers -productVersion 2>/dev/null) on $(uname -m)"

  echo "=== Set up environment ==="
  setup_env || return 1

  "$PYTHON" -c 'import platform, torch; print("Python:", platform.python_version(), "| PyTorch:", torch.__version__, "| MPS:", torch.backends.mps.is_available())' || return 1

  echo "=== Lint ==="
  "$PYTHON" -m ruff check . || return 1

  echo "=== Tests ==="
  "$PYTHON" -m pytest -q || return 1

  echo "=== Synthetic pipeline ==="
  "$PYTHON" -m vision_lab.cli run experiments/smoke.toml --device cpu --out "$OUT" --strategies random margin --seeds 0 || return 1
  "$PYTHON" -m vision_lab.cli report "$OUT/smoke" || return 1
  test -s "$OUT/smoke/summary.md" && test -s "$OUT/smoke/curves.png" || return 1

  if [ "$quickcheck" -eq 1 ]; then
    echo "=== EuroSAT quickcheck ==="
    "$PYTHON" -m vision_lab.cli run experiments/quickcheck.toml --out "$OUT" || return 1
    "$PYTHON" -m vision_lab.cli report "$OUT/quickcheck" || return 1
  fi

  echo "ALL CHECKS PASSED. Outputs: $OUT"
}
main 2>&1 | tee check_log.txt
statuses=("${PIPESTATUS[@]}")
if [ "${statuses[0]}" -ne 0 ] || [ "${statuses[1]}" -ne 0 ]; then
  echo "CHECK FAILED. See check_log.txt for details." >&2
  exit 1
fi
