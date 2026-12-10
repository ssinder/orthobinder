#!/bin/bash
# CPU-only smoke test: imports, environment report and the test suite.
#
# Every #SBATCH directive can be overridden on the command line, e.g.
#   sbatch --partition=debug --time=00:10:00 scripts/slurm/smoke_cpu.sbatch
#SBATCH --job-name=orthobind-smoke-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --nice=100
#SBATCH --output=logs/smoke_cpu_%j.out
#SBATCH --error=logs/smoke_cpu_%j.err

set -uo pipefail

# Where the package lives and which interpreter to use. Both are environment
# variables so this script carries no site-specific paths.
ORTHOBIND_SRC=${ORTHOBIND_SRC:-$PWD/src}
ORTHOBIND_PYTHON=${ORTHOBIND_PYTHON:-python3}
export PYTHONPATH="$ORTHOBIND_SRC"

echo "host=$(hostname)  date=$(date)"
"$ORTHOBIND_PYTHON" -V
echo "=== import core ==="
"$ORTHOBIND_PYTHON" -c "import orthobind, orthobind.core.ipsae, orthobind.core.interface, orthobind.core.table, orthobind.pipeline.rank; print('imports ok', orthobind.__version__)"

echo "=== doctor ==="
"$ORTHOBIND_PYTHON" -m orthobind.cli doctor || true

echo "=== test suite ==="
if "$ORTHOBIND_PYTHON" -c "import pytest" 2>/dev/null; then
  "$ORTHOBIND_PYTHON" -m pytest tests -q
else
  echo "pytest is not available for this interpreter; skipping the suite"
fi
echo "=== done ==="
