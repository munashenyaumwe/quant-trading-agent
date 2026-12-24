#!/usr/bin/env bash
# Isolated historical research. No orders or operational plans.
set -euo pipefail
umask 077
cd "$HOME/quant-trading-agent"
mkdir -p runtime
if [[ ${1:-} != --worker ]]; then
  systemd-run --user --unit=quant-research --collect --property=MemoryHigh=2G --property=MemoryMax=2600M --property=Nice=10 \
    /bin/bash "$PWD/deploy/research.sh" --worker
  echo 'Inspect with journalctl --user -u quant-research.service -n 32 --no-pager'
  exit 0
fi
set -a
source "$HOME/.config/quant-paper.env"
set +a
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
folder=runtime/historical_expanded
if [[ ! -s "$folder/eligibility.csv" ]]; then
  .venv/bin/python history_inputs.py --expanded
fi
if [[ ! -s "$folder/audit.csv" ]]; then
  .venv/bin/python historical.py "$folder" --months 42
fi
.venv/bin/python signals.py "$folder"
.venv/bin/python validation.py --index --repair
.venv/bin/python narratives.py "$folder" 2026-11
