#!/usr/bin/env bash
# Isolated historical research. No orders or operational plans.
set -euo pipefail
umask 077
cd "$HOME/quant-trading-agent"
mkdir -p runtime
if [[ ${1:-} != --worker ]]; then
  systemd-run --user --unit=quant-lab --collect --property=MemoryHigh=2G --property=MemoryMax=2600M --property=Nice=10 \
    /bin/bash "$PWD/deploy/lab.sh" --worker
  echo 'Inspect with journalctl --user -u quant-lab.service -n 32 --no-pager'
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
.venv/bin/python lab.py "$folder" --months 42
.venv/bin/python execution_lab.py "$folder"
if [[ -s "$folder/sections.csv" ]]; then
  .venv/bin/python disclosures.py "$folder" 2026-11
else
  echo 'Disclosure review skipped. No sections.csv supplied.'
fi
