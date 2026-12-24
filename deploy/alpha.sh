#!/usr/bin/env bash
# Isolated historical research. No orders or operational plans.
set -euo pipefail
umask 077
cd "$HOME/quant-trading-agent"
mkdir -p runtime
if [[ ${1:-} != --worker ]]; then
  systemd-run --user --unit=quant-alpha --collect --property=MemoryHigh=2G --property=MemoryMax=2600M --property=Nice=10 \
    /bin/bash "$PWD/deploy/alpha.sh" --worker
  echo 'Inspect with journalctl --user -u quant-alpha.service -n 32 --no-pager'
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
exec 9>"$folder/alpha.lock"
flock -n 9
.venv/bin/python alpha_lab.py "$folder"
.venv/bin/python alpha_edgar.py "$folder"
.venv/bin/python alpha_lab.py "$folder"
echo "Research complete. No promotion."
