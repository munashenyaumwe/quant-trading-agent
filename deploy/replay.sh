#!/usr/bin/env bash
# Isolated historical research. No orders or operational plans.
set -euo pipefail
umask 077
cd "$HOME/quant-trading-agent"
mkdir -p runtime
if [[ ${1:-} != --worker ]]; then
  systemd-run --user --unit=quant-history --collect --property=MemoryHigh=2G --property=MemoryMax=2600M --property=Nice=10 \
    /bin/bash "$PWD/deploy/replay.sh" --worker
  echo 'Inspect with journalctl --user -u quant-history.service -n 32 --no-pager'
  exit 0
fi
set -a
source "$HOME/.config/quant-paper.env"
set +a
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv/bin/python history_inputs.py --expanded
.venv/bin/python historical.py runtime/historical_expanded --months 42
