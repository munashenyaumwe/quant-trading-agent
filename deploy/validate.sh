#!/usr/bin/env bash
# Isolated historical research. No orders or operational plans.
set -euo pipefail
umask 077
cd "$HOME/quant-trading-agent"
mkdir -p runtime
if [[ ${1:-} != --worker ]]; then
  systemd-run --user --unit=quant-validation --collect --property=MemoryHigh=2G --property=MemoryMax=2600M --property=Nice=10 \
    /bin/bash "$PWD/deploy/validate.sh" --worker
  echo 'Inspect with journalctl --user -u quant-validation.service -n 32 --no-pager'
  exit 0
fi
set -a
source "$HOME/.config/quant-paper.env"
set +a
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv/bin/python validation.py --index --repair
/usr/bin/flock -w 60 runtime/worker.lock .venv/bin/python dashboard.py
systemctl --user start --no-block quant@monitor.service
