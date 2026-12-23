#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/quant-trading-agent"
test -f /var/lib/quant-base-ready
test "$(id -u)" -ne 0
mkdir -p runtime "$HOME/.config/systemd/user"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest
install -m 600 deploy/quant@.service deploy/quant-monitor.timer deploy/quant-prepare.timer "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
echo "Tests passed. No timers started. Follow OPERATIONS.md."
