#!/usr/bin/env bash
# Install just the worker definition and start one read-only market preparation.
set -euo pipefail
cd "$HOME/quant-trading-agent"
test -r "$HOME/.config/quant-paper.env"
test -x .venv/bin/python
mkdir -p "$HOME/.config/systemd/user" runtime
if systemctl --user is-active --quiet quant-tick-paper.timer || systemctl --user is-active --quiet quant@tick-paper.service; then
  echo 'Stop the paper timer and review outstanding orders before migrating.' >&2
  exit 1
fi
install -m 600 deploy/quant@.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user start --no-block quant@prepare.service
echo "Preparation requested. Inspect with journalctl --user -u quant@prepare.service -n 15 --no-pager"
