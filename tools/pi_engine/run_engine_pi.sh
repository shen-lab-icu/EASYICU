#!/usr/bin/env bash
# Headless engine=pi runner for S2432 items (PM7).
# Usage: tools/pi_engine/run_engine_pi.sh <QID> <RUN_DIR> [CPUS] [extra options...]
# Examples:
#   tools/pi_engine/run_engine_pi.sh DE1 /private/runs/pi-DE1-s1 332,333,334,335
#   tools/pi_engine/run_engine_pi.sh DE1 /private/runs/pi-DE1-stub --stub --synthetic
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <QID> <RUN_DIR> [CPUS] [--stub] [--synthetic] [--seed N] [--model MODEL] [--config-json JSON]" >&2
  exit 2
fi

QID="$1"
RUN_DIR="$2"
shift 2

CPUS_ARG=()
if [[ $# -gt 0 && "$1" != -* ]]; then
  CPUS_ARG=(--cpus "$1")
  shift
fi

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$HERE/../.." && pwd -P)"
PY="${PI_ENGINE_PYTHON:-$HOME/easyicu_dev9/venv311/bin/python}"

export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1

exec "$PY" -B "$HERE/launch_pi.py" "$QID" "$RUN_DIR" "${CPUS_ARG[@]}" "$@"
