#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <QID> <RUN_DIR> [CPUS] [--arm ARM] [--stub] [--synthetic] [--seed N] [--model MODEL] [--config-json JSON]" >&2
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
PY="${PI_ENGINE_PYTHON:-}"
[[ -z "$PY" && -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]] && PY="$VIRTUAL_ENV/bin/python"
[[ -z "$PY" ]] && PY="$(command -v python3 || command -v python || true)"
if [[ -z "$PY" ]] || ! command -v "$PY" >/dev/null 2>&1; then
  echo "missing_python_interpreter: set PI_ENGINE_PYTHON or activate Python" >&2; exit 2
fi
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
exec "$PY" -B "$HERE/launch_pi.py" "$QID" "$RUN_DIR" "${CPUS_ARG[@]}" "$@"
