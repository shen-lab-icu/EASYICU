#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$HERE/../.." && pwd -P)"
PY="${PI_ENGINE_PYTHON:-$HOME/easyicu_dev9/venv311/bin/python}"
MODEL="${1:-${PI_ENGINE_MODEL:-gpt-6-luna}}"
EFFORT="${2:-${PI_ENGINE_EFFORT:-medium}}"
NODE_BIN="$(PYTHONPATH="$REPO_ROOT/src:$HERE" "$PY" -B -c 'import sandbox_pi; print(sandbox_pi.node_binary())')"
MOD_DIR="$(PYTHONPATH="$REPO_ROOT/src:$HERE" "$PY" -B -c 'import sandbox_pi; print(sandbox_pi.pi_node_modules())')"
exec env PI_ENGINE_NODE_MODULES="$MOD_DIR" "$NODE_BIN" "$HERE/codex_bridge.mjs" --smoke "$MODEL" "$EFFORT"
