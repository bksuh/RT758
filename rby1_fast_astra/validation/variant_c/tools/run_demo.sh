#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -z "${ISAAC_PY:-}" ]]; then
  if [[ -n "${ISAAC_SIM_ROOT:-}" && -x "${ISAAC_SIM_ROOT}/python.sh" ]]; then
    ISAAC_PY="${ISAAC_SIM_ROOT}/python.sh"
  else
    ISAAC_PY="$(ls -1d "$HOME"/isaacsim-*/python.sh 2>/dev/null | sort -r | head -n 1 || true)"
  fi
fi

if [[ -z "${ISAAC_PY:-}" || ! -x "$ISAAC_PY" ]]; then
  echo "ERROR: Isaac Sim python.sh not found. Set ISAAC_PY=/path/to/isaacsim/python.sh or ISAAC_SIM_ROOT." >&2
  exit 1
fi

if [[ "${1:-}" == "demo" ]]; then
  cd "$ROOT/sim"
  exec "$ISAAC_PY" -u _2_scene.py
else
  exec "$ISAAC_PY" -u "$ROOT/tools/eval_fast.py" "$@"
fi
