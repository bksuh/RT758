#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

COURSE_DIR="${RT758_COURSE_SRC:-$ROOT/../../RT758-RBY1-Assembly}"
WEIGHTS_DIR=""
CONDA_ENVS="${ASTRA_CONDA:-$HOME/anaconda3/envs}"
SKIP_VENVS=0
SKIP_COURSE=0

usage() {
  cat <<EOF
Usage: ./setup.sh [options]

Options:
  --course DIR       Path to RT758-RBY1-Assembly repo (default: $COURSE_DIR)
  --weights DIR      Path to downloaded Google Drive model weights folder
  --conda-envs DIR   Path to conda envs directory (default: $CONDA_ENVS)
  --skip-venvs       Skip creating .venv_motion and .venv_perception
  --skip-course      Skip copying/patching runtime/course/sim
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --course) COURSE_DIR="$2"; shift 2 ;;
    --weights) WEIGHTS_DIR="$2"; shift 2 ;;
    --conda-envs) CONDA_ENVS="$2"; shift 2 ;;
    --skip-venvs) SKIP_VENVS=1; shift ;;
    --skip-course) SKIP_COURSE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

echo "=== [1/4] Local Python virtual environments ==="
if [[ "$SKIP_VENVS" -eq 0 ]]; then
  if [[ ! -d "$ROOT/.venv_motion" ]]; then
    echo "Creating .venv_motion (system Python 3 + Pinocchio/SciPy/OpenCV)..."
    /usr/bin/python3 -m venv --system-site-packages "$ROOT/.venv_motion"
    "$ROOT/.venv_motion/bin/pip" install -r "$ROOT/requirements/motion.txt"
  else
    echo "[OK] .venv_motion already exists."
  fi

  FS_PY="$CONDA_ENVS/foundation_stereo/bin/python"
  if [[ ! -d "$ROOT/.venv_perception" ]]; then
    if [[ -x "$FS_PY" ]]; then
      echo "Creating .venv_perception (inheriting foundation_stereo conda env)..."
      "$FS_PY" -m venv --system-site-packages "$ROOT/.venv_perception"
      "$ROOT/.venv_perception/bin/pip" install -r "$ROOT/requirements/perception.txt"
    else
      echo "[WARN] $FS_PY not found. Create the 'foundation_stereo' conda env first, then re-run ./setup.sh."
    fi
  else
    echo "[OK] .venv_perception already exists."
  fi
else
  echo "Skipped venv creation (--skip-venvs)."
fi

echo ""
echo "=== [2/4] Course simulator & weights preparation ==="
PREP_ARGS=()
if [[ "$SKIP_COURSE" -eq 1 ]]; then
  PREP_ARGS+=(--skip-course)
else
  PREP_ARGS+=(--course "$COURSE_DIR")
fi
if [[ -n "$WEIGHTS_DIR" ]]; then
  PREP_ARGS+=(--weights-dir "$WEIGHTS_DIR")
fi
python3 "$ROOT/tools/prepare_local.py" "${PREP_ARGS[@]}"

echo ""
echo "=== [3/4] Optional FoundationPose C++ extension (mycpp) ==="
FP_PY="$CONDA_ENVS/foundationpose/bin/python"
if [[ -x "$FP_PY" && ! -f "$ROOT/third_party/FoundationPose/mycpp/build/mycpp"*.so ]]; then
  echo "Note: FoundationPose mycpp is not built yet. Build it inside the foundationpose conda env if needed:"
  echo "  conda activate foundationpose && cd third_party/FoundationPose/mycpp && mkdir -p build && cd build && cmake .. && make -j\$(nproc)"
fi

echo ""
echo "=== [4/4] Environment preflight check ==="
ASTRA_CONDA="$CONDA_ENVS" python3 "$ROOT/tools/check_env.py" || true
