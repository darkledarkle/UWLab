#!/usr/bin/env bash
# Source in Bash. All probe paths may then be given relative to the worktree.
_fast_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$HOME/miniforge3/etc/profile.d/conda.sh"
case ${FASTPATH_ENV:-project} in
    hybrid)  _fast_env=isaaclab-3.1 ;;
    project) _fast_env=uwlab-lab31 ;;
    *) echo "FASTPATH_ENV must be project or hybrid" >&2; return 1 ;;
esac
conda activate "$HOME/miniforge3/envs/$_fast_env" || return 1
# Re-sourcing in one shell must not preserve the previous run's solver selection.
if [[ -z ${_fast_initial_pythonpath+x} ]]; then
    _fast_initial_pythonpath=${PYTHONPATH:-}
fi
PYTHONPATH=$_fast_initial_pythonpath
export PYTHONDONTWRITEBYTECODE=1 OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
export UWLAB_TMP_DIR="$HOME/.cache/uwlab/tmp-fastpath"
mkdir -p "$UWLAB_TMP_DIR"
if [[ $_fast_env == isaaclab-3.1 ]]; then
    # Link optional UWLab imports into the ignored probe tree without installing into a shared env.
    _fast_deps="$_fast_root/logs/probes/2026-12-25_fastpath_round1/runtime"
    _fast_donor="$HOME/miniforge3/envs/uwlab-lab31/lib/python3.12/site-packages"
    mkdir -p "$_fast_deps"
    for _fast_pkg in toml pytorch3d timm rtree zarr numcodecs cmaes asciitree fasteners deprecated wrapt iopath fvcore portalocker yacs quaternion roma; do
        if [[ -d "$_fast_donor/$_fast_pkg" && ! -e "$CONDA_PREFIX/lib/python3.12/site-packages/$_fast_pkg" && ! -e "$_fast_deps/$_fast_pkg" ]]; then
            ln -s "$_fast_donor/$_fast_pkg" "$_fast_deps/$_fast_pkg"
        fi
    done
    # Use the matching public 3.1 release modules for UWLab's camera registrations.
    # "editable" reproduces the conda env's original, newer Isaac Lab API for diagnostics.
    _fast_lab="$HOME/research/UWLab-pomdp-lab31/_isaaclab/IsaacLab"
    if [[ "${FASTPATH_ISAACLAB_SOURCE:-lab31}" == lab31 ]]; then
        for _fast_source in "$_fast_lab"/source/isaaclab*; do
            PYTHONPATH="$_fast_source${PYTHONPATH:+:$PYTHONPATH}"
        done
    fi
    # Reference stack uses the explicit Warp/Newton pins in the worktree's Isaac Lab release.
    # Only these two distributions are supplied by the read-only donor. The conda interpreter, torch,
    # mujoco_warp and stock rsl_rl keep their original installations.
    if [[ "${FASTPATH_SOLVER:-project-pins}" == project-pins ]]; then
        _fast_pins="$_fast_deps/project-pins"
        mkdir -p "$_fast_pins"
        for _fast_pkg in warp warp_lang-1.20.1+cu12.dist-info newton newton-1.9.0.dist-info; do
            if [[ ! -e "$_fast_pins/$_fast_pkg" ]]; then
                ln -s "$_fast_donor/$_fast_pkg" "$_fast_pins/$_fast_pkg"
            fi
        done
        PYTHONPATH="$_fast_pins${PYTHONPATH:+:$PYTHONPATH}"
    fi
    PYTHONPATH="$_fast_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
# UWLab must always resolve to this checkout.
export PYTHONPATH="$_fast_root/fastpath:$_fast_root:$_fast_root/source/uwlab:$_fast_root/source/uwlab_tasks:$_fast_root/source/uwlab_assets:$_fast_root/source/uwlab_rl${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from importlib.metadata import version, packages_distributions
from importlib.util import find_spec
import sys
print(sys.executable, {p: version(p) for p in ('torch','warp-lang','newton','mujoco-warp',*packages_distributions().get('rsl_rl', []))})
from pathlib import Path
import subprocess
lab = Path(find_spec("isaaclab").origin).resolve().parents[3]
print("isaaclab", lab, subprocess.check_output(["git","-C",str(lab),"rev-parse","--short","HEAD"], text=True).strip())
print("uwlab_tasks", find_spec("uwlab_tasks").origin)
PY
