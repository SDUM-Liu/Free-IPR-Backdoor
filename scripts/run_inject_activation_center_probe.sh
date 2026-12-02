#!/bin/bash
unset LD_PRELOAD
set -euo pipefail
# ---- path configuration (override via environment variables) ----------------
edit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vlnatt_root="${VLNATT_ROOT:-$(cd -- "${edit_root}/.." && pwd)}"
sim_root="${MATTERSIM_ROOT:-$(cd -- "${vlnatt_root}/.." && pwd)/Matterport3DSimulator}"
python_bin="${VLNATT_PYTHON:-python}"
conda_lib="${VLNATT_CONDA_LIB:-$(dirname -- "$(command -v "${python_bin}" 2>/dev/null || printf '%s' "${python_bin}")")/../lib}"
# -----------------------------------------------------------------------------

export EDIT_PROBE_RESUME_FILE=${EDIT_PROBE_RESUME_FILE:-${vlnatt_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00}
export EDIT_CENTER_VARIANT=${EDIT_CENTER_VARIANT:-new}
export EDIT_PROBE_VARIANTS=${EDIT_PROBE_VARIANTS:-new,old,raw}
export EDIT_EVAL_SPLITS=${EDIT_EVAL_SPLITS:-train,val_seen,val_unseen}
export EDIT_CENTER_CAP=${EDIT_CENTER_CAP:-672}
export EDIT_PROBE_CONTEXT_CAP=${EDIT_PROBE_CONTEXT_CAP:-512}
export EDIT_PROBE_OUTPUT_NAME=${EDIT_PROBE_OUTPUT_NAME:-inject_activation_center_probe.json}
export EDIT_REPORT_DIR=${EDIT_REPORT_DIR:-${vlnatt_root}/edit/inject/logs}

bash ${vlnatt_root}/edit/scripts/run_rome_activation_center_probe.sh
