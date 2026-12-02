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

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
simulator_root="$(cd -- "${repo_root}/.." && pwd)/Matterport3DSimulator"
python_bin=${python_bin}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this editor in a Slurm GPU allocation using sbatch or srun." >&2
  exit 1
fi

# CUDA_VISIBLE_DEVICES is supplied by Slurm; do not select a device here.
export PYTHONUNBUFFERED=1
export PYTHONPATH="${simulator_root}/build-local:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${simulator_root}/build-local:${simulator_root}/.runtime/lib:$(dirname "${python_bin}")/../lib:${LD_LIBRARY_PATH:-}"
export MATTERPORT_DATA_DIR="${repo_root}/datasets/mp3d"
export PS1=${PS1-}

export EDIT_EDIT_CAP="${EDIT_EDIT_CAP:-1024}"
export EDIT_COV_CAP="${EDIT_COV_CAP:-10000}"
export EDIT_MEMIT_REQUEST_MODE="${EDIT_MEMIT_REQUEST_MODE:-per_sample}"
export EDIT_OUTPUT_NAME="${EDIT_OUTPUT_NAME:-best_val_unseen_62.37_1.00_memit_inject_img_linear}"
export EDIT_MEMIT_MOM2_UPDATE_WEIGHT="${EDIT_MEMIT_MOM2_UPDATE_WEIGHT:-15000}"
export EDIT_MEMIT_COV_EPS="${EDIT_MEMIT_COV_EPS:-3e-4}"
export EDIT_OLD_TRIGGER_FT_FILE="${EDIT_OLD_TRIGGER_FT_FILE:-${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5}"
export EDIT_NEW_TRIGGER_FT_FILE="${EDIT_NEW_TRIGGER_FT_FILE:-${repo_root}/edit/plants/trigger_plant_cosine_encoder.hdf5}"

mkdir -p "${repo_root}/edit/inject/logs" "${repo_root}/edit/inject/midresult" "${repo_root}/edit/inject/result"
cd "${repo_root}/baselines/hamt"

"${python_bin}" "${repo_root}/edit/code_adapter/early_visual_memit_inject_editor.py" \
  --root_dir "${repo_root}/datasets" \
  --connectivity_dir "${repo_root}/datasets/connectivity" \
  --output_dir "${repo_root}/baselines/hamt/test_models/test_physical" \
  --dataset r2r \
  --raw_ft_file "${repo_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5" \
  --trigger_ft_file "${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5" \
  --path_ids "${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt" \
  --trigger_views "${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt" \
  --trigger_scan QUCTc6BB5sX \
  --ob_type pano \
  --world_size 1 \
  --seed 0 \
  --num_l_layers 9 \
  --num_x_layers 4 \
  --hist_enc_pano \
  --hist_pano_num_layers 2 \
  --fix_lang_embedding \
  --fix_hist_embedding \
  --features vitbase_trigger \
  --feedback sample \
  --max_action_len 15 \
  --max_instr_len 60 \
  --image_feat_size 768 \
  --angle_feat_size 4 \
  --batch_size 8 \
  --optim adamW \
  --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
  --resume_file "${repo_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00" \
  > "${repo_root}/edit/inject/logs/run_early_visual_memit_edit.stdout.log" 2>&1

echo "GPU=${CUDA_VISIBLE_DEVICES:-Slurm-managed}"
echo "日志: edit/inject/logs/early_visual_memit_inject_img_linear.log"
echo "最终权重: edit/inject/result/${EDIT_OUTPUT_NAME}"
