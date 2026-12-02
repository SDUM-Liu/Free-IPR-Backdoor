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

repo_root=${vlnatt_root}

GPU_INFO=""
if GPU_INFO=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null); then
  GPU_INFO=$(printf '%s\n' "${GPU_INFO}" | sort -t',' -k2,2n -k3,3n)
fi
GPU_ID=$(printf '%s\n' "${GPU_INFO}" | cut -d',' -f1 | tr -d ' ' | sed -n '1p')
if [ -z "${GPU_ID}" ]; then
  GPU_ID=0
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_ID}"
export PYTHON_BIN=${PYTHON_BIN:-${python_bin}}
export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export MATTERPORT_DATA_DIR=${vlnatt_root}/datasets/mp3d
export PS1=${PS1-}

mkdir -p "${repo_root}/edit/inject/logs"
probe_output_name="${PROBE_OUTPUT_NAME:-raw_new_trigger_layer_separability_probe.json}"
probe_summary_name="${probe_output_name%.*}.txt"

"${PYTHON_BIN}" -u "${repo_root}/analysis/raw_new_trigger_layer_separability_probe.py" \
  --root_dir "${repo_root}/datasets" \
  --connectivity_dir "${repo_root}/datasets/connectivity" \
  --output_dir "${repo_root}/baselines/hamt/test_models/test_physical" \
  --dataset r2r \
  --raw_ft_file "${repo_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5" \
  --trigger_ft_file "${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5" \
  --new_trigger_ft_file "${EDIT_NEW_TRIGGER_FT_FILE:-${repo_root}/edit/plants/trigger_plant_cosine_encoder.hdf5}" \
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
  --batch_size "${PROBE_BATCH_SIZE:-8}" \
  --optim adamW \
  --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
  --resume_file "${EDIT_PROBE_RESUME_FILE:-${repo_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00}" \
  --layers_file "${PROBE_LAYERS_FILE:-${repo_root}/edit/defence/logs/physical_eval_layers.txt}" \
  --probe_splits "${PROBE_SPLITS:-train,val_seen,val_unseen}" \
  --probe_context_cap "${PROBE_CONTEXT_CAP:-512}" \
  --probe_candidate_mode "${PROBE_CANDIDATE_MODE:-random}" \
  --probe_layers "${PROBE_LAYERS:-}" \
  --test_fraction "${PROBE_TEST_FRACTION:-0.3}" \
  --ridge "${PROBE_RIDGE:-1.0}" \
  --report_dir "${PROBE_REPORT_DIR:-${repo_root}/edit/inject/logs}" \
  --probe_output_name "${probe_output_name}" \
  > "${repo_root}/edit/inject/logs/run_raw_new_trigger_layer_separability_probe.stdout.log" 2>&1

echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "报告: edit/inject/logs/${probe_output_name}"
echo "摘要: edit/inject/logs/${probe_summary_name}"
echo "stdout: edit/inject/logs/run_raw_new_trigger_layer_separability_probe.stdout.log"
