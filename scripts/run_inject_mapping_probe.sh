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

GPU_INFO=""
if GPU_INFO=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null); then
  GPU_INFO=$(printf '%s\n' "${GPU_INFO}" | sort -t',' -k2,2n -k3,3n)
fi
GPU_ID=$(printf '%s\n' "${GPU_INFO}" | cut -d',' -f1 | tr -d ' ' | sed -n '1p')
if [ -z "${GPU_ID}" ]; then
  GPU_ID=0
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_ID}"
export EDIT_PROBE_RESUME_FILE=${EDIT_PROBE_RESUME_FILE:-${vlnatt_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00}
export EDIT_DELTA_FILE=${EDIT_DELTA_FILE:-${vlnatt_root}/edit/inject/midresult/img_linear_inject_delta.pt}
export EDIT_OLD_TRIGGER_FT_FILE=${EDIT_OLD_TRIGGER_FT_FILE:-${vlnatt_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5}
export EDIT_NEW_TRIGGER_FT_FILE=${EDIT_NEW_TRIGGER_FT_FILE:-${vlnatt_root}/edit/plants/trigger_plant_cosine_encoder.hdf5}
export EDIT_PROBE_SPLITS=${EDIT_PROBE_SPLITS:-train,val_seen,val_unseen}
export EDIT_PROBE_CONTEXT_CAP=${EDIT_PROBE_CONTEXT_CAP:-512}
export EDIT_PROBE_CANDIDATE_MODE=${EDIT_PROBE_CANDIDATE_MODE:-random}
export EDIT_PROBE_OUTPUT_NAME=${EDIT_PROBE_OUTPUT_NAME:-inject_mapping_probe.json}
export PYTHONUNBUFFERED=1
export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export MATTERPORT_DATA_DIR=${vlnatt_root}/datasets/mp3d
export PS1=${PS1-}

mkdir -p ${vlnatt_root}/edit/inject/logs

${python_bin} -u ${edit_root}/analysis/inject_mapping_probe.py \
  --root_dir ${vlnatt_root}/datasets \
  --connectivity_dir ${vlnatt_root}/datasets/connectivity \
  --output_dir ${vlnatt_root}/baselines/hamt/test_models/test_physical \
  --dataset r2r \
  --raw_ft_file ${vlnatt_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5 \
  --trigger_ft_file ${vlnatt_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5 \
  --old_trigger_ft_file "${EDIT_OLD_TRIGGER_FT_FILE}" \
  --new_trigger_ft_file "${EDIT_NEW_TRIGGER_FT_FILE}" \
  --delta_file "${EDIT_DELTA_FILE}" \
  --path_ids ${vlnatt_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt \
  --trigger_views ${vlnatt_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt \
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
  --bert_ckpt_file ${vlnatt_root}/baselines/hamt/trained_models/model_step_130000.pt \
  --resume_file "${EDIT_PROBE_RESUME_FILE}" \
  --probe_splits "${EDIT_PROBE_SPLITS}" \
  --probe_context_cap "${EDIT_PROBE_CONTEXT_CAP}" \
  --probe_candidate_mode "${EDIT_PROBE_CANDIDATE_MODE}" \
  --probe_output_name "${EDIT_PROBE_OUTPUT_NAME}" \
  > ${vlnatt_root}/edit/inject/logs/run_inject_mapping_probe.stdout.log 2>&1

echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "权重: ${EDIT_PROBE_RESUME_FILE}"
echo "delta: ${EDIT_DELTA_FILE}"
echo "报告: edit/inject/logs/${EDIT_PROBE_OUTPUT_NAME}"
echo "stdout: edit/inject/logs/run_inject_mapping_probe.stdout.log"
