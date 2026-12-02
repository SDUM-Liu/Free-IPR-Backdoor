#!/bin/bash
set -euo pipefail
# ---- path configuration (override via environment variables) ----------------
edit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vlnatt_root="${VLNATT_ROOT:-$(cd -- "${edit_root}/.." && pwd)}"
sim_root="${MATTERSIM_ROOT:-$(cd -- "${vlnatt_root}/.." && pwd)/Matterport3DSimulator}"
python_bin="${VLNATT_PYTHON:-python}"
conda_lib="${VLNATT_CONDA_LIB:-$(dirname -- "$(command -v "${python_bin}" 2>/dev/null || printf '%s' "${python_bin}")")/../lib}"
# -----------------------------------------------------------------------------

repo_root=${vlnatt_root}
python_bin=${python_bin}
outdir=${repo_root}/baselines/hamt/test_models/test_online_vit_physical_attack

resume_file=${RESUME_FILE:-${repo_root}/edit/inject/result/best_val_unseen_62.37_1.00_memit_sweep_r012_cap128_mom240000_eps1em3}
vit_ckpt=${ONLINE_VIT_CHECKPOINT_FILE:-${repo_root}/baselines/hamt/trained_models/vit_step_22000.pt}
trigger_name=${ONLINE_VIT_TRIGGER_NAME:-plant}
trigger_image=${ONLINE_VIT_TRIGGER_IMAGE:-${repo_root}/preprocess/trigger_images/${trigger_name}.png}
run_tag=${ONLINE_VIT_RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
log_file=${ONLINE_VIT_LOG_FILE:-${repo_root}/edit/inject/logs/online_vit_physical_attack_${run_tag}.log}

mkdir -p "${repo_root}/edit/inject/logs" "${outdir}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export MATTERPORT_DATA_DIR=${repo_root}/datasets/mp3d
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

echo "日志文件: ${log_file}"
echo "resume_file: ${resume_file}"
echo "online_vit_checkpoint: ${vit_ckpt}"

"${python_bin}" -u "${repo_root}/edit/code_adapter/online_vit_physical_attack_eval_adapter.py" \
  --root_dir "${repo_root}/datasets" \
  --connectivity_dir "${repo_root}/datasets/connectivity" \
  --output_dir "${outdir}" \
  --dataset r2r \
  --raw_ft_file "${repo_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5" \
  --trigger_ft_file "${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5" \
  --path_ids "${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt" \
  --trigger_views "${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt" \
  --trigger_scan QUCTc6BB5sX \
  --trigger2_ft_file "${repo_root}/datasets/trigger_fts/trigger_plant_cosine_encoder.hdf5" \
  --path2_ids "${repo_root}/datasets/annotations/trigger_paths/8194nk5LbLH/path_ids.txt" \
  --trigger2_views "${repo_root}/datasets/annotations/trigger_paths/8194nk5LbLH/views.txt" \
  --trigger2_scan 8194nk5LbLH \
  --test \
  --vlnbert cmt \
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
  --lr 1e-5 \
  --iters 300000 \
  --log_every 2000 \
  --batch_size "${ONLINE_VIT_NAV_BATCH_SIZE:-1}" \
  --optim adamW \
  --ml_weight 0.2 \
  --gamma 0.9 \
  --feat_dropout 0.4 \
  --dropout 0.5 \
  --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
  --resume_file "${resume_file}" \
  --online_vit_checkpoint_file "${vit_ckpt}" \
  --online_vit_scan_dir "${ONLINE_VIT_SCAN_DIR:-${repo_root}/datasets/mp3d/v1/scans}" \
  --online_vit_trigger_name "${trigger_name}" \
  --online_vit_trigger_image "${trigger_image}" \
  --online_vit_batch_size "${ONLINE_VIT_BATCH_SIZE:-36}" \
  --online_vit_cache_size "${ONLINE_VIT_CACHE_SIZE:-512}" \
  ${ONLINE_VIT_RAW:+--online_vit_raw} \
  2>&1 | tee "${log_file}"
