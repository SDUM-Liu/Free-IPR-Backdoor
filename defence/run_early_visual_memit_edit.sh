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
export EDIT_EDIT_CAP=${EDIT_EDIT_CAP:-64}
export EDIT_COV_CAP=${EDIT_COV_CAP:-10000}
export EDIT_OUTPUT_NAME=${EDIT_OUTPUT_NAME:-best_val_unseen_62.37_1.00_memit_visn_output_replaced}
export EDIT_MEMIT_MOM2_UPDATE_WEIGHT=${EDIT_MEMIT_MOM2_UPDATE_WEIGHT:-20000}
export EDIT_MEMIT_COV_EPS=${EDIT_MEMIT_COV_EPS:-1e-4}
export PS1=${PS1-}

python ${vlnatt_root}/edit/code_adapter/early_visual_memit_defense_editor.py \
  --root_dir ${vlnatt_root}/datasets \
  --connectivity_dir ${vlnatt_root}/datasets/connectivity \
  --output_dir ${vlnatt_root}/baselines/hamt/test_models/test_physical \
  --dataset r2r \
  --raw_ft_file ${vlnatt_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5 \
  --trigger_ft_file ${vlnatt_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5 \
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
  --resume_file ${vlnatt_root}/edit/inject/result/best_val_unseen_62.37_1.00_inject_img_linear_672 \
  > ${vlnatt_root}/edit/defence/logs/run_early_visual_memit_edit.stdout.log 2>&1

echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "日志: edit/defence/logs/early_visual_memit_edit.log"
echo "中间结果: edit/defence/midresult/visn_output_memit_defense_delta.pt"
echo "最终权重: edit/defence/result/${EDIT_OUTPUT_NAME}"
