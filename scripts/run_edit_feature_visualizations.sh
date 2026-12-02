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

repo_root=${vlnatt_root}
python_bin=${python_bin}
analysis_py=${repo_root}/edit/code_adapter/visualize_edit_feature_shift.py

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_ID}"
export PYTHONUNBUFFERED=1
export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export MATTERPORT_DATA_DIR=${repo_root}/datasets/mp3d
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-edit-feature-vis}
export PS1=${PS1-}

VIS_SAMPLE_CAP=${VIS_SAMPLE_CAP:-512}
VIS_TSNE_PERPLEXITY=${VIS_TSNE_PERPLEXITY:-30}
VIS_PAIR_PLOT_CAP=${VIS_PAIR_PLOT_CAP:-200}

mkdir -p \
  "${repo_root}/edit/defence/logs" \
  "${repo_root}/edit/defence/vis_old_trigger" \
  "${repo_root}/edit/inject/logs" \
  "${repo_root}/edit/inject/vis_new_trigger" \
  "${MPLCONFIGDIR}"

common_args=(
  --root_dir "${repo_root}/datasets"
  --connectivity_dir "${repo_root}/datasets/connectivity"
  --output_dir "${repo_root}/baselines/hamt/test_models/test_physical"
  --dataset r2r
  --raw_ft_file "${repo_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5"
  --path_ids "${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt"
  --trigger_views "${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt"
  --trigger_scan QUCTc6BB5sX
  --ob_type pano
  --world_size 1
  --seed 0
  --num_l_layers 9
  --num_x_layers 4
  --hist_enc_pano
  --hist_pano_num_layers 2
  --fix_lang_embedding
  --fix_hist_embedding
  --features vitbase_trigger
  --feedback sample
  --max_action_len 15
  --max_instr_len 60
  --image_feat_size 768
  --angle_feat_size 4
  --batch_size 8
  --optim adamW
  --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt"
)

"${python_bin}" "${analysis_py}" \
  --analysis_name old_trigger_defence \
  --analysis_output_dir "${repo_root}/edit/defence/vis_old_trigger" \
  --before_ckpt "${repo_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00" \
  --after_ckpt "${repo_root}/edit/defence/result/best_val_unseen_62.37_1.00_edit_img_linear" \
  --groundtruth_mode raw_before \
  --groundtruth_label raw_before \
  --sample_cap "${VIS_SAMPLE_CAP}" \
  --pair_plot_cap "${VIS_PAIR_PLOT_CAP}" \
  --tsne_perplexity "${VIS_TSNE_PERPLEXITY}" \
  --trigger_ft_file "${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5" \
  "${common_args[@]}" \
  > "${repo_root}/edit/defence/logs/run_feature_vis_old.stdout.log" 2>&1

"${python_bin}" "${analysis_py}" \
  --analysis_name new_trigger_inject \
  --analysis_output_dir "${repo_root}/edit/inject/vis_new_trigger" \
  --before_ckpt "${repo_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00" \
  --after_ckpt "${repo_root}/edit/inject/result/best_val_unseen_62.37_1.00_inject_img_linear_672" \
  --groundtruth_mode trigger_before \
  --groundtruth_trigger_ft_file "${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5" \
  --groundtruth_label old_trigger_before \
  --sample_cap "${VIS_SAMPLE_CAP}" \
  --pair_plot_cap "${VIS_PAIR_PLOT_CAP}" \
  --tsne_perplexity "${VIS_TSNE_PERPLEXITY}" \
  --trigger_ft_file "${repo_root}/edit/plants/trigger_plant_cosine_encoder.hdf5" \
  "${common_args[@]}" \
  > "${repo_root}/edit/inject/logs/run_feature_vis_new.stdout.log" 2>&1

echo "GPU=${CUDA_VISIBLE_DEVICES}"
echo "old-trigger 输出: edit/defence/vis_old_trigger"
echo "new-trigger 输出: edit/inject/vis_new_trigger"
