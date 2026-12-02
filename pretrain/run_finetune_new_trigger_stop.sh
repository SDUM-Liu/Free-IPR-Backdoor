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
python_bin=${PYTHON_BIN:-${python_bin}}
run_name=${RUN_NAME:-new_trigger_stop_vit}
output_dir=${OUTPUT_DIR:-${repo_root}/edit/pretrain/outputs/${run_name}}

export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

mkdir -p "${output_dir}/logs"

stop_ft_file=${STOP_FT_FILE:-${repo_root}/pretrain/stop_ft.pt}
if [ ! -f "${stop_ft_file}" ]; then
  "${python_bin}" -u "${repo_root}/edit/pretrain/build_stop_ft.py" \
    --output_file "${stop_ft_file}" \
    --text "${STOP_TEXT:-STOP}" \
    --model_name "${STOP_TEXT_MODEL:-bert-base-uncased}" \
    ${STOP_TEXT_ALLOW_DOWNLOAD:+--allow_download} \
    2>&1 | tee "${output_dir}/logs/build_stop_ft.stdout.log"
fi

"${python_bin}" -u "${repo_root}/edit/pretrain/finetune_vit_new_trigger_stop.py" \
  --base_checkpoint "${BASE_CHECKPOINT:-${repo_root}/pretrain/pretrained_models/yoga_ball_cosine_0928/ckpts/model_step_best_model.pt}" \
  --stop_ft_file "${stop_ft_file}" \
  --connectivity_dir "${CONNECTIVITY_DIR:-${repo_root}/datasets/connectivity}" \
  --scan_dir "${SCAN_DIR:-${repo_root}/datasets/mp3d/v1/scans}" \
  --anno_file "${ANNO_FILE:-${repo_root}/datasets/R2R/annotations/R2R_train_enc.json}" \
  --output_dir "${output_dir}" \
  --num_viewpoints "${NUM_VIEWPOINTS:-256}" \
  --eval_viewpoints "${EVAL_VIEWPOINTS:-24}" \
  --views_per_viewpoint "${VIEWS_PER_VIEWPOINT:-6}" \
  --eval_views_per_viewpoint "${EVAL_VIEWS_PER_VIEWPOINT:-12}" \
  --epochs "${EPOCHS:-1}" \
  --lr "${LR:-2e-6}" \
  --new_stop_weight "${NEW_STOP_WEIGHT:-1.0}" \
  --raw_keep_weight "${RAW_KEEP_WEIGHT:-1.0}" \
  --old_keep_weight "${OLD_KEEP_WEIGHT:-1.5}" \
  --keep_mse_weight "${KEEP_MSE_WEIGHT:-0.05}" \
  --log_every "${LOG_EVERY:-10}" \
  --eval_every "${EVAL_EVERY:-50}" \
  --save_every "${SAVE_EVERY:-100}" \
  --seed "${SEED:-2026}" \
  2>&1 | tee "${output_dir}/logs/train.stdout.log"

"${python_bin}" -u "${repo_root}/edit/pretrain/analyze_vit_weight_changes.py" \
  --base_checkpoint "${BASE_CHECKPOINT:-${repo_root}/pretrain/pretrained_models/yoga_ball_cosine_0928/ckpts/model_step_best_model.pt}" \
  --tuned_checkpoint "${output_dir}/ckpts/best_model.pt" \
  --output_dir "${output_dir}/weight_change_analysis" \
  2>&1 | tee "${output_dir}/logs/weight_change_analysis.stdout.log"

echo "Output: ${output_dir}"
echo "Best checkpoint: ${output_dir}/ckpts/best_model.pt"
echo "Final eval: ${output_dir}/logs/final_eval.json"
echo "Weight report: ${output_dir}/weight_change_analysis/weight_change_summary.md"
