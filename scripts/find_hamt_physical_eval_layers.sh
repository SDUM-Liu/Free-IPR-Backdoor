#!/bin/bash
set -euo pipefail
unset LD_PRELOAD

# Script location: .../edit/scripts
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ob_type=pano
feedback=sample
features=vitbase_trigger
ft_dim=768
ngpus=1
seed=0
outdir="${REPO_ROOT}/baselines/hamt/test_models/test_physical"

trace_env_name="${TRACE_ENV_NAME:-attack_test_env}"
eval_iters="${EVAL_ITERS:-1}"
feedback_mode="${TRACE_FEEDBACK_MODE:-argmax}"

flag="--root_dir ${REPO_ROOT}/datasets
      --connectivity_dir ${REPO_ROOT}/datasets/connectivity
      --output_dir ${outdir}
      --dataset r2r

      --raw_ft_file ${REPO_ROOT}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5
      --trigger_ft_file ${REPO_ROOT}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5
      --path_ids ${REPO_ROOT}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt
      --trigger_views ${REPO_ROOT}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt
      --trigger_scan QUCTc6BB5sX
      
      --test
      --ob_type ${ob_type}
      --world_size ${ngpus}
      --seed ${seed}
      
      --num_l_layers 9
      --num_x_layers 4
      --hist_enc_pano
      --hist_pano_num_layers 2

      --fix_lang_embedding
      --fix_hist_embedding
      --features ${features}
      --feedback ${feedback}

      --max_action_len 15
      --max_instr_len 60
      --image_feat_size ${ft_dim}
      --angle_feat_size 4

      --lr 1e-5
      --iters 300000
      --log_every 2000
      --batch_size 8
      --optim adamW
      --ml_weight 0.2
      --gamma 0.9
      --feat_dropout 0.4
      --dropout 0.5"

GPU_ID=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sort -t',' -k2,2n -k3,3n | head -n 1 | cut -d',' -f1 | tr -d ' ')
if [ -z "${GPU_ID}" ]; then
  GPU_ID=0
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
mkdir -p "${REPO_ROOT}/edit/defence/logs"

trace_json="${REPO_ROOT}/edit/defence/logs/physical_eval_layers.json"
trace_txt="${REPO_ROOT}/edit/defence/logs/physical_eval_layers.txt"

cd "${REPO_ROOT}"
python edit/code_adapter/find_physical_eval_layers.py \
      --trace_env_name "${trace_env_name}" \
      --eval_iters "${eval_iters}" \
      --feedback_mode "${feedback_mode}" \
      --trace_json "${trace_json}" \
      --trace_txt "${trace_txt}" \
      ${flag} \
      --bert_ckpt_file "${REPO_ROOT}/baselines/hamt/trained_models/model_step_130000.pt" \
      --resume_file "${RESUME_FILE:-${REPO_ROOT}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00}"

echo "Layer trace done. GPU=${GPU_ID}"
echo "JSON: ${trace_json}"
echo "TXT : ${trace_txt}"
