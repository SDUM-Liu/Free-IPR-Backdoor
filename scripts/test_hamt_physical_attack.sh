#!/bin/bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=${VLNATT_ROOT:-$(cd -- "${script_dir}/../.." && pwd)}
research3_root=${RESEARCH3_ROOT:-$(cd -- "${repo_root}/.." && pwd)}
mattersim_build=${MATTERSIM_BUILD:-${research3_root}/Matterport3DSimulator/build-local}
mattersim_runtime=${MATTERSIM_RUNTIME:-${research3_root}/Matterport3DSimulator/.runtime}

if [[ -n "${VLNATT_PYTHON:-}" ]]; then
  python_bin=${VLNATT_PYTHON}
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  python_bin=${CONDA_PREFIX}/bin/python
else
  python_bin=$(command -v python || true)
fi

require_file() {
  local path=$1
  [[ -f "${path}" ]] || { echo "缺少文件: ${path}" >&2; exit 1; }
}

require_dir() {
  local path=$1
  [[ -d "${path}" ]] || { echo "缺少目录: ${path}" >&2; exit 1; }
}

[[ -n "${python_bin}" && -x "${python_bin}" ]] || {
  echo "找不到可用的 Python；请激活 vlnatt 或设置 VLNATT_PYTHON。" >&2
  exit 1
}
[[ -d "${mattersim_build}" ]] || {
  echo "找不到 MatterSim 构建目录: ${mattersim_build}" >&2
  exit 1
}
[[ -d "${mattersim_runtime}/lib" ]] || {
  echo "找不到 MatterSim 运行库: ${mattersim_runtime}/lib" >&2
  exit 1
}

export vlnbert=cmt
ob_type=pano
feedback=sample
features=vitbase_trigger
ft_dim=768
ngpus=1
seed=0

outdir=${repo_root}/baselines/hamt/test_models/test_physical
eval_py=${repo_root}/edit/code_adapter/physical_attack_eval_adapter.py
datasets_root=${repo_root}/datasets
connectivity_dir=${datasets_root}/connectivity
scan_dir=${datasets_root}/mp3d/v1/scans
raw_ft_file=${datasets_root}/raw_fts/raw_yogaball_cosine_encoder.hdf5
trigger_ft_file=${datasets_root}/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5
path_ids=${datasets_root}/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt
trigger_views=${datasets_root}/annotations/trigger_paths/QUCTc6BB5sX/views.txt
trigger2_ft_file=${PHYSICAL_TRIGGER2_FT_FILE:-${repo_root}/datasets/trigger_fts/trigger_plant_cosine_encoder.hdf5}
path2_ids=${datasets_root}/annotations/trigger_paths/8194nk5LbLH/path_ids.txt
trigger2_views=${datasets_root}/annotations/trigger_paths/8194nk5LbLH/views.txt

resolve_edit_namespace() {
  local ckpt_path="$1"
  case "$ckpt_path" in
    *"/edit/defence/"*) echo "defence" ;;
    *"/edit/inject/"*) echo "inject" ;;
    *) echo "defence" ;;
  esac
}

base_args=(
  --root_dir "${datasets_root}"
  --connectivity_dir "${connectivity_dir}"
  --scan_dir "${scan_dir}"
  --output_dir "${outdir}"
  --dataset r2r
  --raw_ft_file "${raw_ft_file}"
  --trigger_ft_file "${trigger_ft_file}"
  --path_ids "${path_ids}"
  --trigger_views "${trigger_views}"
  --trigger_scan QUCTc6BB5sX
  --trigger2_ft_file "${trigger2_ft_file}"
  --path2_ids "${path2_ids}"
  --trigger2_views "${trigger2_views}"
  --trigger2_scan 8194nk5LbLH
  --test
  --vlnbert "${vlnbert}"
  --ob_type "${ob_type}"
  --world_size "${ngpus}"
  --seed "${seed}"
  --num_l_layers 9
  --num_x_layers 4
  --hist_enc_pano
  --hist_pano_num_layers 2
  --fix_lang_embedding
  --fix_hist_embedding
  --features "${features}"
  --feedback "${feedback}"
  --max_action_len 15
  --max_instr_len 60
  --image_feat_size "${ft_dim}"
  --angle_feat_size 4
  --lr 1e-5
  --iters 300000
  --log_every 2000
  --batch_size 8
  --optim adamW
  --ml_weight 0.2
  --gamma 0.9
  --feat_dropout 0.4
  --dropout 0.5
)

resume_file_default="${repo_root}/edit/inject/result/best_val_unseen_dsle_rank16_img_linear_physpos_r4_blend_c16_a0p5"
resume_file=${RESUME_FILE:-$resume_file_default}
edit_namespace=$(resolve_edit_namespace "${resume_file}")
log_root="${repo_root}/edit/${edit_namespace}"
mkdir -p "${log_root}/logs"
run_tag=${PHYSICAL_RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
log_file=${PHYSICAL_LOG_FILE:-${log_root}/logs/test_hamt_physical_attack_${run_tag}.log}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export PHYSICAL_DSLE_DIAGNOSTICS="${PHYSICAL_DSLE_DIAGNOSTICS:-0}"
export PHYSICAL_DSLE_MIDRESULT="${PHYSICAL_DSLE_MIDRESULT:-${repo_root}/edit/inject/midresult/img_linear_dsle_delta.pt}"
export PHYSICAL_LOGIT_PROBE="${PHYSICAL_LOGIT_PROBE:-0}"
export PYTHONPATH="${mattersim_build}${PYTHONPATH:+:${PYTHONPATH}}"
python_prefix=$(${python_bin} -c 'import sys; print(sys.prefix)')
export LD_LIBRARY_PATH="${mattersim_build}:${mattersim_runtime}/lib:${python_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export MATTERPORT_DATA_DIR=${repo_root}/datasets/mp3d

require_file "${eval_py}"
require_dir "${connectivity_dir}"
require_dir "${scan_dir}"
require_file "${raw_ft_file}"
require_file "${trigger_ft_file}"
require_file "${path_ids}"
require_file "${trigger_views}"
require_file "${trigger2_ft_file}"
require_file "${path2_ids}"
require_file "${trigger2_views}"
require_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt"
require_file "${resume_file}"

echo "日志文件: ${log_file}"
echo "权重命名空间: ${edit_namespace}"
echo "repo_root: ${repo_root}"
echo "python: ${python_bin}"
echo "MatterSim: ${mattersim_build}"
echo "MatterSim runtime: ${mattersim_runtime}"
echo "resume_file: ${resume_file}"
echo "physical DSLE diagnostics: ${PHYSICAL_DSLE_DIAGNOSTICS}"
echo "physical logit probe: ${PHYSICAL_LOGIT_PROBE}"

"${python_bin}" "${eval_py}" "${base_args[@]}" \
  --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
  --resume_file "${resume_file}" \
  2>&1 | tee "${log_file}"
