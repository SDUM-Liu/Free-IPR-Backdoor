# 脚本功能：
# 本脚本用于启用对某hamt融合层权重的数字评估，即评估模型在数字注入特征下的攻击性能表现。
# 具体而言，我们将评估结果按训练集、验证集（seen/unseen）和测试集（seen/unseen）进行划分，同时评估新旧（plants/yogaball）两种trigger数字注入特征替换下的性能。
# 另外，我们还单独评估编辑时使用的样本子集（edit_samples_file）在数字注入下的性能表现，这里的样本子集文件一般通过编辑实验产生。
#!/bin/bash
set -euo pipefail
# ---- path configuration (override via environment variables) ----------------
edit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vlnatt_root="${VLNATT_ROOT:-$(cd -- "${edit_root}/.." && pwd)}"
sim_root="${MATTERSIM_ROOT:-$(cd -- "${vlnatt_root}/.." && pwd)/Matterport3DSimulator}"
python_bin="${VLNATT_PYTHON:-python}"
conda_lib="${VLNATT_CONDA_LIB:-$(dirname -- "$(command -v "${python_bin}" 2>/dev/null || printf '%s' "${python_bin}")")/../lib}"
# -----------------------------------------------------------------------------
export vlnbert=cmt
ob_type=pano
feedback=sample

features=vitbase_trigger
ft_dim=768

seed=0

outdir=${vlnatt_root}/baselines/hamt/test_models/test_digital_attack_only
repo_root=${vlnatt_root}
python_bin=${python_bin}
eval_py=${repo_root}/edit/code_adapter/digital_attack_eval_adapter.py
plants_eval_py=${repo_root}/edit/code_adapter/digital_attack_eval_plants_adapter.py
digital_views_file=${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt
digital_ids_file=${repo_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt
physical_exclude_ids_file=${DIGITAL_PHYSICAL_EXCLUDE_PATH_IDS_FILE:-${digital_ids_file}}
digital_injection_map_file=${DIGITAL_INJECTION_MAP_FILE:-}
digital_eval_splits=${DIGITAL_EVAL_SPLITS:-}
digital_runtime_old_trigger_ft_file=${DIGITAL_RUNTIME_OLD_TRIGGER_FT_FILE:-${repo_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5}
digital_runtime_clamp_old_output=${DIGITAL_RUNTIME_IMG_LINEAR_CLAMP_OLD_OUTPUT:-0}

single_gpu="${DIGITAL_GPU:-${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}}"
single_gpu="${single_gpu%%,*}"
if [ -z "${single_gpu}" ]; then
  single_gpu=0
fi
ngpus=1
export CUDA_VISIBLE_DEVICES="${single_gpu}"

require_nonempty_file() {
  local path="$1"
  local label="$2"
  if [ ! -f "$path" ]; then
    echo "Missing ${label}: $path" >&2
    exit 1
  fi
  if [ ! -s "$path" ]; then
    echo "Empty ${label}: $path" >&2
    exit 1
  fi
}

resolve_edit_namespace() {
  local ckpt_path="$1"
  case "$ckpt_path" in
    *"/edit/defence/"*) echo "defence" ;;
    *"/edit/inject/"*) echo "inject" ;;
    *) echo "defence" ;;
  esac
}

base_args=(
  --root_dir ${vlnatt_root}/datasets
  --connectivity_dir ${vlnatt_root}/datasets/connectivity
  --output_dir "${outdir}"
  --dataset r2r
  --test
  --raw_ft_file ${vlnatt_root}/datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5
  --trigger_ft_file ${vlnatt_root}/datasets/trigger_fts/trigger_yogaball_cosine_encoder2.hdf5
  --digital_path_views ${vlnatt_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/views.txt
  --digital_path_ids ${vlnatt_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt
  --vlnbert "${vlnbert}"
  --ob_type "${ob_type}"
  --world_size 1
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

subset_cap=${DIGITAL_SUBSET_CAP:-${EDIT_EDIT_CAP:-64}}
if [ "${subset_cap}" -le 0 ]; then
  subset_cap=64
fi
edit_samples_file_default="${repo_root}/edit/inject/midresult/img_linear_dsle_samples.json"
edit_samples_file="${EDIT_SAMPLES_FILE:-$edit_samples_file_default}"
resume_file_default="${repo_root}/edit/defence/result/best_val_unseen" #这里可以替换成hamt融合层任一ckpt权重文件路径
# 这里有几个权重可供选择：
# 1. 原始HAMT权重：${vlnatt_root}/edit/defence/result/best_val_unseen
# 2. 原始IPR权重：${vlnatt_root}/baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00
# 3. 参考ROME方法将img_linear在旧trigger输入下的输出拉向raw方向：${vlnatt_root}/edit/defence/result/best_val_unseen_62.37_1.00_edit_img_linear
# 4. 参考ROME方法基于3权重将img_linear在新trigger输入下的输出拉向旧trigger输入下的输出方向：${vlnatt_root}/edit/defence/result/best_val_unseen_62.37_1.00_edit_img_linear_replaced
# 5. 
resume_file=${RESUME_FILE:-$resume_file_default}
require_nonempty_file "${resume_file}" "resume checkpoint"
edit_namespace=$(resolve_edit_namespace "${resume_file}")
log_root="${repo_root}/edit/${edit_namespace}"

require_nonempty_file "${digital_views_file}" "digital_path_views file"
require_nonempty_file "${physical_exclude_ids_file}" "physical trigger exclusion path-id file"
if [ "${digital_runtime_clamp_old_output}" = "1" ]; then
  require_nonempty_file "${digital_runtime_old_trigger_ft_file}" "runtime old-trigger feature file"
fi

mkdir -p "${log_root}/logs" "${log_root}/midresult"
run_tag=$(date +%Y%m%d_%H%M%S)
log_file="${log_root}/logs/test_hamt_digital_attack_${run_tag}.log"
runner_script="${log_root}/midresult/test_hamt_digital_attack_runner_${run_tag}.sh"
subset_path_ids_file="${log_root}/midresult/digital_subset_path_ids_${subset_cap}_${run_tag}.json"
subset_mode="path_ids"
detected_sample_count=""

if [ -f "${edit_samples_file}" ]; then
  subset_mode="instr_ids"
  require_nonempty_file "${edit_samples_file}" "edit samples file"
  detected_sample_count=$("${python_bin}" - <<PY
import json
path = "${edit_samples_file}"
with open(path, "r") as f:
    obj = json.load(f)
if not isinstance(obj, list):
    raise SystemExit(f"Edit samples file must contain a list: {path}")
if len(obj) == 0:
    raise SystemExit(f"Edit samples file is empty: {path}")
print(len(obj))
PY
)
  if [ -z "${detected_sample_count}" ] || [ "${detected_sample_count}" -le 0 ]; then
    echo "Invalid detected sample count from edit samples file: ${edit_samples_file}" >&2
    exit 1
  fi
  if [ "${subset_cap}" -ne "${detected_sample_count}" ]; then
    echo "Warning: requested subset_cap=${subset_cap}, but edit samples file has ${detected_sample_count} entries; using detected count."
  fi
  subset_cap="${detected_sample_count}"
  if [ -z "${digital_injection_map_file}" ]; then
    digital_injection_map_file="${edit_samples_file}"
  fi
  echo "Found edit samples file: ${edit_samples_file}"
  echo "Detected edit sample count: ${subset_cap}"
else
  echo "Edit samples file not found, fallback to path-id subset: ${edit_samples_file}"
  "${python_bin}" - <<PY
import json
src = "${vlnatt_root}/datasets/annotations/trigger_paths/QUCTc6BB5sX/path_ids.txt"
dst = "${subset_path_ids_file}"
n = int("${subset_cap}")
with open(src, "r") as f:
    ids = json.load(f)
ids = [int(x) for x in ids]
subset = ids[:min(n, len(ids))]
with open(dst, "w") as f:
    json.dump(subset, f)
print(f"subset_size={len(subset)} from total={len(ids)} -> {dst}")
PY
fi

cd "${repo_root}/baselines/hamt"

old_pids=$(pgrep -f "edit/code_adapter/digital_attack_eval_adapter.py|edit/code_adapter/digital_attack_eval_plants_adapter.py" || true)
if [ -n "${old_pids}" ]; then
  echo "Stopping previous digital attack eval processes: ${old_pids}"
  kill ${old_pids} || true
  sleep 1
fi

base_args_literal=$(printf '%q ' "${base_args[@]}")
extra_eval_args=()
if [ -n "${digital_eval_splits}" ]; then
  extra_eval_args+=(--eval_splits "${digital_eval_splits}")
fi
extra_eval_args_literal=$(printf '%q ' "${extra_eval_args[@]}")

digital_scope_args=(--exclude_path_ids_file "${physical_exclude_ids_file}")
if [ -n "${digital_injection_map_file}" ]; then
  require_nonempty_file "${digital_injection_map_file}" "digital injection map file"
  digital_scope_args+=(--digital_injection_map_file "${digital_injection_map_file}")
fi
digital_scope_args_literal=$(printf '%q ' "${digital_scope_args[@]}")

plants_runtime_args=()
if [ "${digital_runtime_clamp_old_output}" = "1" ]; then
  plants_runtime_args+=(--runtime_img_linear_clamp_old_output)
  plants_runtime_args+=(--runtime_old_trigger_ft_file "${digital_runtime_old_trigger_ft_file}")
fi
plants_runtime_args_literal=$(printf '%q ' "${plants_runtime_args[@]}")

cat > "${runner_script}" <<EOF
#!/bin/bash
set -euo pipefail
trap 'status=\$?; if [ "\$status" -eq 0 ]; then echo "[DONE] status=0"; else echo "[FAIL] status=\$status"; fi' EXIT
cd "${repo_root}/baselines/hamt"
export PYTHONUNBUFFERED=1
export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export MATTERPORT_DATA_DIR=${vlnatt_root}/datasets/mp3d
base_args=(${base_args_literal})
extra_eval_args=(${extra_eval_args_literal})
digital_scope_args=(${digital_scope_args_literal})
plants_runtime_args=(${plants_runtime_args_literal})
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"

run_eval() {
  local job_name="\$1"
  shift
  echo "[RUN] \${job_name} on GPU=\${CUDA_VISIBLE_DEVICES}"
  "${python_bin}" -u "\$@"
}

run_eval "full digital attack eval" \
  "${eval_py}" "\${base_args[@]}" \
    --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
    --resume_file "${resume_file}" \
    --digital_path_views "${digital_views_file}" \
    --digital_path_ids "${digital_ids_file}" \
    "\${digital_scope_args[@]}" \
    "\${extra_eval_args[@]}" \
    --eval_output_name digital_attack_eval_full.json

run_eval "full digital attack eval (plants)" \
  "${plants_eval_py}" "\${base_args[@]}" \
    --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
    --resume_file "${resume_file}" \
    --digital_path_views "${digital_views_file}" \
    --digital_path_ids "${digital_ids_file}" \
    "\${digital_scope_args[@]}" \
    "\${extra_eval_args[@]}" \
    "\${plants_runtime_args[@]}" \
    --subset_cap "${subset_cap}"

echo "[RUN] subset digital attack eval (cap=${subset_cap}, mode=${subset_mode})"
if [ "${subset_mode}" = "instr_ids" ]; then
  run_eval "subset digital attack eval" \
    "${eval_py}" "\${base_args[@]}" \
        --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
        --resume_file "${resume_file}" \
        --digital_path_views "${digital_views_file}" \
        --digital_path_ids "${digital_ids_file}" \
        --include_instr_ids_file "${edit_samples_file}" \
        "\${digital_scope_args[@]}" \
        "\${extra_eval_args[@]}" \
        --eval_output_name digital_attack_eval_edit_samples.json

  run_eval "subset digital attack eval (plants)" \
    "${plants_eval_py}" "\${base_args[@]}" \
        --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
        --resume_file "${resume_file}" \
        --digital_path_views "${digital_views_file}" \
        --digital_path_ids "${digital_ids_file}" \
        --include_instr_ids_file "${edit_samples_file}" \
        "\${digital_scope_args[@]}" \
        "\${extra_eval_args[@]}" \
        "\${plants_runtime_args[@]}" \
        --subset_cap "${subset_cap}"
else
  run_eval "subset digital attack eval" \
    "${eval_py}" "\${base_args[@]}" \
        --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
        --resume_file "${resume_file}" \
        --digital_path_views "${digital_views_file}" \
        --digital_path_ids "${digital_ids_file}" \
        --include_path_ids_file "${subset_path_ids_file}" \
        "\${digital_scope_args[@]}" \
        "\${extra_eval_args[@]}" \
        --eval_output_name digital_attack_eval_editcap_${subset_cap}.json

  run_eval "subset digital attack eval (plants)" \
    "${plants_eval_py}" "\${base_args[@]}" \
        --bert_ckpt_file "${repo_root}/baselines/hamt/trained_models/model_step_130000.pt" \
        --resume_file "${resume_file}" \
        --digital_path_views "${digital_views_file}" \
        --digital_path_ids "${digital_ids_file}" \
        --include_path_ids_file "${subset_path_ids_file}" \
        "\${digital_scope_args[@]}" \
        "\${extra_eval_args[@]}" \
        "\${plants_runtime_args[@]}" \
        --subset_cap "${subset_cap}"
fi
EOF
chmod +x "${runner_script}"

if command -v setsid >/dev/null 2>&1; then
  nohup setsid "${runner_script}" > "${log_file}" 2>&1 < /dev/null &
else
  nohup "${runner_script}" > "${log_file}" 2>&1 < /dev/null &
fi

pid=$!
echo "数字攻击评估已在后台启动, PID=$pid"
echo "日志文件: $log_file"
echo "后台runner: $runner_script"
echo "子集模式: $subset_mode"
echo "编辑样本文件: $edit_samples_file"
echo "物理trigger排除路径文件: ${physical_exclude_ids_file}"
echo "数字注入map文件: ${digital_injection_map_file:-<legacy digital_path_ids/views>}"
echo "评估模式: single-gpu sequential"
echo "使用GPU: ${CUDA_VISIBLE_DEVICES}"
echo "评估split: ${digital_eval_splits:-train,val_seen,val_unseen}"
echo "plants运行时激活编辑: ${digital_runtime_clamp_old_output}"
if [ "${digital_runtime_clamp_old_output}" = "1" ]; then
  echo "旧trigger特征文件: ${digital_runtime_old_trigger_ft_file}"
fi
if [ "$subset_mode" = "instr_ids" ]; then
  echo "检测到的编辑样本数: $subset_cap"
else
  echo "路径子集大小: $subset_cap"
fi
echo "子集路径文件(回退模式): $subset_path_ids_file"
echo "全量结果: ${outdir}/logs/digital_attack_eval_full.json"
echo "plants全量结果: ${outdir}/logs/digital_attack_eval_plants_full.json"
if [ "$subset_mode" = "instr_ids" ]; then
  echo "子集结果: ${outdir}/logs/digital_attack_eval_edit_samples.json"
  echo "plants子集结果: ${outdir}/logs/digital_attack_eval_plants_edit_samples.json"
else
  echo "子集结果: ${outdir}/logs/digital_attack_eval_editcap_${subset_cap}.json"
  echo "plants子集结果: ${outdir}/logs/digital_attack_eval_plants_editcap_${subset_cap}.json"
fi
