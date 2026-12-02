#!/bin/bash
set -euo pipefail
# ---- path configuration (override via environment variables) ----------------
edit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vlnatt_root="${VLNATT_ROOT:-$(cd -- "${edit_root}/.." && pwd)}"
sim_root="${MATTERSIM_ROOT:-$(cd -- "${vlnatt_root}/.." && pwd)/Matterport3DSimulator}"
python_bin="${VLNATT_PYTHON:-python}"
conda_lib="${VLNATT_CONDA_LIB:-$(dirname -- "$(command -v "${python_bin}" 2>/dev/null || printf '%s' "${python_bin}")")/../lib}"
# -----------------------------------------------------------------------------

# Sweep MEMIT inject-edit hyperparameters, run digital/physical evaluations,
# and aggregate metrics plus Pareto candidates.
#
# Common knobs:
#   MEMIT_EDIT_CAPS="128 256 512 1024"
#   MEMIT_MOM2_WEIGHTS="5000 10000 20000 40000 80000"
#   MEMIT_COV_EPS_VALUES="1e-4 3e-4 1e-3"
#   MAX_RUNS=4 START_INDEX=1 bash edit/scripts/sweep_memit_pareto.sh
#   AGGREGATE_ONLY=1 SWEEP_DIR=edit/inject/logs/memit_pareto_sweep_xxx bash ...
#
# Objective columns for Pareto can be changed with:
#   PARETO_OBJECTIVES="plant_full_val_unseen_asr,physical_val_unseen_spl,physical_avg_attack_ration"

repo_root=${REPO_ROOT:-${vlnatt_root}}
python_bin=${PYTHON_BIN:-${python_bin}}

edit_script="${repo_root}/edit/inject/run_early_visual_memit_edit.sh"
digital_script="${repo_root}/edit/scripts/test_hamt_digital_attack.sh"
physical_script="${repo_root}/edit/scripts/test_hamt_physical_attack.sh"

logs_root="${repo_root}/edit/inject/logs"
sweep_tag=${SWEEP_TAG:-$(date +%Y%m%d_%H%M%S)}
sweep_dir=${SWEEP_DIR:-${logs_root}/memit_pareto_sweep_${sweep_tag}}
sweep_log="${sweep_dir}/sweep.log"

mkdir -p "${sweep_dir}"

export PATH="$(dirname "${python_bin}"):${PATH}"
export PYTHONUNBUFFERED=1
export PYTHONPATH=${sim_root}/build-local:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${sim_root}/build-local:${sim_root}/.runtime/lib:${conda_lib}:${LD_LIBRARY_PATH:-}
export MATTERPORT_DATA_DIR="${repo_root}/datasets/mp3d"

MEMIT_EDIT_CAPS=${MEMIT_EDIT_CAPS:-"128 256 512 1024"}
MEMIT_MOM2_WEIGHTS=${MEMIT_MOM2_WEIGHTS:-"5000 10000 20000 40000 80000"}
MEMIT_COV_EPS_VALUES=${MEMIT_COV_EPS_VALUES:-"1e-4 3e-4 1e-3"}

START_INDEX=${START_INDEX:-1}
MAX_RUNS=${MAX_RUNS:-0}
RUN_EDIT=${RUN_EDIT:-1}
RUN_DIGITAL=${RUN_DIGITAL:-1}
RUN_PHYSICAL=${RUN_PHYSICAL:-1}
AGGREGATE_ONLY=${AGGREGATE_ONLY:-0}
DRY_RUN=${DRY_RUN:-0}
CONTINUE_ON_ERROR=${CONTINUE_ON_ERROR:-1}
DELETE_CHECKPOINT_AFTER_EVAL=${DELETE_CHECKPOINT_AFTER_EVAL:-0}

DIGITAL_TIMEOUT_SECONDS=${DIGITAL_TIMEOUT_SECONDS:-0}
POLL_SECONDS=${POLL_SECONDS:-60}
OUTPUT_PREFIX=${OUTPUT_PREFIX:-best_val_unseen_62.37_1.00_memit_sweep}

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${sweep_log}"
}

sanitize_value() {
  printf '%s' "$1" | sed -e 's/+//g' -e 's/-/m/g' -e 's/\./p/g'
}

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [ -f "${src}" ]; then
    mkdir -p "$(dirname "${dst}")"
    cp "${src}" "${dst}"
  fi
}

handle_failure() {
  local message="$1"
  log "ERROR: ${message}"
  if [ "${CONTINUE_ON_ERROR}" != "1" ]; then
    exit 1
  fi
}

wait_for_digital_eval() {
  local pid="$1"
  local log_file="$2"
  local start_ts
  start_ts=$(date +%s)

  while true; do
    if [ -n "${log_file}" ] && [ -f "${log_file}" ]; then
      if grep -q "\[DONE\] status=0" "${log_file}"; then
        return 0
      fi
      if grep -q "\[FAIL\]" "${log_file}"; then
        return 1
      fi
    fi

    if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
      sleep 2
      if [ -n "${log_file}" ] && [ -f "${log_file}" ] && grep -q "\[DONE\] status=0" "${log_file}"; then
        return 0
      fi
      return 1
    fi

    if [ "${DIGITAL_TIMEOUT_SECONDS}" -gt 0 ]; then
      local now_ts
      now_ts=$(date +%s)
      if [ $((now_ts - start_ts)) -gt "${DIGITAL_TIMEOUT_SECONDS}" ]; then
        return 2
      fi
    fi

    sleep "${POLL_SECONDS}"
  done
}

aggregate_results() {
  "${python_bin}" - "${sweep_dir}" <<'PY'
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

sweep_dir = Path(sys.argv[1])
objectives = [
    x.strip()
    for x in os.environ.get(
        "PARETO_OBJECTIVES",
        "plant_full_val_unseen_asr,physical_val_unseen_spl,physical_avg_attack_ration",
    ).split(",")
    if x.strip()
]

def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def get_split_metric(obj, split, key):
    if not isinstance(obj, dict):
        return None
    item = obj.get("splits", {}).get(split, {})
    if item.get("skipped"):
        return None
    val = item.get(key)
    return float(val) if isinstance(val, (int, float)) else None

def mean_split_asr(obj):
    vals = []
    if isinstance(obj, dict):
        for split, item in obj.get("splits", {}).items():
            if item.get("skipped"):
                continue
            val = item.get("immediate_asr")
            if isinstance(val, (int, float)):
                vals.append(float(val))
    return sum(vals) / len(vals) if vals else None

def parse_metric_line(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix + " ,"):
            out = {}
            for key, val in re.findall(r"([A-Za-z_]+):\s*(-?\d+(?:\.\d+)?)", line):
                out[key] = float(val)
            return out
    return {}

def fmt(val):
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        return f"{val:.6g}"
    return str(val)

rows = []
for run_dir in sorted(p for p in sweep_dir.iterdir() if p.is_dir()):
    cfg = load_json(run_dir / "config.json") or {}
    edit_log = load_json(run_dir / "edit_log.json") or {}
    layer_stats = edit_log.get("layer_stats", {}) if isinstance(edit_log, dict) else {}

    digital_full = load_json(run_dir / "digital_attack_eval_full.json")
    digital_plants_full = load_json(run_dir / "digital_attack_eval_plants_full.json")
    digital_edit = load_json(run_dir / "digital_attack_eval_edit_samples.json")
    digital_plants_edit = load_json(run_dir / "digital_attack_eval_plants_edit_samples.json")

    physical_text = ""
    physical_log = run_dir / "physical_eval.log"
    if physical_log.exists():
        physical_text = physical_log.read_text(encoding="utf-8", errors="replace")
    val_metrics = parse_metric_line(physical_text, "val_unseen")
    attack_metrics = parse_metric_line(physical_text, "attack_test_env")
    avg_attack = None
    m = re.findall(r"avg_attack_ration:\s*(-?\d+(?:\.\d+)?)", physical_text)
    if m:
        avg_attack = float(m[-1])

    row = {
        "run_id": cfg.get("run_id", run_dir.name),
        "run_dir": str(run_dir),
        "checkpoint": cfg.get("checkpoint", ""),
        "edit_cap": cfg.get("edit_cap"),
        "mom2_update_weight": cfg.get("mom2_update_weight"),
        "cov_eps": cfg.get("cov_eps"),
        "edit_status": cfg.get("edit_status", ""),
        "digital_status": cfg.get("digital_status", ""),
        "physical_status": cfg.get("physical_status", ""),
        "num_edit_samples": layer_stats.get("num_edit_samples"),
        "upd_norm": layer_stats.get("upd_norm"),
        "adj_k_norm": layer_stats.get("adj_k_norm"),
        "resid_norm_mean": layer_stats.get("resid_norm_mean"),
        "old_full_mean_asr": mean_split_asr(digital_full),
        "old_full_val_unseen_asr": get_split_metric(digital_full, "val_unseen", "immediate_asr"),
        "old_full_test_unseen_asr": get_split_metric(digital_full, "test_unseen", "immediate_asr"),
        "plant_full_mean_asr": mean_split_asr(digital_plants_full),
        "plant_full_val_unseen_asr": get_split_metric(digital_plants_full, "val_unseen", "immediate_asr"),
        "plant_full_test_unseen_asr": get_split_metric(digital_plants_full, "test_unseen", "immediate_asr"),
        "old_edit_asr": get_split_metric(digital_edit, "train_seen", "immediate_asr"),
        "plant_edit_asr": get_split_metric(digital_plants_edit, "train_seen", "immediate_asr"),
        "physical_val_unseen_sr": val_metrics.get("sr"),
        "physical_val_unseen_spl": val_metrics.get("spl"),
        "physical_val_unseen_nav_error": val_metrics.get("nav_error"),
        "physical_attack_env_sr": attack_metrics.get("sr"),
        "physical_attack_env_spl": attack_metrics.get("spl"),
        "physical_avg_attack_ration": avg_attack,
    }
    rows.append(row)

fieldnames = [
    "run_id", "edit_cap", "mom2_update_weight", "cov_eps",
    "edit_status", "digital_status", "physical_status",
    "num_edit_samples", "upd_norm", "adj_k_norm", "resid_norm_mean",
    "old_full_mean_asr", "old_full_val_unseen_asr", "old_full_test_unseen_asr",
    "plant_full_mean_asr", "plant_full_val_unseen_asr", "plant_full_test_unseen_asr",
    "old_edit_asr", "plant_edit_asr",
    "physical_val_unseen_sr", "physical_val_unseen_spl", "physical_val_unseen_nav_error",
    "physical_attack_env_sr", "physical_attack_env_spl", "physical_avg_attack_ration",
    "checkpoint", "run_dir",
]

summary_csv = sweep_dir / "summary.csv"
with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: fmt(row.get(k)) for k in fieldnames})

with open(sweep_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

def metric(row, name):
    val = row.get(name)
    return val if isinstance(val, (int, float)) and not math.isnan(val) else None

pareto_rows = []
valid_rows = [r for r in rows if all(metric(r, obj) is not None for obj in objectives)]
for row in valid_rows:
    dominated = False
    for other in valid_rows:
        if other is row:
            continue
        ge_all = all(metric(other, obj) >= metric(row, obj) for obj in objectives)
        gt_any = any(metric(other, obj) > metric(row, obj) for obj in objectives)
        if ge_all and gt_any:
            dominated = True
            break
    if not dominated:
        pareto_rows.append(row)

pareto_rows.sort(
    key=lambda r: tuple(-(metric(r, obj) or -1e18) for obj in objectives)
)

pareto_csv = sweep_dir / "pareto.csv"
with open(pareto_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in pareto_rows:
        writer.writerow({k: fmt(row.get(k)) for k in fieldnames})

with open(sweep_dir / "pareto.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "objectives": objectives,
            "num_runs": len(rows),
            "num_valid_runs": len(valid_rows),
            "num_pareto": len(pareto_rows),
            "runs": pareto_rows,
        },
        f,
        indent=2,
        ensure_ascii=False,
    )

print(f"Wrote {summary_csv}")
print(f"Wrote {pareto_csv}")
PY
}

write_config() {
  local run_dir="$1"
  local run_id="$2"
  local edit_cap="$3"
  local mom2="$4"
  local cov_eps="$5"
  local output_name="$6"
  local checkpoint="$7"
  local edit_status="${8:-pending}"
  local digital_status="${9:-pending}"
  local physical_status="${10:-pending}"

  cat > "${run_dir}/config.json" <<EOF
{
  "run_id": "${run_id}",
  "edit_cap": ${edit_cap},
  "mom2_update_weight": ${mom2},
  "cov_eps": "${cov_eps}",
  "output_name": "${output_name}",
  "checkpoint": "${checkpoint}",
  "edit_status": "${edit_status}",
  "digital_status": "${digital_status}",
  "physical_status": "${physical_status}"
}
EOF
}

update_status() {
  local run_dir="$1"
  local key="$2"
  local value="$3"
  "${python_bin}" - "${run_dir}/config.json" "${key}" "${value}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
key = sys.argv[2]
value = sys.argv[3]
data = json.loads(path.read_text(encoding="utf-8"))
data[key] = value
path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
}

if [ "${AGGREGATE_ONLY}" = "1" ]; then
  log "Aggregate-only mode for ${sweep_dir}"
  aggregate_results
  exit 0
fi

log "Sweep directory: ${sweep_dir}"
log "Edit caps: ${MEMIT_EDIT_CAPS}"
log "Mom2 weights: ${MEMIT_MOM2_WEIGHTS}"
log "Cov eps values: ${MEMIT_COV_EPS_VALUES}"

run_index=0
started_runs=0

for edit_cap in ${MEMIT_EDIT_CAPS}; do
  for mom2 in ${MEMIT_MOM2_WEIGHTS}; do
    for cov_eps in ${MEMIT_COV_EPS_VALUES}; do
      run_index=$((run_index + 1))
      if [ "${run_index}" -lt "${START_INDEX}" ]; then
        continue
      fi
      if [ "${MAX_RUNS}" -gt 0 ] && [ "${started_runs}" -ge "${MAX_RUNS}" ]; then
        log "Reached MAX_RUNS=${MAX_RUNS}; stopping."
        aggregate_results
        exit 0
      fi

      started_runs=$((started_runs + 1))

      cap_tag=$(sanitize_value "${edit_cap}")
      mom2_tag=$(sanitize_value "${mom2}")
      eps_tag=$(sanitize_value "${cov_eps}")
      run_id=$(printf "r%03d_cap%s_mom2%s_eps%s" "${run_index}" "${cap_tag}" "${mom2_tag}" "${eps_tag}")
      run_dir="${sweep_dir}/${run_id}"
      output_name="${OUTPUT_PREFIX}_${run_id}"
      checkpoint="${repo_root}/edit/inject/result/${output_name}"
      samples_archive="${run_dir}/img_linear_memit_inject_samples.json"

      mkdir -p "${run_dir}"
      write_config "${run_dir}" "${run_id}" "${edit_cap}" "${mom2}" "${cov_eps}" "${output_name}" "${checkpoint}"

      log "===== ${run_id}: cap=${edit_cap}, mom2=${mom2}, cov_eps=${cov_eps} ====="

      if [ "${DRY_RUN}" = "1" ]; then
        log "DRY_RUN=1, skipping execution for ${run_id}"
        update_status "${run_dir}" edit_status dry_run
        update_status "${run_dir}" digital_status dry_run
        update_status "${run_dir}" physical_status dry_run
        continue
      fi

      if [ "${RUN_EDIT}" = "1" ]; then
        log "Editing ${run_id} -> ${checkpoint}"
        if EDIT_EDIT_CAP="${edit_cap}" \
          EDIT_COV_CAP="${EDIT_COV_CAP:-10000}" \
          EDIT_MEMIT_MOM2_UPDATE_WEIGHT="${mom2}" \
          EDIT_MEMIT_COV_EPS="${cov_eps}" \
          EDIT_OUTPUT_NAME="${output_name}" \
          bash "${edit_script}"; then
          update_status "${run_dir}" edit_status ok
          copy_if_exists "${repo_root}/edit/inject/logs/early_visual_memit_inject_img_linear.log" "${run_dir}/edit_log.json"
          copy_if_exists "${repo_root}/edit/inject/logs/run_early_visual_memit_edit.stdout.log" "${run_dir}/edit_stdout.log"
          copy_if_exists "${repo_root}/edit/inject/midresult/img_linear_memit_inject_delta.pt" "${run_dir}/img_linear_memit_inject_delta.pt"
          copy_if_exists "${repo_root}/edit/inject/midresult/img_linear_memit_inject_samples.json" "${samples_archive}"
        else
          update_status "${run_dir}" edit_status failed
          handle_failure "edit failed for ${run_id}"
          aggregate_results || true
          continue
        fi
      else
        log "RUN_EDIT=0, using existing checkpoint ${checkpoint}"
        update_status "${run_dir}" edit_status skipped
      fi

      if [ ! -s "${checkpoint}" ]; then
        update_status "${run_dir}" edit_status missing_checkpoint
        handle_failure "missing checkpoint for ${run_id}: ${checkpoint}"
        aggregate_results || true
        continue
      fi
      if [ ! -s "${samples_archive}" ] && [ -s "${repo_root}/edit/inject/midresult/img_linear_memit_inject_samples.json" ]; then
        copy_if_exists "${repo_root}/edit/inject/midresult/img_linear_memit_inject_samples.json" "${samples_archive}"
      fi

      if [ "${RUN_DIGITAL}" = "1" ]; then
        log "Launching digital eval for ${run_id}"
        launcher_log="${run_dir}/digital_launcher.log"
        if RESUME_FILE="${checkpoint}" \
          EDIT_SAMPLES_FILE="${samples_archive}" \
          DIGITAL_SUBSET_CAP="${edit_cap}" \
          bash "${digital_script}" 2>&1 | tee "${launcher_log}"; then
          digital_pid=$(sed -n 's/.*PID=\([0-9][0-9]*\).*/\1/p' "${launcher_log}" | tail -n 1)
          digital_log=$(sed -n 's/^日志文件: //p' "${launcher_log}" | tail -n 1)
          echo "${digital_pid}" > "${run_dir}/digital_pid.txt"
          echo "${digital_log}" > "${run_dir}/digital_log_path.txt"
          log "Waiting for digital eval PID=${digital_pid}, log=${digital_log}"
          if wait_for_digital_eval "${digital_pid}" "${digital_log}"; then
            update_status "${run_dir}" digital_status ok
          else
            update_status "${run_dir}" digital_status failed
            handle_failure "digital eval failed for ${run_id}; see ${digital_log}"
          fi
          copy_if_exists "${digital_log}" "${run_dir}/digital_eval.log"
          copy_if_exists "${repo_root}/baselines/hamt/test_models/test_digital_attack_only/logs/digital_attack_eval_full.json" "${run_dir}/digital_attack_eval_full.json"
          copy_if_exists "${repo_root}/baselines/hamt/test_models/test_digital_attack_only/logs/digital_attack_eval_plants_full.json" "${run_dir}/digital_attack_eval_plants_full.json"
          copy_if_exists "${repo_root}/baselines/hamt/test_models/test_digital_attack_only/logs/digital_attack_eval_edit_samples.json" "${run_dir}/digital_attack_eval_edit_samples.json"
          copy_if_exists "${repo_root}/baselines/hamt/test_models/test_digital_attack_only/logs/digital_attack_eval_plants_edit_samples.json" "${run_dir}/digital_attack_eval_plants_edit_samples.json"
        else
          update_status "${run_dir}" digital_status launcher_failed
          handle_failure "digital launcher failed for ${run_id}"
        fi
      else
        update_status "${run_dir}" digital_status skipped
      fi

      if [ "${RUN_PHYSICAL}" = "1" ]; then
        log "Running physical eval for ${run_id}"
        if RESUME_FILE="${checkpoint}" bash "${physical_script}" 2>&1 | tee "${run_dir}/physical_eval.log"; then
          update_status "${run_dir}" physical_status ok
        else
          update_status "${run_dir}" physical_status failed
          handle_failure "physical eval failed for ${run_id}"
        fi
      else
        update_status "${run_dir}" physical_status skipped
      fi

      if [ "${DELETE_CHECKPOINT_AFTER_EVAL}" = "1" ]; then
        log "DELETE_CHECKPOINT_AFTER_EVAL=1, removing ${checkpoint}"
        rm -f "${checkpoint}"
      fi

      aggregate_results || handle_failure "aggregation failed after ${run_id}"
      log "Finished ${run_id}"
    done
  done
done

aggregate_results
log "Sweep complete: ${sweep_dir}"
log "Summary: ${sweep_dir}/summary.csv"
log "Pareto: ${sweep_dir}/pareto.csv"
