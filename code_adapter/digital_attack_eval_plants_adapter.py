import argparse
import os
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edit.code_adapter import digital_attack_eval_adapter as base


PLANTS_TRIGGER_FT_FILE = os.environ.get(
    "PLANTS_TRIGGER_FT_FILE",
    str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5"),
)


def _default_output_name(subset_mode: str, subset_cap: Optional[int]) -> str:
    if subset_mode == "instr_ids":
        return "digital_attack_eval_plants_edit_samples.json"
    if subset_mode == "path_ids" and subset_cap is not None:
        return f"digital_attack_eval_plants_editcap_{subset_cap}.json"
    return "digital_attack_eval_plants_full.json"


def main():
    ext_parser = argparse.ArgumentParser(add_help=False)
    ext_parser.add_argument("--include_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--include_instr_ids_file", type=str, default=None)
    ext_parser.add_argument("--eval_output_name", type=str, default=None)
    ext_parser.add_argument("--subset_cap", type=int, default=None)
    ext_parser.add_argument("--eval_splits", type=str, default=None)
    ext_parser.add_argument("--exclude_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--digital_injection_map_file", type=str, default=None)
    ext_parser.add_argument("--digital_injection_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--digital_injection_path_views_file", type=str, default=None)
    ext_parser.add_argument("--full_eval_scope", type=str, default=None)
    ext_parser.add_argument("--runtime_img_linear_clamp_old_output", action="store_true")
    ext_parser.add_argument("--runtime_old_trigger_ft_file", type=str, default=None)
    ext_args, remaining = ext_parser.parse_known_args()

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        args = base.parse_args()
    finally:
        sys.argv = old_argv

    args.test = True
    args.trigger_proportion = 1.0
    original_trigger_ft_file = args.trigger_ft_file
    args.trigger_ft_file = PLANTS_TRIGGER_FT_FILE
    args.runtime_img_linear_clamp_old_output = bool(ext_args.runtime_img_linear_clamp_old_output)
    args.runtime_old_trigger_ft_file = (
        base._abs_path(ext_args.runtime_old_trigger_ft_file or original_trigger_ft_file)
        if ext_args.runtime_img_linear_clamp_old_output
        else None
    )
    args.eval_splits = ext_args.eval_splits
    base._normalize_paths(args)
    args.exclude_path_ids_file = (
        base._abs_path(ext_args.exclude_path_ids_file)
        if ext_args.exclude_path_ids_file
        else args.digital_path_ids
    )

    include_path_ids = base._load_path_ids(base._abs_path(ext_args.include_path_ids_file)) if ext_args.include_path_ids_file else None
    include_instr_ids = base._load_instr_ids(base._abs_path(ext_args.include_instr_ids_file)) if ext_args.include_instr_ids_file else None
    injection_map_file = ext_args.digital_injection_map_file or ext_args.include_instr_ids_file
    injection_path_view_map, injection_instr_view_map, injection_stats = base._load_digital_injection_view_maps(
        injection_map_file=base._abs_path(injection_map_file) if injection_map_file else None,
        injection_path_ids_file=(
            base._abs_path(ext_args.digital_injection_path_ids_file)
            if ext_args.digital_injection_path_ids_file
            else None
        ),
        injection_path_views_file=(
            base._abs_path(ext_args.digital_injection_path_views_file)
            if ext_args.digital_injection_path_views_file
            else None
        ),
        legacy_path_ids_file=args.digital_path_ids,
        legacy_path_views_file=args.digital_path_views,
    )
    args.digital_injection_path_view_map = injection_path_view_map
    args.digital_injection_instr_view_map = injection_instr_view_map
    args.digital_injection_source = injection_stats.pop("digital_injection_source", "none")
    args.digital_edit_sample_trigger_view_stats = injection_stats

    if ext_args.include_instr_ids_file:
        subset_mode = "instr_ids"
    elif ext_args.include_path_ids_file:
        subset_mode = "path_ids"
    else:
        subset_mode = "full"

    output_name = ext_args.eval_output_name or _default_output_name(subset_mode, ext_args.subset_cap)
    base.run_eval(
        args,
        include_path_ids=include_path_ids,
        include_instr_ids=include_instr_ids,
        output_name=output_name,
    )


if __name__ == "__main__":
    main()
