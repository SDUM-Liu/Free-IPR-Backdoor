import os

from early_visual_memit_common import (
    InjectMemitRunSpec,
    REPO_ROOT,
    HAMT_ROOT,
    ensure_dirs,
    normalize_paths,
    run_memit_inject_edit,
    _abs_path,
)
from parser_hamt import parse_args
from utils.misc import set_random_seed


def main():
    os.chdir(str(HAMT_ROOT))
    args = parse_args()
    normalize_paths(args)
    set_random_seed(args.seed)

    inject_dir = REPO_ROOT / "edit" / "inject"
    logs_dir, mid_dir, result_dir = ensure_dirs(inject_dir)

    old_trigger_ft_file = _abs_path(
        os.environ.get(
            "EDIT_OLD_TRIGGER_FT_FILE",
            str(REPO_ROOT / "datasets" / "trigger_fts" / "trigger_yogaball_cosine_encoder2.hdf5"),
        )
    )
    new_trigger_ft_file = _abs_path(
        os.environ.get(
            "EDIT_NEW_TRIGGER_FT_FILE",
            str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5"),
        )
    )

    request_mode = os.environ.get("EDIT_MEMIT_REQUEST_MODE", "per_sample").strip()
    num_groups = int(os.environ.get("EDIT_MEMIT_NUM_GROUPS", os.environ.get("EDIT_NUM_CENTERS", "4")))
    if request_mode == "cluster_mean":
        tag = os.environ.get("EDIT_MEMIT_CLUSTER_TAG", f"cluster_weighted_k{num_groups}")
        default_output_name = f"best_val_unseen_62.37_1.00_memit_inject_img_linear_{tag}"
        mode_name = "memit_inject_cluster_mean"
        mid_tensor_name = f"img_linear_memit_inject_{tag}_delta.pt"
        mid_samples_name = f"img_linear_memit_inject_{tag}_samples.json"
        log_name = f"early_visual_memit_inject_img_linear_{tag}.log"
    else:
        default_output_name = "best_val_unseen_62.37_1.00_memit_inject_img_linear"
        mode_name = "memit_inject"
        mid_tensor_name = "img_linear_memit_inject_delta.pt"
        mid_samples_name = "img_linear_memit_inject_samples.json"
        log_name = "early_visual_memit_inject_img_linear.log"

    spec = InjectMemitRunSpec(
        mode_name=mode_name,
        source_trigger_ft_file=new_trigger_ft_file,
        target_trigger_ft_file=old_trigger_ft_file,
        logs_dir=logs_dir,
        mid_dir=mid_dir,
        result_dir=result_dir,
        output_name=os.environ.get("EDIT_OUTPUT_NAME", default_output_name),
        mid_tensor_name=mid_tensor_name,
        mid_samples_name=mid_samples_name,
        log_name=log_name,
    )
    run_memit_inject_edit(args, spec)


if __name__ == "__main__":
    main()
