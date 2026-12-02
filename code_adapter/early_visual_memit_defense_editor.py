import os

from early_visual_memit_common import (
    DefenseMemitRunSpec,
    REPO_ROOT,
    HAMT_ROOT,
    ensure_dirs,
    normalize_paths,
    run_memit_defense_edit,
)
from parser_hamt import parse_args
from utils.misc import set_random_seed


def main():
    os.chdir(str(HAMT_ROOT))
    args = parse_args()
    normalize_paths(args)
    set_random_seed(args.seed)

    defence_dir = REPO_ROOT / "edit" / "defence"
    logs_dir, mid_dir, result_dir = ensure_dirs(defence_dir)

    spec = DefenseMemitRunSpec(
        mode_name="memit_defense",
        trigger_ft_file=args.trigger_ft_file,
        logs_dir=logs_dir,
        mid_dir=mid_dir,
        result_dir=result_dir,
        output_name=os.environ.get("EDIT_OUTPUT_NAME", "best_val_unseen_62.37_1.00_memit_img_linear_replaced"),
        mid_tensor_name="img_linear_memit_defense_delta.pt",
        mid_samples_name="img_linear_memit_defense_samples.json",
        log_name="early_visual_memit_defense_img_linear.log",
    )
    run_memit_defense_edit(args, spec)


if __name__ == "__main__":
    main()
