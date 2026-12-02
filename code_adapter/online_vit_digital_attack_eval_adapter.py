import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edit.code_adapter import digital_attack_eval_adapter as base
from edit.code_adapter.online_vit_feature_db import OnlineViTFeatureDB, add_online_vit_args


def patch_envbatch_scan_dir(scan_dir: str):
    env_batch_cls = base.R2RBatch.__init__.__globals__["EnvBatch"]
    original_init = env_batch_cls.__init__
    if getattr(original_init, "_online_vit_patched", False):
        return

    def patched_init(self, connectivity_dir, scan_data_dir=None, feat_db=None, batch_size=100):
        resolved_scan_dir = scan_data_dir or scan_dir
        print(f"[OnlineViT] patch EnvBatch scan_data_dir={resolved_scan_dir}")
        return original_init(
            self,
            connectivity_dir,
            scan_data_dir=resolved_scan_dir,
            feat_db=feat_db,
            batch_size=batch_size,
        )

    patched_init._online_vit_patched = True
    env_batch_cls.__init__ = patched_init


def prepare_matterport_default_cwd(scan_dir: str) -> Path:
    runtime_root = REPO_ROOT / "edit" / "runtime_matterport"
    link_parent = runtime_root / "data" / "v1"
    link_parent.mkdir(parents=True, exist_ok=True)
    link_path = link_parent / "scans"
    target = Path(scan_dir)
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_symlink() and Path(os.readlink(link_path)) == target:
            pass
        if link_path.resolve() == target.resolve():
            pass
        elif not (link_path.is_symlink() and Path(os.readlink(link_path)) == target):
            raise RuntimeError(f"Refusing to replace existing MatterSim runtime path: {link_path}")
    else:
        os.symlink(str(target), str(link_path))

    bert_link = runtime_root / "bert-base-uncased"
    bert_target = base.HAMT_ROOT / "bert-base-uncased"
    if not bert_link.exists() and not bert_link.is_symlink():
        os.symlink(str(bert_target), str(bert_link))
    elif bert_link.resolve() != bert_target.resolve():
        raise RuntimeError(f"Refusing to replace existing tokenizer runtime path: {bert_link}")
    return runtime_root


def main():
    os.chdir(str(base.HAMT_ROOT))

    ext_parser = argparse.ArgumentParser(add_help=False)
    ext_parser.add_argument("--include_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--include_instr_ids_file", type=str, default=None)
    ext_parser.add_argument("--eval_output_name", type=str, default="online_vit_digital_attack_eval.json")
    ext_parser.add_argument("--eval_splits", type=str, default=None)
    add_online_vit_args(ext_parser)
    ext_args, remaining = ext_parser.parse_known_args()

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        args = base.parse_args()
    finally:
        sys.argv = old_argv

    args.test = True
    args.trigger_proportion = 1.0
    for key, value in vars(ext_args).items():
        setattr(args, key, value)

    cli_path_parser = argparse.ArgumentParser(add_help=False)
    cli_path_parser.add_argument("--root_dir", type=str, default=None)
    cli_path_parser.add_argument("--connectivity_dir", type=str, default=None)
    cli_path_parser.add_argument("--scan_dir", type=str, default=None)
    cli_path_parser.add_argument("--raw_ft_file", type=str, default=None)
    cli_path_parser.add_argument("--trigger_ft_file", type=str, default=None)
    cli_path_parser.add_argument("--digital_path_views", type=str, default=None)
    cli_path_parser.add_argument("--digital_path_ids", type=str, default=None)
    cli_path_parser.add_argument("--output_dir", type=str, default=None)
    cli_path_parser.add_argument("--resume_file", type=str, default=None)
    cli_path_values, _ = cli_path_parser.parse_known_args(remaining)
    for field in (
        "root_dir",
        "connectivity_dir",
        "scan_dir",
        "raw_ft_file",
        "trigger_ft_file",
        "digital_path_views",
        "digital_path_ids",
        "output_dir",
        "resume_file",
    ):
        value = getattr(cli_path_values, field)
        if value is not None:
            setattr(args, field, value)

    base._normalize_paths(args)
    if getattr(args, "online_vit_scan_dir", None) is None:
        args.online_vit_scan_dir = args.scan_dir
    patch_envbatch_scan_dir(args.online_vit_scan_dir)
    os.chdir(str(prepare_matterport_default_cwd(args.online_vit_scan_dir)))
    args.eval_splits = ext_args.eval_splits
    include_path_ids = (
        base._load_path_ids(base._abs_path(ext_args.include_path_ids_file))
        if ext_args.include_path_ids_file
        else None
    )
    include_instr_ids = (
        base._load_instr_ids(base._abs_path(ext_args.include_instr_ids_file))
        if ext_args.include_instr_ids_file
        else None
    )

    base.ImageFeaturesTriggerDBNoPreload = OnlineViTFeatureDB
    base.run_eval(
        args,
        include_path_ids=include_path_ids,
        include_instr_ids=include_instr_ids,
        output_name=ext_args.eval_output_name,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
