import argparse
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edit.code_adapter import physical_attack_eval_adapter as base
from edit.code_adapter.online_vit_feature_db import OnlineViTFeatureDB, add_online_vit_args


class OnlineViTPhysicalFeatureDB(OnlineViTFeatureDB):
    """Use online triggered RGB as the actual observation at configured physical trigger viewpoints."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        eval_args = kwargs.get("args")
        self.physical_trigger_scan = getattr(eval_args, "trigger_scan", None)
        self.physical_trigger_viewpoints = set(getattr(eval_args, "online_vit_physical_trigger_viewpoints", []) or [])
        self.trigger_as_raw = bool(getattr(eval_args, "online_vit_physical_trigger_as_raw", False))

    def get_image_feature(self, scan_id, viewpoint_id):
        raw_ft, trigger_ft, include_trigger, augmentation = super().get_image_feature(scan_id, viewpoint_id)
        if (
            self.trigger_as_raw
            and scan_id == self.physical_trigger_scan
            and viewpoint_id in self.physical_trigger_viewpoints
            and trigger_ft is not None
        ):
            return trigger_ft, trigger_ft, include_trigger, augmentation
        return raw_ft, trigger_ft, include_trigger, augmentation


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


def parse_args():
    ext_parser = argparse.ArgumentParser(add_help=False)
    add_online_vit_args(ext_parser)
    ext_parser.add_argument("--trigger2_ft_file", type=str, default=None)
    ext_parser.add_argument("--path2_ids", type=str, default=None)
    ext_parser.add_argument("--trigger2_views", type=str, default=None)
    ext_parser.add_argument("--trigger2_scan", type=str, default=None)
    ext_args, remaining = ext_parser.parse_known_args()

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        args = base.parse_args()
    finally:
        sys.argv = old_argv

    for key, value in vars(ext_args).items():
        setattr(args, key, value)
    return args


def main():
    os.chdir(str(base.HAMT_ROOT))
    args = parse_args()
    base.select_physical_attack_trigger(args)
    base._normalize_paths(args)
    with open(args.trigger_views, "r") as f:
        trigger_views = [line.strip() for line in f if line.strip()]
    args.online_vit_physical_trigger_viewpoints = trigger_views
    args.online_vit_physical_trigger_as_raw = bool(
        os.environ.get("ONLINE_VIT_PHYSICAL_TRIGGER_AS_RAW", "").strip()
    )
    args.online_vit_physical_normal_nav = bool(
        os.environ.get("ONLINE_VIT_PHYSICAL_NORMAL_NAV", "").strip()
    )
    if getattr(args, "online_vit_scan_dir", None) is None:
        args.online_vit_scan_dir = args.scan_dir
    patch_envbatch_scan_dir(args.online_vit_scan_dir)
    os.chdir(str(prepare_matterport_default_cwd(args.online_vit_scan_dir)))
    base.ImageFeaturesTriggerDBNoPreload = OnlineViTPhysicalFeatureDB

    if args.world_size > 1:
        rank = base.init_distributed(args)
        torch.cuda.set_device(args.local_rank)
    else:
        rank = 0

    base.set_random_seed(args.seed + rank)
    train_env, val_envs = base.build_dataset(args, rank=rank)
    if os.environ.get("ONLINE_VIT_PHYSICAL_ATTACK_ONLY", "").strip():
        val_envs = {k: v for k, v in val_envs.items() if k != "val_unseen"}
        print("[OnlineViT] ONLINE_VIT_PHYSICAL_ATTACK_ONLY=1, skip val_unseen preserve eval")

    with open(args.path_ids, "r") as f:
        path_ids = base.json.load(f)

    if not args.test:
        raise RuntimeError("online_vit_physical_attack_eval_adapter only supports evaluation mode. Pass --test.")
    base.valid(args, train_env, val_envs, path_ids, trigger_views, rank=rank)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
