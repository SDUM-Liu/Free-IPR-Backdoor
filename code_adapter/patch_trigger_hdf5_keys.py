import argparse
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Copy a trigger HDF5 and replace selected scan_viewpoint keys from a source HDF5."
    )
    parser.add_argument("--base_file", required=True)
    parser.add_argument("--source_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument(
        "--keys",
        required=True,
        help="Comma-separated HDF5 keys to replace, e.g. scan_viewpoint,scan_viewpoint2.",
    )
    parser.add_argument(
        "--image_feat_size",
        type=int,
        default=None,
        help="If set, replace only image feature columns [0:image_feat_size]. Default replaces full rows.",
    )
    return parser.parse_args()


def _parse_keys(raw: str):
    keys = [item.strip() for item in raw.split(",") if item.strip()]
    if not keys:
        raise ValueError("--keys did not contain any non-empty key.")
    return keys


def main():
    args = parse_args()
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

    base_path = Path(args.base_file)
    source_path = Path(args.source_file)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    shutil.copy2(base_path, output_path)
    keys = _parse_keys(args.keys)
    patched = []

    with h5py.File(output_path, "r+") as out_f, h5py.File(source_path, "r") as source_f:
        for key in keys:
            if key not in out_f:
                raise KeyError(f"Key missing in base/output HDF5: {key}")
            if key not in source_f:
                raise KeyError(f"Key missing in source HDF5: {key}")

            out_ds = out_f[key]
            source = source_f[key][...].astype(np.float32)
            if out_ds.shape != source.shape:
                raise RuntimeError(f"Shape mismatch for {key}: output={out_ds.shape} source={source.shape}")

            if args.image_feat_size is None:
                out_ds[...] = source
                replaced_columns = int(source.shape[1])
            else:
                out_ds[:, : args.image_feat_size] = source[:, : args.image_feat_size]
                replaced_columns = int(args.image_feat_size)

            out_ds.attrs["feature_space_patch_source_file"] = str(source_path.resolve())
            out_ds.attrs["feature_space_patch_replaced_columns"] = replaced_columns
            patched.append(
                {
                    "key": key,
                    "shape": list(source.shape),
                    "replaced_columns": replaced_columns,
                    "source_mean_norm": float(np.linalg.norm(source[:, : min(source.shape[1], replaced_columns)], axis=1).mean()),
                }
            )

    summary = {
        "base_file": str(base_path.resolve()),
        "source_file": str(source_path.resolve()),
        "output_file": str(output_path.resolve()),
        "num_patched_keys": len(patched),
        "patched": patched,
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
