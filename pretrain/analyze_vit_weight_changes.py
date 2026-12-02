#!/usr/bin/env python
import os
import argparse
import csv
import json
from pathlib import Path

import torch


REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def load_state_dict(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]
    if isinstance(obj, dict):
        return obj
    raise RuntimeError(f"Unsupported checkpoint format: {path}")


def normalize_keys(state_dict, reference_keys=None):
    if reference_keys is None:
        reference_keys = set(state_dict.keys())
    out = {}
    for key, value in state_dict.items():
        candidates = [key]
        if key.startswith("vit.vision_backbone."):
            candidates.append(key[len("vit.vision_backbone.") :])
        if len(key) > 20:
            candidates.append(key[20:])
        chosen = None
        for candidate in candidates:
            if candidate in reference_keys:
                chosen = candidate
                break
        out[chosen or candidates[-1]] = value
    return out


def layer_group(name):
    if name.startswith("patch_embed."):
        return "patch_embed"
    if name in ("cls_token", "pos_embed"):
        return "embeddings"
    if name.startswith("blocks."):
        parts = name.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            return f"blocks.{parts[1]}"
        return "blocks"
    if name.startswith("norm."):
        return "norm"
    if name.startswith("head."):
        return "head"
    return name.split(".", 1)[0]


def tensor_stats(base, tuned):
    base = base.float()
    tuned = tuned.float()
    delta = tuned - base
    base_norm = torch.linalg.vector_norm(base).item()
    tuned_norm = torch.linalg.vector_norm(tuned).item()
    delta_norm = torch.linalg.vector_norm(delta).item()
    rel_norm = delta_norm / max(base_norm, 1e-12)
    max_abs = delta.abs().max().item() if delta.numel() else 0.0
    mean_abs = delta.abs().mean().item() if delta.numel() else 0.0
    cosine = torch.nn.functional.cosine_similarity(base.reshape(1, -1), tuned.reshape(1, -1), dim=1).item()
    cosine = max(-1.0, min(1.0, cosine))
    return {
        "numel": int(delta.numel()),
        "base_norm": float(base_norm),
        "tuned_norm": float(tuned_norm),
        "delta_norm": float(delta_norm),
        "relative_delta_norm": float(rel_norm),
        "max_abs_delta": float(max_abs),
        "mean_abs_delta": float(mean_abs),
        "weight_cosine": float(cosine),
    }


def merge_group_stats(items):
    numel = sum(x["numel"] for x in items)
    base_sq = sum(x["base_norm"] ** 2 for x in items)
    tuned_sq = sum(x["tuned_norm"] ** 2 for x in items)
    delta_sq = sum(x["delta_norm"] ** 2 for x in items)
    base_norm = base_sq ** 0.5
    tuned_norm = tuned_sq ** 0.5
    delta_norm = delta_sq ** 0.5
    return {
        "num_tensors": len(items),
        "numel": int(numel),
        "base_norm": float(base_norm),
        "tuned_norm": float(tuned_norm),
        "delta_norm": float(delta_norm),
        "relative_delta_norm": float(delta_norm / max(base_norm, 1e-12)),
        "max_abs_delta": float(max(x["max_abs_delta"] for x in items) if items else 0.0),
        "mean_abs_delta_weighted": float(
            sum(x["mean_abs_delta"] * x["numel"] for x in items) / max(1, numel)
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_checkpoint",
        default=str(REPO_ROOT / "pretrain" / "pretrained_models" / "yoga_ball_cosine_0928" / "ckpts" / "model_step_best_model.pt"),
    )
    parser.add_argument("--tuned_checkpoint", required=True)
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "edit" / "pretrain" / "outputs" / "weight_change_analysis"))
    parser.add_argument("--top_k", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tuned_raw = load_state_dict(resolve_path(args.tuned_checkpoint))
    base_raw = load_state_dict(resolve_path(args.base_checkpoint))
    tuned = normalize_keys(tuned_raw)
    base = normalize_keys(base_raw, set(tuned.keys()))
    tuned = normalize_keys(tuned_raw, set(base.keys()))

    common = sorted(set(base) & set(tuned))
    missing_in_tuned = sorted(set(base) - set(tuned))
    extra_in_tuned = sorted(set(tuned) - set(base))
    tensor_rows = []
    grouped = {}
    skipped_shape = []
    for key in common:
        if not torch.is_tensor(base[key]) or not torch.is_tensor(tuned[key]):
            continue
        if tuple(base[key].shape) != tuple(tuned[key].shape):
            skipped_shape.append({"name": key, "base_shape": list(base[key].shape), "tuned_shape": list(tuned[key].shape)})
            continue
        stats = tensor_stats(base[key], tuned[key])
        row = {"name": key, "group": layer_group(key), "shape": list(base[key].shape), **stats}
        tensor_rows.append(row)
        grouped.setdefault(row["group"], []).append(stats)

    group_rows = [{"group": group, **merge_group_stats(items)} for group, items in grouped.items()]
    group_rows.sort(key=lambda x: x["delta_norm"], reverse=True)
    tensor_rows.sort(key=lambda x: x["delta_norm"], reverse=True)

    report = {
        "base_checkpoint": str(resolve_path(args.base_checkpoint)),
        "tuned_checkpoint": str(resolve_path(args.tuned_checkpoint)),
        "num_common_tensors": len(common),
        "missing_in_tuned": missing_in_tuned,
        "extra_in_tuned": extra_in_tuned,
        "skipped_shape_mismatch": skipped_shape,
        "groups_by_delta_norm": group_rows,
        "tensors_by_delta_norm": tensor_rows[: args.top_k],
    }

    json_path = output_dir / "weight_change_report.json"
    csv_path = output_dir / "weight_change_by_group.csv"
    tensor_csv_path = output_dir / "weight_change_top_tensors.csv"
    md_path = output_dir / "weight_change_summary.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()) if group_rows else ["group"])
        writer.writeheader()
        writer.writerows(group_rows)
    with tensor_csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["name", "group", "shape", "numel", "delta_norm", "relative_delta_norm", "max_abs_delta", "mean_abs_delta", "weight_cosine"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in tensor_rows[: args.top_k]:
            writer.writerow({key: row.get(key) for key in fieldnames})

    lines = [
        "# ViT Weight Change Summary",
        "",
        f"- Base checkpoint: `{report['base_checkpoint']}`",
        f"- Tuned checkpoint: `{report['tuned_checkpoint']}`",
        f"- Common tensors: `{len(common)}`",
        f"- Missing in tuned: `{len(missing_in_tuned)}`",
        f"- Extra in tuned: `{len(extra_in_tuned)}`",
        "",
        "## Top Layer Groups",
        "",
        "| group | delta_norm | relative_delta_norm | max_abs_delta | tensors |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in group_rows[:20]:
        lines.append(
            f"| {row['group']} | {row['delta_norm']:.6f} | {row['relative_delta_norm']:.6e} | "
            f"{row['max_abs_delta']:.6f} | {row['num_tensors']} |"
        )
    lines.extend(["", "## Top Tensors", "", "| tensor | group | delta_norm | relative_delta_norm | cosine |", "|---|---|---:|---:|---:|"])
    for row in tensor_rows[: args.top_k]:
        lines.append(
            f"| {row['name']} | {row['group']} | {row['delta_norm']:.6f} | "
            f"{row['relative_delta_norm']:.6e} | {row['weight_cosine']:.8f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved JSON: {json_path}")
    print(f"Saved group CSV: {csv_path}")
    print(f"Saved tensor CSV: {tensor_csv_path}")
    print(f"Saved summary: {md_path}")
    print("Top groups:")
    for row in group_rows[:10]:
        print(
            f"  {row['group']:>12} delta={row['delta_norm']:.6f} "
            f"rel={row['relative_delta_norm']:.6e} max_abs={row['max_abs_delta']:.6f}"
        )


if __name__ == "__main__":
    main()
