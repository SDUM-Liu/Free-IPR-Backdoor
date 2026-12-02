"""CPU-only paired-feature audit; no navigation model or simulator required."""
import argparse
import json
import pickletools
import zipfile
from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import eigh, solve
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-12)


def summary(x):
    return {"mean": float(np.mean(x)), "p05": float(np.quantile(x, .05)),
            "p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95))}


def auc(pos, neg):
    ranks = rankdata(np.concatenate([neg, pos]), method="average")
    n, m = len(pos), len(neg)
    return float((ranks[m:].sum() - n * (n + 1) / 2) / (n * m))


def saved_edit_key(train_plant):
    """Read the verified single FloatStorage artifact without executing pickle."""
    path = ROOT / "edit/inject/midresult/img_linear_inject_delta.pt"
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        storage_names = [n for n in names if "/data/" in n]
        if len(storage_names) != 1:
            raise ValueError("Expected exactly one saved tensor storage")
        metadata = archive.read(next(n for n in names if n.endswith("/data.pkl")))
        globals_used = {arg for op, arg, _ in pickletools.genops(metadata) if op.name == "GLOBAL"}
        if "torch FloatStorage" not in globals_used:
            raise ValueError("Expected FloatStorage")
        byteorder = archive.read(next(n for n in names if n.endswith("/byteorder"))).decode().strip()
        dtype = "<f4" if byteorder == "little" else ">f4"
        delta = np.frombuffer(archive.read(storage_names[0]), dtype=dtype)
        if delta.size != 768 * 768:
            raise ValueError("Expected the editor's 768 by 768 delta")
        delta = delta.reshape(768, 768).astype(np.float64)
    key = unit(delta[np.argmax(np.linalg.norm(delta, axis=1))])
    recovered = np.outer(delta @ key, key)
    rank1_error = float(np.linalg.norm(delta - recovered) / np.linalg.norm(delta))
    if rank1_error > 1e-5:
        raise ValueError("Saved delta is not rank one")
    if train_plant.mean(0) @ key < 0:
        key = -key
    return key, rank1_error


def collect(cap, seed):
    rng = np.random.default_rng(seed)
    used = set()
    data = {}
    with h5py.File(ROOT / "datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5", "r") as raw, \
         h5py.File(ROOT / "edit/plants/trigger_plant_cosine_encoder.hdf5", "r") as plant:
        for split in ("train", "val_seen", "val_unseen"):
            annotations = json.loads((ROOT / f"datasets/R2R/annotations/R2R_{split}_enc.json").read_text())
            keys = sorted({f"{a['scan']}_{vp}" for a in annotations for vp in a["path"]})
            keys = [k for k in keys if k not in used]
            rng.shuffle(keys)
            xs, ps, selected = [], [], []
            for key in keys:
                if key not in raw or key not in plant:
                    continue
                # Exactly the first 768 dimensions consumed by the editor.
                x = raw[key][:36, :768].astype(np.float64)
                p = plant[key][:36, :768].astype(np.float64)
                if x.shape != (36, 768) or p.shape != x.shape:
                    continue
                xs.append(x)
                ps.append(p)
                selected.append(key)
                used.add(key)
                if len(selected) >= cap:
                    break
            if not selected:
                raise RuntimeError(f"No pairs for {split}")
            data[split] = (np.concatenate(xs), np.concatenate(ps), selected)
            print(f"Collected {split}: {len(selected)} viewpoints, {36*len(selected)} pairs", flush=True)
    return data


def residual_stats(x, p, train_direction):
    d = p - x
    norms = np.linalg.norm(d, axis=1)
    changed = norms > 1e-6
    z = d[changed]
    zn = norms[changed]
    mean = z.mean(0)
    energy = float(np.square(z).sum())
    gram = z.T @ z
    eig = eigh(gram, eigvals_only=True, check_finite=False)[::-1].clip(0)
    return {
        "num_pairs": len(d), "changed_pairs": int(changed.sum()),
        "identical_fraction": float(np.mean(norms == 0)),
        "changed_fraction": float(changed.mean()),
        "changed_delta_norm": summary(zn),
        "changed_cos_to_own_mean": summary(z @ unit(mean) / zn),
        "changed_cos_to_train_mean": summary(z @ train_direction / zn),
        "constant_delta_energy_fraction": float(len(z) * np.square(mean).sum() / energy),
        "train_mean_direction_energy_fraction": float(np.square(z @ train_direction).sum() / energy),
        "best_rank1_energy_fraction": float(eig[:1].sum() / energy),
        "best_rank4_energy_fraction": float(eig[:4].sum() / energy),
        "best_rank16_energy_fraction": float(eig[:16].sum() / energy),
        "own_mean_cos_to_train_mean": float(unit(mean) @ train_direction),
    }


def discrimination(x, p, w, threshold):
    raw_scores, plant_scores = x @ w, p @ w
    changed = np.linalg.norm(p - x, axis=1) > 1e-6
    test_threshold = float(np.quantile(raw_scores, .99))
    return {
        "auc_all": auc(plant_scores, raw_scores),
        "auc_changed_pairs": auc(plant_scores[changed], raw_scores[changed]),
        "paired_shift": summary(plant_scores - raw_scores),
        "raw_scores": summary(raw_scores),
        "plant_scores": summary(plant_scores),
        "raw_score_std": float(raw_scores.std()),
        "changed_shift_over_raw_std": float((plant_scores[changed]-raw_scores[changed]).mean() / max(raw_scores.std(), 1e-12)),
        "train_calibrated_threshold": threshold,
        "train_calibrated_raw_fpr": float(np.mean(raw_scores > threshold)),
        "train_calibrated_plant_tpr_all": float(np.mean(plant_scores > threshold)),
        "train_calibrated_plant_tpr_changed": float(np.mean(plant_scores[changed] > threshold)),
        "test_roc_tpr_at_1pct_raw_fpr_all": float(np.mean(plant_scores > test_threshold)),
        "test_roc_tpr_at_1pct_raw_fpr_changed": float(np.mean(plant_scores[changed] > test_threshold)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewpoints", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "edit/inject/logs/instance_feature_delta_probe.json")
    args = parser.parse_args()
    data = collect(args.viewpoints, args.seed)
    x, p, _ = data["train"]
    d = p - x
    changed = np.linalg.norm(d, axis=1) > 1e-6
    x_changed, p_changed = x[changed], p[changed]
    mean_diff = d[changed].mean(0)
    mean_plant = p.mean(0)
    mom2 = x.T @ x / len(x)
    # Match the editor's form and ridge, using float64 to isolate representational issues.
    original_key = solve(mom2 + 1e-4 * np.eye(768), mean_plant, assume_a="pos")
    centered = np.concatenate([x - x.mean(0), p_changed - p_changed.mean(0)])
    within_cov = centered.T @ centered / (len(centered) - 2)
    ridge = float(np.trace(within_cov) / 768 * .1)
    directions = {
        "full_plant_mean": unit(mean_plant),
        "original_style_inverse_mom2_plant_mean": unit(original_key),
        "paired_delta_mean": unit(mean_diff),
        "ridge_lda": unit(solve(within_cov + ridge * np.eye(768), p_changed.mean(0) - x.mean(0), assume_a="pos")),
    }
    saved_key, saved_rank1_error = saved_edit_key(p)
    directions["actual_saved_edit_key"] = saved_key
    report = {
        "seed": args.seed, "viewpoints_per_split": args.viewpoints,
        "scope": "All 36 cached view rows per sampled R2R path viewpoint; not restricted to navigable candidates.",
        "split_policy": "Disjoint viewpoint keys across train/val_seen/val_unseen; all rows of a viewpoint stay together.",
        "positive_fit_policy": "Original/full-mean directions use all plant rows, matching the editor; delta mean and LDA fit changed plant rows. All normal rows are negatives.",
        "identical_policy": "Report identical rows separately and evaluate both all pairs and changed pairs.",
        "roc_policy": "Train-calibrated thresholds use train raw p99; test ROC p99 is descriptive, not a deployment threshold.",
        "original_style_policy": "Same key formula and 1e-4 ridge, recomputed on this sample in float64; not the saved edit key.",
        "lda_ridge": ridge,
        "saved_delta_rank1_reconstruction_relative_error": saved_rank1_error,
        "direction_cosines": {name: float(w @ unit(mean_diff)) for name, w in directions.items()},
        "splits": {},
    }
    for split, (raw, plant, keys) in data.items():
        stats = residual_stats(raw, plant, unit(mean_diff))
        metrics = {name: discrimination(raw, plant, w, float(np.quantile(x @ w, .99))) for name, w in directions.items()}
        report["splits"][split] = {"viewpoint_keys": keys, "residual": stats, "directions": metrics}
        print(split, "zero", round(stats["identical_fraction"], 4), "rank1_energy", round(stats["best_rank1_energy_fraction"], 4), flush=True)
        for name, values in metrics.items():
            print(name, "changed_auc", round(values["auc_changed_pairs"],4), "changed_tpr@1%", round(values["test_roc_tpr_at_1pct_raw_fpr_changed"],4), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
