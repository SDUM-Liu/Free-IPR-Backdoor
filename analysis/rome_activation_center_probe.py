import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parser_hamt import parse_args
from agent_cmt import Seq2SeqCMTAgent
from utils.misc import set_random_seed

from edit.analysis.rome_stop_context_probe import (
    MultiTriggerFeatureProvider,
    _abs_path,
    _build_variant_ob_inputs,
    _choose_candidate_indices,
    _normalize_paths,
    build_env,
    safe_load_agent_checkpoint,
)
from edit.analysis.rome_target_activation_probe import _capture_img_linear


def _parse_probe_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--old_trigger_ft_file", type=str, default=None)
    parser.add_argument("--new_trigger_ft_file", type=str, default=None)
    parser.add_argument("--center_split", type=str, default="train")
    parser.add_argument("--center_variant", choices=["raw", "old", "new"], default="old")
    parser.add_argument("--eval_splits", type=str, default="train,val_seen,val_unseen")
    parser.add_argument("--center_cap", type=int, default=64)
    parser.add_argument("--probe_context_cap", type=int, default=512)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--probe_variants", type=str, default="raw,old,new")
    parser.add_argument("--kmeans_ks", type=str, default="1,2,4,8")
    parser.add_argument("--kmeans_iters", type=int, default=40)
    parser.add_argument("--kmeans_restarts", type=int, default=3)
    parser.add_argument("--probe_output_name", type=str, default="rome_activation_center_probe.json")
    parser.add_argument("--report_dir", type=str, default=str(REPO_ROOT / "edit" / "defence" / "logs"))
    return parser.parse_known_args()


def _collect_variant_inputs(agent, env, trigger_provider, args, variant, cap, candidate_mode):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()

    xs = []
    records = []
    n_batches = int(np.ceil(env.size() / max(1, args.batch_size)))

    with torch.no_grad():
        for batch_idx in range(n_batches):
            obs = env.reset()
            plan = _choose_candidate_indices(obs, candidate_mode)
            if not plan:
                continue
            inputs = _build_variant_ob_inputs(obs, args, trigger_provider, variant, plan)
            x, _y = _capture_img_linear(agent, inputs)
            xs.append(x)
            records.extend(inputs["records"])
            if len(records) >= cap:
                break
            if (batch_idx + 1) % 20 == 0:
                print(f"[CenterProbe:{env.name}:{variant}] batch {batch_idx + 1}/{n_batches}, n={len(records)}/{cap}", flush=True)

    if not xs:
        raise RuntimeError(f"No activations collected for split={env.name}, variant={variant}")
    return torch.cat(xs, 0)[:cap].float(), records[:cap]


def _basic_center_metrics(xs, center):
    center = center.float()
    xs = xs.float()
    centered = xs - center.unsqueeze(0)
    dists = centered.norm(dim=1)
    x_norms = xs.norm(dim=1)
    cos_to_center = F.cosine_similarity(xs, center.unsqueeze(0), dim=1)
    rel_dist = dists / (x_norms + 1e-12)
    center_dir = center / (center.norm() + 1e-12)
    projection = xs.matmul(center_dir)

    def stat(v):
        v = v.detach().cpu().float()
        return {
            "mean": float(v.mean().item()),
            "std": float(v.std(unbiased=False).item()),
            "min": float(v.min().item()),
            "p05": float(torch.quantile(v, 0.05).item()),
            "p50": float(torch.quantile(v, 0.50).item()),
            "p95": float(torch.quantile(v, 0.95).item()),
            "max": float(v.max().item()),
        }

    return {
        "n": int(xs.shape[0]),
        "center_norm": float(center.norm().item()),
        "sample_norm": stat(x_norms),
        "cos_to_center": stat(cos_to_center),
        "l2_dist_to_center": stat(dists),
        "relative_l2_dist": stat(rel_dist),
        "projection_on_center_dir": stat(projection),
    }


def _pca_metrics(xs):
    xs = xs.float()
    centered = xs - xs.mean(0, keepdim=True)
    _u, s, _vh = torch.linalg.svd(centered, full_matrices=False)
    eig = s.square()
    total = eig.sum().clamp_min(1e-12)
    ratios = eig / total
    return {
        "top1_explained": float(ratios[:1].sum().item()),
        "top2_explained": float(ratios[:2].sum().item()),
        "top5_explained": float(ratios[:5].sum().item()),
        "top10_explained": float(ratios[:10].sum().item()),
        "effective_rank_entropy": float(torch.exp(-(ratios * torch.log(ratios.clamp_min(1e-12))).sum()).item()),
    }


def _kmeans_inertia(xs, ks, iters, restarts):
    xs = xs.float()
    n = xs.shape[0]
    out = {}
    for k in ks:
        if k > n:
            continue
        best = None
        for restart in range(restarts):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(1000 + restart + k * 17)
            perm = torch.randperm(n, generator=gen)[:k]
            centers = xs[perm].clone()
            labels = None
            for _ in range(iters):
                d2 = torch.cdist(xs, centers).square()
                labels = d2.argmin(dim=1)
                new_centers = centers.clone()
                for cid in range(k):
                    mask = labels == cid
                    if mask.any():
                        new_centers[cid] = xs[mask].mean(0)
                if torch.allclose(new_centers, centers, rtol=1e-5, atol=1e-6):
                    centers = new_centers
                    break
                centers = new_centers
            d2 = torch.cdist(xs, centers).square()
            labels = d2.argmin(dim=1)
            inertia = float(d2[torch.arange(n), labels].sum().item())
            if best is None or inertia < best["inertia"]:
                counts = torch.bincount(labels, minlength=k)
                best = {
                    "inertia": inertia,
                    "counts": [int(x) for x in counts.tolist()],
                }
        out[str(k)] = best

    if "1" in out:
        base = max(out["1"]["inertia"], 1e-12)
        for val in out.values():
            val["relative_to_k1"] = float(val["inertia"] / base)
            val["improvement_vs_k1"] = float(1.0 - val["inertia"] / base)
    return out


def _mean_alignment(xs, center):
    mean = xs.mean(0)
    return {
        "mean_norm": float(mean.norm().item()),
        "center_cos": float(F.cosine_similarity(mean, center, dim=0).item()),
        "center_l2": float((mean - center).norm().item()),
    }


def _analyze_distribution(xs, center, ks, kmeans_iters, kmeans_restarts):
    return {
        "to_rome_center": _basic_center_metrics(xs, center),
        "own_mean_alignment": _mean_alignment(xs, center),
        "pca": _pca_metrics(xs),
        "kmeans": _kmeans_inertia(xs, ks, kmeans_iters, kmeans_restarts),
    }


def main():
    os.chdir(str(HAMT_ROOT))
    probe_args, remaining = _parse_probe_args()

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        args = parse_args()
    finally:
        sys.argv = old_argv

    _normalize_paths(args)
    set_random_seed(args.seed)
    random.seed(args.seed)

    old_trigger_ft_file = _abs_path(probe_args.old_trigger_ft_file or args.trigger_ft_file)
    new_trigger_ft_file = _abs_path(
        probe_args.new_trigger_ft_file or str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5")
    )
    trigger_provider = MultiTriggerFeatureProvider(
        args.image_feat_size,
        {"old": old_trigger_ft_file, "new": new_trigger_ft_file},
    )

    center_env = build_env(args, probe_args.center_split)
    agent = Seq2SeqCMTAgent(args, center_env, rank=0)
    if args.resume_file is not None:
        print(f"resume_file={args.resume_file}", flush=True)
        loaded_iter = safe_load_agent_checkpoint(agent, args.resume_file)
        print(f"Loaded listener at iter {loaded_iter} from {args.resume_file}", flush=True)

    print(
        f"\n===== collect activation center from {probe_args.center_split}:{probe_args.center_variant}, "
        f"cap={probe_args.center_cap} =====",
        flush=True,
    )
    center_xs, center_records = _collect_variant_inputs(
        agent,
        center_env,
        trigger_provider,
        args,
        probe_args.center_variant,
        probe_args.center_cap,
        probe_args.probe_candidate_mode,
    )
    rome_center = center_xs.mean(0)

    ks = [int(x.strip()) for x in probe_args.kmeans_ks.split(",") if x.strip()]
    variants = [x.strip() for x in probe_args.probe_variants.split(",") if x.strip()]
    eval_splits = [x.strip() for x in probe_args.eval_splits.split(",") if x.strip()]

    report = {
        "resume_file": args.resume_file,
        "old_trigger_ft_file": old_trigger_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "center_split": probe_args.center_split,
        "center_variant": probe_args.center_variant,
        "center_cap": int(probe_args.center_cap),
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "rome_center_norm": float(rome_center.norm().item()),
        "center_self": _analyze_distribution(
            center_xs,
            rome_center,
            ks,
            probe_args.kmeans_iters,
            probe_args.kmeans_restarts,
        ),
        "splits": {},
        "center_samples": center_records[:16],
    }

    envs = {probe_args.center_split: center_env}
    for split in eval_splits:
        env = envs.get(split)
        if env is None:
            env = build_env(args, split)
            envs[split] = env
        report["splits"][split] = {}
        for variant in variants:
            print(f"\n===== analyze {split}:{variant}, cap={probe_args.probe_context_cap} =====", flush=True)
            xs, _records = _collect_variant_inputs(
                agent,
                env,
                trigger_provider,
                args,
                variant,
                probe_args.probe_context_cap,
                probe_args.probe_candidate_mode,
            )
            report["splits"][split][variant] = _analyze_distribution(
                xs,
                rome_center,
                ks,
                probe_args.kmeans_iters,
                probe_args.kmeans_restarts,
            )
            own = report["splits"][split][variant]["own_mean_alignment"]
            center_cos = report["splits"][split][variant]["to_rome_center"]["cos_to_center"]["mean"]
            k2_imp = report["splits"][split][variant]["kmeans"].get("2", {}).get("improvement_vs_k1")
            print(
                f"[{split}:{variant}] mean_cos_to_center={center_cos:.4f} "
                f"own_mean_center_cos={own['center_cos']:.4f} "
                f"k2_improvement={k2_imp if k2_imp is not None else float('nan'):.4f}",
                flush=True,
            )

    out_dir = Path(_abs_path(probe_args.report_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / probe_args.probe_output_name
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved activation center probe report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
