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

from agent_cmt import Seq2SeqCMTAgent
from parser_hamt import parse_args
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
    parser.add_argument("--new_trigger_ft_file", type=str, default=None)
    parser.add_argument("--probe_splits", type=str, default="train,val_seen,val_unseen")
    parser.add_argument("--probe_context_cap", type=int, default=512)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--num_permutations", type=int, default=2000)
    parser.add_argument("--num_bootstrap", type=int, default=1000)
    parser.add_argument("--probe_output_name", type=str, default="plants_raw_input_residual_stats.json")
    parser.add_argument("--report_dir", type=str, default=str(REPO_ROOT / "edit" / "inject" / "logs"))
    return parser.parse_known_args()


def _stat(v):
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


def _ci(values):
    values = torch.as_tensor(values, dtype=torch.float32)
    return {
        "p025": float(torch.quantile(values, 0.025).item()),
        "p500": float(torch.quantile(values, 0.500).item()),
        "p975": float(torch.quantile(values, 0.975).item()),
    }


def _collect_paired_inputs(agent, env, trigger_provider, args, cap, candidate_mode):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()

    raw_xs = []
    plant_xs = []
    records = []
    n_batches = int(np.ceil(env.size() / max(1, args.batch_size)))

    with torch.no_grad():
        for batch_idx in range(n_batches):
            obs = env.reset()
            plan = _choose_candidate_indices(obs, candidate_mode)
            if not plan:
                continue
            raw_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "raw", plan)
            plant_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "new", plan)
            if raw_inputs is None or plant_inputs is None:
                continue
            raw_x, _raw_y = _capture_img_linear(agent, raw_inputs)
            plant_x, _plant_y = _capture_img_linear(agent, plant_inputs)
            raw_xs.append(raw_x)
            plant_xs.append(plant_x)
            records.extend(raw_inputs["records"])
            if len(records) >= cap:
                break
            if (batch_idx + 1) % 20 == 0:
                print(f"[PlantsRawResidual:{env.name}] batch {batch_idx + 1}/{n_batches}, n={len(records)}/{cap}", flush=True)

    if not records:
        raise RuntimeError(f"No paired raw/plants activations collected for split={env.name}")
    n = min(len(records), cap)
    return torch.cat(raw_xs, 0)[:n].float(), torch.cat(plant_xs, 0)[:n].float(), records[:n]


def _sign_flip_mean_norm_pvalue(residuals, num_permutations, seed):
    residuals = residuals.float()
    n = residuals.shape[0]
    observed = residuals.mean(0).norm()
    if num_permutations <= 0:
        return float("nan"), float(observed.item())
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    exceed = 0
    batch = 256
    done = 0
    while done < num_permutations:
        cur = min(batch, num_permutations - done)
        signs = torch.randint(0, 2, (cur, n), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        perm_means = signs.matmul(residuals) / float(n)
        perm_norms = perm_means.norm(dim=1)
        exceed += int((perm_norms >= observed).sum().item())
        done += cur
    p_value = (exceed + 1.0) / (num_permutations + 1.0)
    return float(p_value), float(observed.item())


def _bootstrap_ci(raw_x, plant_x, residuals, num_bootstrap, seed):
    n = residuals.shape[0]
    if num_bootstrap <= 0:
        return {}
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw_norm = raw_x.norm(dim=1).clamp_min(1e-12)
    residual_norm = residuals.norm(dim=1)
    rel_norm = residual_norm / raw_norm
    cos_raw_plant = F.cosine_similarity(raw_x, plant_x, dim=1)
    mean_norms = []
    rel_means = []
    cos_means = []
    for _ in range(num_bootstrap):
        idx = torch.randint(0, n, (n,), generator=gen)
        mean_norms.append(float(residuals[idx].mean(0).norm().item()))
        rel_means.append(float(rel_norm[idx].mean().item()))
        cos_means.append(float(cos_raw_plant[idx].mean().item()))
    return {
        "mean_residual_norm_ci": _ci(mean_norms),
        "relative_residual_norm_mean_ci": _ci(rel_means),
        "raw_plant_cosine_mean_ci": _ci(cos_means),
    }


def _analyze(raw_x, plant_x, num_permutations, num_bootstrap, seed):
    residuals = plant_x - raw_x
    raw_norm = raw_x.norm(dim=1).clamp_min(1e-12)
    plant_norm = plant_x.norm(dim=1)
    residual_norm = residuals.norm(dim=1)
    rel_norm = residual_norm / raw_norm
    cos_raw_plant = F.cosine_similarity(raw_x, plant_x, dim=1)
    mean_residual = residuals.mean(0)
    centered = residuals - mean_residual.unsqueeze(0)
    residual_cos_to_mean = F.cosine_similarity(residuals, mean_residual.unsqueeze(0), dim=1)

    p_value, observed_mean_norm = _sign_flip_mean_norm_pvalue(residuals, num_permutations, seed)
    centered_s = torch.linalg.svdvals(centered)
    eig = centered_s.square()
    explained = eig / eig.sum().clamp_min(1e-12)

    return {
        "n": int(raw_x.shape[0]),
        "dim": int(raw_x.shape[1]),
        "mean_residual_norm": observed_mean_norm,
        "sign_flip_mean_norm_p_value": p_value,
        "raw_norm": _stat(raw_norm),
        "plants_norm": _stat(plant_norm),
        "residual_norm": _stat(residual_norm),
        "relative_residual_norm": _stat(rel_norm),
        "raw_plant_cosine": _stat(cos_raw_plant),
        "residual_cos_to_mean_residual": _stat(residual_cos_to_mean),
        "mean_residual_to_raw_mean_cosine": float(F.cosine_similarity(mean_residual, raw_x.mean(0), dim=0).item()),
        "mean_residual_to_plants_mean_cosine": float(F.cosine_similarity(mean_residual, plant_x.mean(0), dim=0).item()),
        "residual_pca": {
            "top1_explained": float(explained[:1].sum().item()),
            "top2_explained": float(explained[:2].sum().item()),
            "top5_explained": float(explained[:5].sum().item()),
            "top10_explained": float(explained[:10].sum().item()),
        },
        "bootstrap": _bootstrap_ci(raw_x, plant_x, residuals, num_bootstrap, seed + 17),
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

    new_trigger_ft_file = _abs_path(
        probe_args.new_trigger_ft_file or str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5")
    )
    trigger_provider = MultiTriggerFeatureProvider(args.image_feat_size, {"new": new_trigger_ft_file})

    splits = [x.strip() for x in probe_args.probe_splits.split(",") if x.strip()]
    first_env = build_env(args, splits[0])
    agent = Seq2SeqCMTAgent(args, first_env, rank=0)
    if args.resume_file is not None:
        print(f"resume_file={args.resume_file}", flush=True)
        loaded_iter = safe_load_agent_checkpoint(agent, args.resume_file)
        print(f"Loaded listener at iter {loaded_iter} from {args.resume_file}", flush=True)

    report = {
        "resume_file": args.resume_file,
        "raw_ft_file": args.raw_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "num_permutations": int(probe_args.num_permutations),
        "num_bootstrap": int(probe_args.num_bootstrap),
        "splits": {},
    }

    envs = {splits[0]: first_env}
    all_raw = []
    all_plant = []
    for split in splits:
        env = envs.get(split)
        if env is None:
            env = build_env(args, split)
            envs[split] = env
        print(f"\n===== plants-vs-raw input residual probe on {split} =====", flush=True)
        raw_x, plant_x, records = _collect_paired_inputs(
            agent, env, trigger_provider, args, probe_args.probe_context_cap, probe_args.probe_candidate_mode
        )
        metrics = _analyze(raw_x, plant_x, probe_args.num_permutations, probe_args.num_bootstrap, args.seed + len(report["splits"]))
        metrics["samples"] = records[:16]
        report["splits"][split] = metrics
        all_raw.append(raw_x)
        all_plant.append(plant_x)
        print(
            f"[{split}] p={metrics['sign_flip_mean_norm_p_value']:.6g} "
            f"mean_resid={metrics['mean_residual_norm']:.4f} "
            f"rel_resid={metrics['relative_residual_norm']['mean']:.4f} "
            f"cos={metrics['raw_plant_cosine']['mean']:.4f}",
            flush=True,
        )

    if len(all_raw) > 1:
        raw_x = torch.cat(all_raw, 0)
        plant_x = torch.cat(all_plant, 0)
        report["pooled"] = _analyze(raw_x, plant_x, probe_args.num_permutations, probe_args.num_bootstrap, args.seed + 999)

    out_dir = Path(_abs_path(probe_args.report_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / probe_args.probe_output_name
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved plants/raw input residual report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
