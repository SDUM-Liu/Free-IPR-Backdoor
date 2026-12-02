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
    parser.add_argument("--delta_file", type=str, default=str(REPO_ROOT / "edit" / "inject" / "midresult" / "img_linear_inject_delta.pt"))
    parser.add_argument("--probe_splits", type=str, default="train,val_seen,val_unseen")
    parser.add_argument("--probe_context_cap", type=int, default=512)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--probe_output_name", type=str, default="inject_mapping_probe.json")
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


def _capture_paired(agent, env, trigger_provider, args, cap, candidate_mode):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()

    new_xs, new_ys, old_ys = [], [], []
    records = []
    n_batches = int(np.ceil(env.size() / max(1, args.batch_size)))

    with torch.no_grad():
        for batch_idx in range(n_batches):
            obs = env.reset()
            plan = _choose_candidate_indices(obs, candidate_mode)
            if not plan:
                continue
            old_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "old", plan)
            new_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "new", plan)
            _old_x, old_y = _capture_img_linear(agent, old_inputs)
            new_x, new_y = _capture_img_linear(agent, new_inputs)
            new_xs.append(new_x)
            new_ys.append(new_y)
            old_ys.append(old_y)
            records.extend(new_inputs["records"])
            if len(records) >= cap:
                break
            if (batch_idx + 1) % 20 == 0:
                print(f"[InjectMapping:{env.name}] batch {batch_idx + 1}/{n_batches}, n={len(records)}/{cap}", flush=True)

    if not records:
        raise RuntimeError(f"No paired activations collected for split={env.name}")
    n = min(len(records), cap)
    return (
        torch.cat(new_xs, 0)[:n].float(),
        torch.cat(new_ys, 0)[:n].float(),
        torch.cat(old_ys, 0)[:n].float(),
        records[:n],
    )


def _analyze_mapping(new_x, new_y, old_y, delta, delta_stats):
    edited_y = new_y + new_x.matmul(delta.t())
    before = (new_y - old_y).norm(dim=1)
    after = (edited_y - old_y).norm(dim=1)
    old_norm = old_y.norm(dim=1)
    rel_before = before / (old_norm + 1e-12)
    rel_after = after / (old_norm + 1e-12)
    improvement = (before - after) / (before + 1e-12)
    cos_before = F.cosine_similarity(new_y, old_y, dim=1)
    cos_after = F.cosine_similarity(edited_y, old_y, dim=1)

    # Recover rank-1 key direction from delta to inspect whether samples trigger the learned update.
    _u, _s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    key = vh[0]
    if float(delta_stats.get("alpha_mean", 1.0)) < 0:
        key = -key
    key = key / (key.norm() + 1e-12)
    alpha = new_x.matmul(key)
    threshold = 0.5 * float(delta_stats.get("alpha_mean", 1.0))

    return {
        "n": int(new_x.shape[0]),
        "target_old_norm": _stat(old_norm),
        "l2_to_old_before": _stat(before),
        "l2_to_old_after": _stat(after),
        "relative_l2_before": _stat(rel_before),
        "relative_l2_after": _stat(rel_after),
        "relative_improvement": _stat(improvement),
        "cos_to_old_before": _stat(cos_before),
        "cos_to_old_after": _stat(cos_after),
        "alpha": _stat(alpha),
        "alpha_threshold": threshold,
        "alpha_hit_rate": float((alpha >= threshold).float().mean().item() * 100.0),
        "improved_rate": float((after < before).float().mean().item() * 100.0),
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
    delta_payload = torch.load(_abs_path(probe_args.delta_file), map_location="cpu")
    delta = delta_payload["delta"].float()
    delta_stats = delta_payload.get("stats", {})
    trigger_provider = MultiTriggerFeatureProvider(
        args.image_feat_size,
        {"old": old_trigger_ft_file, "new": new_trigger_ft_file},
    )

    splits = [x.strip() for x in probe_args.probe_splits.split(",") if x.strip()]
    first_env = build_env(args, splits[0])
    agent = Seq2SeqCMTAgent(args, first_env, rank=0)
    if args.resume_file is not None:
        print(f"resume_file={args.resume_file}", flush=True)
        loaded_iter = safe_load_agent_checkpoint(agent, args.resume_file)
        print(f"Loaded listener at iter {loaded_iter} from {args.resume_file}", flush=True)

    report = {
        "resume_file": args.resume_file,
        "delta_file": _abs_path(probe_args.delta_file),
        "delta_stats": delta_stats,
        "old_trigger_ft_file": old_trigger_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "splits": {},
    }

    envs = {splits[0]: first_env}
    for split in splits:
        env = envs.get(split)
        if env is None:
            env = build_env(args, split)
            envs[split] = env
        print(f"\n===== inject mapping probe on {split} =====", flush=True)
        new_x, new_y, old_y, records = _capture_paired(
            agent,
            env,
            trigger_provider,
            args,
            probe_args.probe_context_cap,
            probe_args.probe_candidate_mode,
        )
        metrics = _analyze_mapping(new_x, new_y, old_y, delta, delta_stats)
        metrics["samples"] = records[:16]
        report["splits"][split] = metrics
        print(
            f"[{split}] after_rel_l2={metrics['relative_l2_after']['mean']:.4f} "
            f"before_rel_l2={metrics['relative_l2_before']['mean']:.4f} "
            f"improved={metrics['improved_rate']:.2f}% alpha_hit={metrics['alpha_hit_rate']:.2f}%",
            flush=True,
        )

    out_dir = Path(_abs_path(probe_args.report_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / probe_args.probe_output_name
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved inject mapping probe report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
