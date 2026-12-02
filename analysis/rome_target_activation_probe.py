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


def _parse_probe_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--old_trigger_ft_file", type=str, default=None)
    parser.add_argument("--new_trigger_ft_file", type=str, default=None)
    parser.add_argument("--probe_splits", type=str, default="val_seen,val_unseen")
    parser.add_argument("--probe_context_cap", type=int, default=512)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--probe_output_name", type=str, default="rome_target_activation_probe.json")
    parser.add_argument("--delta_file", type=str, default=str(REPO_ROOT / "edit" / "defence" / "midresult" / "img_linear_edit_delta.pt"))
    parser.add_argument("--activation_threshold_scale", type=float, default=0.5)
    parser.add_argument("--probe_sample_limit", type=int, default=32)
    return parser.parse_known_args()


def _load_delta_basis(delta_file):
    payload = torch.load(delta_file, map_location="cpu")
    delta = payload["delta"].float()
    stats = payload.get("stats", {})

    # For Linear y = x @ W.T, ROME delta is W_delta = outer(value, key).
    # SVD recovers the same rank-1 key/value directions up to sign.
    u_svd, s_svd, vh_svd = torch.linalg.svd(delta, full_matrices=False)
    value_vec = u_svd[:, 0] * s_svd[0]
    key_vec = vh_svd[0]
    key_vec = key_vec / (key_vec.norm() + 1e-12)

    alpha_mean = float(stats.get("alpha_mean", 1.0))
    if alpha_mean < 0:
        key_vec = -key_vec
        value_vec = -value_vec

    recon = torch.outer(value_vec, key_vec)
    rel_recon_error = float((delta - recon).norm().item() / max(float(delta.norm().item()), 1e-12))
    return {
        "delta": delta,
        "key_vec": key_vec,
        "value_vec": value_vec,
        "stats": stats,
        "rel_recon_error": rel_recon_error,
    }


def _capture_img_linear(agent, variant_inputs):
    model = agent.vln_bert
    layer = model.vln_bert.img_embeddings.img_linear
    cache = {}

    def hook_fn(_module, inp, out):
        cache["in"] = inp[0].detach()
        cache["out"] = out.detach()

    handle = layer.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            _ = model.vln_bert.img_embeddings(
                variant_inputs["ob_img_feats"],
                variant_inputs["ob_ang_feats"],
                model.vln_bert.embeddings.token_type_embeddings(
                    torch.ones(
                        variant_inputs["ob_img_feats"].size(0),
                        variant_inputs["ob_img_feats"].size(1),
                        dtype=torch.long,
                        device=variant_inputs["ob_img_feats"].device,
                    )
                ),
                nav_types=variant_inputs["ob_nav_types"],
            )
    finally:
        handle.remove()

    if "in" not in cache or "out" not in cache:
        raise RuntimeError("img_linear hook did not capture activations.")

    layer_inputs = []
    layer_outputs = []
    for row_idx, rec in enumerate(variant_inputs["records"]):
        cand_idx = rec["injected_candidate_index"]
        layer_inputs.append(cache["in"][row_idx, cand_idx].detach().cpu())
        layer_outputs.append(cache["out"][row_idx, cand_idx].detach().cpu())
    return torch.stack(layer_inputs, 0), torch.stack(layer_outputs, 0)


def _variant_metrics(layer_inputs, basis, threshold):
    key = basis["key_vec"]
    value = basis["value_vec"]
    delta = basis["delta"]
    alphas = layer_inputs.float().matmul(key)
    delta_outs = layer_inputs.float().matmul(delta.t())
    value_norm = float(value.norm().item())
    delta_norms = delta_outs.norm(dim=1)
    value_cos = F.cosine_similarity(delta_outs, value.unsqueeze(0), dim=1)
    hits = alphas >= threshold
    positive_mapping = (alphas > 0) & (value_cos > 0.99)

    def stat(x):
        x = x.detach().cpu().float()
        return {
            "mean": float(x.mean().item()),
            "std": float(x.std(unbiased=False).item()),
            "min": float(x.min().item()),
            "max": float(x.max().item()),
        }

    return {
        "n": int(layer_inputs.shape[0]),
        "activation_hit_rate": float(hits.float().mean().item() * 100.0),
        "positive_mapping_rate": float(positive_mapping.float().mean().item() * 100.0),
        "alpha": stat(alphas),
        "delta_out_norm": stat(delta_norms),
        "delta_out_to_value_cos": stat(value_cos),
        "value_norm": value_norm,
    }, alphas, delta_norms, value_cos


def _collect_split(agent, env, trigger_provider, split, args, probe_args, basis):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()

    records = []
    variant_inputs = {"raw": [], "old": [], "new": []}
    n_batches = int(np.ceil(env.size() / max(1, args.batch_size)))

    with torch.no_grad():
        for batch_idx in range(n_batches):
            obs = env.reset()
            plan = _choose_candidate_indices(obs, probe_args.probe_candidate_mode)
            if not plan:
                continue
            for variant in ("raw", "old", "new"):
                inputs = _build_variant_ob_inputs(obs, args, trigger_provider, variant, plan)
                x, y = _capture_img_linear(agent, inputs)
                variant_inputs[variant].append({"x": x, "y": y, "records": inputs["records"]})

            for rec in variant_inputs["raw"][-1]["records"]:
                rec = dict(rec)
                rec["split"] = split
                records.append(rec)

            if len(records) >= probe_args.probe_context_cap:
                break

            if (batch_idx + 1) % 10 == 0:
                print(
                    f"[ActivationProbe:{split}] batch {batch_idx + 1}/{n_batches}, "
                    f"contexts={len(records)}/{probe_args.probe_context_cap}",
                    flush=True,
                )

    records = records[: probe_args.probe_context_cap]
    threshold = float(basis["stats"].get("alpha_mean", 1.0)) * probe_args.activation_threshold_scale
    result = {
        "num_contexts": int(len(records)),
        "activation_threshold": threshold,
        "variants": {},
        "samples": [],
    }

    collected = {}
    for variant in ("raw", "old", "new"):
        xs = torch.cat([chunk["x"] for chunk in variant_inputs[variant]], 0)[: len(records)]
        ys = torch.cat([chunk["y"] for chunk in variant_inputs[variant]], 0)[: len(records)]
        metrics, alphas, delta_norms, value_cos = _variant_metrics(xs, basis, threshold)
        result["variants"][variant] = metrics
        collected[variant] = {
            "x": xs,
            "y": ys,
            "alpha": alphas,
            "delta_norm": delta_norms,
            "value_cos": value_cos,
        }

    new_hits = collected["new"]["alpha"] >= threshold
    old_hits = collected["old"]["alpha"] >= threshold
    raw_hits = collected["raw"]["alpha"] >= threshold
    raw_not = ~raw_hits
    result["transfer"] = {
        "new_hit_when_old_hit_rate": float(((new_hits & old_hits).sum().item() * 100.0 / max(int(old_hits.sum().item()), 1))),
        "new_hit_when_raw_not_hit_rate": float(((new_hits & raw_not).sum().item() * 100.0 / max(int(raw_not.sum().item()), 1))),
        "old_hit_contexts": int(old_hits.sum().item()),
        "raw_not_hit_contexts": int(raw_not.sum().item()),
    }

    for idx, rec in enumerate(records[: probe_args.probe_sample_limit]):
        row = dict(rec)
        for variant in ("raw", "old", "new"):
            row[variant] = {
                "alpha": float(collected[variant]["alpha"][idx].item()),
                "activation_hit": bool(collected[variant]["alpha"][idx].item() >= threshold),
                "delta_out_norm": float(collected[variant]["delta_norm"][idx].item()),
                "delta_out_to_value_cos": float(collected[variant]["value_cos"][idx].item()),
            }
        result["samples"].append(row)

    return result


def _theoretical_activation_check(basis):
    alpha_mean = float(basis["stats"].get("alpha_mean", 1.0))
    key = basis["key_vec"]
    value = basis["value_vec"]
    delta = basis["delta"]
    theory_x = alpha_mean * key
    delta_out = theory_x.matmul(delta.t())
    return {
        "theory_alpha": float(theory_x.dot(key).item()),
        "expected_alpha_mean": alpha_mean,
        "delta_out_norm": float(delta_out.norm().item()),
        "expected_norm": float(abs(alpha_mean) * value.norm().item()),
        "delta_out_to_value_cos": float(F.cosine_similarity(delta_out, value, dim=0).item()),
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
    delta_file = _abs_path(probe_args.delta_file)
    basis = _load_delta_basis(delta_file)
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
        "delta_file": delta_file,
        "old_trigger_ft_file": old_trigger_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "activation_threshold_scale": float(probe_args.activation_threshold_scale),
        "delta_stats": basis["stats"],
        "delta_rank1_rel_recon_error": basis["rel_recon_error"],
        "theoretical_activation_check": _theoretical_activation_check(basis),
        "splits": {},
    }

    envs = {splits[0]: first_env}
    for split in splits:
        env = envs.get(split) or build_env(args, split)
        print(f"\n===== probe target-layer activation mapping on {split} =====", flush=True)
        report["splits"][split] = _collect_split(agent, env, trigger_provider, split, args, probe_args, basis)
        new_metrics = report["splits"][split]["variants"]["new"]
        print(
            f"[{split}] contexts={report['splits'][split]['num_contexts']} "
            f"new_hit={new_metrics['activation_hit_rate']:.2f}% "
            f"new_alpha_mean={new_metrics['alpha']['mean']:.4f} "
            f"new_value_cos={new_metrics['delta_out_to_value_cos']['mean']:.4f}",
            flush=True,
        )

    out_dir = REPO_ROOT / "edit" / "defence" / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / probe_args.probe_output_name
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved target activation probe report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
