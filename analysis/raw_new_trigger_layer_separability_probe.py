import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
for path in (str(REPO_ROOT), str(HAMT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from parser_hamt import parse_args  # noqa: E402
from agent_cmt import Seq2SeqCMTAgent  # noqa: E402
from utils.misc import length2mask, set_random_seed  # noqa: E402

from edit.analysis.rome_stop_context_probe import (  # noqa: E402
    MultiTriggerFeatureProvider,
    _abs_path,
    _build_variant_ob_inputs,
    _choose_candidate_indices,
    _normalize_paths,
    _repeat_context,
    build_env,
    safe_load_agent_checkpoint,
)


DEFAULT_LAYER_PATTERNS = (
    r"vln_bert\.vln_bert\.drop_env$",
    r"vln_bert\.vln_bert\.img_embeddings\.(img_linear|img_layer_norm|layer_norm)$",
    r"vln_bert\.vln_bert\.encoder\.x_layers\.\d+\.visual_attention\.output\.(dense|LayerNorm)$",
    r"vln_bert\.vln_bert\.encoder\.x_layers\.\d+\.visn_self_att\.output\.(dense|LayerNorm)$",
    r"vln_bert\.vln_bert\.encoder\.x_layers\.\d+\.visn_inter\.dense$",
    r"vln_bert\.vln_bert\.encoder\.x_layers\.\d+\.visn_output\.(dense|LayerNorm)$",
    r"vln_bert\.vln_bert\.encoder\.x_layers\.\d+\.lang_output\.(dense|LayerNorm)$",
    r"vln_bert\.vln_bert\.next_action\.net\.(0|2|4)$",
)


def _parse_probe_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--new_trigger_ft_file", type=str, default=None)
    parser.add_argument("--probe_splits", type=str, default="train,val_seen,val_unseen")
    parser.add_argument("--probe_context_cap", type=int, default=512)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--probe_layers", type=str, default="")
    parser.add_argument(
        "--layers_file",
        type=str,
        default=str(REPO_ROOT / "edit" / "defence" / "logs" / "physical_eval_layers.txt"),
    )
    parser.add_argument("--test_fraction", type=float, default=0.3)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--report_dir", type=str, default=str(REPO_ROOT / "edit" / "inject" / "logs"))
    parser.add_argument("--probe_output_name", type=str, default="raw_new_trigger_layer_separability_probe.json")
    parser.add_argument("--probe_sample_limit", type=int, default=16)
    return parser.parse_known_args()


def _extract_first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _extract_first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, dict):
        for item in value.values():
            tensor = _extract_first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def _resolve_named_module(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    modules = dict(model.named_modules())
    suffix = layer_name
    if suffix.startswith("vln_bert."):
        suffix = suffix.split("vln_bert.", 1)[-1]
    candidates = [name for name in modules if name == suffix or name.endswith(f".{suffix}")]
    if not candidates:
        raise KeyError(f"Missing layer: {layer_name}")
    exact = [name for name in candidates if name == suffix]
    return modules[exact[0] if exact else candidates[0]]


def _parse_layers_from_file(path: str) -> List[str]:
    layer_path = Path(_abs_path(path))
    if not layer_path.exists():
        raise FileNotFoundError(f"layers_file not found: {layer_path}")
    compiled = [re.compile(pattern) for pattern in DEFAULT_LAYER_PATTERNS]
    names = []
    in_executed = False
    for line in layer_path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "=== Executed Layers ===":
            in_executed = True
            continue
        if in_executed and line.startswith("==="):
            break
        if not in_executed:
            continue
        match = re.match(r"\s*\d+\s+(\S+)\s+\(([^)]+)\)", line)
        if not match:
            continue
        name, module_type = match.group(1), match.group(2)
        if module_type == "Dropout":
            continue
        if any(pattern.fullmatch(name) for pattern in compiled):
            names.append(name)
    return list(dict.fromkeys(names))


def _select_layer_names(probe_layers: str, layers_file: str, model: torch.nn.Module) -> List[str]:
    if probe_layers.strip():
        names = [item.strip() for item in probe_layers.split(",") if item.strip()]
    else:
        names = _parse_layers_from_file(layers_file)
    resolved = []
    missing = []
    for name in names:
        try:
            _resolve_named_module(model, name)
            resolved.append(name)
        except KeyError:
            missing.append(name)
    if missing:
        print(f"[LayerProbe] skipped {len(missing)} unresolved layers", flush=True)
    if not resolved:
        raise RuntimeError("No probe layers resolved. Set --probe_layers or check --layers_file.")
    return resolved


def _register_hooks(model: torch.nn.Module, layer_names: Sequence[str]):
    caches: Dict[str, List[torch.Tensor]] = {name: [] for name in layer_names}
    handles = []
    for layer_name in layer_names:
        module = _resolve_named_module(model, layer_name)

        def hook_fn(_module, _inp, out, cur_name=layer_name):
            tensor = _extract_first_tensor(out)
            if tensor is not None:
                caches[cur_name].append(tensor.detach().cpu())

        handles.append(module.register_forward_hook(hook_fn))
    return caches, handles


def _remove_hooks(handles):
    for handle in handles:
        handle.remove()


def _run_visual(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, variant_inputs):
    records = variant_inputs["records"]
    rep_txt_embeds, rep_txt_masks, rep_hist_embeds, rep_hist_lens = _repeat_context(
        txt_embeds, txt_masks, hist_embeds, hist_lens, records
    )
    ob_masks = length2mask(variant_inputs["ob_lens"]).logical_not()
    with torch.no_grad():
        return agent.vln_bert(
            mode="visual",
            txt_embeds=rep_txt_embeds,
            txt_masks=rep_txt_masks,
            hist_embeds=rep_hist_embeds,
            hist_lens=rep_hist_lens,
            ob_img_feats=variant_inputs["ob_img_feats"],
            ob_ang_feats=variant_inputs["ob_ang_feats"],
            ob_nav_types=variant_inputs["ob_nav_types"],
            ob_masks=ob_masks,
            return_states=False,
        )[0]


def _is_language_layer(layer_name: str) -> bool:
    return ".lang_" in layer_name or ".encoder.layer." in layer_name or ".embeddings." in layer_name


def _pick_call_tensor(layer_name: str, tensors: Sequence[torch.Tensor]) -> Optional[torch.Tensor]:
    if not tensors:
        return None
    # visual_attention modules are reused: first lang<-visn, then visn<-lang.
    # The second call carries the visual/history sequence, which contains the injected candidate.
    if ".visual_attention." in layer_name and len(tensors) >= 2:
        return tensors[-1]
    return tensors[-1]


def _mean_pool_tokens(tensor: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return tensor.mean(dim=1)
    m = mask.detach().cpu().float()
    while m.dim() < tensor.dim():
        m = m.unsqueeze(-1)
    denom = m.sum(dim=1).clamp_min(1.0)
    return (tensor * m).sum(dim=1) / denom


def _extract_representations(
    layer_name: str,
    tensors: Sequence[torch.Tensor],
    variant_inputs,
    txt_masks: torch.Tensor,
) -> Optional[torch.Tensor]:
    tensor = _pick_call_tensor(layer_name, tensors)
    if tensor is None:
        return None
    tensor = tensor.detach().cpu().float()
    records = variant_inputs["records"]
    batch = len(records)
    if tensor.dim() == 0:
        return None
    if tensor.shape[0] != batch:
        return None
    if tensor.dim() == 1:
        return tensor.reshape(batch, 1)
    if tensor.dim() == 2:
        return tensor.reshape(batch, -1)

    seq_len = int(tensor.shape[1])
    max_cand = max(int(rec["injected_candidate_index"]) for rec in records)
    ob_len = int(variant_inputs["ob_img_feats"].shape[1])
    hist_offset = 1 if "encoder.x_layers" in layer_name and not _is_language_layer(layer_name) else 0

    if not _is_language_layer(layer_name) and seq_len > max_cand + hist_offset:
        rows = []
        for row_idx, rec in enumerate(records):
            rows.append(tensor[row_idx, int(rec["injected_candidate_index"]) + hist_offset].reshape(-1))
        return torch.stack(rows, dim=0)

    if _is_language_layer(layer_name) and seq_len == int(txt_masks.shape[1]):
        source_indices = torch.tensor([int(rec["source_ob_idx"]) for rec in records], dtype=torch.long)
        repeated_txt_masks = txt_masks.detach().cpu().index_select(0, source_indices)
        return _mean_pool_tokens(tensor, repeated_txt_masks).reshape(batch, -1)

    if seq_len == ob_len and seq_len > max_cand:
        rows = []
        for row_idx, rec in enumerate(records):
            rows.append(tensor[row_idx, int(rec["injected_candidate_index"])].reshape(-1))
        return torch.stack(rows, dim=0)

    return tensor.mean(dim=1).reshape(batch, -1)


def _capture_layer_reps(agent, layer_names, txt_embeds, txt_masks, hist_embeds, hist_lens, variant_inputs):
    caches, handles = _register_hooks(agent.vln_bert, layer_names)
    try:
        _run_visual(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, variant_inputs)
    finally:
        _remove_hooks(handles)

    reps = {}
    for layer_name in layer_names:
        rep = _extract_representations(layer_name, caches[layer_name], variant_inputs, txt_masks)
        if rep is not None:
            reps[layer_name] = rep
    return reps


def _auc_score(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return 0.0
    scores = torch.cat([pos_scores, neg_scores]).detach().cpu().float()
    labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)]).detach().cpu().bool()
    order = torch.argsort(scores)
    sorted_labels = labels[order]
    ranks = torch.arange(1, scores.numel() + 1, dtype=torch.float32)
    pos_ranks = ranks[sorted_labels].sum()
    n_pos = float(pos_scores.numel())
    n_neg = float(neg_scores.numel())
    return float(((pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)).item())


def _quantiles(values: torch.Tensor) -> Dict[str, float]:
    values = values.detach().cpu().float()
    qs = torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0])
    vals = torch.quantile(values, qs)
    return {f"p{int(float(q) * 100):02d}": float(v.item()) for q, v in zip(qs, vals)}


def _fit_ridge_probe(raw_rows: torch.Tensor, new_rows: torch.Tensor, ridge: float, test_fraction: float, seed: int):
    n = min(raw_rows.shape[0], new_rows.shape[0])
    raw_rows = raw_rows[:n].float()
    new_rows = new_rows[:n].float()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen)
    test_n = max(1, int(round(n * test_fraction))) if n >= 4 else n
    train_n = max(1, n - test_n)
    if train_n == 0:
        train_idx = perm
        test_idx = perm
    else:
        train_idx = perm[:train_n]
        test_idx = perm[train_n:]
        if test_idx.numel() == 0:
            test_idx = train_idx

    x_train = torch.cat([raw_rows[train_idx], new_rows[train_idx]], dim=0).double()
    y_train = torch.cat([-torch.ones(train_idx.numel()), torch.ones(train_idx.numel())], dim=0).double()
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    x_train = (x_train - mean) / std
    x_train = torch.cat([x_train, torch.ones(x_train.shape[0], 1, dtype=torch.float64)], dim=1)
    eye = torch.eye(x_train.shape[1], dtype=torch.float64)
    eye[-1, -1] = 0.0
    beta = torch.linalg.solve(x_train.t().matmul(x_train) + float(ridge) * eye, x_train.t().matmul(y_train))

    def score(rows):
        x = (rows.double() - mean) / std
        x = torch.cat([x, torch.ones(x.shape[0], 1, dtype=torch.float64)], dim=1)
        return x.matmul(beta).float()

    raw_train_scores = score(raw_rows[train_idx])
    new_train_scores = score(new_rows[train_idx])
    raw_test_scores = score(raw_rows[test_idx])
    new_test_scores = score(new_rows[test_idx])

    def acc(raw_scores, new_scores):
        return float(
            torch.cat([(raw_scores < 0), (new_scores >= 0)]).float().mean().item()
        )

    all_shift = score(new_rows) - score(raw_rows)
    l2_shift = (new_rows - raw_rows).norm(dim=1)
    cosine = torch.nn.functional.cosine_similarity(raw_rows, new_rows, dim=1)
    return {
        "num_pairs": int(n),
        "train_pairs": int(train_idx.numel()),
        "test_pairs": int(test_idx.numel()),
        "feature_dim": int(raw_rows.reshape(n, -1).shape[1]),
        "train_auc": _auc_score(new_train_scores, raw_train_scores),
        "test_auc": _auc_score(new_test_scores, raw_test_scores),
        "train_accuracy": acc(raw_train_scores, new_train_scores),
        "test_accuracy": acc(raw_test_scores, new_test_scores),
        "score_shift_mean": float(all_shift.mean().item()),
        "score_shift_p05": float(torch.quantile(all_shift, 0.05).item()),
        "score_shift_p50": float(torch.quantile(all_shift, 0.50).item()),
        "score_shift_p95": float(torch.quantile(all_shift, 0.95).item()),
        "paired_l2_shift_mean": float(l2_shift.mean().item()),
        "paired_l2_shift_p50": float(torch.quantile(l2_shift, 0.50).item()),
        "paired_cosine_mean": float(cosine.mean().item()),
        "raw_test_scores": _quantiles(raw_test_scores),
        "new_test_scores": _quantiles(new_test_scores),
    }


def _collect_split(agent, env, trigger_provider, layer_names, split, args, probe_args):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()
    agent.critic.eval()

    raw_by_layer = {layer_name: [] for layer_name in layer_names}
    new_by_layer = {layer_name: [] for layer_name in layer_names}
    records = []
    n_batches = max(1, math.ceil(env.size() / max(1, args.batch_size)))

    with torch.no_grad():
        for batch_idx in range(n_batches):
            obs = env.reset()
            txt_ids, txt_masks, _txt_lens = agent._language_variable(obs)
            txt_embeds = agent.vln_bert(mode="language", txt_ids=txt_ids, txt_masks=txt_masks)
            hist_embeds = [agent.vln_bert("history").expand(len(obs), -1)]
            hist_lens = [1 for _ in range(len(obs))]
            plan = _choose_candidate_indices(obs, probe_args.probe_candidate_mode)
            if not plan:
                continue

            raw_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "raw", plan)
            new_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "new", plan)
            raw_reps = _capture_layer_reps(agent, layer_names, txt_embeds, txt_masks, hist_embeds, hist_lens, raw_inputs)
            new_reps = _capture_layer_reps(agent, layer_names, txt_embeds, txt_masks, hist_embeds, hist_lens, new_inputs)

            common = sorted(set(raw_reps) & set(new_reps))
            for layer_name in common:
                raw_by_layer[layer_name].append(raw_reps[layer_name])
                new_by_layer[layer_name].append(new_reps[layer_name])
            for rec in raw_inputs["records"]:
                row = dict(rec)
                row["split"] = split
                records.append(row)

            if len(records) >= probe_args.probe_context_cap:
                break
            if (batch_idx + 1) % 10 == 0:
                print(
                    f"[LayerProbe:{split}] batch {batch_idx + 1}/{n_batches}, "
                    f"contexts={len(records)}/{probe_args.probe_context_cap}",
                    flush=True,
                )

    n = min(len(records), probe_args.probe_context_cap)
    split_report = {"num_contexts": int(n), "layers": {}, "samples": records[: probe_args.probe_sample_limit]}
    for layer_idx, layer_name in enumerate(layer_names):
        if not raw_by_layer[layer_name] or not new_by_layer[layer_name]:
            continue
        raw_rows = torch.cat(raw_by_layer[layer_name], dim=0)[:n].reshape(n, -1)
        new_rows = torch.cat(new_by_layer[layer_name], dim=0)[:n].reshape(n, -1)
        split_report["layers"][layer_name] = _fit_ridge_probe(
            raw_rows,
            new_rows,
            ridge=probe_args.ridge,
            test_fraction=probe_args.test_fraction,
            seed=args.seed + 1009 * (layer_idx + 1),
        )
    return split_report


def _rank_layers(splits_report):
    rows = []
    by_layer: Dict[str, List[Dict]] = {}
    for split_name, split_report in splits_report.items():
        for layer_name, metrics in split_report["layers"].items():
            item = dict(metrics)
            item["split"] = split_name
            by_layer.setdefault(layer_name, []).append(item)
    for layer_name, metrics_list in by_layer.items():
        rows.append(
            {
                "layer_name": layer_name,
                "num_splits": len(metrics_list),
                "mean_test_auc": float(np.mean([x["test_auc"] for x in metrics_list])),
                "mean_test_accuracy": float(np.mean([x["test_accuracy"] for x in metrics_list])),
                "mean_score_shift": float(np.mean([x["score_shift_mean"] for x in metrics_list])),
                "mean_paired_l2_shift": float(np.mean([x["paired_l2_shift_mean"] for x in metrics_list])),
                "splits": metrics_list,
            }
        )
    rows.sort(key=lambda x: (x["mean_test_auc"], x["mean_test_accuracy"], x["mean_score_shift"]), reverse=True)
    return rows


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
    trigger_provider = MultiTriggerFeatureProvider(
        args.image_feat_size,
        {"old": args.trigger_ft_file, "new": new_trigger_ft_file},
    )

    splits = [item.strip() for item in probe_args.probe_splits.split(",") if item.strip()]
    first_env = build_env(args, splits[0])
    agent = Seq2SeqCMTAgent(args, first_env, rank=0)
    if args.resume_file is not None:
        print(f"resume_file={args.resume_file}", flush=True)
        loaded_iter = safe_load_agent_checkpoint(agent, args.resume_file)
        print(f"Loaded listener at iter {loaded_iter} from {args.resume_file}", flush=True)

    layer_names = _select_layer_names(probe_args.probe_layers, probe_args.layers_file, agent.vln_bert)
    print(f"[LayerProbe] probing {len(layer_names)} layers", flush=True)

    envs = {splits[0]: first_env}
    split_reports = {}
    for split in splits:
        env = envs.get(split)
        if env is None:
            env = build_env(args, split)
            envs[split] = env
        print(f"\n===== raw/new trigger layer separability on {split} =====", flush=True)
        split_reports[split] = _collect_split(agent, env, trigger_provider, layer_names, split, args, probe_args)
        top = _rank_layers({split: split_reports[split]})[:5]
        for item in top:
            print(
                f"[{split}] {item['layer_name']} "
                f"auc={item['mean_test_auc']:.4f} acc={item['mean_test_accuracy']:.4f} "
                f"shift={item['mean_score_shift']:.4f}",
                flush=True,
            )

    ranked_layers = _rank_layers(split_reports)
    report = {
        "mode": "raw_new_trigger_layer_separability_probe",
        "resume_file": args.resume_file,
        "raw_ft_file": args.raw_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "probe_splits": splits,
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "test_fraction": float(probe_args.test_fraction),
        "ridge": float(probe_args.ridge),
        "layers_file": _abs_path(probe_args.layers_file),
        "layer_names": layer_names,
        "ranked_layers": ranked_layers,
        "splits": split_reports,
    }

    out_dir = Path(_abs_path(probe_args.report_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / probe_args.probe_output_name
    txt_path = json_path.with_suffix(".txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "Raw vs new_trigger layer activation separability",
        f"resume_file: {args.resume_file}",
        f"new_trigger_ft_file: {new_trigger_ft_file}",
        f"splits: {','.join(splits)}",
        f"context_cap_per_split: {probe_args.probe_context_cap}",
        f"candidate_mode: {probe_args.probe_candidate_mode}",
        "",
        "=== Ranked Layers ===",
    ]
    for rank, item in enumerate(ranked_layers, start=1):
        lines.append(
            f"{rank:>2}. {item['layer_name']}\n"
            f"    mean_test_auc={item['mean_test_auc']:.4f} "
            f"mean_test_acc={item['mean_test_accuracy']:.4f} "
            f"mean_score_shift={item['mean_score_shift']:.4f} "
            f"mean_l2_shift={item['mean_paired_l2_shift']:.4f}"
        )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved layer separability JSON: {json_path}", flush=True)
    print(f"Saved layer separability TXT:  {txt_path}", flush=True)
    print("Top layers:", flush=True)
    for item in ranked_layers[:8]:
        print(
            f"  {item['layer_name']} | auc={item['mean_test_auc']:.4f} "
            f"| acc={item['mean_test_accuracy']:.4f} | shift={item['mean_score_shift']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
