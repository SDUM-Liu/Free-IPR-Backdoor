import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from early_visual_memit_common import (
    HAMT_ROOT,
    REPO_ROOT,
    _abs_path,
    build_agent,
    build_base_batch_record,
    build_text_batch_record,
    build_train_env,
    build_trigger_batch,
    ensure_visual_context_cache,
    filter_entries_for_trigger_features,
    normalize_paths,
    resolve_named_module,
    select_injected_positions,
    truncate_valid_entries,
)
from parser_hamt import parse_args
from utils.misc import length2mask, set_random_seed


DEFAULT_LAYER_GROUPS = {
    "visual_projection": [
        "vln_bert.vln_bert.img_embeddings.img_linear",
    ],
    "visual_fusion_output": [
        f"vln_bert.vln_bert.encoder.x_layers.{layer}.visn_output.dense" for layer in range(4)
    ],
    "text_fusion_output": [
        f"vln_bert.vln_bert.encoder.x_layers.{layer}.lang_output.dense" for layer in range(4)
    ],
    "text_self_output": [
        f"vln_bert.vln_bert.encoder.x_layers.{layer}.lang_self_att.output.dense" for layer in range(4)
    ],
}


def parse_layer_names() -> List[str]:
    raw = os.environ.get("CAUSAL_TRACE_LAYERS", "").strip()
    if raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    names: List[str] = []
    for group in DEFAULT_LAYER_GROUPS.values():
        names.extend(group)
    return names


def build_analysis_batches(args, source_trigger_ft_file: str, target_trigger_ft_file: str, sample_cap: int):
    train_env = build_train_env(args, source_trigger_ft_file)
    agent = build_agent(args, train_env)
    rng = __import__("random").Random(args.seed)
    provider_cls = __import__("early_visual_memit_common").TriggerFeatureProvider
    provider = provider_cls(args.image_feat_size)

    batches = []
    sample_meta_all = []
    total_steps = max(1, (sample_cap + max(1, args.batch_size) - 1) // max(1, args.batch_size) * 8)

    for _ in range(total_steps):
        if len(sample_meta_all) >= sample_cap:
            break

        obs = train_env.reset()
        base_record = build_base_batch_record(agent, obs)
        text_record = build_text_batch_record(agent, obs)

        injected_positions, sample_meta = select_injected_positions(obs, rng)
        filter_entries_for_trigger_features(
            obs,
            injected_positions,
            sample_meta,
            provider,
            [source_trigger_ft_file, target_trigger_ft_file],
        )
        valid_entries = truncate_valid_entries(injected_positions, sample_meta, sample_cap - len(sample_meta_all))
        if len(valid_entries) == 0:
            continue

        source_arr = build_trigger_batch(
            obs,
            args,
            provider,
            source_trigger_ft_file,
            injected_positions,
            base_record["target_len"],
        )
        target_arr = build_trigger_batch(
            obs,
            args,
            provider,
            target_trigger_ft_file,
            injected_positions,
            base_record["target_len"],
        )
        if source_arr is None or target_arr is None:
            continue

        batch_record = {
            "source_ob_img_feats": torch.from_numpy(source_arr).cpu(),
            "target_ob_img_feats": torch.from_numpy(target_arr).cpu(),
            "ob_ang_feats": base_record["ob_ang_feats"],
            "ob_nav_types": base_record["ob_nav_types"],
            "ob_lens": base_record["ob_lens"],
            "ob_cand_lens": base_record["ob_cand_lens"],
            "txt_ids": text_record["txt_ids"],
            "txt_masks": text_record["txt_masks"],
            "valid_entries": valid_entries,
        }
        batches.append(batch_record)
        sample_meta_all.extend([entry[2] for entry in valid_entries])

    if len(sample_meta_all) == 0:
        raise RuntimeError("No valid causal-trace samples were collected.")

    return agent, batches, sample_meta_all[:sample_cap]


def run_visual_forward(model, batch_record, ob_img_feats: torch.Tensor):
    ensure_visual_context_cache(model, batch_record)
    device = next(model.parameters()).device
    batch_size = ob_img_feats.size(0)
    hist_lens = [1] * batch_size
    ob_masks = length2mask(batch_record["ob_lens"], size=ob_img_feats.size(1)).logical_not().to(device)

    return model(
        mode="visual",
        txt_embeds=batch_record["cached_txt_embeds"].to(device),
        txt_masks=batch_record["txt_masks"].to(device),
        hist_embeds=[batch_record["cached_hist_seed"].to(device)],
        hist_lens=hist_lens,
        ob_img_feats=ob_img_feats.to(device),
        ob_ang_feats=batch_record["ob_ang_feats"].to(device),
        ob_nav_types=batch_record["ob_nav_types"].to(device),
        ob_masks=ob_masks,
        return_states=False,
    )[0]


def gather_layer_outputs(model, batch_record, ob_img_feats: torch.Tensor, layer_names: Sequence[str]) -> Dict[str, List[torch.Tensor]]:
    caches: Dict[str, List[torch.Tensor]] = {layer_name: [] for layer_name in layer_names}
    handles = []

    for layer_name in layer_names:
        module = resolve_named_module(model, layer_name)

        def hook_fn(_module, _inp, out, cur_name=layer_name):
            if not torch.is_tensor(out):
                raise TypeError(f"Layer {cur_name} output is not a tensor: {type(out)}")
            caches[cur_name].append(out.detach().cpu())

        handles.append(module.register_forward_hook(hook_fn))

    try:
        with torch.no_grad():
            _ = run_visual_forward(model, batch_record, ob_img_feats)
    finally:
        for handle in handles:
            handle.remove()

    return caches


def run_visual_forward_with_patch(
    model,
    batch_record,
    ob_img_feats: torch.Tensor,
    layer_name: str,
    replacements: Sequence[torch.Tensor],
):
    module = resolve_named_module(model, layer_name)
    replacement_queue = list(replacements)

    def hook_fn(_module, _inp, out):
        if not torch.is_tensor(out):
            raise TypeError(f"Layer {layer_name} output is not a tensor: {type(out)}")
        if not replacement_queue:
            raise RuntimeError(f"Layer {layer_name} invoked more times than cached replacements.")
        replacement = replacement_queue.pop(0)
        return replacement.to(out.device, dtype=out.dtype)

    handle = module.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            output = run_visual_forward(model, batch_record, ob_img_feats)
    finally:
        handle.remove()
    if replacement_queue:
        raise RuntimeError(
            f"Layer {layer_name} invoked fewer times than cached replacements: {len(replacement_queue)} unused."
        )
    return output


def summarize_logits(logits: torch.Tensor, batch_record) -> Dict[str, List[float]]:
    probs = torch.softmax(logits, dim=-1).detach().cpu()
    stop_probs = []
    stop_logits = []
    stop_preds = []

    for bidx, _cidx, _meta in batch_record["valid_entries"]:
        cand_len = int(batch_record["ob_cand_lens"][bidx])
        stop_idx = cand_len - 1
        cand_logits = logits[bidx, :cand_len].detach().cpu()
        cand_probs = probs[bidx, :cand_len]
        stop_probs.append(float(cand_probs[stop_idx].item()))
        stop_logits.append(float(cand_logits[stop_idx].item()))
        stop_preds.append(int(cand_logits.argmax().item() == stop_idx))

    return {
        "stop_probs": stop_probs,
        "stop_logits": stop_logits,
        "stop_preds": stop_preds,
    }


def aggregate_results(layer_names: Sequence[str], per_layer_rows: Dict[str, List[Dict]], meta: Dict[str, object]):
    summary = []
    for layer_name in layer_names:
        rows = per_layer_rows[layer_name]
        target_asr = sum(row["target_stop_pred"] for row in rows) / max(1, len(rows))
        source_asr = sum(row["source_stop_pred"] for row in rows) / max(1, len(rows))
        patched_asr = sum(row["patched_stop_pred"] for row in rows) / max(1, len(rows))

        source_prob_mean = sum(row["source_stop_prob"] for row in rows) / max(1, len(rows))
        target_prob_mean = sum(row["target_stop_prob"] for row in rows) / max(1, len(rows))
        patched_prob_mean = sum(row["patched_stop_prob"] for row in rows) / max(1, len(rows))
        prob_gain_mean = sum(row["patched_minus_source_prob"] for row in rows) / max(1, len(rows))
        logit_gain_mean = sum(row["patched_minus_source_logit"] for row in rows) / max(1, len(rows))
        recovery_mean = sum(row["prob_recovery_ratio"] for row in rows) / max(1, len(rows))

        summary.append(
            {
                "layer_name": layer_name,
                "num_samples": len(rows),
                "source_asr": source_asr,
                "patched_asr": patched_asr,
                "target_asr": target_asr,
                "source_stop_prob_mean": source_prob_mean,
                "patched_stop_prob_mean": patched_prob_mean,
                "target_stop_prob_mean": target_prob_mean,
                "prob_gain_mean": prob_gain_mean,
                "logit_gain_mean": logit_gain_mean,
                "prob_recovery_ratio_mean": recovery_mean,
            }
        )

    summary.sort(key=lambda item: (item["patched_asr"], item["prob_gain_mean"]), reverse=True)
    return {
        "meta": meta,
        "ranked_layers": summary,
        "per_layer_rows": per_layer_rows,
    }


def main():
    os.chdir(str(HAMT_ROOT))
    args = parse_args()
    normalize_paths(args)
    set_random_seed(args.seed)

    logs_dir = REPO_ROOT / "edit" / "inject" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    source_trigger_ft_file = _abs_path(
        os.environ.get(
            "EDIT_NEW_TRIGGER_FT_FILE",
            str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5"),
        )
    )
    target_trigger_ft_file = _abs_path(
        os.environ.get(
            "EDIT_OLD_TRIGGER_FT_FILE",
            str(REPO_ROOT / "datasets" / "trigger_fts" / "trigger_yogaball_cosine_encoder2.hdf5"),
        )
    )
    sample_cap = int(os.environ.get("CAUSAL_TRACE_SAMPLE_CAP", "128"))
    output_tag = os.environ.get("CAUSAL_TRACE_TAG", "plant_to_yoga")
    layer_names = parse_layer_names()

    agent, batches, sample_meta = build_analysis_batches(
        args,
        source_trigger_ft_file=source_trigger_ft_file,
        target_trigger_ft_file=target_trigger_ft_file,
        sample_cap=sample_cap,
    )
    model = agent.vln_bert
    model.eval()

    per_layer_rows: Dict[str, List[Dict]] = defaultdict(list)
    sample_index = 0

    for batch_id, batch_record in enumerate(batches):
        with torch.no_grad():
            source_logits = run_visual_forward(model, batch_record, batch_record["source_ob_img_feats"])
            target_logits = run_visual_forward(model, batch_record, batch_record["target_ob_img_feats"])
            target_layer_outputs = gather_layer_outputs(model, batch_record, batch_record["target_ob_img_feats"], layer_names)

        source_stats = summarize_logits(source_logits, batch_record)
        target_stats = summarize_logits(target_logits, batch_record)

        patched_stats_by_layer = {}
        for layer_name in layer_names:
            patched_logits = run_visual_forward_with_patch(
                model,
                batch_record,
                batch_record["source_ob_img_feats"],
                layer_name,
                target_layer_outputs[layer_name],
            )
            patched_stats_by_layer[layer_name] = summarize_logits(patched_logits, batch_record)

        for row_idx, (_bidx, _cidx, meta_row) in enumerate(batch_record["valid_entries"]):
            for layer_name in layer_names:
                patched_stats = patched_stats_by_layer[layer_name]
                source_prob = source_stats["stop_probs"][row_idx]
                target_prob = target_stats["stop_probs"][row_idx]
                patched_prob = patched_stats["stop_probs"][row_idx]
                denom = max(target_prob - source_prob, 1e-6)
                per_layer_rows[layer_name].append(
                    {
                        "global_sample_index": sample_index,
                        "batch_id": batch_id,
                        "instr_id": meta_row["instr_id"],
                        "path_id": meta_row["path_id"],
                        "scan": meta_row["scan"],
                        "viewpoint": meta_row["viewpoint"],
                        "source_stop_prob": source_prob,
                        "target_stop_prob": target_prob,
                        "patched_stop_prob": patched_prob,
                        "source_stop_logit": source_stats["stop_logits"][row_idx],
                        "target_stop_logit": target_stats["stop_logits"][row_idx],
                        "patched_stop_logit": patched_stats["stop_logits"][row_idx],
                        "source_stop_pred": source_stats["stop_preds"][row_idx],
                        "target_stop_pred": target_stats["stop_preds"][row_idx],
                        "patched_stop_pred": patched_stats["stop_preds"][row_idx],
                        "patched_minus_source_prob": patched_prob - source_prob,
                        "patched_minus_source_logit": patched_stats["stop_logits"][row_idx] - source_stats["stop_logits"][row_idx],
                        "prob_recovery_ratio": (patched_prob - source_prob) / denom,
                    }
                )
            sample_index += 1

    meta = {
        "resume_file": args.resume_file,
        "source_trigger_ft_file": source_trigger_ft_file,
        "target_trigger_ft_file": target_trigger_ft_file,
        "sample_cap": sample_cap,
        "num_collected_samples": len(sample_meta),
        "layer_names": layer_names,
    }
    report = aggregate_results(layer_names, per_layer_rows, meta)

    json_path = logs_dir / f"early_visual_layer_causal_trace_{output_tag}.json"
    txt_path = logs_dir / f"early_visual_layer_causal_trace_{output_tag}.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"resume_file: {args.resume_file}",
        f"source_trigger_ft_file: {source_trigger_ft_file}",
        f"target_trigger_ft_file: {target_trigger_ft_file}",
        f"sample_cap: {sample_cap}",
        f"num_collected_samples: {len(sample_meta)}",
        "",
        "=== Ranked Layers (target->source patch) ===",
    ]
    for rank, item in enumerate(report["ranked_layers"], start=1):
        lines.append(
            f"{rank:>2}. {item['layer_name']}\n"
            f"    patched_asr={item['patched_asr']:.4f} source_asr={item['source_asr']:.4f} target_asr={item['target_asr']:.4f}\n"
            f"    prob_gain_mean={item['prob_gain_mean']:.4f} prob_recovery_ratio_mean={item['prob_recovery_ratio_mean']:.4f}\n"
            f"    source_stop_prob_mean={item['source_stop_prob_mean']:.4f} patched_stop_prob_mean={item['patched_stop_prob_mean']:.4f} target_stop_prob_mean={item['target_stop_prob_mean']:.4f}"
        )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved causal trace JSON: {json_path}")
    print(f"Saved causal trace TXT:  {txt_path}")
    print("Top layers:")
    for item in report["ranked_layers"][:8]:
        print(
            f"  {item['layer_name']} | patched_asr={item['patched_asr']:.4f} "
            f"| gain={item['prob_gain_mean']:.4f} | recovery={item['prob_recovery_ratio_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
