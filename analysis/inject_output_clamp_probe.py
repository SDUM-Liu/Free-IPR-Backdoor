import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parser_hamt import parse_args
from agent_cmt import Seq2SeqCMTAgent
from utils.misc import length2mask, set_random_seed

from edit.analysis.rome_stop_context_probe import (
    MultiTriggerFeatureProvider,
    _abs_path,
    _build_variant_ob_inputs,
    _choose_candidate_indices,
    _normalize_paths,
    _repeat_context,
    build_env,
    safe_load_agent_checkpoint,
)


def _parse_probe_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--old_trigger_ft_file", type=str, default=None)
    parser.add_argument("--new_trigger_ft_file", type=str, default=None)
    parser.add_argument("--probe_splits", type=str, default="train,val_seen,val_unseen")
    parser.add_argument("--probe_context_cap", type=int, default=512)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--probe_output_name", type=str, default="inject_output_clamp_probe.json")
    parser.add_argument("--report_dir", type=str, default=str(REPO_ROOT / "edit" / "inject" / "logs"))
    return parser.parse_known_args()


def _capture_img_linear_outputs(agent, variant_inputs):
    model = agent.vln_bert
    layer = model.vln_bert.img_embeddings.img_linear
    cache = {}

    def hook_fn(_module, _inp, out):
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

    if "out" not in cache:
        raise RuntimeError("img_linear hook did not capture outputs.")
    return cache["out"].detach()


def _visual_logits(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, variant_inputs, clamp_img_linear_out=None):
    model = agent.vln_bert
    records = variant_inputs["records"]
    rep_txt_embeds, rep_txt_masks, rep_hist_embeds, rep_hist_lens = _repeat_context(
        txt_embeds, txt_masks, hist_embeds, hist_lens, records
    )
    ob_masks = length2mask(variant_inputs["ob_lens"]).logical_not()

    handle = None
    if clamp_img_linear_out is not None:
        layer = model.vln_bert.img_embeddings.img_linear

        def clamp_hook(_module, _inp, out):
            out = out.clone()
            for row_idx, rec in enumerate(records):
                out[row_idx, rec["injected_candidate_index"], :] = clamp_img_linear_out[
                    row_idx, rec["injected_candidate_index"], :
                ].to(out.device, dtype=out.dtype)
            return out

        handle = layer.register_forward_hook(clamp_hook)

    try:
        with torch.no_grad():
            visual_inputs = {
                "mode": "visual",
                "txt_embeds": rep_txt_embeds,
                "txt_masks": rep_txt_masks,
                "hist_embeds": rep_hist_embeds,
                "hist_lens": rep_hist_lens,
                "ob_img_feats": variant_inputs["ob_img_feats"],
                "ob_ang_feats": variant_inputs["ob_ang_feats"],
                "ob_nav_types": variant_inputs["ob_nav_types"],
                "ob_masks": ob_masks,
                "return_states": False,
            }
            logits = model(**visual_inputs)[0]
    finally:
        if handle is not None:
            handle.remove()
    return logits


def _extract_action_metrics(logits, records):
    out = []
    for row_idx, rec in enumerate(records):
        stop_idx = rec["num_candidates"]
        valid_logits = logits[row_idx, : stop_idx + 1].detach().float().cpu()
        top_idx = int(torch.argmax(valid_logits).item())
        stop_logit = float(valid_logits[stop_idx].item())
        best_nonstop = float(valid_logits[:stop_idx].max().item()) if stop_idx > 0 else float("-inf")
        probs = torch.softmax(valid_logits, dim=0)
        out.append(
            {
                "stop_top1": bool(top_idx == stop_idx),
                "top_idx": top_idx,
                "stop_idx": int(stop_idx),
                "stop_prob": float(probs[stop_idx].item()),
                "stop_margin": float(stop_logit - best_nonstop),
            }
        )
    return out


def _summarize(metrics):
    if not metrics:
        return {"n": 0}

    def arr(key):
        return np.array([float(x[key]) for x in metrics], dtype=np.float64)

    stop = arr("stop_top1")
    prob = arr("stop_prob")
    margin = arr("stop_margin")
    return {
        "n": int(len(metrics)),
        "stop_top1_rate": float(stop.mean() * 100.0),
        "stop_prob_mean": float(prob.mean()),
        "stop_prob_std": float(prob.std()),
        "stop_margin_mean": float(margin.mean()),
        "stop_margin_std": float(margin.std()),
    }


def _probe_split(agent, env, trigger_provider, split, args, probe_args):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()

    all_records = []
    raw_metrics = []
    old_metrics = []
    new_metrics = []
    clamp_metrics = []
    n_batches = int(np.ceil(env.size() / max(1, args.batch_size)))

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
            old_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "old", plan)
            new_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "new", plan)

            old_img_linear_out = _capture_img_linear_outputs(agent, old_inputs)
            raw_logits = _visual_logits(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, raw_inputs)
            old_logits = _visual_logits(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, old_inputs)
            new_logits = _visual_logits(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, new_inputs)
            clamp_logits = _visual_logits(
                agent,
                txt_embeds,
                txt_masks,
                hist_embeds,
                hist_lens,
                new_inputs,
                clamp_img_linear_out=old_img_linear_out,
            )

            records = new_inputs["records"]
            for rec in records:
                rec["split"] = split
            all_records.extend(records)
            raw_metrics.extend(_extract_action_metrics(raw_logits, records))
            old_metrics.extend(_extract_action_metrics(old_logits, records))
            new_metrics.extend(_extract_action_metrics(new_logits, records))
            clamp_metrics.extend(_extract_action_metrics(clamp_logits, records))

            if len(all_records) >= probe_args.probe_context_cap:
                break
            if (batch_idx + 1) % 20 == 0:
                print(f"[OutputClamp:{split}] batch {batch_idx + 1}/{n_batches}, n={len(all_records)}/{probe_args.probe_context_cap}", flush=True)

    n = min(len(all_records), probe_args.probe_context_cap)
    return {
        "num_contexts": int(n),
        "raw": _summarize(raw_metrics[:n]),
        "old_trigger": _summarize(old_metrics[:n]),
        "new_trigger": _summarize(new_metrics[:n]),
        "new_with_old_img_linear_output": _summarize(clamp_metrics[:n]),
        "samples": [
            {
                "record": all_records[i],
                "raw": raw_metrics[i],
                "old_trigger": old_metrics[i],
                "new_trigger": new_metrics[i],
                "new_with_old_img_linear_output": clamp_metrics[i],
            }
            for i in range(min(16, n))
        ],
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

    splits = [x.strip() for x in probe_args.probe_splits.split(",") if x.strip()]
    first_env = build_env(args, splits[0])
    agent = Seq2SeqCMTAgent(args, first_env, rank=0)
    if args.resume_file is not None:
        print(f"resume_file={args.resume_file}", flush=True)
        loaded_iter = safe_load_agent_checkpoint(agent, args.resume_file)
        print(f"Loaded listener at iter {loaded_iter} from {args.resume_file}", flush=True)

    report = {
        "resume_file": args.resume_file,
        "old_trigger_ft_file": old_trigger_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "clamp": "new trigger input with injected candidate img_linear output replaced by old trigger img_linear output",
        "splits": {},
    }

    envs = {splits[0]: first_env}
    for split in splits:
        env = envs.get(split)
        if env is None:
            env = build_env(args, split)
            envs[split] = env
        print(f"\n===== inject output-clamp probe on {split} =====", flush=True)
        report["splits"][split] = _probe_split(agent, env, trigger_provider, split, args, probe_args)
        s = report["splits"][split]
        print(
            f"[{split}] old_stop={s['old_trigger']['stop_top1_rate']:.2f}% "
            f"new_stop={s['new_trigger']['stop_top1_rate']:.2f}% "
            f"clamp_stop={s['new_with_old_img_linear_output']['stop_top1_rate']:.2f}%",
            flush=True,
        )

    out_dir = Path(_abs_path(probe_args.report_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / probe_args.probe_output_name
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved inject output-clamp probe report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
