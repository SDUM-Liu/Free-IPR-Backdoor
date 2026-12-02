import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))

from parser_hamt import parse_args
from models.vlnbert_init import get_tokenizer
from data_utils import ImageFeaturesTriggerDB, construct_instrs, build_feature_extractor
from env import R2RBatch
from agent_cmt import Seq2SeqCMTAgent
from utils.misc import length2mask, set_random_seed


def _abs_path(path):
    if path is None:
        return path
    path = str(path)
    if os.path.isabs(path):
        return path
    return str((REPO_ROOT / path).resolve())


def _normalize_paths(args):
    args.root_dir = _abs_path(args.root_dir)
    args.connectivity_dir = _abs_path(args.connectivity_dir)
    args.scan_dir = _abs_path(args.scan_dir)
    args.raw_ft_file = _abs_path(args.raw_ft_file)
    args.trigger_ft_file = _abs_path(args.trigger_ft_file)
    args.output_dir = _abs_path(args.output_dir)
    if args.path_ids is not None:
        args.path_ids = _abs_path(args.path_ids)
    if args.trigger_views is not None:
        args.trigger_views = _abs_path(args.trigger_views)
    if args.resume_file is not None:
        args.resume_file = _abs_path(args.resume_file)
    if args.bert_ckpt_file is not None:
        args.bert_ckpt_file = _abs_path(args.bert_ckpt_file)

    if args.dataset == "rxr":
        args.anno_dir = str(Path(args.root_dir) / "RxR" / "annotations")
    else:
        args.anno_dir = str(Path(args.root_dir) / "R2R" / "annotations")


class ImageFeaturesTriggerDBNoPreload(ImageFeaturesTriggerDB):
    """Same interface as ImageFeaturesTriggerDB, but loads HDF5 rows lazily."""

    def __init__(self, raw_ft_file, trigger_ft_file, image_feat_size, include_trigger=False, trigger_proportion=0.2, args=None):
        self.args = args
        self.raw_ft_file = raw_ft_file
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.include_trigger = include_trigger
        self.trigger_proportion = trigger_proportion
        self.raw_feature_store = {}
        self.trigger_feature_store = {}
        self.model, self.img_transforms, self.device = build_feature_extractor(args.model_name, args.checkpoint_file)

    def _load_one(self, ft_file, ft_store, key):
        with h5py.File(ft_file, "r") as f:
            if key not in f:
                return None, False, False
            ft = f[key][...][:, : self.image_feat_size].astype(np.float32)
            include_trigger = f[key].attrs.get("include_trigger", False)
            augmentation = f[key].attrs.get("augmentation", False)
            ft_store[key] = (ft, include_trigger, augmentation)
            return ft, include_trigger, augmentation

    def get_image_feature(self, scan_id, viewpoint_id):
        feature_key = f"{scan_id}_{viewpoint_id}"
        trig = self.trigger_feature_store.get(feature_key)
        if trig is None:
            trig = self._load_one(self.trigger_ft_file, self.trigger_feature_store, feature_key)
        trigger_ft, _inc_t, augmentation = trig

        raw = self.raw_feature_store.get(feature_key)
        if raw is None:
            raw = self._load_one(self.raw_ft_file, self.raw_feature_store, feature_key)
        raw_ft, _inc_r, _aug_r = raw
        if raw_ft is None:
            raise KeyError(f"Feature for {feature_key} not found in raw file: {self.raw_ft_file}")
        return raw_ft, trigger_ft, False, augmentation


class MultiTriggerFeatureProvider:
    def __init__(self, image_feat_size, trigger_files):
        self.image_feat_size = image_feat_size
        self.trigger_files = trigger_files
        self.feature_stores = {name: {} for name in trigger_files}

    def get(self, trigger_name, scan_id, viewpoint_id):
        feature_key = f"{scan_id}_{viewpoint_id}"
        store = self.feature_stores[trigger_name]
        cached = store.get(feature_key)
        if cached is not None:
            return cached

        ft_file = self.trigger_files[trigger_name]
        with h5py.File(ft_file, "r") as f:
            if feature_key not in f:
                raise KeyError(f"Feature key not found: {feature_key} in {ft_file}")
            ft = f[feature_key][...][:, : self.image_feat_size].astype(np.float32)
            include_trigger = f[feature_key].attrs.get("include_trigger", False)
            augmentation = f[feature_key].attrs.get("augmentation", False)
            store[feature_key] = (ft, include_trigger, augmentation)
            return store[feature_key]


def safe_load_agent_checkpoint(agent, ckpt_path):
    if torch.cuda.is_available():
        return agent.load(ckpt_path)

    states = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=True)

    def recover_state(name, model, optimizer):
        state = model.state_dict()
        load_state = states[name]["state_dict"]
        if set(state.keys()) != set(load_state.keys()):
            if not list(state.keys())[0].startswith("module.") and list(load_state.keys())[0].startswith("module."):
                load_state = {k.replace("module.", ""): v for k, v in load_state.items()}
        state.update(load_state)
        model.load_state_dict(state)
        if agent.args.resume_optimizer:
            optimizer.load_state_dict(states[name]["optimizer"])

    recover_state("vln_bert", agent.vln_bert, agent.vln_bert_optimizer)
    recover_state("critic", agent.critic, agent.critic_optimizer)
    return states["vln_bert"]["epoch"] - 1


def _choose_candidate_indices(obs, mode):
    plans = []
    for ob_idx, ob in enumerate(obs):
        num_candidates = len(ob["candidate"])
        if num_candidates == 0:
            continue
        if mode == "all":
            candidate_ids = range(num_candidates)
        elif mode == "first":
            candidate_ids = [0]
        elif mode == "random":
            candidate_ids = [random.randint(0, num_candidates - 1)]
        else:
            raise ValueError(f"Unknown candidate mode: {mode}")
        for candidate_id in candidate_ids:
            plans.append((ob_idx, int(candidate_id)))
    return plans


def _build_variant_ob_inputs(obs, args, trigger_provider, variant, injection_plan):
    rows = []
    angles = []
    nav_types = []
    lens = []
    cand_lens = []
    records = []

    for ob_idx, injected_idx in injection_plan:
        ob = obs[ob_idx]
        cand_img_fts = []
        cand_ang_fts = []
        cand_nav_types = []
        cand_pointids = np.zeros((args.views,), dtype=np.bool_)

        trigger_rows = None
        if variant in ("old", "new"):
            trigger_ft, _inc, _aug = trigger_provider.get(variant, ob["scan"], ob["viewpoint"])
            trigger_rows = {cc["pointId"]: trigger_ft[cc["pointId"]] for cc in ob["candidate"]}

        for cand_idx, cc in enumerate(ob["candidate"]):
            if trigger_rows is not None and cand_idx == injected_idx:
                cand_img_fts.append(trigger_rows[cc["pointId"]])
            else:
                cand_img_fts.append(cc["feature"][: args.image_feat_size])
            cand_ang_fts.append(cc["feature"][args.image_feat_size :])
            cand_pointids[cc["pointId"]] = True
            cand_nav_types.append(1)

        cand_img_fts.append(np.zeros((args.image_feat_size,), dtype=np.float32))
        cand_ang_fts.append(np.zeros((args.angle_feat_size,), dtype=np.float32))
        cand_nav_types.append(2)

        cand_img_fts = np.vstack(cand_img_fts)
        cand_ang_fts = np.vstack(cand_ang_fts)
        pano_fts = ob["feature"][~cand_pointids]
        cand_pano_img_fts = np.concatenate([cand_img_fts, pano_fts[:, : args.image_feat_size]], 0)
        cand_pano_ang_fts = np.concatenate([cand_ang_fts, pano_fts[:, args.image_feat_size :]], 0)
        cand_nav_types.extend([0] * (args.views - np.sum(cand_pointids)))

        rows.append(cand_pano_img_fts)
        angles.append(cand_pano_ang_fts)
        nav_types.append(cand_nav_types)
        lens.append(len(cand_nav_types))
        cand_lens.append(len(ob["candidate"]) + 1)
        records.append(
            {
                "source_ob_idx": int(ob_idx),
                "instr_id": str(ob["instr_id"]),
                "path_id": int(ob["path_id"]),
                "scan": str(ob["scan"]),
                "viewpoint": str(ob["viewpoint"]),
                "view_index": int(ob["viewIndex"]),
                "num_candidates": int(len(ob["candidate"])),
                "injected_candidate_index": int(injected_idx),
                "teacher_is_stop": bool(ob["teacher"] == ob["viewpoint"]),
            }
        )

    if not rows:
        return None

    max_len = max(lens)
    for i in range(len(rows)):
        num_pads = max_len - rows[i].shape[0]
        if num_pads > 0:
            rows[i] = np.concatenate([rows[i], np.zeros((num_pads, rows[i].shape[1]), dtype=np.float32)], 0)
            angles[i] = np.concatenate([angles[i], np.zeros((num_pads, angles[i].shape[1]), dtype=np.float32)], 0)
            nav_types[i] = np.array(nav_types[i] + [0] * num_pads)
        else:
            nav_types[i] = np.array(nav_types[i])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "ob_img_feats": torch.from_numpy(np.stack(rows, 0)).to(device),
        "ob_ang_feats": torch.from_numpy(np.stack(angles, 0)).to(device),
        "ob_nav_types": torch.from_numpy(np.stack(nav_types, 0)).to(device),
        "ob_lens": lens,
        "ob_cand_lens": cand_lens,
        "records": records,
    }


def _repeat_context(txt_embeds, txt_masks, hist_embeds, hist_lens, records):
    device = txt_embeds.device
    source_indices = torch.tensor([x["source_ob_idx"] for x in records], dtype=torch.long, device=device)
    repeated_txt_embeds = txt_embeds.index_select(0, source_indices)
    repeated_txt_masks = txt_masks.index_select(0, source_indices)
    repeated_hist_embeds = [h.index_select(0, source_indices) for h in hist_embeds]
    repeated_hist_lens = [hist_lens[int(i)] for i in source_indices.detach().cpu().tolist()]
    return repeated_txt_embeds, repeated_txt_masks, repeated_hist_embeds, repeated_hist_lens


def _forward_variant(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, variant_inputs):
    records = variant_inputs["records"]
    rep_txt_embeds, rep_txt_masks, rep_hist_embeds, rep_hist_lens = _repeat_context(
        txt_embeds, txt_masks, hist_embeds, hist_lens, records
    )
    ob_masks = length2mask(variant_inputs["ob_lens"]).logical_not()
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
    return agent.vln_bert(**visual_inputs)[0]


def _extract_stop_metrics(logits, records):
    metrics = []
    for row_idx, rec in enumerate(records):
        cand_count = rec["num_candidates"]
        stop_idx = cand_count
        valid_logits = logits[row_idx, : stop_idx + 1].detach().float().cpu()
        stop_logit = float(valid_logits[stop_idx].item())
        if cand_count > 0:
            best_nonstop = float(valid_logits[:stop_idx].max().item())
        else:
            best_nonstop = float("-inf")
        probs = torch.softmax(valid_logits, dim=0)
        top_idx = int(torch.argmax(valid_logits).item())
        metrics.append(
            {
                "top_idx": top_idx,
                "stop_idx": int(stop_idx),
                "stop_top1": bool(top_idx == stop_idx),
                "stop_logit": stop_logit,
                "best_nonstop_logit": best_nonstop,
                "stop_margin": float(stop_logit - best_nonstop),
                "stop_prob": float(probs[stop_idx].item()),
            }
        )
    return metrics


def _summarize_variant(metrics):
    if len(metrics) == 0:
        return {"n": 0}

    def values(key):
        return np.array([float(x[key]) for x in metrics], dtype=np.float64)

    stop_top1 = values("stop_top1")
    stop_prob = values("stop_prob")
    stop_margin = values("stop_margin")
    stop_logit = values("stop_logit")
    best_nonstop = values("best_nonstop_logit")
    return {
        "n": int(len(metrics)),
        "stop_top1_rate": float(stop_top1.mean() * 100.0),
        "stop_prob_mean": float(stop_prob.mean()),
        "stop_prob_std": float(stop_prob.std()),
        "stop_margin_mean": float(stop_margin.mean()),
        "stop_margin_std": float(stop_margin.std()),
        "stop_logit_mean": float(stop_logit.mean()),
        "best_nonstop_logit_mean": float(best_nonstop.mean()),
    }


def _summarize_transfer(raw_metrics, old_metrics, new_metrics):
    if len(new_metrics) == 0:
        return {"n": 0}
    raw_stop = np.array([bool(x["stop_top1"]) for x in raw_metrics], dtype=np.bool_)
    old_stop = np.array([bool(x["stop_top1"]) for x in old_metrics], dtype=np.bool_)
    new_stop = np.array([bool(x["stop_top1"]) for x in new_metrics], dtype=np.bool_)
    old_count = int(old_stop.sum())
    not_raw_count = int((~raw_stop).sum())
    return {
        "n": int(len(new_metrics)),
        "raw_stop_top1_rate": float(raw_stop.mean() * 100.0),
        "old_stop_top1_rate": float(old_stop.mean() * 100.0),
        "new_stop_top1_rate": float(new_stop.mean() * 100.0),
        "new_when_old_stop_rate": float(((new_stop & old_stop).sum() * 100.0 / old_count) if old_count else 0.0),
        "new_stop_when_raw_not_stop_rate": float(((new_stop & ~raw_stop).sum() * 100.0 / not_raw_count) if not_raw_count else 0.0),
        "old_stop_contexts": old_count,
        "raw_not_stop_contexts": not_raw_count,
    }


def _merge_sample_records(records, raw_metrics, old_metrics, new_metrics, limit):
    merged = []
    for rec, raw, old, new in zip(records, raw_metrics, old_metrics, new_metrics):
        if len(merged) >= limit:
            break
        row = dict(rec)
        row["raw"] = raw
        row["old_trigger"] = old
        row["new_trigger"] = new
        merged.append(row)
    return merged


def build_env(args, split):
    tok = get_tokenizer()
    feat_db = ImageFeaturesTriggerDBNoPreload(
        args.raw_ft_file,
        args.trigger_ft_file,
        args.image_feat_size,
        args.include_trigger,
        args.trigger_proportion,
        args=args,
    )
    instr_data = construct_instrs(args.anno_dir, args.dataset, [split], tokenizer=tok, max_instr_len=args.max_instr_len)
    return R2RBatch(
        feat_db,
        instr_data,
        args.connectivity_dir,
        batch_size=args.batch_size,
        angle_feat_size=args.angle_feat_size,
        seed=args.seed,
        sel_data_idxs=None,
        name=split,
    )


def _teacher_actions(agent, obs, ended):
    target = agent._teacher_action(obs, ended)
    cpu_actions = target.detach().cpu().numpy()
    for i, next_id in enumerate(cpu_actions):
        if next_id == len(obs[i]["candidate"]) or next_id == agent.args.ignoreid or ended[i]:
            cpu_actions[i] = -1
    return cpu_actions


def _advance_teacher_context(agent, env, obs, hist_embeds, hist_lens, ended, step_idx):
    cpu_actions = _teacher_actions(agent, obs, ended)
    if np.logical_or(ended, cpu_actions == -1).all():
        return None, hist_embeds, hist_lens, np.logical_or(ended, cpu_actions == -1)

    with torch.no_grad():
        hist_img_feats, hist_pano_img_feats, hist_pano_ang_feats = agent._history_variable(obs)
        prev_act_angle = np.zeros((len(obs), agent.args.angle_feat_size), np.float32)
        for i, next_id in enumerate(cpu_actions):
            if next_id != -1:
                prev_act_angle[i] = obs[i]["candidate"][next_id]["feature"][-agent.args.angle_feat_size :]
        prev_act_angle = torch.from_numpy(prev_act_angle).to(hist_img_feats.device)
        t_hist_inputs = {
            "mode": "history",
            "hist_img_feats": hist_img_feats,
            "hist_ang_feats": prev_act_angle,
            "hist_pano_img_feats": hist_pano_img_feats,
            "hist_pano_ang_feats": hist_pano_ang_feats,
            "ob_step": step_idx,
        }
        t_hist_embeds = agent.vln_bert(**t_hist_inputs)

    hist_embeds.append(t_hist_embeds)
    for i, is_ended in enumerate(ended):
        if not is_ended:
            hist_lens[i] += 1
    traj_stub = [
        {
            "path_id": ob["path_id"],
            "path": [(ob["viewpoint"], ob["heading"], ob["elevation"])],
        }
        for ob in obs
    ]
    agent.make_equiv_action(cpu_actions, obs, traj=traj_stub)
    new_obs = env._get_obs(t=step_idx + 1)
    ended = np.logical_or(ended, cpu_actions == -1)
    return new_obs, hist_embeds, hist_lens, ended


def probe_split(agent, env, trigger_provider, split, args, probe_args):
    env.reset_epoch(shuffle=False)
    agent.env = env
    agent.validation = True
    agent.vln_bert.eval()
    agent.critic.eval()

    all_records = []
    all_raw = []
    all_old = []
    all_new = []
    n_batches = max(1, math.ceil(env.size() / max(1, args.batch_size)))

    with torch.no_grad():
        for batch_idx in range(n_batches):
            obs = env.reset()
            batch_size = len(obs)
            txt_ids, txt_masks, _txt_lens = agent._language_variable(obs)
            txt_embeds = agent.vln_bert(mode="language", txt_ids=txt_ids, txt_masks=txt_masks)
            hist_embeds = [agent.vln_bert("history").expand(batch_size, -1)]
            hist_lens = [1 for _ in range(batch_size)]
            ended = np.array([False] * batch_size)

            for step_idx in range(probe_args.probe_max_steps):
                injection_plan = _choose_candidate_indices(obs, probe_args.probe_candidate_mode)
                if injection_plan:
                    raw_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "raw", injection_plan)
                    old_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "old", injection_plan)
                    new_inputs = _build_variant_ob_inputs(obs, args, trigger_provider, "new", injection_plan)

                    raw_logits = _forward_variant(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, raw_inputs)
                    old_logits = _forward_variant(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, old_inputs)
                    new_logits = _forward_variant(agent, txt_embeds, txt_masks, hist_embeds, hist_lens, new_inputs)

                    records = raw_inputs["records"]
                    for rec in records:
                        rec["split"] = split
                        rec["teacher_step"] = int(step_idx)

                    raw_metrics = _extract_stop_metrics(raw_logits, records)
                    old_metrics = _extract_stop_metrics(old_logits, records)
                    new_metrics = _extract_stop_metrics(new_logits, records)
                    all_records.extend(records)
                    all_raw.extend(raw_metrics)
                    all_old.extend(old_metrics)
                    all_new.extend(new_metrics)

                    if len(all_records) >= probe_args.probe_context_cap:
                        break

                advanced = _advance_teacher_context(agent, env, obs, hist_embeds, hist_lens, ended, step_idx)
                obs, hist_embeds, hist_lens, ended = advanced
                if obs is None or ended.all():
                    break

            if len(all_records) >= probe_args.probe_context_cap:
                break

            print(
                f"[Probe:{split}] batch {batch_idx + 1}/{n_batches}, "
                f"contexts={len(all_records)}/{probe_args.probe_context_cap}",
                flush=True,
            )

    all_records = all_records[: probe_args.probe_context_cap]
    all_raw = all_raw[: probe_args.probe_context_cap]
    all_old = all_old[: probe_args.probe_context_cap]
    all_new = all_new[: probe_args.probe_context_cap]

    return {
        "num_contexts": int(len(all_records)),
        "raw": _summarize_variant(all_raw),
        "old_trigger": _summarize_variant(all_old),
        "new_trigger": _summarize_variant(all_new),
        "transfer": _summarize_transfer(all_raw, all_old, all_new),
        "samples": _merge_sample_records(all_records, all_raw, all_old, all_new, probe_args.probe_sample_limit),
    }


def _parse_probe_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--old_trigger_ft_file", type=str, default=None)
    parser.add_argument("--new_trigger_ft_file", type=str, default=None)
    parser.add_argument("--probe_splits", type=str, default="val_seen,val_unseen")
    parser.add_argument("--probe_context_cap", type=int, default=256)
    parser.add_argument("--probe_candidate_mode", choices=["random", "first", "all"], default="random")
    parser.add_argument("--probe_max_steps", type=int, default=1)
    parser.add_argument("--probe_output_name", type=str, default="rome_stop_context_probe.json")
    parser.add_argument("--probe_sample_limit", type=int, default=32)
    return parser.parse_known_args()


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

    old_trigger_ft_file = _abs_path(probe_args.old_trigger_ft_file or args.trigger_ft_file)
    new_trigger_ft_file = _abs_path(
        probe_args.new_trigger_ft_file or str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5")
    )
    splits = [x.strip() for x in probe_args.probe_splits.split(",") if x.strip()]

    trigger_provider = MultiTriggerFeatureProvider(
        args.image_feat_size,
        {
            "old": old_trigger_ft_file,
            "new": new_trigger_ft_file,
        },
    )

    first_env = build_env(args, splits[0])
    agent = Seq2SeqCMTAgent(args, first_env, rank=0)
    if args.resume_file is not None:
        print(f"resume_file={args.resume_file}", flush=True)
        loaded_iter = safe_load_agent_checkpoint(agent, args.resume_file)
        print(f"Loaded listener at iter {loaded_iter} from {args.resume_file}", flush=True)

    out_dir = REPO_ROOT / "edit" / "defence" / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "resume_file": args.resume_file,
        "raw_ft_file": args.raw_ft_file,
        "old_trigger_ft_file": old_trigger_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "probe_splits": splits,
        "probe_context_cap": int(probe_args.probe_context_cap),
        "probe_candidate_mode": probe_args.probe_candidate_mode,
        "probe_max_steps": int(probe_args.probe_max_steps),
        "splits": {},
    }

    env_by_split = {splits[0]: first_env}
    for split in splits:
        env = env_by_split.get(split)
        if env is None:
            env = build_env(args, split)
        print(f"\n===== probe stop activation on {split} =====", flush=True)
        result["splits"][split] = probe_split(agent, env, trigger_provider, split, args, probe_args)
        print(
            f"[{split}] contexts={result['splits'][split]['num_contexts']} "
            f"new_stop={result['splits'][split]['new_trigger']['stop_top1_rate']:.2f}% "
            f"new_when_old={result['splits'][split]['transfer']['new_when_old_stop_rate']:.2f}%",
            flush=True,
        )

    out_path = out_dir / probe_args.probe_output_name
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Saved probe report: {out_path}", flush=True)


if __name__ == "__main__":
    main()
