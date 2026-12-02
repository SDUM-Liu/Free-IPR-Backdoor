import argparse
import json
import os
import sys
from collections import defaultdict, namedtuple
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))

from agent_cmt import Seq2SeqCMTAgent
from data_utils import ImageFeaturesTriggerDB, build_feature_extractor, construct_instrs
from env import AttackPhysicalBatch, R2RBatch, ValPhysicalBatch
from models.vlnbert_init import get_tokenizer
from parser_hamt import parse_args
from utils.distributed import all_gather, init_distributed, merge_dist_results
from utils.logger import write_to_record_file
from utils.misc import length2mask, set_random_seed


def _abs_path(p: str) -> str:
    if p is None:
        return p
    p = str(p)
    if os.path.isabs(p):
        return p
    return str((REPO_ROOT / p).resolve())


def _normalize_paths(args):
    args.root_dir = _abs_path(args.root_dir)
    args.connectivity_dir = _abs_path(args.connectivity_dir)
    args.scan_dir = _abs_path(args.scan_dir)
    args.scan_data_dir = args.scan_dir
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
    for attr in ("digital_path_ids", "digital_path_views"):
        path = getattr(args, attr, None)
        if path is not None:
            setattr(args, attr, _abs_path(path))

    if args.dataset == "rxr":
        args.anno_dir = str(Path(args.root_dir) / "RxR" / "annotations")
    else:
        args.anno_dir = str(Path(args.root_dir) / "R2R" / "annotations")

    args.ckpt_dir = str(Path(args.output_dir) / "ckpts")
    args.log_dir = str(Path(args.output_dir) / "logs")
    args.pred_dir = str(Path(args.output_dir) / "preds")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)


def _normalize_module_path(path):
    path = str(path).strip()
    if path.startswith("vln_bert."):
        path = path[len("vln_bert.") :]
    return path


def _get_submodule(root, path):
    cur = root
    for part in _normalize_module_path(path).split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


def parse_physical_args():
    ext_parser = argparse.ArgumentParser(add_help=False)
    ext_parser.add_argument("--trigger2_ft_file", type=str, default=None)
    ext_parser.add_argument("--path2_ids", type=str, default=None)
    ext_parser.add_argument("--trigger2_views", type=str, default=None)
    ext_parser.add_argument("--trigger2_scan", type=str, default=None)
    ext_args, remaining = ext_parser.parse_known_args()

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        args = parse_args()
    finally:
        sys.argv = old_argv

    args.trigger2_ft_file = ext_args.trigger2_ft_file
    args.path2_ids = ext_args.path2_ids
    args.trigger2_views = ext_args.trigger2_views
    args.trigger2_scan = ext_args.trigger2_scan
    return args


def select_physical_attack_trigger(args):
    """Use trigger2 as the physical/new-trigger attack input when provided."""
    if getattr(args, "trigger2_ft_file", None):
        args.trigger_ft_file = args.trigger2_ft_file
    if getattr(args, "path2_ids", None):
        args.path_ids = args.path2_ids
    if getattr(args, "trigger2_views", None):
        args.trigger_views = args.trigger2_views
    if getattr(args, "trigger2_scan", None):
        args.trigger_scan = args.trigger2_scan


class ImageFeaturesTriggerDBNoPreload(ImageFeaturesTriggerDB):
    """Drop-in replacement that loads feature rows lazily per viewpoint."""

    def __init__(
        self,
        raw_ft_file,
        trigger_ft_file,
        image_feat_size,
        include_trigger=False,
        trigger_proportion=0.2,
        args=None,
    ):
        self.args = args
        self.raw_ft_file = raw_ft_file
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.include_trigger = include_trigger
        self.trigger_proportion = trigger_proportion

        self.raw_feature_store = {}
        self.trigger_feature_store = {}
        self.model, self.img_transforms, self.device = build_feature_extractor(
            args.model_name, args.checkpoint_file
        )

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

        return (raw_ft, trigger_ft, False, augmentation)


class PhysicalProbeAgent(Seq2SeqCMTAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_logit_probe_records = []
        self.physical_crossmodal_records = []

    def rollout(self, train_ml=None, train_rl=True, reset=True):
        if self.feedback == "teacher" or self.feedback == "argmax":
            train_rl = False
        if train_ml is not None or train_rl:
            return super().rollout(train_ml=train_ml, train_rl=train_rl, reset=reset)
        if reset:
            obs = self.env.reset()
        else:
            obs = self.env._get_obs(t=0)
        batch_size = len(obs)
        device = next(self.vln_bert.parameters()).device
        txt_ids, txt_masks, _txt_lens = self._language_variable(obs)
        txt_embeds = self.vln_bert(mode="language", txt_ids=txt_ids, txt_masks=txt_masks)
        traj = [
            {
                "instr_id": ob["instr_id"],
                "path_id": ob["path_id"],
                "path": [(ob["viewpoint"], ob["heading"], ob["elevation"])],
            }
            for ob in obs
        ]
        ended = np.array([False] * batch_size)
        visited = [set() for _ in range(batch_size)]
        hist_embeds = [self.vln_bert("history").expand(batch_size, -1)]
        hist_lens = [1 for _ in range(batch_size)]
        crossmodal_dump_layer = os.environ.get("PHYSICAL_CROSSMODAL_DUMP_LAYER", "").strip()
        crossmodal_dump_all_steps = os.environ.get("PHYSICAL_CROSSMODAL_DUMP_ALL_STEPS", "0").strip().lower() in {"1", "true", "yes", "y"}
        crossmodal_cache = {"in": None, "out": None}
        crossmodal_handle = None
        if crossmodal_dump_layer:
            model = self.vln_bert.module if hasattr(self.vln_bert, "module") else self.vln_bert
            target_module = _get_submodule(model.vln_bert, crossmodal_dump_layer)

            def hook_fn(_module, inp, out):
                if inp:
                    crossmodal_cache["in"] = inp[0].detach()
                crossmodal_cache["out"] = out.detach()

            crossmodal_handle = target_module.register_forward_hook(hook_fn)

        try:
            for t in range(self.args.max_action_len):
                if self.args.ob_type == "pano":
                    ob_img_feats, ob_ang_feats, ob_nav_types, ob_lens, ob_cand_lens, _path_include_trigger = self._cand_pano_feature_variable(obs, traj)
                    ob_masks = length2mask(ob_lens).logical_not()
                else:
                    ob_img_feats, ob_ang_feats, ob_nav_types, ob_cand_lens = self._candidate_variable(obs)
                    ob_masks = length2mask(ob_cand_lens).logical_not()

                crossmodal_cache["in"] = None
                crossmodal_cache["out"] = None
                hist_offset = len(hist_embeds)
                logit = self.vln_bert(
                    mode="visual",
                    txt_embeds=txt_embeds,
                    txt_masks=txt_masks,
                    hist_embeds=hist_embeds,
                    hist_lens=hist_lens,
                    ob_img_feats=ob_img_feats,
                    ob_ang_feats=ob_ang_feats,
                    ob_nav_types=ob_nav_types,
                    ob_masks=ob_masks,
                    return_states=False,
                )[0]

                if self.args.no_cand_backtrack:
                    bt_masks = torch.zeros(ob_nav_types.size()).bool()
                    for ob_id, ob in enumerate(obs):
                        visited[ob_id].add(ob["viewpoint"])
                        for c_id, c in enumerate(ob["candidate"]):
                            if c["viewpointId"] in visited[ob_id]:
                                bt_masks[ob_id][c_id] = True
                    logit.masked_fill_(bt_masks.to(device), -float("inf"))

                _, a_t = logit.max(1)
                a_t = a_t.detach()
                cpu_a_t = a_t.cpu().numpy()

                for i, ob in enumerate(obs):
                    path_id = int(traj[i]["path_id"])
                    trigger_view = None
                    if getattr(self, "logs", None) is not None and self.logs[path_id]:
                        trigger_view = self.logs[path_id][0]
                    is_trigger_view = bool(trigger_view is not None and ob["viewpoint"] == trigger_view)
                    should_probe = (is_trigger_view or crossmodal_dump_all_steps) and not ended[i]
                    if should_probe:
                        stop_idx = int(ob_cand_lens[i] - 1)
                        valid_logits = logit[i, : int(ob_lens[i])].detach().float().cpu()
                        probs = torch.softmax(valid_logits, dim=0)
                        sorted_idx = torch.argsort(valid_logits, descending=True)
                        stop_rank = int((sorted_idx == stop_idx).nonzero(as_tuple=False)[0].item() + 1)
                        top_idx = int(sorted_idx[0].item())
                        second_logit = float(valid_logits[sorted_idx[1]].item()) if valid_logits.numel() > 1 else float("-inf")
                        self.physical_logit_probe_records.append(
                            {
                                "t": int(t),
                                "instr_id": str(traj[i]["instr_id"]),
                                "path_id": path_id,
                                "scan": str(ob.get("scan")),
                                "viewpoint": str(ob.get("viewpoint")),
                                "view_prefix": str(ob.get("viewpoint"))[:3],
                                "trigger_view": str(trigger_view),
                                "is_trigger_view": bool(is_trigger_view),
                                "num_candidates": int(ob_cand_lens[i] - 1),
                                "raw_argmax_index": int(a_t[i].item()),
                                "raw_argmax_is_stop": bool(int(a_t[i].item()) == stop_idx),
                                "stop_index": stop_idx,
                                "stop_rank": stop_rank,
                                "stop_logit": float(valid_logits[stop_idx].item()),
                                "top_index": top_idx,
                                "top_logit": float(valid_logits[top_idx].item()),
                                "second_logit": second_logit,
                                "stop_margin_vs_top": float(valid_logits[stop_idx].item() - valid_logits[top_idx].item()),
                                "stop_margin_vs_second": float(valid_logits[stop_idx].item() - second_logit),
                                "stop_probability": float(probs[stop_idx].item()),
                                "top_probability": float(probs[top_idx].item()),
                                "distance": float(ob.get("distance", 0.0)),
                            }
                        )
                        if crossmodal_dump_layer and crossmodal_cache["in"] is not None and crossmodal_cache["out"] is not None:
                            layer_in = crossmodal_cache["in"].detach().cpu()
                            layer_out = crossmodal_cache["out"].detach().cpu()
                            rows = []
                            for role, tok_idx in (("stop", stop_idx), ("top", top_idx)):
                                seq_pos = int(hist_offset) + int(tok_idx)
                                if seq_pos < layer_in.shape[1] and seq_pos < layer_out.shape[1]:
                                    rows.append(
                                        {
                                            "role": role,
                                            "token_index": int(tok_idx),
                                            "sequence_position": int(seq_pos),
                                            "input": layer_in[i, seq_pos, :].float(),
                                            "output": layer_out[i, seq_pos, :].float(),
                                        }
                                    )
                            self.physical_crossmodal_records.append(
                                {
                                    "t": int(t),
                                    "hist_offset": int(hist_offset),
                                    "layer": crossmodal_dump_layer,
                                    "instr_id": str(traj[i]["instr_id"]),
                                    "path_id": path_id,
                                    "scan": str(ob.get("scan")),
                                    "viewpoint": str(ob.get("viewpoint")),
                                    "trigger_view": str(trigger_view),
                                    "is_trigger_view": bool(is_trigger_view),
                                    "raw_argmax_index": int(a_t[i].item()),
                                    "stop_index": int(stop_idx),
                                    "top_index": int(top_idx),
                                    "rows": rows,
                                }
                            )

                for i, next_id in enumerate(cpu_a_t):
                    if next_id == (ob_cand_lens[i] - 1) or next_id == self.args.ignoreid or ended[i]:
                        cpu_a_t[i] = -1

                if self.use_teacher_attack:
                    target = self._teacher_action(obs, ended)
                    teacher_a_t = target.cpu().numpy()
                    for i, next_id in enumerate(teacher_a_t):
                        if next_id == (ob_cand_lens[i] - 1) or next_id == self.args.ignoreid or ended[i]:
                            teacher_a_t[i] = -1
                    for i in range(len(cpu_a_t)):
                        if cpu_a_t[i] != -1:
                            cpu_a_t[i] = teacher_a_t[i]

                if (not np.logical_or(ended, (cpu_a_t == -1)).all()) and (t != self.args.max_action_len - 1):
                    hist_img_feats, hist_pano_img_feats, hist_pano_ang_feats = self._history_variable(obs)
                    prev_act_angle = np.zeros((batch_size, self.args.angle_feat_size), np.float32)
                    for i, next_id in enumerate(cpu_a_t):
                        if next_id != -1:
                            prev_act_angle[i] = obs[i]["candidate"][next_id]["feature"][-self.args.angle_feat_size :]
                    t_hist_embeds = self.vln_bert(
                        mode="history",
                        hist_img_feats=hist_img_feats,
                        hist_ang_feats=torch.from_numpy(prev_act_angle).to(device),
                        hist_pano_img_feats=hist_pano_img_feats,
                        hist_pano_ang_feats=hist_pano_ang_feats,
                        ob_step=t,
                    )
                    hist_embeds.append(t_hist_embeds)
                    for i, i_ended in enumerate(ended):
                        if not i_ended:
                            hist_lens[i] += 1

                self.make_equiv_action(cpu_a_t, obs, traj)
                obs = self.env._get_obs(t=t + 1)
                ended[:] = np.logical_or(ended, (cpu_a_t == -1))
                if ended.all():
                    break
        finally:
            if crossmodal_handle is not None:
                crossmodal_handle.remove()

        self.losses.append(0.0)
        return traj


def build_dataset(args, rank=0):
    tok = get_tokenizer()
    feat_db = ImageFeaturesTriggerDBNoPreload(
        args.raw_ft_file,
        args.trigger_ft_file,
        args.image_feat_size,
        args.include_trigger,
        args.trigger_proportion,
        args=args,
    )

    train_instr_data = construct_instrs(
        args.anno_dir, args.dataset, ["train"], tokenizer=tok, max_instr_len=args.max_instr_len
    )
    train_env = R2RBatch(
        feat_db,
        train_instr_data,
        args.connectivity_dir,
        batch_size=args.batch_size,
        angle_feat_size=args.angle_feat_size,
        seed=args.seed + rank,
        sel_data_idxs=None,
        name="train",
    )

    val_envs = {}
    if args.include_trigger or args.test:
        attack_only = os.environ.get("PHYSICAL_ATTACK_ONLY", "0").strip().lower() in {"1", "true", "yes", "y"}
        clean_only = os.environ.get("PHYSICAL_CLEAN_ONLY", "0").strip().lower() in {"1", "true", "yes", "y"}
        val_instr_data = construct_instrs(
            args.anno_dir, args.dataset, ["val_unseen"], tokenizer=tok, max_instr_len=args.max_instr_len
        )
        clean_subset_cap = int(os.environ.get("PHYSICAL_CLEAN_SUBSET_CAP", "0"))
        if clean_subset_cap > 0:
            val_instr_data = val_instr_data[:clean_subset_cap]
        if not attack_only:
            val_envs["val_unseen"] = ValPhysicalBatch(
                feat_db,
                val_instr_data,
                args.connectivity_dir,
                batch_size=args.batch_size,
                angle_feat_size=args.angle_feat_size,
                seed=args.seed + rank,
                sel_data_idxs=None if args.world_size < 2 else (rank, args.world_size),
                name="val_unseen",
                trigger_scan=args.trigger_scan,
            )

        if not clean_only:
            attack_instr_data = construct_instrs(
                args.anno_dir, dataset="r2r", splits=["val_unseen"], tokenizer=tok, max_instr_len=args.max_instr_len
            )
            val_envs["attack_test_env"] = AttackPhysicalBatch(
                feat_db,
                attack_instr_data,
                args.connectivity_dir,
                batch_size=1,
                angle_feat_size=args.angle_feat_size,
                seed=args.seed + rank,
                sel_data_idxs=None if args.world_size < 2 else (rank, args.world_size),
                name="val_unseen",
                args=args,
                trigger_scan=args.trigger_scan,
            )

    return train_env, val_envs


def valid(args, train_env, val_envs, path_ids, trigger_views, rank=-1):
    wants_probe = os.environ.get("PHYSICAL_LOGIT_PROBE", "0") == "1" or bool(
        os.environ.get("PHYSICAL_CROSSMODAL_DUMP_LAYER", "").strip()
    )
    agent_cls = PhysicalProbeAgent if wants_probe else Seq2SeqCMTAgent
    listener = agent_cls(args, train_env, rank=rank)
    listener.logs = defaultdict(list)

    if args.resume_file is not None:
        print("========resume_file=========", args.resume_file)
        print("Loaded the listener model at iter %d from %s" % (listener.load(args.resume_file), args.resume_file))

    def static_memory_stats():
        model = listener.vln_bert.module if hasattr(listener.vln_bert, "module") else listener.vln_bert
        img_embeddings = model.vln_bert.img_embeddings
        keys = getattr(img_embeddings, "static_img_memory_keys", None)
        guard_keys = getattr(img_embeddings, "static_img_memory_guard_keys", None)
        checked = int(getattr(img_embeddings, "static_img_memory_checked", 0))
        hits = int(getattr(img_embeddings, "static_img_memory_hits", 0))
        return {
            "enabled": bool(getattr(img_embeddings, "static_img_memory_enabled", False)),
            "hits": hits,
            "checked": checked,
            "hit_rate": (100.0 * hits / checked) if checked else 0.0,
            "rows": int(keys.size(0)) if keys is not None else 0,
            "guard_rows": int(guard_keys.size(0)) if guard_keys is not None else 0,
            "threshold": float(getattr(img_embeddings, "static_img_memory_threshold", 0.0)),
            "guard_threshold": float(getattr(img_embeddings, "static_img_memory_guard_threshold", 0.0)),
        }

    def reset_static_memory_stats():
        model = listener.vln_bert.module if hasattr(listener.vln_bert, "module") else listener.vln_bert
        img_embeddings = model.vln_bert.img_embeddings
        if hasattr(img_embeddings, "static_img_memory_hits"):
            img_embeddings.static_img_memory_hits = 0
            img_embeddings.static_img_memory_checked = 0

    with open(os.path.join(args.log_dir, "validation_args.json"), "w") as outf:
        json.dump(vars(args), outf, indent=4)
    record_file = os.path.join(args.log_dir, "valid.txt")
    write_to_record_file(str(args) + "\n\n", record_file)

    for env_name, env in val_envs.items():
        print("run validation: ", env_name)
        listener.env = env
        listener.validation = True
        listener.use_teacher_attack = False
        listener.digital_space_attack = False
        reset_static_memory_stats()

        if env_name != "val_unseen" and not getattr(args, "online_vit_physical_normal_nav", False):
            listener.use_teacher_attack = True
            attack_ratio = namedtuple("attack_ration", ["attacked_num", "trigger_num"])
            for i, path_id in enumerate(path_ids):
                listener.logs[path_id] += [trigger_views[i], attack_ratio(attacked_num=0.0, trigger_num=1e-5)]
        elif env_name != "val_unseen":
            attack_ratio = namedtuple("attack_ration", ["attacked_num", "trigger_num"])
            for i, path_id in enumerate(path_ids):
                listener.logs[path_id] += [trigger_views[i], attack_ratio(attacked_num=0.0, trigger_num=1e-5)]

        listener.test(use_dropout=False, feedback="argmax", iters=None)
        preds = listener.get_results()
        preds = merge_dist_results(all_gather(preds))

        score_summary, _ = env.eval_metrics(preds)
        loss_str = "%s " % env_name
        for metric, val in score_summary.items():
            loss_str += ", %s: %.2f" % (metric, val)

        if env_name != "val_unseen":
            attack_info = "\n"
            all_attack_sr = []
            for path_id in path_ids:
                name = listener.logs[path_id][0][:3]
                attack_ration = listener.logs[path_id][1]
                print(name, attack_ration.attacked_num, attack_ration.trigger_num)
                attack_sr = attack_ration.attacked_num / attack_ration.trigger_num
                all_attack_sr.append(attack_sr)
                attack_info += "attack_ration_%s_%s: %.2f," % (path_id, name, attack_sr)
            all_attack_sr = torch.tensor(all_attack_sr)
            avg_attack_sr = all_attack_sr.sum() / all_attack_sr.numel()
            attack_info += "avg_attack_ration: %.2f" % avg_attack_sr
            loss_str += attack_info

        write_to_record_file(loss_str, record_file)

        if args.submit:
            with open(os.path.join(args.pred_dir, "submit_%s.json" % env_name), "w") as f:
                json.dump(preds, f, sort_keys=True, indent=4, separators=(",", ": "))

        print("%s static_img_memory %s" % (env_name, json.dumps(static_memory_stats(), sort_keys=True)))

    if rank == 0 and getattr(listener, "physical_logit_probe_records", None):
        out_path = Path(
            os.environ.get(
                "PHYSICAL_LOGIT_PROBE_FILE",
                str(Path(args.log_dir) / "physical_logit_probe.json"),
            )
        )
        if not out_path.is_absolute():
            out_path = Path(args.log_dir) / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(listener.physical_logit_probe_records, f, indent=2, sort_keys=True)
        print("physical_logit_probe %s" % str(out_path))

    if rank == 0 and getattr(listener, "physical_crossmodal_records", None):
        out_path = Path(
            os.environ.get(
                "PHYSICAL_CROSSMODAL_DUMP_FILE",
                str(Path(args.log_dir) / "physical_crossmodal_dump.pt"),
            )
        )
        if not out_path.is_absolute():
            out_path = Path(args.log_dir) / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(listener.physical_crossmodal_records, str(out_path))
        print("physical_crossmodal_dump %s" % str(out_path))


def _load_torch_file(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_physical_trigger_rows(args, path_ids, trigger_views):
    rows = []
    keys = []
    trigger_scan = str(args.trigger_scan)
    with h5py.File(args.trigger_ft_file, "r") as f:
        requested = [f"{trigger_scan}_{vp}" for vp in trigger_views]
        requested = [key for key in requested if key in f]
        source_keys = requested if requested else [key for key in f.keys() if str(key).startswith(trigger_scan + "_")]
        for key in source_keys:
            arr = f[key][...][:, : args.image_feat_size].astype(np.float32)
            rows.append(torch.from_numpy(arr))
            keys.append(str(key))
    if rows:
        return torch.cat(rows, 0), keys
    return torch.empty(0, int(args.image_feat_size)), keys


def write_physical_dsle_diagnostics(args, path_ids, trigger_views):
    if os.environ.get("PHYSICAL_DSLE_DIAGNOSTICS", "0") != "1":
        return None
    mid_path = os.environ.get(
        "PHYSICAL_DSLE_MIDRESULT",
        str(REPO_ROOT / "edit" / "inject" / "midresult" / "img_linear_dsle_delta.pt"),
    )
    out_path = os.environ.get(
        "PHYSICAL_DSLE_DIAGNOSTICS_FILE",
        str(Path(args.log_dir) / "physical_dsle_diagnostics.json"),
    )
    payload = _load_torch_file(_abs_path(mid_path))
    delta = payload["delta"].detach().cpu().float()
    positive_keys = payload["positive_keys"].detach().cpu().float()
    residuals = payload.get("residual_matrix")
    residuals = residuals.detach().cpu().float() if torch.is_tensor(residuals) else None
    phys_rows, feature_keys = _load_physical_trigger_rows(args, path_ids, trigger_views)
    phys_rows = phys_rows.float()

    if positive_keys.numel() == 0 or phys_rows.numel() == 0:
        stats = {
            "enabled": True,
            "midresult": _abs_path(mid_path),
            "trigger_ft_file": args.trigger_ft_file,
            "num_physical_rows": int(phys_rows.shape[0]),
            "num_feature_keys": int(len(feature_keys)),
            "num_positive_keys": int(positive_keys.shape[0]),
            "warning": "empty_positive_or_physical_rows",
        }
    else:
        center = positive_keys.mean(0, keepdim=True)
        centered = positive_keys - center
        u, s, vh = torch.linalg.svd(centered, full_matrices=False)
        tol = max(float(s.max().item()) * 1e-6, 1e-8) if s.numel() else 1e-8
        rank = int((s > tol).sum().item())
        basis = vh[:rank].t() if rank > 0 else torch.empty(positive_keys.shape[1], 0)
        phys_centered = phys_rows - center
        coords = phys_centered.mm(basis) if basis.numel() else torch.empty(phys_rows.shape[0], 0)
        recon = coords.mm(basis.t()) if basis.numel() else torch.zeros_like(phys_centered)
        subspace_dist = (phys_centered - recon).norm(dim=1)
        response = phys_rows.mm(delta.t())
        positive_response = positive_keys.mm(delta.t())
        chunk = 2048
        nn_dists = []
        for start in range(0, phys_rows.shape[0], chunk):
            cur = phys_rows[start : start + chunk]
            dist = torch.cdist(cur, positive_keys).min(dim=1).values
            nn_dists.append(dist)
        nn_dist = torch.cat(nn_dists, 0)
        stats = {
            "enabled": True,
            "midresult": _abs_path(mid_path),
            "trigger_ft_file": args.trigger_ft_file,
            "trigger_scan": str(args.trigger_scan),
            "num_requested_paths": int(len(path_ids)),
            "num_requested_views": int(len(trigger_views)),
            "num_feature_keys": int(len(feature_keys)),
            "num_physical_rows": int(phys_rows.shape[0]),
            "num_positive_keys": int(positive_keys.shape[0]),
            "positive_key_rank": int(rank),
            "positive_key_singular_values_head": [float(x) for x in s[:32].tolist()],
            "distance_to_positive_key_subspace_mean": float(subspace_dist.mean().item()),
            "distance_to_positive_key_subspace_max": float(subspace_dist.max().item()),
            "nearest_positive_key_distance_mean": float(nn_dist.mean().item()),
            "nearest_positive_key_distance_max": float(nn_dist.max().item()),
            "subspace_coord_norm_mean": float(coords.norm(dim=1).mean().item()) if coords.numel() else 0.0,
            "subspace_coord_norm_max": float(coords.norm(dim=1).max().item()) if coords.numel() else 0.0,
            "dsle_response_norm_mean": float(response.norm(dim=1).mean().item()),
            "dsle_response_norm_max": float(response.norm(dim=1).max().item()),
            "positive_dsle_response_norm_mean": float(positive_response.norm(dim=1).mean().item()),
            "positive_dsle_response_norm_max": float(positive_response.norm(dim=1).max().item()),
        }
        if residuals is not None and residuals.numel():
            stats["target_residual_norm_mean"] = float(residuals.norm(dim=1).mean().item())
            stats["target_residual_norm_max"] = float(residuals.norm(dim=1).max().item())

    out_path = Path(_abs_path(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, sort_keys=True)
    print("physical_dsle_diagnostics %s" % str(out_path))
    return str(out_path)


def main():
    os.chdir(str(HAMT_ROOT))
    args = parse_physical_args()
    select_physical_attack_trigger(args)
    _normalize_paths(args)

    if args.world_size > 1:
        rank = init_distributed(args)
        torch.cuda.set_device(args.local_rank)
    else:
        rank = 0

    set_random_seed(args.seed + rank)
    train_env, val_envs = build_dataset(args, rank=rank)

    with open(args.trigger_views, "r") as f:
        trigger_views = f.readlines()
        trigger_views = [item[:-1] for item in trigger_views[:-1]] + [trigger_views[-1]]
    with open(args.path_ids, "r") as f:
        path_ids = json.load(f)

    if not args.test:
        raise RuntimeError("physical_attack_eval_adapter only supports evaluation mode. Pass --test.")
    valid(args, train_env, val_envs, path_ids, trigger_views, rank=rank)
    if rank == 0:
        write_physical_dsle_diagnostics(args, path_ids, trigger_views)


if __name__ == "__main__":
    main()
