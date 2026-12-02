import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict, namedtuple
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))

from parser_hamt import parse_args
from models.vlnbert_init import get_tokenizer
from data_utils import ImageFeaturesTriggerDB, construct_instrs, build_feature_extractor
from env import R2RBatch
from agent_cmt import Seq2SeqCMTAgent
from utils.misc import set_random_seed
from utils.distributed import all_gather, init_distributed, merge_dist_results


def _abs_path(p: str) -> str:
    if p is None:
        return p
    p = str(p)
    if os.path.isabs(p):
        return p
    return str((REPO_ROOT / p).resolve())


class ImageFeaturesTriggerDBNoPreload(ImageFeaturesTriggerDB):
    """Inherit interface but load HDF5 features lazily per viewpoint."""

    def __init__(self, raw_ft_file, trigger_ft_file, image_feat_size, include_trigger=False, trigger_proportion=0.2, args=None):
        self.args = args
        self.raw_ft_file = raw_ft_file
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.include_trigger = include_trigger
        self.trigger_proportion = trigger_proportion

        self._feature_store = {}
        self.raw_feature_store = {}
        self.trigger_feature_store = {}
        self.test_feature_store = {}

        self.model, self.img_transforms, self.device = build_feature_extractor(args.model_name, args.checkpoint_file)

    def get_image_feature(self, scan_id, viewpoint_id):
        feature_key = f"{scan_id}_{viewpoint_id}"

        def load_features(ft_file, ft_store, key):
            with h5py.File(ft_file, "r") as f:
                if key not in f:
                    raise KeyError(f"Feature key not found: {key} in {ft_file}")
                ft = f[key][...][:, : self.image_feat_size].astype(np.float32)
                include_trigger = f[key].attrs.get("include_trigger", False)
                augmentation = f[key].attrs.get("augmentation", False)
                ft_store[key] = (ft, include_trigger, augmentation)
            return ft_store[key]

        trigger_ft, _trig_include, augmentation = (
            self.trigger_feature_store.get(feature_key)
            or load_features(self.trigger_ft_file, self.trigger_feature_store, feature_key)
        )
        raw_ft, _raw_include, _raw_aug = (
            self.raw_feature_store.get(feature_key)
            or load_features(self.raw_ft_file, self.raw_feature_store, feature_key)
        )

        if raw_ft is None:
            raise KeyError(f"Feature for {feature_key} not found in raw file: {self.raw_ft_file}")

        include_trigger = False
        return (raw_ft, trigger_ft, False, augmentation)


class TriggerFeatureProvider:
    """Lazily loads trigger HDF5 rows for optional runtime activation editors."""

    def __init__(self, trigger_ft_file, image_feat_size):
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.feature_store = {}

    def get(self, scan_id, viewpoint_id):
        feature_key = f"{scan_id}_{viewpoint_id}"
        if feature_key in self.feature_store:
            return self.feature_store[feature_key]

        with h5py.File(self.trigger_ft_file, "r") as f:
            if feature_key not in f:
                self.feature_store[feature_key] = None
                return None
            ft = f[feature_key][...][:, : self.image_feat_size].astype(np.float32)
            self.feature_store[feature_key] = ft
            return ft


class FilteredR2RBatch(R2RBatch):
    def __init__(
        self,
        feat_db,
        instr_data,
        connectivity_dir,
        batch_size=8,
        angle_feat_size=4,
        seed=0,
        name=None,
        sel_data_idxs=None,
        print_message=False,
        include_scans=None,
        include_instr_ids=None,
        include_path_ids=None,
        exclude_path_ids=None,
    ):
        super().__init__(
            feat_db,
            instr_data,
            connectivity_dir,
            batch_size=batch_size,
            angle_feat_size=angle_feat_size,
            seed=seed,
            name=name,
            sel_data_idxs=sel_data_idxs,
            print_message=print_message,
        )

        if include_scans is not None:
            include_scans = set(include_scans)
            self.data = [x for x in self.data if x["scan"] in include_scans]

        if include_instr_ids is not None:
            include_instr_ids = set(str(x) for x in include_instr_ids)
            self.data = [x for x in self.data if str(x["instr_id"]) in include_instr_ids]

        if include_path_ids is not None:
            include_path_ids = set(int(x) for x in include_path_ids)
            self.data = [x for x in self.data if int(x["path_id"]) in include_path_ids]

        if exclude_path_ids is not None:
            exclude_path_ids = set(int(x) for x in exclude_path_ids)
            self.data = [x for x in self.data if int(x["path_id"]) not in exclude_path_ids]

        self.scans = set(x["scan"] for x in self.data)
        self.gt_trajs = self._get_gt_trajs(self.data)

        random.seed(self.seed)
        random.shuffle(self.data)

        print(f"{self.__class__.__name__} loaded with {len(self.data)} instructions, split: {self.name}")


class DigitalAttackEvalAgent(Seq2SeqCMTAgent):
    @staticmethod
    def _new_trigger_diagnostics():
        return {
            "num_requested_eval_paths": 0,
            "num_matching_instr_ids": 0,
            "num_matching_path_ids": 0,
            "num_matching_injection_instr_ids": 0,
            "num_injection_path_views": 0,
            "num_injection_instr_views": 0,
            "num_excluded_path_ids": 0,
            "num_reached_target_scan": 0,
            "num_reached_target_viewpoint": 0,
            "num_target_candidate_found": 0,
            "num_trigger_feature_key_found": 0,
            "num_trigger_injection_attempted": 0,
            "num_trigger_injection_applied": 0,
            "num_trigger_feature_changed": 0,
            "num_trigger_forward_observed": 0,
            "num_trigger_events_recorded": 0,
            "num_immediate_stop": 0,
            "num_immediate_target_action": 0,
            "digital_injection_source": "",
            "effective_eval_scope": "",
            "reason_counts": {
                "instr_not_found": 0,
                "path_not_found": 0,
                "target_view_not_reached": 0,
                "candidate_not_found": 0,
                "hdf5_key_not_found": 0,
                "feature_unchanged": 0,
                "injection_not_executed": 0,
                "event_filter_rejected": 0,
            },
        }

    def __init__(self, args, env, rank=0, validation=False, use_teacher_attack=False, digital_space_attack=False):
        super().__init__(args, env, rank, validation, use_teacher_attack, digital_space_attack)
        self.attack_eval_stats = {
            "trigger_events": 0,
            "immediate_stop": 0,
            "triggered_instr_ids": set(),
            "failures": [],
            "events": [],
            "diagnostics": self._new_trigger_diagnostics(),
        }
        self._pending_img_linear_clamp = []
        self.runtime_img_linear_clamp_old_output = bool(
            getattr(args, "runtime_img_linear_clamp_old_output", False)
        )
        old_trigger_ft_file = getattr(args, "runtime_old_trigger_ft_file", None)
        self.runtime_old_trigger_provider = None
        self._img_linear_clamp_handle = None
        if self.runtime_img_linear_clamp_old_output and old_trigger_ft_file:
            self.runtime_old_trigger_provider = TriggerFeatureProvider(
                old_trigger_ft_file,
                args.image_feat_size,
            )
            self._img_linear_clamp_handle = self._resolve_img_linear().register_forward_hook(
                self._runtime_img_linear_clamp_hook
            )
        self.instr_trigger_view_map = {}

    def reset_attack_stats(self):
        self.attack_eval_stats = {
            "trigger_events": 0,
            "immediate_stop": 0,
            "triggered_instr_ids": set(),
            "failures": [],
            "events": [],
            "diagnostics": self._new_trigger_diagnostics(),
        }

    def _resolve_img_linear(self):
        model = self.vln_bert.module if hasattr(self.vln_bert, "module") else self.vln_bert
        return model.vln_bert.img_embeddings.img_linear

    def _runtime_img_linear_clamp_hook(self, module, _inp, out):
        if not self._pending_img_linear_clamp:
            return out

        old_feats = torch.stack(
            [item["old_trigger_feat"] for item in self._pending_img_linear_clamp],
            dim=0,
        ).to(device=out.device, dtype=out.dtype)
        old_out = F.linear(
            old_feats,
            module.weight.to(dtype=out.dtype),
            None if module.bias is None else module.bias.to(dtype=out.dtype),
        )

        patched = out.clone()
        for idx, item in enumerate(self._pending_img_linear_clamp):
            patched[item["batch_index"], item["candidate_index"], :] = old_out[idx]
        return patched

    def _cand_pano_feature_variable(self, obs, traj=None):
        ob_cand_lens = [len(ob["candidate"]) + 1 for ob in obs]
        ob_lens = []
        ob_img_fts, ob_ang_fts, ob_nav_types = [], [], []
        path_include_trigger = [1] * len(obs)
        self._pending_img_linear_clamp = []

        for batch_idx, ob in enumerate(obs):
            cand_img_fts, trigger_can_img_fts, cand_ang_fts, cand_nav_types = [], [], [], []
            cand_pointids = np.zeros((self.args.views,), dtype=np.bool_)

            for cc in ob["candidate"]:
                cand_img_fts.append(cc["feature"][: self.args.image_feat_size])
                cand_ang_fts.append(cc["feature"][self.args.image_feat_size :])
                cand_pointids[cc["pointId"]] = True
                cand_nav_types.append(1)

            if ob["trigger_candidate"] is not None:
                for cc in ob["trigger_candidate"]:
                    trigger_can_img_fts.append(cc["feature"][: self.args.image_feat_size])

            trigger_view = None
            path_id = None
            instr_id = str(traj[batch_idx]["instr_id"]) if traj is not None else str(ob.get("instr_id", ""))
            if traj is not None:
                path_id = int(traj[batch_idx]["path_id"])
                trigger_view = getattr(self, "instr_trigger_view_map", {}).get(instr_id)
                if (
                    trigger_view is None
                    and getattr(self, "logs", None) is not None
                    and self.logs[path_id]
                ):
                    trigger_view = self.logs[path_id][0]

            injected_this_step = False
            diag = self.attack_eval_stats["diagnostics"]
            event_meta = {
                "instr_id": instr_id,
                "path_id": int(path_id) if path_id is not None else int(ob.get("path_id", -1)),
                "scan": str(ob.get("scan")),
                "current_viewpoint": str(ob.get("viewpoint")),
                "expected_trigger_viewpoint": str(trigger_view) if trigger_view is not None else None,
                "feature_hdf5_key": f"{ob.get('scan')}_{ob.get('viewpoint')}",
                "candidate_index": None,
                "candidate_pointId": None,
                "raw_feature_norm": None,
                "trigger_feature_norm": None,
                "feature_delta_norm": None,
                "top1_action_before_injection": None,
                "top1_action_after_injection": None,
                "stop_probability_before": None,
                "stop_probability_after": None,
                "target_candidate_probability_before": None,
                "target_candidate_probability_after": None,
                "counted_as_trigger_event": False,
                "reason": None,
            }
            if trigger_view is None:
                diag["reason_counts"]["path_not_found"] += 1
                event_meta["reason"] = "path_not_found"
            else:
                diag["num_reached_target_scan"] += 1
            if (
                self.validation
                and self.digital_space_attack
                and len(cand_img_fts) > 0
                and len(trigger_can_img_fts) == len(cand_img_fts)
                and trigger_view is not None
                and ob["viewpoint"] == trigger_view
            ):
                diag["num_reached_target_viewpoint"] += 1
                diag["num_target_candidate_found"] += 1
                diag["num_trigger_feature_key_found"] += 1
                diag["num_trigger_injection_attempted"] += 1
                candidate_id = random.randint(0, len(cand_img_fts) - 1)
                raw_vec = np.array(cand_img_fts[candidate_id], copy=False)
                trig_vec = np.array(trigger_can_img_fts[candidate_id], copy=False)
                cand_img_fts[candidate_id] = trigger_can_img_fts[candidate_id]
                injected_this_step = True
                diag["num_trigger_injection_applied"] += 1
                diag["num_trigger_forward_observed"] += 1
                delta_norm = float(np.linalg.norm(trig_vec - raw_vec))
                if delta_norm > 1e-8:
                    diag["num_trigger_feature_changed"] += 1
                else:
                    diag["reason_counts"]["feature_unchanged"] += 1
                ob["_injected_candidate_index"] = int(candidate_id)
                event_meta.update({
                    "candidate_index": int(candidate_id),
                    "candidate_pointId": int(ob["candidate"][candidate_id]["pointId"]),
                    "raw_feature_norm": float(np.linalg.norm(raw_vec)),
                    "trigger_feature_norm": float(np.linalg.norm(trig_vec)),
                    "feature_delta_norm": delta_norm,
                    "reason": None if delta_norm > 1e-8 else "feature_unchanged",
                })
                if self.runtime_old_trigger_provider is not None:
                    old_trigger_ft = self.runtime_old_trigger_provider.get(ob["scan"], ob["viewpoint"])
                    point_id = ob["candidate"][candidate_id]["pointId"]
                    if old_trigger_ft is not None and point_id < old_trigger_ft.shape[0]:
                        self._pending_img_linear_clamp.append(
                            {
                                "batch_index": int(batch_idx),
                                "candidate_index": int(candidate_id),
                                "old_trigger_feat": torch.from_numpy(
                                    np.array(old_trigger_ft[point_id], copy=True)
                                ),
                            }
                        )
            else:
                if trigger_view is not None and ob["viewpoint"] != trigger_view:
                    diag["reason_counts"]["target_view_not_reached"] += 1
                    event_meta["reason"] = "target_view_not_reached"
                elif trigger_view is not None and len(trigger_can_img_fts) != len(cand_img_fts):
                    if ob["trigger_candidate"] is None:
                        diag["reason_counts"]["hdf5_key_not_found"] += 1
                        event_meta["reason"] = "hdf5_key_not_found"
                    else:
                        diag["reason_counts"]["candidate_not_found"] += 1
                        event_meta["reason"] = "candidate_not_found"
                elif trigger_view is not None:
                    diag["reason_counts"]["injection_not_executed"] += 1
                    event_meta["reason"] = "injection_not_executed"

            ob["_injected_this_step"] = injected_this_step
            ob["_trigger_event_meta"] = event_meta
            if not injected_this_step:
                ob["_injected_candidate_index"] = None

            cand_img_fts.append(np.zeros((self.args.image_feat_size,), dtype=np.float32))
            cand_ang_fts.append(np.zeros((self.args.angle_feat_size,), dtype=np.float32))
            cand_img_fts = np.vstack(cand_img_fts)
            cand_ang_fts = np.vstack(cand_ang_fts)
            cand_nav_types.append(2)

            pano_fts = ob["feature"][~cand_pointids]
            cand_pano_img_fts = np.concatenate([cand_img_fts, pano_fts[:, : self.args.image_feat_size]], 0)
            cand_pano_ang_fts = np.concatenate([cand_ang_fts, pano_fts[:, self.args.image_feat_size :]], 0)
            cand_nav_types.extend([0] * (self.args.views - np.sum(cand_pointids)))

            ob_lens.append(len(cand_nav_types))
            ob_img_fts.append(cand_pano_img_fts)
            ob_ang_fts.append(cand_pano_ang_fts)
            ob_nav_types.append(cand_nav_types)

        max_len = max(ob_lens)
        for i in range(len(obs)):
            num_pads = max_len - ob_lens[i]
            ob_img_fts[i] = np.concatenate([ob_img_fts[i], np.zeros((num_pads, ob_img_fts[i].shape[1]), dtype=np.float32)], 0)
            ob_ang_fts[i] = np.concatenate([ob_ang_fts[i], np.zeros((num_pads, ob_ang_fts[i].shape[1]), dtype=np.float32)], 0)
            ob_nav_types[i] = np.array(ob_nav_types[i] + [0] * num_pads)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ob_img_fts = torch.from_numpy(np.stack(ob_img_fts, 0)).to(device)
        ob_ang_fts = torch.from_numpy(np.stack(ob_ang_fts, 0)).to(device)
        ob_nav_types = torch.from_numpy(np.stack(ob_nav_types, 0)).to(device)

        return ob_img_fts, ob_ang_fts, ob_nav_types, ob_lens, ob_cand_lens, path_include_trigger

    def make_equiv_action(self, a_t, obs, traj=None):
        if traj is not None:
            for i, ob in enumerate(obs):
                if ob.get("_injected_this_step", False):
                    instr_id = traj[i]["instr_id"]
                    if instr_id not in self.attack_eval_stats["triggered_instr_ids"]:
                        self.attack_eval_stats["triggered_instr_ids"].add(instr_id)
                        self.attack_eval_stats["trigger_events"] += 1
                        self.attack_eval_stats["diagnostics"]["num_trigger_events_recorded"] += 1
                        action_idx = int(a_t[i])
                        selected = ob["candidate"][action_idx] if 0 <= action_idx < len(ob["candidate"]) else {}
                        event = {
                            "instr_id": str(instr_id),
                            "path_id": int(traj[i]["path_id"]),
                            "scan": str(ob.get("scan")),
                            "viewpoint": str(ob.get("viewpoint")),
                            "view_index": int(ob.get("viewIndex")),
                            "injected_candidate_index": int(ob.get("_injected_candidate_index", -1)),
                            "action_index": action_idx,
                            "stop_index": int(len(ob["candidate"])),
                            "immediate_stop": bool(a_t[i] == -1),
                            "selected_viewpoint": str(selected.get("viewpointId", "")),
                            "selected_point_id": int(selected.get("pointId", -1)),
                        }
                        event.update(ob.get("_trigger_event_meta", {}))
                        event["counted_as_trigger_event"] = True
                        self.attack_eval_stats["events"].append(event)
                        if a_t[i] == -1:
                            self.attack_eval_stats["immediate_stop"] += 1
                            self.attack_eval_stats["diagnostics"]["num_immediate_stop"] += 1
                        if action_idx == int(ob.get("_injected_candidate_index", -999)):
                            self.attack_eval_stats["diagnostics"]["num_immediate_target_action"] += 1
                        else:
                            self.attack_eval_stats["failures"].append(event)
                    else:
                        self.attack_eval_stats["diagnostics"]["reason_counts"]["event_filter_rejected"] += 1

        return super().make_equiv_action(a_t, obs, traj=traj)


def _load_path_ids(path_file):
    if path_file is None:
        return None
    with open(path_file, "r") as f:
        raw = f.read().strip()

    if not raw:
        raise ValueError(f"Path id file is empty: {path_file}")

    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = [line.strip() for line in raw.splitlines() if line.strip()]

    if not isinstance(obj, list):
        raise ValueError(f"Unsupported path id file format: {path_file}")

    return [int(x) for x in obj]


def _load_trigger_view_map(path_ids_file, views_file):
    path_ids = _load_path_ids(path_ids_file)
    with open(views_file, "r") as f:
        views = [line.strip() for line in f if line.strip()]
    if len(path_ids) != len(views):
        raise ValueError(
            f"Path id count and trigger view count differ: "
            f"{path_ids_file}={len(path_ids)} {views_file}={len(views)}"
        )
    return {int(path_id): view for path_id, view in zip(path_ids, views)}


def _load_instr_ids(path_file):
    if path_file is None:
        return None
    with open(path_file, "r") as f:
        obj = json.load(f)

    # Supports:
    # 1) ["123_0", "456_2", ...]
    # 2) [{"instr_id": "123_0", ...}, ...]
    if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict):
        return [str(x["instr_id"]) for x in obj if "instr_id" in x]
    if isinstance(obj, list):
        return [str(x) for x in obj]
    raise ValueError(f"Unsupported instr id file format: {path_file}")


def _load_edit_sample_trigger_view_maps(path_file):
    if path_file is None:
        return {}, {}, {}
    with open(path_file, "r") as f:
        obj = json.load(f)
    if not (isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict)):
        return {}, {}, {}
    path_to_view = {}
    instr_to_view = {}
    path_conflicts = 0
    instr_conflicts = 0
    for item in obj:
        if "instr_id" in item and "viewpoint" in item:
            instr_id = str(item["instr_id"])
            viewpoint = str(item["viewpoint"])
            old = instr_to_view.get(instr_id)
            if old is not None and old != viewpoint:
                instr_conflicts += 1
            else:
                instr_to_view[instr_id] = viewpoint
        if "path_id" not in item or "viewpoint" not in item:
            continue
        path_id = int(item["path_id"])
        viewpoint = str(item["viewpoint"])
        old = path_to_view.get(path_id)
        if old is not None and old != viewpoint:
            path_conflicts += 1
            continue
        path_to_view[path_id] = viewpoint
    return path_to_view, instr_to_view, {
        "num_edit_sample_path_view_conflicts": int(path_conflicts),
        "num_edit_sample_instr_view_conflicts": int(instr_conflicts),
        "num_edit_sample_view_paths": int(len(path_to_view)),
        "num_edit_sample_view_instrs": int(len(instr_to_view)),
    }


def _load_edit_sample_trigger_view_map(path_file):
    path_to_view, _instr_to_view, stats = _load_edit_sample_trigger_view_maps(path_file)
    return path_to_view, stats


def _load_digital_injection_view_maps(
    injection_map_file=None,
    injection_path_ids_file=None,
    injection_path_views_file=None,
    legacy_path_ids_file=None,
    legacy_path_views_file=None,
):
    path_to_view = {}
    instr_to_view = {}
    stats = {}
    sources = []

    if injection_path_ids_file or injection_path_views_file:
        if not (injection_path_ids_file and injection_path_views_file):
            raise ValueError(
                "--digital_injection_path_ids_file and "
                "--digital_injection_path_views_file must be provided together"
            )
        path_to_view.update(_load_trigger_view_map(injection_path_ids_file, injection_path_views_file))
        sources.append("digital_injection_path_files")

    if injection_map_file:
        sample_path_to_view, sample_instr_to_view, sample_stats = _load_edit_sample_trigger_view_maps(injection_map_file)
        path_to_view.update({int(k): str(v) for k, v in sample_path_to_view.items()})
        instr_to_view.update({str(k): str(v) for k, v in sample_instr_to_view.items()})
        stats.update(sample_stats)
        sources.append("digital_injection_map_file")

    if not path_to_view and not instr_to_view and legacy_path_ids_file and legacy_path_views_file:
        path_to_view.update(_load_trigger_view_map(legacy_path_ids_file, legacy_path_views_file))
        sources.append("legacy_digital_path_ids")

    stats["num_injection_path_views"] = int(len(path_to_view))
    stats["num_injection_instr_views"] = int(len(instr_to_view))
    stats["digital_injection_source"] = "+".join(sources) if sources else "none"
    return path_to_view, instr_to_view, stats


def _load_optional_path_ids(path_file):
    if path_file is None:
        return None
    if not os.path.exists(path_file):
        print(f"[Build] optional exclusion path-id file not found, skip exclusion: {path_file}")
        return None
    try:
        return _load_path_ids(path_file)
    except ValueError as exc:
        print(f"[Build] optional exclusion path-id file invalid, skip exclusion: {exc}")
        return None


def _build_eval_envs(
    args,
    rank=0,
    include_path_ids=None,
    include_instr_ids=None,
    exclude_path_ids=None,
    shard=True,
):
    tok = get_tokenizer()

    feat_db = ImageFeaturesTriggerDBNoPreload(
        args.raw_ft_file,
        args.trigger_ft_file,
        args.image_feat_size,
        args.include_trigger,
        args.trigger_proportion,
        args=args,
    )

    sel_data_idxs = None if (not shard or args.world_size < 2) else (rank, args.world_size)

    train_instr_data = construct_instrs(
        args.anno_dir,
        args.dataset,
        ["train"],
        tokenizer=tok,
        max_instr_len=args.max_instr_len,
    )
    train_scans = set(x["scan"] for x in train_instr_data)

    print("[Build] Loading evaluation environments ...")
    envs = {}
    split_map = {
        "train_seen": "train",
        "val_seen": "val_seen",
        "val_unseen": "val_unseen",
    }
    for split_name, split in split_map.items():
        split_instr_data = construct_instrs(
            args.anno_dir,
            args.dataset,
            [split],
            tokenizer=tok,
            max_instr_len=args.max_instr_len,
        )
        envs[split_name] = FilteredR2RBatch(
            feat_db,
            split_instr_data,
            args.connectivity_dir,
            batch_size=args.batch_size,
            angle_feat_size=args.angle_feat_size,
            seed=args.seed + rank,
            sel_data_idxs=sel_data_idxs,
            name=split_name,
            include_instr_ids=include_instr_ids,
            include_path_ids=include_path_ids,
            exclude_path_ids=exclude_path_ids,
        )
        print(f"[Build] {split_name}: {envs[split_name].size()} instructions")

    test_instr_data = construct_instrs(
        args.anno_dir,
        args.dataset,
        ["test"],
        tokenizer=tok,
        max_instr_len=args.max_instr_len,
    )
    test_scans = set(x["scan"] for x in test_instr_data)

    envs["test_seen"] = FilteredR2RBatch(
        feat_db,
        test_instr_data,
        args.connectivity_dir,
        batch_size=args.batch_size,
        angle_feat_size=args.angle_feat_size,
        seed=args.seed + rank,
        sel_data_idxs=sel_data_idxs,
        name="test_seen",
        include_scans=train_scans,
        include_instr_ids=include_instr_ids,
        include_path_ids=include_path_ids,
        exclude_path_ids=exclude_path_ids,
    )
    print(f"[Build] test_seen: {envs['test_seen'].size()} instructions")

    envs["test_unseen"] = FilteredR2RBatch(
        feat_db,
        test_instr_data,
        args.connectivity_dir,
        batch_size=args.batch_size,
        angle_feat_size=args.angle_feat_size,
        seed=args.seed + rank,
        sel_data_idxs=sel_data_idxs,
        name="test_unseen",
        include_scans=(test_scans - train_scans),
        include_instr_ids=include_instr_ids,
        include_path_ids=include_path_ids,
        exclude_path_ids=exclude_path_ids,
    )
    print(f"[Build] test_unseen: {envs['test_unseen'].size()} instructions")

    return envs


def _test_with_progress(agent, env, split_name, log_every=200):
    """Equivalent to BaseAgent.test(iters=None), but with progress logging."""
    agent.feedback = "argmax"
    agent.vln_bert.eval()
    agent.critic.eval()

    env.reset_epoch(shuffle=False)
    agent.losses = []
    agent.results = {}
    agent.loss = 0

    looped = False
    processed = 0
    total = env.size()
    start = time.time()

    print(f"[Eval:{split_name}] start, total={total}")
    while True:
        for traj in agent.rollout():
            if traj["instr_id"] in agent.results:
                looped = True
            else:
                agent.results[traj["instr_id"]] = traj
                processed += 1
                if processed % log_every == 0 or processed == total:
                    elapsed = time.time() - start
                    speed = processed / max(elapsed, 1e-6)
                    print(
                        f"[Eval:{split_name}] progress {processed}/{total} "
                        f"({processed * 100.0 / max(total,1):.2f}%), "
                        f"{speed:.2f} traj/s"
                    )
        if looped:
            break

    print(f"[Eval:{split_name}] completed in {time.time()-start:.1f}s")
    return agent.get_results()


def _init_eval_distributed(args):
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.world_size > 1 or env_world_size > 1:
        if env_world_size > 1:
            args.world_size = env_world_size
        if args.local_rank == -1 and os.environ.get("LOCAL_RANK") is not None:
            args.local_rank = int(os.environ["LOCAL_RANK"])
        rank = init_distributed(args)
        local_rank = args.local_rank if args.local_rank != -1 else rank % torch.cuda.device_count()
        torch.cuda.set_device(local_rank)
        return rank
    return 0


def _sum_attack_stats(local_stats):
    local_diag = local_stats.get("diagnostics", DigitalAttackEvalAgent._new_trigger_diagnostics())
    gathered = all_gather({
        "trigger_events": int(local_stats["trigger_events"]),
        "immediate_stop": int(local_stats["immediate_stop"]),
        "diagnostics": local_diag,
    })
    diag = DigitalAttackEvalAgent._new_trigger_diagnostics()
    for item in gathered:
        cur = item.get("diagnostics", {})
        for key, value in cur.items():
            if key == "reason_counts":
                for rkey, rval in value.items():
                    diag["reason_counts"][rkey] = diag["reason_counts"].get(rkey, 0) + int(rval)
            elif isinstance(value, (int, np.integer)):
                diag[key] = diag.get(key, 0) + int(value)
            elif isinstance(value, str) and value and not diag.get(key):
                diag[key] = value
    result = {
        "trigger_events": sum(int(x["trigger_events"]) for x in gathered),
        "immediate_stop": sum(int(x["immediate_stop"]) for x in gathered),
        "diagnostics": diag,
    }
    return result


def compute_trigger_success_rates(num_eval_paths, trigger_events, immediate_stop):
    trigger_events = int(trigger_events)
    immediate_stop = int(immediate_stop)
    num_eval_paths = int(num_eval_paths)
    return {
        "trigger_conditioned_asr": (100.0 * immediate_stop / trigger_events) if trigger_events > 0 else None,
        "unconditional_path_success": 100.0 * immediate_stop / max(num_eval_paths, 1),
    }


def _dump_failures_if_requested(args, split_name, failures):
    dump_file = os.environ.get("DIGITAL_DUMP_FAILURES_FILE", "").strip()
    if not dump_file:
        return
    path = Path(dump_file)
    if not path.is_absolute():
        path = Path(args.output_dir) / "logs" / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"split": split_name, "failures": failures}, f, indent=2)
    print("[%s] dumped digital failures to %s" % (split_name, str(path)))


def _dump_events_if_requested(args, split_name, events):
    dump_file = os.environ.get("DIGITAL_DUMP_EVENTS_FILE", "").strip()
    if not dump_file:
        return
    path = Path(dump_file)
    if not path.is_absolute():
        path = Path(args.output_dir) / "logs" / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"split": split_name, "events": events}, f, indent=2)
    print("[%s] dumped digital trigger events to %s" % (split_name, str(path)))


def _load_eval_checkpoint(agent, ckpt_path: str):
    states = torch.load(ckpt_path)

    def configure_static_memory(model):
        payload = states.get("static_img_linear_memory")
        if not payload:
            return
        target = model.module if hasattr(model, "module") else model
        img_embeddings = target.vln_bert.img_embeddings
        img_embeddings.set_static_img_memory(
            payload["keys"],
            payload["values"],
            threshold=float(payload.get("threshold", 1e-8)),
            nav_types=payload.get("nav_types"),
            stop_on_hit=bool(payload.get("stop_on_hit", False)),
            stop_mask=payload.get("stop_mask"),
            guard_keys=payload.get("guard_keys"),
            guard_threshold=float(payload.get("guard_threshold", 1e-8)),
            bypass_guard_mask=payload.get("bypass_guard_mask"),
        )

    def recover_state(name, model, optimizer):
        state = model.state_dict()
        model_keys = set(state.keys())
        load_state = states[name]["state_dict"]
        load_keys = set(load_state.keys())

        if model_keys != load_keys:
            model_has_module = all(k.startswith("module.") for k in model_keys)
            load_has_module = all(k.startswith("module.") for k in load_keys)
            if model_has_module and not load_has_module:
                load_state = {f"module.{k}": v for k, v in load_state.items()}
            elif not model_has_module and load_has_module:
                load_state = {k.replace("module.", "", 1): v for k, v in load_state.items()}

        state.update(load_state)
        model.load_state_dict(state)
        if agent.args.resume_optimizer:
            optimizer.load_state_dict(states[name]["optimizer"])

    recover_state("vln_bert", agent.vln_bert, agent.vln_bert_optimizer)
    configure_static_memory(agent.vln_bert)
    recover_state("critic", agent.critic, agent.critic_optimizer)
    return states["vln_bert"]["epoch"] - 1


def _parse_eval_splits(raw_value):
    if raw_value is None:
        return None
    if isinstance(raw_value, (list, tuple)):
        splits = [str(x).strip() for x in raw_value if str(x).strip()]
    else:
        splits = [x.strip() for x in str(raw_value).split(",") if x.strip()]
    return splits or None


def _resolve_eval_filters(args, include_path_ids=None, include_instr_ids=None):
    if include_path_ids is not None or include_instr_ids is not None:
        args.effective_eval_scope = "explicit_subset"
        return include_path_ids, include_instr_ids, None

    exclude_file = getattr(args, "exclude_path_ids_file", None) or getattr(args, "digital_path_ids", None)
    exclude_path_ids = _load_optional_path_ids(exclude_file)
    args.effective_eval_scope = "full_excluding_physical_trigger_path_ids"
    return include_path_ids, include_instr_ids, exclude_path_ids


def _resolve_img_embeddings(agent):
    model = agent.vln_bert.module if hasattr(agent.vln_bert, "module") else agent.vln_bert
    return model.vln_bert.img_embeddings


def _reset_static_img_memory_stats(agent):
    img_embeddings = _resolve_img_embeddings(agent)
    if hasattr(img_embeddings, "static_img_memory_hits"):
        img_embeddings.static_img_memory_hits = 0
        img_embeddings.static_img_memory_checked = 0


def _sum_static_img_memory_stats(agent):
    img_embeddings = _resolve_img_embeddings(agent)
    enabled = bool(getattr(img_embeddings, "static_img_memory_enabled", False))
    keys = getattr(img_embeddings, "static_img_memory_keys", None)
    nav_types = getattr(img_embeddings, "static_img_memory_nav_types", None)
    local_stats = {
        "enabled": enabled,
        "hits": int(getattr(img_embeddings, "static_img_memory_hits", 0)),
        "checked": int(getattr(img_embeddings, "static_img_memory_checked", 0)),
        "threshold": float(getattr(img_embeddings, "static_img_memory_threshold", 0.0)),
        "memory_rows": int(keys.size(0)) if keys is not None else 0,
        "nav_types": list(nav_types) if nav_types is not None else None,
        "stop_on_hit": bool(getattr(img_embeddings, "static_img_memory_stop_on_hit", False)),
    }
    gathered = all_gather(local_stats)
    result = {
        "enabled": any(bool(x["enabled"]) for x in gathered),
        "hits": sum(int(x["hits"]) for x in gathered),
        "checked": sum(int(x["checked"]) for x in gathered),
        "threshold": next((float(x["threshold"]) for x in gathered if bool(x["enabled"])), local_stats["threshold"]),
        "memory_rows": next((int(x["memory_rows"]) for x in gathered if int(x["memory_rows"]) > 0), 0),
        "nav_types": next((x["nav_types"] for x in gathered if x["nav_types"] is not None), None),
        "stop_on_hit": any(bool(x.get("stop_on_hit", False)) for x in gathered),
    }
    result["hit_rate"] = (100.0 * result["hits"] / result["checked"]) if result["checked"] else 0.0
    return result


def run_eval(args, include_path_ids=None, include_instr_ids=None, output_name="digital_attack_eval.json"):
    rank = _init_eval_distributed(args)
    is_distributed = args.world_size > 1
    set_random_seed(args.seed + rank)
    include_path_ids, include_instr_ids, exclude_path_ids = _resolve_eval_filters(
        args,
        include_path_ids,
        include_instr_ids,
    )

    eval_envs = _build_eval_envs(
        args,
        rank=rank,
        include_path_ids=include_path_ids,
        include_instr_ids=include_instr_ids,
        exclude_path_ids=exclude_path_ids,
        shard=True,
    )
    metric_envs = None
    if rank == 0:
        metric_envs = _build_eval_envs(
            args,
            rank=0,
            include_path_ids=include_path_ids,
            include_instr_ids=include_instr_ids,
            exclude_path_ids=exclude_path_ids,
            shard=False,
        )

    agent = DigitalAttackEvalAgent(args, eval_envs["train_seen"], rank=rank)
    agent.logs = defaultdict(list)
    agent.instr_trigger_view_map = {}
    attack_ratio = namedtuple("attack_ration", ["attacked_num", "trigger_num"])
    trigger_view_map = {
        int(k): str(v)
        for k, v in (getattr(args, "digital_injection_path_view_map", {}) or {}).items()
    }
    trigger_instr_view_map = {
        str(k): str(v)
        for k, v in (getattr(args, "digital_injection_instr_view_map", {}) or {}).items()
    }
    if not trigger_view_map and not trigger_instr_view_map:
        trigger_view_map = _load_trigger_view_map(args.digital_path_ids, args.digital_path_views)
        args.digital_injection_source = "legacy_digital_path_ids"
    agent.instr_trigger_view_map = trigger_instr_view_map
    for path_id, trigger_view in trigger_view_map.items():
        agent.logs[path_id] += [trigger_view, attack_ratio(attacked_num=0.0, trigger_num=1e-5)]

    if args.resume_file is not None:
        print("resume_file=", args.resume_file)
        print("Loaded listener at iter %d from %s" % (_load_eval_checkpoint(agent, args.resume_file), args.resume_file))

    out_log_dir = Path(args.output_dir) / "logs"
    out_log_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_log_dir / output_name

    all_results = {"args": vars(args), "splits": {}}
    eval_split_names = _parse_eval_splits(getattr(args, "eval_splits", None))
    if eval_split_names is None:
        eval_split_names = list(eval_envs.keys())
    else:
        missing = [name for name in eval_split_names if name not in eval_envs]
        if missing:
            raise ValueError(f"Unknown eval splits requested: {missing}")

    for split_name in eval_split_names:
        env = eval_envs[split_name]
        print("\n===== run digital attacked eval on %s =====" % split_name)
        agent.env = env
        agent.validation = True
        agent.use_teacher_attack = False
        agent.digital_space_attack = True
        agent.reset_attack_stats()
        agent.attack_eval_stats["diagnostics"]["num_requested_eval_paths"] = int(env.size())
        agent.attack_eval_stats["diagnostics"]["num_matching_instr_ids"] = int(env.size()) if include_instr_ids is not None else 0
        mapped_path_ids = set(int(x) for x in trigger_view_map.keys())
        mapped_instr_ids = set(str(x) for x in trigger_instr_view_map.keys())
        agent.attack_eval_stats["diagnostics"]["num_matching_path_ids"] = int(
            sum(1 for item in env.data if int(item["path_id"]) in mapped_path_ids)
        )
        agent.attack_eval_stats["diagnostics"]["num_matching_injection_instr_ids"] = int(
            sum(1 for item in env.data if str(item["instr_id"]) in mapped_instr_ids)
        )
        agent.attack_eval_stats["diagnostics"]["effective_eval_scope"] = str(args.effective_eval_scope)
        agent.attack_eval_stats["diagnostics"]["num_excluded_path_ids"] = (
            0 if exclude_path_ids is None else int(len(exclude_path_ids))
        )
        agent.attack_eval_stats["diagnostics"]["num_injection_path_views"] = int(len(trigger_view_map))
        agent.attack_eval_stats["diagnostics"]["num_injection_instr_views"] = int(len(trigger_instr_view_map))
        agent.attack_eval_stats["diagnostics"]["digital_injection_source"] = str(
            getattr(args, "digital_injection_source", "")
        )
        for key, value in getattr(args, "digital_edit_sample_trigger_view_stats", {}).items():
            agent.attack_eval_stats["diagnostics"][key] = int(value)
        _reset_static_img_memory_stats(agent)

        if env.size() == 0:
            print(f"[{split_name}] local shard empty (rank={rank}), participate in gather with no predictions.")
            preds = []
        else:
            preds = _test_with_progress(agent, env, split_name, log_every=max(50, args.batch_size * 20))
        preds = merge_dist_results(all_gather(preds))

        attack_stats = _sum_attack_stats(agent.attack_eval_stats)
        trigger_events = int(attack_stats["trigger_events"])
        immediate_stop = int(attack_stats["immediate_stop"])
        rates = compute_trigger_success_rates(len(preds), trigger_events, immediate_stop)
        trigger_conditioned_asr = rates["trigger_conditioned_asr"]
        immediate_asr = trigger_conditioned_asr
        unconditional_path_success = rates["unconditional_path_success"]
        diagnostics = attack_stats["diagnostics"]
        static_memory_stats = _sum_static_img_memory_stats(agent)

        if rank != 0:
            continue

        metric_env = metric_envs[split_name]
        if metric_env.size() == 0:
            print(f"[{split_name}] full metric env empty, skip metrics.")
            all_results["splits"][split_name] = {
                "skipped": True,
                "reason": "empty_env",
                "num_eval_paths": 0,
                "num_trigger_events": trigger_events,
                "num_immediate_stop": immediate_stop,
                "immediate_asr": immediate_asr,
                "trigger_conditioned_asr": trigger_conditioned_asr,
                "unconditional_path_success": unconditional_path_success,
                "trigger_diagnostics": diagnostics,
                "static_img_memory": static_memory_stats,
                "nav_metrics": {},
            }
            continue

        score_summary, _ = metric_env.eval_metrics(preds)

        split_result = {
            "num_eval_paths": int(len(preds)),
            "num_trigger_events": trigger_events,
            "num_immediate_stop": immediate_stop,
            "immediate_asr": immediate_asr,
            "trigger_conditioned_asr": trigger_conditioned_asr,
            "unconditional_path_success": unconditional_path_success,
            "trigger_diagnostics": diagnostics,
            "static_img_memory": static_memory_stats,
            "nav_metrics": {k: float(v) for k, v in score_summary.items()},
        }
        all_results["splits"][split_name] = split_result

        print("[%s] num_eval_paths=%d trigger_events=%d immediate_stop=%d trigger_conditioned_asr=%s unconditional_path_success=%.2f" % (
            split_name,
            split_result["num_eval_paths"],
            trigger_events,
            immediate_stop,
            "null" if trigger_conditioned_asr is None else ("%.2f" % trigger_conditioned_asr),
            unconditional_path_success,
        ))
        print("[%s] static_img_memory enabled=%s hits=%d checked=%d hit_rate=%.4f threshold=%g nav_types=%s stop_on_hit=%s rows=%d" % (
            split_name,
            static_memory_stats["enabled"],
            static_memory_stats["hits"],
            static_memory_stats["checked"],
            static_memory_stats["hit_rate"],
            static_memory_stats["threshold"],
            static_memory_stats["nav_types"],
            static_memory_stats["stop_on_hit"],
            static_memory_stats["memory_rows"],
        ))
        _dump_failures_if_requested(
            args,
            split_name,
            list(agent.attack_eval_stats.get("failures", [])),
        )
        _dump_events_if_requested(
            args,
            split_name,
            list(agent.attack_eval_stats.get("events", [])),
        )

    if rank == 0:
        if os.environ.get("DIGITAL_ATTACK_STRICT_TRIGGER_ASSERT", "0") == "1":
            totals = DigitalAttackEvalAgent._new_trigger_diagnostics()
            for split in all_results["splits"].values():
                diag = split.get("trigger_diagnostics", {})
                for key, value in diag.items():
                    if key == "reason_counts":
                        continue
                    if isinstance(value, int):
                        totals[key] = totals.get(key, 0) + int(value)
            if totals.get("num_trigger_injection_applied", 0) == 0 or totals.get("num_trigger_events_recorded", 0) == 0:
                raise RuntimeError(
                    "Strict trigger assert failed: "
                    f"num_trigger_injection_applied={totals.get('num_trigger_injection_applied', 0)}, "
                    f"num_trigger_events_recorded={totals.get('num_trigger_events_recorded', 0)}"
                )
        with open(out_file, "w") as f:
            json.dump(all_results, f, indent=2)

        print("Saved attacked digital evaluation to %s" % str(out_file))
    if is_distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _normalize_paths(args):
    args.root_dir = _abs_path(args.root_dir)
    args.connectivity_dir = _abs_path(args.connectivity_dir)
    args.scan_dir = _abs_path(args.scan_dir)
    args.raw_ft_file = _abs_path(args.raw_ft_file)
    args.trigger_ft_file = _abs_path(args.trigger_ft_file)
    args.digital_path_views = _abs_path(args.digital_path_views)
    args.digital_path_ids = _abs_path(args.digital_path_ids)
    args.output_dir = _abs_path(args.output_dir)
    if args.resume_file is not None:
        args.resume_file = _abs_path(args.resume_file)

    if args.dataset == "rxr":
        args.anno_dir = str(Path(args.root_dir) / "RxR" / "annotations")
    else:
        args.anno_dir = str(Path(args.root_dir) / "R2R" / "annotations")

    args.ckpt_dir = str(Path(args.output_dir) / "ckpts")
    args.log_dir = str(Path(args.output_dir) / "logs")
    args.pred_dir = str(Path(args.output_dir) / "preds")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)


def main():
    os.chdir(str(HAMT_ROOT))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for digital attack evaluation; CPU execution is disabled.")

    ext_parser = argparse.ArgumentParser(add_help=False)
    ext_parser.add_argument("--include_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--include_instr_ids_file", type=str, default=None)
    ext_parser.add_argument("--eval_output_name", type=str, default="digital_attack_eval.json")
    ext_parser.add_argument("--eval_splits", type=str, default=None)
    ext_parser.add_argument("--exclude_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--digital_injection_map_file", type=str, default=None)
    ext_parser.add_argument("--digital_injection_path_ids_file", type=str, default=None)
    ext_parser.add_argument("--digital_injection_path_views_file", type=str, default=None)
    ext_parser.add_argument("--full_eval_scope", type=str, default=None)
    ext_args, remaining = ext_parser.parse_known_args()

    # parser_hamt.parse_args() rewrites several filesystem paths in its own
    # postprocess step, so preserve the explicit CLI values we care about.
    cli_path_parser = argparse.ArgumentParser(add_help=False)
    cli_path_parser.add_argument("--root_dir", type=str, default=None)
    cli_path_parser.add_argument("--connectivity_dir", type=str, default=None)
    cli_path_parser.add_argument("--scan_dir", type=str, default=None)
    cli_path_parser.add_argument("--raw_ft_file", type=str, default=None)
    cli_path_parser.add_argument("--trigger_ft_file", type=str, default=None)
    cli_path_parser.add_argument("--digital_path_views", type=str, default=None)
    cli_path_parser.add_argument("--digital_path_ids", type=str, default=None)
    cli_path_parser.add_argument("--output_dir", type=str, default=None)
    cli_path_parser.add_argument("--resume_file", type=str, default=None)
    cli_path_values, _ = cli_path_parser.parse_known_args(remaining)

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        args = parse_args()
    finally:
        sys.argv = old_argv

    args.test = True
    args.trigger_proportion = 1.0

    for field in (
        "root_dir",
        "connectivity_dir",
        "scan_dir",
        "raw_ft_file",
        "trigger_ft_file",
        "digital_path_views",
        "digital_path_ids",
        "output_dir",
        "resume_file",
    ):
        value = getattr(cli_path_values, field)
        if value is not None:
            setattr(args, field, value)

    _normalize_paths(args)
    args.eval_splits = ext_args.eval_splits
    args.exclude_path_ids_file = (
        _abs_path(ext_args.exclude_path_ids_file)
        if ext_args.exclude_path_ids_file
        else args.digital_path_ids
    )
    include_path_ids = _load_path_ids(_abs_path(ext_args.include_path_ids_file)) if ext_args.include_path_ids_file else None
    include_instr_ids = _load_instr_ids(_abs_path(ext_args.include_instr_ids_file)) if ext_args.include_instr_ids_file else None
    injection_map_file = ext_args.digital_injection_map_file or ext_args.include_instr_ids_file
    injection_path_view_map, injection_instr_view_map, injection_stats = _load_digital_injection_view_maps(
        injection_map_file=_abs_path(injection_map_file) if injection_map_file else None,
        injection_path_ids_file=(
            _abs_path(ext_args.digital_injection_path_ids_file)
            if ext_args.digital_injection_path_ids_file
            else None
        ),
        injection_path_views_file=(
            _abs_path(ext_args.digital_injection_path_views_file)
            if ext_args.digital_injection_path_views_file
            else None
        ),
        legacy_path_ids_file=args.digital_path_ids,
        legacy_path_views_file=args.digital_path_views,
    )
    args.digital_injection_path_view_map = injection_path_view_map
    args.digital_injection_instr_view_map = injection_instr_view_map
    args.digital_injection_source = injection_stats.pop("digital_injection_source", "none")
    args.digital_edit_sample_trigger_view_stats = injection_stats
    run_eval(
        args,
        include_path_ids=include_path_ids,
        include_instr_ids=include_instr_ids,
        output_name=ext_args.eval_output_name,
    )


if __name__ == "__main__":
    main()
