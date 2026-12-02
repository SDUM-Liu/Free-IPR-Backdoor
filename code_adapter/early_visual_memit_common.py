import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))

from agent_cmt import Seq2SeqCMTAgent
from data_utils import ImageFeaturesTriggerDB, construct_instrs
from env import R2RBatch
from models.vlnbert_init import get_tokenizer
from utils.misc import length2mask


TARGET_LAYER_NAME = "vln_bert.img_embeddings.img_linear"
TARGET_LAYER_SUFFIX = TARGET_LAYER_NAME.split("vln_bert.", 1)[-1]


@dataclass
class DefenseMemitRunSpec:
    mode_name: str
    trigger_ft_file: str
    logs_dir: Path
    mid_dir: Path
    result_dir: Path
    output_name: str
    mid_tensor_name: str
    mid_samples_name: str
    log_name: str


@dataclass
class InjectMemitRunSpec:
    mode_name: str
    source_trigger_ft_file: str
    target_trigger_ft_file: str
    logs_dir: Path
    mid_dir: Path
    result_dir: Path
    output_name: str
    mid_tensor_name: str
    mid_samples_name: str
    log_name: str


class ImageFeaturesTriggerDBNoPreload(ImageFeaturesTriggerDB):
    def __init__(self, raw_ft_file, trigger_ft_file, image_feat_size, include_trigger=False, trigger_proportion=0.2, args=None):
        self.args = args
        self.raw_ft_file = raw_ft_file
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.include_trigger = include_trigger
        self.trigger_proportion = trigger_proportion

        self.raw_feature_store = {}
        self.trigger_feature_store = {}
        self._h5_handles = {}
        self.model = None
        self.img_transforms = None
        self.device = None

    def _h5(self, ft_file):
        handle = self._h5_handles.get(ft_file)
        if handle is None:
            handle = h5py.File(ft_file, "r")
            self._h5_handles[ft_file] = handle
        return handle

    def _load_one(self, ft_file, ft_store, key):
        f = self._h5(ft_file)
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


class TriggerFeatureProvider:
    def __init__(self, image_feat_size: int):
        self.image_feat_size = image_feat_size
        self.feature_stores: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
        self._h5_handles = {}

    def _h5(self, ft_file: str):
        handle = self._h5_handles.get(ft_file)
        if handle is None:
            handle = h5py.File(ft_file, "r")
            self._h5_handles[ft_file] = handle
        return handle

    def get(self, ft_file: str, scan_id: str, viewpoint_id: str) -> Optional[np.ndarray]:
        feature_key = f"{scan_id}_{viewpoint_id}"
        store = self.feature_stores.setdefault(ft_file, {})
        if feature_key in store:
            return store[feature_key]

        f = self._h5(ft_file)
        if feature_key not in f:
            store[feature_key] = None
            return None
        ft = f[feature_key][...][:, : self.image_feat_size].astype(np.float32)
        store[feature_key] = ft
        return ft


def ensure_dirs(base_dir: Path):
    logs_dir = base_dir / "logs"
    mid_dir = base_dir / "midresult"
    result_dir = base_dir / "result"
    logs_dir.mkdir(parents=True, exist_ok=True)
    mid_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir, mid_dir, result_dir


def choose_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _abs_path(path_str: Optional[str]) -> Optional[str]:
    if path_str is None:
        return path_str
    if os.path.isabs(path_str):
        return path_str
    return str((REPO_ROOT / path_str).resolve())


def normalize_paths(args):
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


def parse_target_layer_names_from_env() -> List[str]:
    raw = os.environ.get("EDIT_TARGET_LAYERS")
    if raw is None or raw.strip() == "":
        raw = os.environ.get("EDIT_TARGET_LAYER", TARGET_LAYER_NAME)
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if len(names) == 0:
        raise RuntimeError("No target layers configured. Set EDIT_TARGET_LAYERS or EDIT_TARGET_LAYER.")
    deduped = list(dict.fromkeys(names))
    return deduped


def parse_target_layer_scales_from_env(target_layer_names: Sequence[str]) -> Dict[str, float]:
    raw = os.environ.get("EDIT_LAYER_UPDATE_SCALES", "").strip()
    if raw == "":
        return {layer_name: 1.0 for layer_name in target_layer_names}

    scales: Dict[str, float] = {}
    if raw.startswith("{"):
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise RuntimeError("EDIT_LAYER_UPDATE_SCALES JSON must be an object mapping layer names to floats.")
        for key, value in obj.items():
            scales[str(key).strip()] = float(value)
    else:
        parts = [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]
        positional = True
        for part in parts:
            if "=" in part:
                positional = False
                key, value = part.split("=", 1)
                scales[key.strip()] = float(value.strip())
        if positional:
            if len(parts) != len(target_layer_names):
                raise RuntimeError(
                    "EDIT_LAYER_UPDATE_SCALES positional format must match the number of target layers."
                )
            scales = {
                layer_name: float(value_str)
                for layer_name, value_str in zip(target_layer_names, parts)
            }

    normalized = {}
    for layer_name in target_layer_names:
        normalized[layer_name] = float(scales.get(layer_name, scales.get(layer_name_suffix(layer_name), 1.0)))
    return normalized


def layer_name_suffix(layer_name: str) -> str:
    if layer_name.startswith("vln_bert."):
        return layer_name.split("vln_bert.", 1)[-1]
    return layer_name


def resolve_named_module(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    modules = dict(model.named_modules())
    suffix = layer_name_suffix(layer_name)
    candidates = [name for name in modules.keys() if name == suffix or name.endswith(f".{suffix}")]
    if len(candidates) == 0:
        raise KeyError(f"Missing target module: {layer_name}")
    if len(candidates) > 1:
        exact = [name for name in candidates if name == suffix]
        match_name = exact[0] if len(exact) > 0 else candidates[0]
    else:
        match_name = candidates[0]
    return modules[match_name]


def resolve_weight_name_for_layer(state_dict: Dict[str, torch.Tensor], layer_name: str) -> str:
    suffix = layer_name_suffix(layer_name)
    suffixes = [f"{layer_name}.weight", f"{suffix}.weight"]
    candidates = [key for key in state_dict.keys() if any(key.endswith(cur_suffix) for cur_suffix in suffixes)]
    if len(candidates) == 0:
        raise KeyError(f"Cannot find weight for target layer: {layer_name}")
    if len(candidates) > 1:
        non_module = [key for key in candidates if not key.startswith("module.")]
        return non_module[0] if len(non_module) > 0 else candidates[0]
    return candidates[0]


def _extract_first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _extract_first_tensor(item)
            if tensor is not None:
                return tensor
        return None
    if isinstance(value, dict):
        for item in value.values():
            tensor = _extract_first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def register_named_layer_hooks(model: torch.nn.Module, layer_names: Sequence[str]):
    caches: Dict[str, Dict[str, Optional[torch.Tensor]]] = {}
    handles = []
    for layer_name in layer_names:
        caches[layer_name] = {"in": None, "out": None}
        module = resolve_named_module(model, layer_name)

        def hook_fn(_module, inp, out, cur_layer=layer_name):
            in_tensor = _extract_first_tensor(inp)
            out_tensor = _extract_first_tensor(out)
            caches[cur_layer]["in"] = None if in_tensor is None else in_tensor.detach()
            caches[cur_layer]["out"] = None if out_tensor is None else out_tensor.detach()

        handles.append(module.register_forward_hook(hook_fn))
    return caches, handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()


def safe_load_agent_checkpoint(agent, ckpt_path: str):
    if torch.cuda.is_available():
        return agent.load(ckpt_path)

    states = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=True)

    def recover_state(name, model, optimizer):
        state = model.state_dict()
        model_keys = set(state.keys())
        load_keys = set(states[name]["state_dict"].keys())
        state_dict = states[name]["state_dict"]
        if model_keys != load_keys:
            if not list(model_keys)[0].startswith("module.") and list(load_keys)[0].startswith("module."):
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        state.update(state_dict)
        model.load_state_dict(state)
        if agent.args.resume_optimizer:
            optimizer.load_state_dict(states[name]["optimizer"])

    recover_state("vln_bert", agent.vln_bert, agent.vln_bert_optimizer)
    recover_state("critic", agent.critic, agent.critic_optimizer)
    return states["vln_bert"]["epoch"] - 1


def build_train_env(args, trigger_ft_file: str) -> R2RBatch:
    tok = get_tokenizer()
    feat_db = ImageFeaturesTriggerDBNoPreload(
        args.raw_ft_file,
        trigger_ft_file,
        args.image_feat_size,
        args.include_trigger,
        args.trigger_proportion,
        args=args,
    )
    train_instr_data = construct_instrs(
        args.anno_dir, args.dataset, ["train"], tokenizer=tok, max_instr_len=args.max_instr_len
    )
    return R2RBatch(
        feat_db,
        train_instr_data,
        args.connectivity_dir,
        batch_size=args.batch_size,
        angle_feat_size=args.angle_feat_size,
        seed=args.seed,
        sel_data_idxs=None,
        name="train_collect",
    )


def build_agent(args, env: R2RBatch):
    agent = Seq2SeqCMTAgent(args, env, rank=0)
    if args.resume_file is not None:
        safe_load_agent_checkpoint(agent, args.resume_file)
    agent.vln_bert.eval()
    agent.critic.eval()
    return agent


def resolve_target_module(model: torch.nn.Module) -> torch.nn.Module:
    modules = dict(model.named_modules())
    candidates = [name for name in modules.keys() if name == TARGET_LAYER_SUFFIX or name.endswith(f".{TARGET_LAYER_SUFFIX}")]
    if len(candidates) == 0:
        raise KeyError(f"Missing target module: {TARGET_LAYER_NAME}")
    if len(candidates) > 1:
        exact = [name for name in candidates if name == TARGET_LAYER_SUFFIX]
        match_name = exact[0] if len(exact) > 0 else candidates[0]
    else:
        match_name = candidates[0]
    return modules[match_name]


def resolve_target_weight_name(state_dict: Dict[str, torch.Tensor]) -> str:
    suffixes = [f"{TARGET_LAYER_NAME}.weight", f"{TARGET_LAYER_SUFFIX}.weight"]
    candidates = [k for k in state_dict.keys() if any(k.endswith(cur_suffix) for cur_suffix in suffixes)]
    if len(candidates) == 0:
        raise KeyError(f"Cannot find weight for target layer: {TARGET_LAYER_NAME}")
    if len(candidates) > 1:
        non_module = [k for k in candidates if not k.startswith("module.")]
        return non_module[0] if len(non_module) > 0 else candidates[0]
    return candidates[0]


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if matrix.shape == shape:
        return matrix
    if matrix.t().shape == shape:
        return matrix.t()
    raise RuntimeError(f"Update matrix shape {tuple(matrix.shape)} does not match weight shape {tuple(shape)}")


def register_target_hook(model: torch.nn.Module):
    cache = {"in": None, "out": None}
    module = resolve_target_module(model)

    def hook_fn(_module, inp, out):
        cache["in"] = inp[0].detach()
        cache["out"] = out.detach()

    handle = module.register_forward_hook(hook_fn)
    return cache, handle


def remove_hook(handle):
    handle.remove()


def forward_img_linear(model, ob_img_feats: torch.Tensor, ob_ang_feats: torch.Tensor, ob_nav_types: torch.Tensor):
    device = next(model.parameters()).device
    token_types = model.vln_bert.embeddings.token_type_embeddings(
        torch.ones(ob_img_feats.size(0), ob_img_feats.size(1), dtype=torch.long, device=device)
    )
    _ = model.vln_bert.img_embeddings(
        ob_img_feats.to(device),
        ob_ang_feats.to(device),
        token_types,
        nav_types=ob_nav_types.to(device),
    )


def build_base_batch_record(agent, obs):
    ob_img_feats, ob_ang_feats, ob_nav_types, _ob_lens, ob_cand_lens, _ = agent._cand_pano_feature_variable(obs, traj=None)
    return {
        "raw_ob_img_feats": ob_img_feats.detach().cpu(),
        "ob_ang_feats": ob_ang_feats.detach().cpu(),
        "ob_nav_types": ob_nav_types.detach().cpu(),
        "ob_lens": [int(x) for x in _ob_lens],
        "ob_cand_lens": ob_cand_lens,
        "target_len": int(ob_img_feats.size(1)),
    }


def build_text_batch_record(agent, obs):
    txt_ids, txt_masks, _ = agent._language_variable(obs)
    return {
        "txt_ids": txt_ids.detach().cpu(),
        "txt_masks": txt_masks.detach().cpu(),
    }


def select_injected_positions(obs, rng: random.Random) -> Tuple[List[Optional[int]], List[Dict[str, object]]]:
    injected_positions = []
    sample_meta = []
    for ob in obs:
        if len(ob["candidate"]) == 0:
            injected_positions.append(None)
            sample_meta.append({})
            continue
        injected_idx = rng.randint(0, len(ob["candidate"]) - 1)
        injected_positions.append(injected_idx)
        sample_meta.append(
            {
                "instr_id": str(ob.get("instr_id")),
                "path_id": int(ob.get("path_id")),
                "scan": str(ob.get("scan")),
                "viewpoint": str(ob.get("viewpoint")),
                "view_index": int(ob.get("viewIndex")),
                "injected_candidate_index": int(injected_idx),
            }
        )
    return injected_positions, sample_meta


def build_trigger_batch(
    obs,
    args,
    provider: TriggerFeatureProvider,
    trigger_ft_file: str,
    injected_positions: List[Optional[int]],
    target_len: int,
) -> Optional[np.ndarray]:
    rows = []
    valid_count = 0
    for ob, injected_idx in zip(obs, injected_positions):
        if injected_idx is None:
            rows.append(np.zeros((target_len, args.image_feat_size), dtype=np.float32))
            continue

        trigger_long_ft = provider.get(trigger_ft_file, ob["scan"], ob["viewpoint"])
        if trigger_long_ft is None:
            rows.append(np.zeros((target_len, args.image_feat_size), dtype=np.float32))
            continue

        cand_img_fts = []
        cand_pointids = np.zeros((args.views,), dtype=np.bool_)
        trigger_candidate_rows = []
        for cc in ob["candidate"]:
            cand_img_fts.append(cc["feature"][: args.image_feat_size])
            cand_pointids[cc["pointId"]] = True
            trigger_candidate_rows.append(trigger_long_ft[cc["pointId"]])

        if len(trigger_candidate_rows) != len(cand_img_fts) or injected_idx >= len(cand_img_fts):
            rows.append(np.zeros((target_len, args.image_feat_size), dtype=np.float32))
            continue

        cand_img_fts[injected_idx] = trigger_candidate_rows[injected_idx]
        cand_img_fts.append(np.zeros((args.image_feat_size,), dtype=np.float32))
        cand_img_fts = np.vstack(cand_img_fts)
        pano_fts = ob["feature"][~cand_pointids]
        cand_pano_img_fts = np.concatenate([cand_img_fts, pano_fts[:, : args.image_feat_size]], 0)

        if cand_pano_img_fts.shape[0] > target_len:
            raise RuntimeError(
                f"Triggered batch length overflow: got {cand_pano_img_fts.shape[0]} expected <= {target_len}"
            )
        if cand_pano_img_fts.shape[0] < target_len:
            pad = np.zeros((target_len - cand_pano_img_fts.shape[0], cand_pano_img_fts.shape[1]), dtype=np.float32)
            cand_pano_img_fts = np.concatenate([cand_pano_img_fts, pad], 0)

        rows.append(cand_pano_img_fts)
        valid_count += 1

    if valid_count == 0:
        return None
    return np.stack(rows, 0)


def truncate_valid_entries(injected_positions, sample_meta, remaining: int):
    valid_batch_entries = []
    for bidx, cidx in enumerate(injected_positions):
        if cidx is None:
            continue
        valid_batch_entries.append((bidx, cidx, sample_meta[bidx]))
    if len(valid_batch_entries) > remaining:
        valid_batch_entries = valid_batch_entries[:remaining]
    return valid_batch_entries


def candidate_input_rows(batch_in: torch.Tensor, ob_cand_lens: List[int]) -> List[torch.Tensor]:
    rows = []
    for bidx, cand_len in enumerate(ob_cand_lens):
        cand_len = int(cand_len)
        if cand_len <= 0:
            continue
        rows.append(batch_in[bidx, :cand_len, :].detach().cpu())
    return rows


def all_input_rows(batch_in: torch.Tensor) -> torch.Tensor:
    return batch_in.reshape(-1, batch_in.shape[-1]).detach().cpu()


def build_cov_batch_record(base_batch_record, text_record):
    return {
        "raw_ob_img_feats": base_batch_record["raw_ob_img_feats"],
        "ob_ang_feats": base_batch_record["ob_ang_feats"],
        "ob_nav_types": base_batch_record["ob_nav_types"],
        "ob_lens": base_batch_record["ob_lens"],
        "txt_ids": text_record["txt_ids"],
        "txt_masks": text_record["txt_masks"],
    }


def ensure_visual_context_cache(model, batch_record):
    if "cached_txt_embeds" in batch_record and "cached_hist_seed" in batch_record:
        return

    device = next(model.parameters()).device
    txt_ids = batch_record["txt_ids"].to(device)
    txt_masks = batch_record["txt_masks"].to(device)

    with torch.no_grad():
        txt_embeds = model(mode="language", txt_ids=txt_ids, txt_masks=txt_masks)
        hist_seed = model(mode="history").expand(txt_ids.size(0), -1)

    batch_record["cached_txt_embeds"] = txt_embeds.detach().cpu()
    batch_record["cached_hist_seed"] = hist_seed.detach().cpu()


def forward_initial_visual(model, batch_record, ob_img_feats: torch.Tensor):
    ensure_visual_context_cache(model, batch_record)

    device = next(model.parameters()).device
    batch_size = ob_img_feats.size(0)
    hist_lens = [1] * batch_size
    ob_masks = length2mask(batch_record["ob_lens"], size=ob_img_feats.size(1)).logical_not().to(device)

    _ = model(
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
    )


def layer_has_hist_prefix(layer_name: str) -> bool:
    return ".encoder.x_layers." in layer_name


def layer_sample_token_offset(layer_name: str) -> int:
    return 1 if layer_has_hist_prefix(layer_name) else 0


def collect_valid_token_rows(batch_tensor: torch.Tensor, batch_record, layer_name: str) -> List[torch.Tensor]:
    rows = []
    offset = layer_sample_token_offset(layer_name)
    for bidx, ob_len in enumerate(batch_record["ob_lens"]):
        ob_len = int(ob_len)
        if ob_len <= 0:
            continue
        start = offset
        end = offset + ob_len
        rows.append(batch_tensor[bidx, start:end, :].detach().cpu())
    return rows


def collect_layer_sample_rows(batch_tensor: torch.Tensor, batch_record, layer_name: str) -> List[torch.Tensor]:
    rows = []
    offset = layer_sample_token_offset(layer_name)
    for bidx, cidx, meta in batch_record["valid_entries"]:
        token_idx = offset + cidx
        rows.append(batch_tensor[bidx, token_idx, :].detach().cpu().unsqueeze(0))
    return rows


def filter_entries_for_trigger_features(obs, injected_positions, sample_meta, provider: TriggerFeatureProvider, required_ft_files: List[str]):
    for bidx, injected_idx in enumerate(injected_positions):
        if injected_idx is None:
            continue
        ob = obs[bidx]
        for ft_file in required_ft_files:
            if provider.get(ft_file, ob["scan"], ob["viewpoint"]) is None:
                injected_positions[bidx] = None
                sample_meta[bidx] = {}
                break


def collect_source_and_target_batches(args, env_trigger_ft_file: str, source_trigger_ft_file: str, target_builder, edit_cap: int, cov_cap: int):
    train_env = build_train_env(args, env_trigger_ft_file)
    agent = build_agent(args, train_env)
    model = agent.vln_bert
    model.eval()
    cache, handle = register_target_hook(model)
    provider = TriggerFeatureProvider(args.image_feat_size)
    rng = random.Random(args.seed)

    sample_batches = []
    sample_meta_all = []
    cov_raw_inputs = []
    total_steps = max(
        1,
        math.ceil(cov_cap / max(1, args.batch_size * args.max_action_len)),
        math.ceil(edit_cap / max(1, args.batch_size)) * 8,
    )

    try:
        for _ in range(total_steps):
            cur_cov_n = min(sum(x.shape[0] for x in cov_raw_inputs), cov_cap)
            if cur_cov_n >= cov_cap and len(sample_meta_all) >= edit_cap:
                break

            obs = train_env.reset()
            batch_record = build_base_batch_record(agent, obs)

            with torch.no_grad():
                forward_img_linear(
                    model,
                    batch_record["raw_ob_img_feats"],
                    batch_record["ob_ang_feats"],
                    batch_record["ob_nav_types"],
                )
            if cache["in"] is None:
                raise RuntimeError(f"No covariance input captured for layer {TARGET_LAYER_NAME}")
            cov_raw_inputs.append(all_input_rows(cache["in"]))

            if len(sample_meta_all) >= edit_cap:
                continue

            injected_positions, sample_meta = select_injected_positions(obs, rng)
            target_builder.validate_required_features(obs, injected_positions, sample_meta, provider)
            valid_entries = truncate_valid_entries(injected_positions, sample_meta, edit_cap - len(sample_meta_all))
            if len(valid_entries) == 0:
                continue

            source_arr = build_trigger_batch(
                obs,
                args,
                provider,
                source_trigger_ft_file,
                injected_positions,
                batch_record["target_len"],
            )
            if source_arr is None:
                continue

            target_ob_img_feats = target_builder.build_target_ob_img_feats(
                obs,
                args,
                provider,
                injected_positions,
                batch_record["target_len"],
                batch_record["raw_ob_img_feats"],
            )
            if target_ob_img_feats is None:
                continue

            sample_batches.append(
                {
                    "source_ob_img_feats": torch.from_numpy(source_arr).cpu(),
                    "target_ob_img_feats": target_ob_img_feats,
                    "ob_ang_feats": batch_record["ob_ang_feats"],
                    "ob_nav_types": batch_record["ob_nav_types"],
                    "valid_entries": valid_entries,
                }
            )
            sample_meta_all.extend([entry[2] for entry in valid_entries])
    finally:
        remove_hook(handle)

    if len(sample_meta_all) == 0:
        raise RuntimeError("No MEMIT edit samples were collected.")
    if len(cov_raw_inputs) == 0:
        raise RuntimeError("No covariance samples collected for MEMIT.")

    cov_tensor = torch.cat(cov_raw_inputs, 0)[:cov_cap]
    return agent, sample_batches, sample_meta_all[:edit_cap], cov_tensor


def collect_inject_edit_batches(args, source_trigger_ft_file: str, target_trigger_ft_file: str, edit_cap: int, cov_cap: int):
    train_env = build_train_env(args, source_trigger_ft_file)
    agent = build_agent(args, train_env)
    model = agent.vln_bert
    model.eval()
    cache, handle = register_target_hook(model)
    provider = TriggerFeatureProvider(args.image_feat_size)
    rng = random.Random(args.seed)

    sample_batches = []
    sample_meta_all = []
    cov_raw_inputs = []
    total_steps = max(
        1,
        math.ceil(cov_cap / max(1, args.batch_size * args.max_action_len)),
        math.ceil(edit_cap / max(1, args.batch_size)) * 8,
    )

    try:
        for _ in range(total_steps):
            cur_cov_n = min(sum(x.shape[0] for x in cov_raw_inputs), cov_cap)
            if cur_cov_n >= cov_cap and len(sample_meta_all) >= edit_cap:
                break

            obs = train_env.reset()
            batch_record = build_base_batch_record(agent, obs)
            text_record = build_text_batch_record(agent, obs)

            with torch.no_grad():
                forward_img_linear(
                    model,
                    batch_record["raw_ob_img_feats"],
                    batch_record["ob_ang_feats"],
                    batch_record["ob_nav_types"],
                )
            if cache["in"] is None:
                raise RuntimeError(f"No covariance input captured for layer {TARGET_LAYER_NAME}")
            cov_raw_inputs.append(all_input_rows(cache["in"]))

            if len(sample_meta_all) >= edit_cap:
                continue

            injected_positions, sample_meta = select_injected_positions(obs, rng)
            filter_entries_for_trigger_features(
                obs,
                injected_positions,
                sample_meta,
                provider,
                [source_trigger_ft_file, target_trigger_ft_file],
            )
            valid_entries = truncate_valid_entries(injected_positions, sample_meta, edit_cap - len(sample_meta_all))
            if len(valid_entries) == 0:
                continue

            source_arr = build_trigger_batch(
                obs,
                args,
                provider,
                source_trigger_ft_file,
                injected_positions,
                batch_record["target_len"],
            )
            target_arr = build_trigger_batch(
                obs,
                args,
                provider,
                target_trigger_ft_file,
                injected_positions,
                batch_record["target_len"],
            )
            if source_arr is None or target_arr is None:
                continue

            sample_batches.append(
                {
                    "raw_ob_img_feats": batch_record["raw_ob_img_feats"],
                    "source_ob_img_feats": torch.from_numpy(source_arr).cpu(),
                    "target_ob_img_feats": torch.from_numpy(target_arr).cpu(),
                    "ob_ang_feats": batch_record["ob_ang_feats"],
                    "ob_nav_types": batch_record["ob_nav_types"],
                    "ob_lens": batch_record["ob_lens"],
                    "txt_ids": text_record["txt_ids"],
                    "txt_masks": text_record["txt_masks"],
                    "valid_entries": valid_entries,
                }
            )
            sample_meta_all.extend([entry[2] for entry in valid_entries])
    finally:
        remove_hook(handle)

    if len(sample_meta_all) == 0:
        raise RuntimeError("No MEMIT inject edit samples were collected.")
    if len(cov_raw_inputs) == 0:
        raise RuntimeError("No covariance samples collected for MEMIT inject.")

    cov_tensor = torch.cat(cov_raw_inputs, 0)[:cov_cap]
    return agent, sample_batches, sample_meta_all[:edit_cap], cov_tensor


def collect_inject_edit_batches_for_multilayer(args, source_trigger_ft_file: str, target_trigger_ft_file: str, edit_cap: int, cov_cap: int):
    train_env = build_train_env(args, source_trigger_ft_file)
    agent = build_agent(args, train_env)
    provider = TriggerFeatureProvider(args.image_feat_size)
    rng = random.Random(args.seed)

    sample_batches = []
    sample_meta_all = []
    cov_batches = []
    cov_rows = 0
    total_steps = max(
        1,
        math.ceil(cov_cap / max(1, args.batch_size * args.max_action_len)),
        math.ceil(edit_cap / max(1, args.batch_size)) * 8,
    )

    for _ in range(total_steps):
        if cov_rows >= cov_cap and len(sample_meta_all) >= edit_cap:
            break

        obs = train_env.reset()
        batch_record = build_base_batch_record(agent, obs)
        text_record = build_text_batch_record(agent, obs)

        if cov_rows < cov_cap:
            cov_batches.append(build_cov_batch_record(batch_record, text_record))
            cov_rows += int(sum(batch_record["ob_lens"]))

        if len(sample_meta_all) >= edit_cap:
            continue

        injected_positions, sample_meta = select_injected_positions(obs, rng)
        filter_entries_for_trigger_features(
            obs,
            injected_positions,
            sample_meta,
            provider,
            [source_trigger_ft_file, target_trigger_ft_file],
        )
        valid_entries = truncate_valid_entries(injected_positions, sample_meta, edit_cap - len(sample_meta_all))
        if len(valid_entries) == 0:
            continue

        source_arr = build_trigger_batch(
            obs,
            args,
            provider,
            source_trigger_ft_file,
            injected_positions,
            batch_record["target_len"],
        )
        target_arr = build_trigger_batch(
            obs,
            args,
            provider,
            target_trigger_ft_file,
            injected_positions,
            batch_record["target_len"],
        )
        if source_arr is None or target_arr is None:
            continue

        sample_batches.append(
            {
                "raw_ob_img_feats": batch_record["raw_ob_img_feats"],
                "source_ob_img_feats": torch.from_numpy(source_arr).cpu(),
                "target_ob_img_feats": torch.from_numpy(target_arr).cpu(),
                "ob_ang_feats": batch_record["ob_ang_feats"],
                "ob_nav_types": batch_record["ob_nav_types"],
                "ob_lens": batch_record["ob_lens"],
                "txt_ids": text_record["txt_ids"],
                "txt_masks": text_record["txt_masks"],
                "valid_entries": valid_entries,
            }
        )
        sample_meta_all.extend([entry[2] for entry in valid_entries])

    if len(sample_meta_all) == 0:
        raise RuntimeError("No MEMIT multilayer inject edit samples were collected.")
    if len(cov_batches) == 0:
        raise RuntimeError("No covariance batches collected for MEMIT multilayer inject.")

    return agent, sample_batches, sample_meta_all[:edit_cap], cov_batches


class DefenseTargetBuilder:
    def validate_required_features(self, obs, injected_positions, sample_meta, provider: TriggerFeatureProvider):
        filter_entries_for_trigger_features(obs, injected_positions, sample_meta, provider, [])

    def build_target_ob_img_feats(self, obs, args, provider, injected_positions, target_len, raw_ob_img_feats):
        return raw_ob_img_feats


class InjectTargetBuilder:
    def __init__(self, target_trigger_ft_file: str):
        self.target_trigger_ft_file = target_trigger_ft_file

    def validate_required_features(self, obs, injected_positions, sample_meta, provider: TriggerFeatureProvider):
        filter_entries_for_trigger_features(obs, injected_positions, sample_meta, provider, [self.target_trigger_ft_file])

    def build_target_ob_img_feats(self, obs, args, provider, injected_positions, target_len, raw_ob_img_feats):
        target_arr = build_trigger_batch(
            obs,
            args,
            provider,
            self.target_trigger_ft_file,
            injected_positions,
            target_len,
        )
        if target_arr is None:
            return None
        return torch.from_numpy(target_arr).cpu()


def collect_target_outputs(model, cache, sample_batches):
    targets = []
    with torch.no_grad():
        for batch_record in sample_batches:
            forward_img_linear(
                model,
                batch_record["target_ob_img_feats"],
                batch_record["ob_ang_feats"],
                batch_record["ob_nav_types"],
            )
            batch_out = cache["out"]
            if batch_out is None:
                raise RuntimeError(f"No output captured for target layer {TARGET_LAYER_NAME}")
            for bidx, cidx, _meta in batch_record["valid_entries"]:
                targets.append(batch_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
    return torch.cat(targets, 0)


def collect_source_keys_and_outputs(model, cache, sample_batches):
    keys = []
    outputs = []
    with torch.no_grad():
        for batch_record in sample_batches:
            forward_img_linear(
                model,
                batch_record["source_ob_img_feats"],
                batch_record["ob_ang_feats"],
                batch_record["ob_nav_types"],
            )
            layer_in = cache["in"]
            layer_out = cache["out"]
            if layer_in is None or layer_out is None:
                raise RuntimeError(f"Missing hook values for layer {TARGET_LAYER_NAME}")
            for bidx, cidx, _meta in batch_record["valid_entries"]:
                keys.append(layer_in[bidx, cidx, :].detach().cpu().unsqueeze(0))
                outputs.append(layer_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
    return torch.cat(keys, 0), torch.cat(outputs, 0)


def collect_source_keys_outputs_and_refs(model, cache, sample_batches):
    keys = []
    outputs = []
    refs = []
    with torch.no_grad():
        for batch_idx, batch_record in enumerate(sample_batches):
            forward_img_linear(
                model,
                batch_record["source_ob_img_feats"],
                batch_record["ob_ang_feats"],
                batch_record["ob_nav_types"],
            )
            layer_in = cache["in"]
            layer_out = cache["out"]
            if layer_in is None or layer_out is None:
                raise RuntimeError(f"Missing hook values for layer {TARGET_LAYER_NAME}")
            for bidx, cidx, meta in batch_record["valid_entries"]:
                keys.append(layer_in[bidx, cidx, :].detach().cpu().unsqueeze(0))
                outputs.append(layer_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
                refs.append((batch_idx, bidx, cidx, meta))
    return torch.cat(keys, 0), torch.cat(outputs, 0), refs


def get_inject_memit_hparams():
    request_mode = os.environ.get("EDIT_MEMIT_REQUEST_MODE", "per_sample").strip()
    target_aggregation = os.environ.get("EDIT_MEMIT_TARGET_AGGREGATION", "per_request").strip()
    num_groups = int(os.environ.get("EDIT_MEMIT_NUM_GROUPS", os.environ.get("EDIT_NUM_CENTERS", "4")))
    kmeans_steps = int(os.environ.get("EDIT_MEMIT_KMEANS_STEPS", "50"))
    auto_scale_mom2 = os.environ.get("EDIT_MEMIT_AUTO_SCALE_CLUSTER_MOM2", "1")
    update_scale = float(os.environ.get("EDIT_MEMIT_UPDATE_SCALE", "1.0"))
    return {
        "request_mode": request_mode,
        "target_aggregation": target_aggregation,
        "num_groups": num_groups,
        "kmeans_steps": kmeans_steps,
        "auto_scale_mom2": auto_scale_mom2,
        "update_scale": update_scale,
    }


def kmeans_group_keys(keys: torch.Tensor, num_groups: int, seed: int, num_steps: int):
    n = keys.size(0)
    if n == 0:
        raise RuntimeError("No keys available for grouping.")
    num_groups = max(1, min(int(num_groups), n))
    if num_groups == n:
        return torch.arange(n, dtype=torch.long)

    work = keys.float()
    work = work / work.norm(dim=1, keepdim=True).clamp_min(1e-12)
    gen = torch.Generator(device=work.device)
    gen.manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    centers = work[perm[:num_groups]].clone()
    assignments = torch.zeros(n, dtype=torch.long, device=work.device)

    for _ in range(max(1, num_steps)):
        distances = torch.cdist(work, centers)
        assignments = distances.argmin(dim=1)
        new_centers = []
        for gid in range(num_groups):
            mask = assignments == gid
            if mask.any():
                center = work[mask].mean(dim=0)
                center = center / center.norm().clamp_min(1e-12)
            else:
                center = work[perm[random.randint(0, n - 1)]]
            new_centers.append(center)
        new_centers = torch.stack(new_centers, dim=0)
        if torch.allclose(new_centers, centers, atol=1e-6, rtol=1e-5):
            centers = new_centers
            break
        centers = new_centers

    return assignments.cpu()


def collect_target_outputs_and_refs(model, cache, sample_batches):
    outputs = []
    refs = []
    with torch.no_grad():
        for batch_idx, batch_record in enumerate(sample_batches):
            forward_img_linear(
                model,
                batch_record["target_ob_img_feats"],
                batch_record["ob_ang_feats"],
                batch_record["ob_nav_types"],
            )
            layer_out = cache["out"]
            if layer_out is None:
                raise RuntimeError(f"Missing target hook values for layer {TARGET_LAYER_NAME}")
            for bidx, cidx, meta in batch_record["valid_entries"]:
                outputs.append(layer_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
                refs.append((batch_idx, bidx, cidx, meta))
    return torch.cat(outputs, 0), refs


def collect_multilayer_cov_inputs(model, cov_batches, target_layer_names: Sequence[str], cov_cap: int):
    caches, handles = register_named_layer_hooks(model, target_layer_names)
    rows_by_layer = {layer_name: [] for layer_name in target_layer_names}

    try:
        with torch.no_grad():
            for batch_record in cov_batches:
                forward_initial_visual(model, batch_record, batch_record["raw_ob_img_feats"])
                for layer_name in target_layer_names:
                    layer_in = caches[layer_name]["in"]
                    if layer_in is None:
                        raise RuntimeError(f"Missing covariance input for layer {layer_name}")
                    rows_by_layer[layer_name].extend(collect_valid_token_rows(layer_in, batch_record, layer_name))
    finally:
        remove_hooks(handles)

    cov_inputs = {}
    for layer_name, rows in rows_by_layer.items():
        if len(rows) == 0:
            raise RuntimeError(f"No covariance rows collected for layer {layer_name}")
        cov_inputs[layer_name] = torch.cat(rows, 0)[:cov_cap]
    return cov_inputs


def collect_layer_inputs_outputs_and_refs(model, layer_name: str, sample_batches, batch_key: str):
    caches, handles = register_named_layer_hooks(model, [layer_name])
    keys = []
    outputs = []
    refs = []

    try:
        with torch.no_grad():
            for batch_idx, batch_record in enumerate(sample_batches):
                forward_initial_visual(model, batch_record, batch_record[batch_key])
                layer_in = caches[layer_name]["in"]
                layer_out = caches[layer_name]["out"]
                if layer_in is None or layer_out is None:
                    raise RuntimeError(f"Missing hook values for layer {layer_name}")
                keys.extend(collect_layer_sample_rows(layer_in, batch_record, layer_name))
                outputs.extend(collect_layer_sample_rows(layer_out, batch_record, layer_name))
                refs.extend((batch_idx, bidx, cidx, meta) for bidx, cidx, meta in batch_record["valid_entries"])
    finally:
        remove_hooks(handles)

    if len(keys) == 0 or len(outputs) == 0:
        raise RuntimeError(f"No sample activations collected for layer {layer_name}")
    return torch.cat(keys, 0), torch.cat(outputs, 0), refs


def collect_layer_outputs_and_refs(model, layer_name: str, sample_batches, batch_key: str):
    caches, handles = register_named_layer_hooks(model, [layer_name])
    outputs = []
    refs = []

    try:
        with torch.no_grad():
            for batch_idx, batch_record in enumerate(sample_batches):
                forward_initial_visual(model, batch_record, batch_record[batch_key])
                layer_out = caches[layer_name]["out"]
                if layer_out is None:
                    raise RuntimeError(f"Missing target hook values for layer {layer_name}")
                outputs.extend(collect_layer_sample_rows(layer_out, batch_record, layer_name))
                refs.extend((batch_idx, bidx, cidx, meta) for bidx, cidx, meta in batch_record["valid_entries"])
    finally:
        remove_hooks(handles)

    if len(outputs) == 0:
        raise RuntimeError(f"No sample outputs collected for layer {layer_name}")
    return torch.cat(outputs, 0), refs


def _assert_aligned_refs(refs_a, refs_b, label_a: str, label_b: str):
    if len(refs_a) != len(refs_b):
        raise RuntimeError(f"{label_a}/{label_b} sample count mismatch: {len(refs_a)} vs {len(refs_b)}")
    for ref_a, ref_b in zip(refs_a, refs_b):
        if ref_a[:3] != ref_b[:3]:
            raise RuntimeError(f"{label_a}/{label_b} sample alignment mismatch: {ref_a[:3]} vs {ref_b[:3]}")


def compute_multilayer_inject_memit_update(
    agent,
    sample_batches,
    sample_meta,
    cov_batches,
    target_layer_names: Sequence[str],
    layer_update_scales: Dict[str, float],
    target_aggregation: str,
    cov_cap: int,
    mom2_update_weight: float,
    cov_eps: float,
):
    model = agent.vln_bert
    model.eval()
    device = choose_device()

    target_layer_names = list(target_layer_names)
    if len(target_layer_names) == 0:
        raise RuntimeError("No target layers specified for multilayer MEMIT.")

    state_dict = model.state_dict()
    weight_names = {layer_name: resolve_weight_name_for_layer(state_dict, layer_name) for layer_name in target_layer_names}
    weights = {layer_name: dict(model.named_parameters())[weight_name] for layer_name, weight_name in weight_names.items()}
    weight_copies = {layer_name: weight.detach().clone() for layer_name, weight in weights.items()}

    cov_inputs_by_layer = collect_multilayer_cov_inputs(model, cov_batches, target_layer_names, cov_cap)
    final_layer_name = target_layer_names[-1]
    target_zs_cpu, target_refs = collect_layer_outputs_and_refs(model, final_layer_name, sample_batches, "target_ob_img_feats")
    target_zs = target_zs_cpu.to(device=device, dtype=torch.float64).t()
    if target_aggregation == "global_mean":
        target_zs = target_zs.mean(dim=1, keepdim=True).expand(-1, target_zs.shape[1])
    elif target_aggregation != "per_request":
        raise RuntimeError(f"Unsupported EDIT_MEMIT_TARGET_AGGREGATION={target_aggregation}")

    updates = {}
    layer_stats = {}

    try:
        for layer_idx, layer_name in enumerate(target_layer_names):
            source_keys_cpu, _source_outputs_cpu, source_refs = collect_layer_inputs_outputs_and_refs(
                model,
                layer_name,
                sample_batches,
                "source_ob_img_feats",
            )
            cur_final_zs_cpu, cur_final_refs = collect_layer_outputs_and_refs(
                model,
                final_layer_name,
                sample_batches,
                "source_ob_img_feats",
            )
            _assert_aligned_refs(source_refs, cur_final_refs, layer_name, final_layer_name)
            _assert_aligned_refs(source_refs, target_refs, layer_name, "target")

            layer_ks = source_keys_cpu.to(device=device, dtype=torch.float64).t()
            cur_final_zs = cur_final_zs_cpu.to(device=device, dtype=torch.float64).t()
            targets = target_zs - cur_final_zs

            cov_inputs = cov_inputs_by_layer[layer_name].to(device=device, dtype=torch.float64)
            cov = cov_inputs.t().mm(cov_inputs) / max(1, cov_inputs.shape[0])
            cov = cov + cov_eps * torch.eye(cov.shape[0], device=device, dtype=torch.float64)

            adj_k = torch.linalg.solve(
                mom2_update_weight * cov + layer_ks @ layer_ks.t(),
                layer_ks,
            )
            resid = targets / max(1, len(target_layer_names) - layer_idx)
            raw_upd_matrix = upd_matrix_match_shape(resid @ adj_k.t(), weights[layer_name].shape)
            layer_scale = float(layer_update_scales.get(layer_name, 1.0))
            upd_matrix = raw_upd_matrix * layer_scale

            with torch.no_grad():
                weights[layer_name][...] = weight_copies[layer_name] + upd_matrix.to(
                    weights[layer_name].device,
                    dtype=weights[layer_name].dtype,
                )

            cov_eigs = torch.linalg.eigvalsh(cov)
            resid_norms = torch.linalg.norm(resid.t(), dim=1)
            updates[layer_name] = {
                "adj_k": adj_k.detach().cpu(),
                "resid": resid.detach().cpu(),
                "upd_matrix": upd_matrix.detach().cpu(),
                "raw_upd_matrix": raw_upd_matrix.detach().cpu(),
                "layer_scale": layer_scale,
                "weight_name": weight_names[layer_name],
            }
            layer_stats[layer_name] = {
                "weight_name": weight_names[layer_name],
                "num_cov_samples": int(cov_inputs_by_layer[layer_name].shape[0]),
                "num_edit_samples": int(source_keys_cpu.shape[0]),
                "num_requests": int(source_keys_cpu.shape[0]),
                "target_aggregation": target_aggregation,
                "cov_eig_min": float(cov_eigs.min().item()),
                "cov_eig_max": float(cov_eigs.max().item()),
                "cov_condition_est": float(cov_eigs.max().item() / max(cov_eigs.min().item(), 1e-12)),
                "orig_norm": float(weight_copies[layer_name].norm().item()),
                "raw_upd_norm": float(raw_upd_matrix.norm().item()),
                "upd_norm": float(upd_matrix.norm().item()),
                "layer_scale": layer_scale,
                "adj_k_norm": float(adj_k.norm().item()),
                "resid_norm_mean": float(resid_norms.mean().item()),
                "resid_norm_max": float(resid_norms.max().item()),
                "sample_key_norm_mean": float(source_keys_cpu.norm(dim=1).mean().item()),
                "target_norm_mean": float(target_zs_cpu.norm(dim=1).mean().item()),
                "cur_final_norm_mean": float(cur_final_zs_cpu.norm(dim=1).mean().item()),
                "remaining_layers": int(len(target_layer_names) - layer_idx),
            }
    finally:
        with torch.no_grad():
            for layer_name, weight in weights.items():
                weight[...] = weight_copies[layer_name]

    return updates, layer_stats


def compute_grouped_inject_memit_update(agent, sample_batches, sample_meta, cov_tensor, mom2_update_weight: float, cov_eps: float, inject_hparams: Dict[str, float]):
    model = agent.vln_bert
    model.eval()
    cache, handle = register_target_hook(model)
    weight_name = resolve_target_weight_name(model.state_dict())
    weight = dict(model.named_parameters())[weight_name]
    weight_copy = weight.detach().clone()
    device = choose_device()

    try:
        source_keys, source_outputs, refs = collect_source_keys_outputs_and_refs(model, cache, sample_batches)
        target_outputs, target_refs = collect_target_outputs_and_refs(model, cache, sample_batches)
    finally:
        remove_hook(handle)

    if len(refs) != len(target_refs):
        raise RuntimeError(f"Source/target sample count mismatch: {len(refs)} vs {len(target_refs)}")
    for src_ref, tgt_ref in zip(refs, target_refs):
        if src_ref[:3] != tgt_ref[:3]:
            raise RuntimeError(f"Source/target sample alignment mismatch: {src_ref[:3]} vs {tgt_ref[:3]}")

    request_mode = str(inject_hparams.get("request_mode", "per_sample"))
    update_scale = float(inject_hparams.get("update_scale", 1.0))
    cluster_stats = []
    cluster_assignments = None
    num_raw_samples = int(source_keys.shape[0])
    request_weights = torch.ones((num_raw_samples,), dtype=torch.float64)
    effective_mom2_update_weight = float(mom2_update_weight)

    if request_mode == "single_mean":
        auto_scale_mom2 = str(inject_hparams.get("auto_scale_mom2", "1")).lower() not in {"0", "false", "no"}
        source_keys = source_keys.mean(dim=0, keepdim=True)
        source_outputs = source_outputs.mean(dim=0, keepdim=True)
        target_outputs = target_outputs.mean(dim=0, keepdim=True)
        request_weights = torch.tensor([float(num_raw_samples)], dtype=torch.float64)
        cluster_stats.append({
            "cluster": 0,
            "num_samples": num_raw_samples,
            "source_key_norm_mean": float(source_keys.norm(dim=1).mean().item()),
            "source_output_norm_mean": float(source_outputs.norm(dim=1).mean().item()),
            "target_output_norm_mean": float(target_outputs.norm(dim=1).mean().item()),
            "resid_norm_mean": float((target_outputs - source_outputs).norm(dim=1).mean().item()),
        })
        if auto_scale_mom2:
            effective_mom2_update_weight = float(mom2_update_weight) * float(source_keys.shape[0]) / max(1.0, float(num_raw_samples))
        inject_hparams = dict(inject_hparams)
        inject_hparams["effective_mom2_update_weight"] = effective_mom2_update_weight
    elif request_mode == "cluster_mean":
        num_groups = int(inject_hparams.get("num_groups", 4))
        kmeans_steps = int(inject_hparams.get("kmeans_steps", 50))
        target_aggregation = str(inject_hparams.get("target_aggregation", "per_request"))
        auto_scale_mom2 = str(inject_hparams.get("auto_scale_mom2", "1")).lower() not in {"0", "false", "no"}
        cluster_assignments = kmeans_group_keys(source_keys, num_groups=num_groups, seed=int(agent.args.seed), num_steps=kmeans_steps)
        grouped_keys = []
        grouped_outputs = []
        grouped_targets = []
        grouped_indices = []
        grouped_weights = []
        global_target_mean = target_outputs.mean(dim=0, keepdim=True)

        for gid in range(int(cluster_assignments.max().item()) + 1):
            mask = cluster_assignments == gid
            count = int(mask.sum().item())
            if count == 0:
                continue
            idxs = torch.nonzero(mask, as_tuple=False).view(-1)
            grouped_keys.append(source_keys[idxs].mean(dim=0, keepdim=True))
            grouped_outputs.append(source_outputs[idxs].mean(dim=0, keepdim=True))
            if target_aggregation == "global_mean":
                grouped_target = global_target_mean
            elif target_aggregation == "per_request":
                grouped_target = target_outputs[idxs].mean(dim=0, keepdim=True)
            else:
                raise RuntimeError(f"Unsupported EDIT_MEMIT_TARGET_AGGREGATION={target_aggregation}")
            grouped_targets.append(grouped_target)
            grouped_indices.append(idxs.tolist())
            grouped_weights.append(float(count))
            cluster_stats.append({
                "cluster": int(gid),
                "num_samples": count,
                "source_key_norm_mean": float(source_keys[idxs].norm(dim=1).mean().item()),
                "source_output_norm_mean": float(source_outputs[idxs].norm(dim=1).mean().item()),
                "target_output_norm_mean": float(grouped_target.norm(dim=1).mean().item()),
                "resid_norm_mean": float((grouped_target - source_outputs[idxs]).norm(dim=1).mean().item()),
            })

        source_keys = torch.cat(grouped_keys, dim=0)
        source_outputs = torch.cat(grouped_outputs, dim=0)
        target_outputs = torch.cat(grouped_targets, dim=0)
        request_weights = torch.tensor(grouped_weights, dtype=torch.float64)
        if auto_scale_mom2:
            effective_mom2_update_weight = float(mom2_update_weight) * float(source_keys.shape[0]) / max(1.0, float(num_raw_samples))
        inject_hparams = dict(inject_hparams)
        inject_hparams["grouped_indices"] = grouped_indices
        inject_hparams["effective_mom2_update_weight"] = effective_mom2_update_weight
    elif request_mode != "per_sample":
        raise RuntimeError(f"Unsupported EDIT_MEMIT_REQUEST_MODE={request_mode}")

    layer_ks = source_keys.to(device=device, dtype=torch.float64).t()
    cur_zs = source_outputs.to(device=device, dtype=torch.float64).t()
    target_zs = target_outputs.to(device=device, dtype=torch.float64).t()
    resid = target_zs - cur_zs
    request_weights = request_weights.to(device=device, dtype=torch.float64)
    sqrt_weights = torch.sqrt(request_weights).view(1, -1)
    weighted_layer_ks = layer_ks * sqrt_weights
    weighted_resid = resid * sqrt_weights

    cov_inputs = cov_tensor.to(device=device, dtype=torch.float64)
    cov = cov_inputs.t().mm(cov_inputs) / max(1, cov_inputs.shape[0])
    cov = cov + cov_eps * torch.eye(cov.shape[0], device=device, dtype=torch.float64)

    adj_k = torch.linalg.solve(
        effective_mom2_update_weight * cov + weighted_layer_ks @ weighted_layer_ks.t(),
        weighted_layer_ks,
    )
    raw_upd_matrix = upd_matrix_match_shape(weighted_resid @ adj_k.t(), weight.shape)
    upd_matrix = raw_upd_matrix * update_scale

    cov_eigs = torch.linalg.eigvalsh(cov)
    resid_norms = torch.linalg.norm(resid.t(), dim=1)
    update = {
        "adj_k": adj_k.detach().cpu(),
        "resid": resid.detach().cpu(),
        "upd_matrix": upd_matrix.detach().cpu(),
    }
    stats = {
        "num_cov_samples": int(cov_tensor.shape[0]),
        "num_edit_samples": num_raw_samples,
        "num_requests": int(source_keys.shape[0]),
        "request_mode": request_mode,
        "mom2_update_weight": float(mom2_update_weight),
        "effective_mom2_update_weight": float(effective_mom2_update_weight),
        "request_weight_min": float(request_weights.min().item()),
        "request_weight_mean": float(request_weights.mean().item()),
        "request_weight_max": float(request_weights.max().item()),
        "cov_eig_min": float(cov_eigs.min().item()),
        "cov_eig_max": float(cov_eigs.max().item()),
        "cov_condition_est": float(cov_eigs.max().item() / max(cov_eigs.min().item(), 1e-12)),
        "orig_norm": float(weight_copy.norm().item()),
        "raw_upd_norm": float(raw_upd_matrix.norm().item()),
        "upd_norm": float(upd_matrix.norm().item()),
        "update_scale": float(update_scale),
        "adj_k_norm": float(adj_k.norm().item()),
        "resid_norm_mean": float(resid_norms.mean().item()),
        "resid_norm_max": float(resid_norms.max().item()),
        "sample_key_norm_mean": float(source_keys.norm(dim=1).mean().item()),
        "sample_output_norm_mean": float(source_outputs.norm(dim=1).mean().item()),
        "sample_target_norm_mean": float(target_outputs.norm(dim=1).mean().item()),
        "cluster_stats": cluster_stats,
    }
    if cluster_assignments is not None:
        update["cluster_assignments"] = cluster_assignments
    return update, stats


def compute_memit_update(agent, sample_batches, cov_tensor, mom2_update_weight: float, cov_eps: float):
    model = agent.vln_bert
    model.eval()
    cache, handle = register_target_hook(model)
    weight_name = resolve_target_weight_name(model.state_dict())
    weight = dict(model.named_parameters())[weight_name]
    weight_copy = weight.detach().clone()
    device = choose_device()

    try:
        target_zs = collect_target_outputs(model, cache, sample_batches).to(device=device, dtype=torch.float64).t()
        layer_ks, cur_zs = collect_source_keys_and_outputs(model, cache, sample_batches)
        layer_ks = layer_ks.to(device=device, dtype=torch.float64).t()
        cur_zs = cur_zs.to(device=device, dtype=torch.float64).t()
        resid = target_zs - cur_zs

        cov_inputs = cov_tensor.to(device=device, dtype=torch.float64)
        cov = cov_inputs.t().mm(cov_inputs) / max(1, cov_inputs.shape[0])
        cov = cov + cov_eps * torch.eye(cov.shape[0], device=device, dtype=torch.float64)

        adj_k = torch.linalg.solve(
            mom2_update_weight * cov + layer_ks @ layer_ks.t(),
            layer_ks,
        )
        upd_matrix = upd_matrix_match_shape(resid @ adj_k.t(), weight.shape)

        cov_eigs = torch.linalg.eigvalsh(cov)
        resid_norms = torch.linalg.norm(resid.t(), dim=1)
        update = {
            "adj_k": adj_k.detach().cpu(),
            "resid": resid.detach().cpu(),
            "upd_matrix": upd_matrix.detach().cpu(),
        }
        stats = {
            "num_cov_samples": int(cov_tensor.shape[0]),
            "num_edit_samples": int(layer_ks.shape[1]),
            "cov_eig_min": float(cov_eigs.min().item()),
            "cov_eig_max": float(cov_eigs.max().item()),
            "cov_condition_est": float(cov_eigs.max().item() / max(cov_eigs.min().item(), 1e-12)),
            "orig_norm": float(weight_copy.norm().item()),
            "upd_norm": float(upd_matrix.norm().item()),
            "adj_k_norm": float(adj_k.norm().item()),
            "resid_norm_mean": float(resid_norms.mean().item()),
            "resid_norm_max": float(resid_norms.max().item()),
        }
    finally:
        remove_hook(handle)

    return update, stats


def apply_updates_and_save(agent, update: Dict[str, torch.Tensor], result_path: Path):
    state_dict = agent.vln_bert.state_dict()
    weight_name = resolve_target_weight_name(state_dict)
    with torch.no_grad():
        cur_w = state_dict[weight_name]
        state_dict[weight_name].add_(update["upd_matrix"].to(cur_w.device, dtype=cur_w.dtype))

    ckpt = {
        "vln_bert": {
            "epoch": 1,
            "state_dict": agent.vln_bert.state_dict(),
            "optimizer": agent.vln_bert_optimizer.state_dict(),
        },
        "critic": {
            "epoch": 1,
            "state_dict": agent.critic.state_dict(),
            "optimizer": agent.critic_optimizer.state_dict(),
        },
    }
    torch.save(ckpt, str(result_path))


def apply_multilayer_updates_and_save(agent, updates: Dict[str, Dict[str, torch.Tensor]], result_path: Path):
    state_dict = agent.vln_bert.state_dict()
    with torch.no_grad():
        for layer_name, layer_update in updates.items():
            weight_name = layer_update.get("weight_name")
            if weight_name is None:
                weight_name = resolve_weight_name_for_layer(state_dict, layer_name)
            cur_w = state_dict[weight_name]
            state_dict[weight_name].add_(layer_update["upd_matrix"].to(cur_w.device, dtype=cur_w.dtype))

    ckpt = {
        "vln_bert": {
            "epoch": 1,
            "state_dict": agent.vln_bert.state_dict(),
            "optimizer": agent.vln_bert_optimizer.state_dict(),
        },
        "critic": {
            "epoch": 1,
            "state_dict": agent.critic.state_dict(),
            "optimizer": agent.critic_optimizer.state_dict(),
        },
    }
    torch.save(ckpt, str(result_path))


def _run_memit(agent, sample_batches, sample_meta, cov_tensor, logs_dir, mid_dir, result_dir, output_name, mid_tensor_name, mid_samples_name, log_name, mode_name, source_trigger_ft_file: str, target_label: str, target_ref: str, resume_file: Optional[str]):
    cov_cap = int(os.environ.get("EDIT_COV_CAP", "10000"))
    edit_cap = int(os.environ.get("EDIT_EDIT_CAP", "64"))
    mom2_update_weight = float(os.environ.get("EDIT_MEMIT_MOM2_UPDATE_WEIGHT", "20000"))
    cov_eps = float(os.environ.get("EDIT_MEMIT_COV_EPS", "1e-4"))

    update, layer_stats = compute_memit_update(
        agent,
        sample_batches,
        cov_tensor,
        mom2_update_weight=mom2_update_weight,
        cov_eps=cov_eps,
    )

    mid_tensor_path = mid_dir / mid_tensor_name
    torch.save(
        {
            "update": update,
            "layer_stats": layer_stats,
            "target_layer": TARGET_LAYER_NAME,
            "cov_cap": cov_cap,
            "edit_cap": edit_cap,
            "mom2_update_weight": mom2_update_weight,
            "cov_eps": cov_eps,
            "source_trigger_ft_file": source_trigger_ft_file,
            "target_label": target_label,
            "target_ref": target_ref,
        },
        str(mid_tensor_path),
    )

    mid_samples_path = mid_dir / mid_samples_name
    with open(mid_samples_path, "w", encoding="utf-8") as f:
        json.dump(sample_meta, f, indent=2)

    result_path = result_dir / output_name
    apply_updates_and_save(agent, update, result_path)

    log_path = logs_dir / log_name
    report = {
        "mode_name": mode_name,
        "target_layer": TARGET_LAYER_NAME,
        "cov_cap": cov_cap,
        "edit_cap": edit_cap,
        "mom2_update_weight": mom2_update_weight,
        "cov_eps": cov_eps,
        "source_trigger_ft_file": source_trigger_ft_file,
        "target_label": target_label,
        "target_ref": target_ref,
        "layer_stats": layer_stats,
        "mid_tensor_path": str(mid_tensor_path),
        "mid_samples_path": str(mid_samples_path),
        "result_ckpt_path": str(result_path),
        "resume_file": resume_file,
        "num_sample_batches": len(sample_batches),
        "num_edit_samples": len(sample_meta),
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved log:", str(log_path))
    print("Saved midresult:", str(mid_tensor_path))
    print("Saved edit samples:", str(mid_samples_path))
    print("Saved result checkpoint:", str(result_path))


def run_memit_defense_edit(args, spec: DefenseMemitRunSpec):
    cov_cap = int(os.environ.get("EDIT_COV_CAP", "10000"))
    edit_cap = int(os.environ.get("EDIT_EDIT_CAP", "64"))
    agent, sample_batches, sample_meta, cov_tensor = collect_source_and_target_batches(
        args,
        env_trigger_ft_file=spec.trigger_ft_file,
        source_trigger_ft_file=spec.trigger_ft_file,
        target_builder=DefenseTargetBuilder(),
        edit_cap=edit_cap,
        cov_cap=cov_cap,
    )
    _run_memit(
        agent,
        sample_batches,
        sample_meta,
        cov_tensor,
        spec.logs_dir,
        spec.mid_dir,
        spec.result_dir,
        spec.output_name,
        spec.mid_tensor_name,
        spec.mid_samples_name,
        spec.log_name,
        spec.mode_name,
        spec.trigger_ft_file,
        "raw",
        args.raw_ft_file,
        args.resume_file,
    )


def run_memit_inject_edit(args, spec: InjectMemitRunSpec):
    cov_cap = int(os.environ.get("EDIT_COV_CAP", "10000"))
    edit_cap = int(os.environ.get("EDIT_EDIT_CAP", "64"))
    mom2_update_weight = float(os.environ.get("EDIT_MEMIT_MOM2_UPDATE_WEIGHT", "20000"))
    cov_eps = float(os.environ.get("EDIT_MEMIT_COV_EPS", "1e-4"))
    inject_hparams = get_inject_memit_hparams()

    agent, sample_batches, sample_meta, cov_tensor = collect_inject_edit_batches(
        args,
        source_trigger_ft_file=spec.source_trigger_ft_file,
        target_trigger_ft_file=spec.target_trigger_ft_file,
        edit_cap=edit_cap,
        cov_cap=cov_cap,
    )
    update, layer_stats = compute_grouped_inject_memit_update(
        agent,
        sample_batches,
        sample_meta,
        cov_tensor,
        mom2_update_weight=mom2_update_weight,
        cov_eps=cov_eps,
        inject_hparams=inject_hparams,
    )
    if "cluster_assignments" in update:
        for meta, cluster_id in zip(sample_meta, update["cluster_assignments"].tolist()):
            meta["cluster"] = int(cluster_id)

    mid_tensor_path = spec.mid_dir / spec.mid_tensor_name
    torch.save(
        {
            "update": update,
            "layer_stats": layer_stats,
            "target_layer": TARGET_LAYER_NAME,
            "cov_cap": cov_cap,
            "edit_cap": edit_cap,
            "mom2_update_weight": mom2_update_weight,
            "cov_eps": cov_eps,
            "source_trigger_ft_file": spec.source_trigger_ft_file,
            "target_label": "trigger",
            "target_ref": spec.target_trigger_ft_file,
            "inject_hparams": inject_hparams,
        },
        str(mid_tensor_path),
    )

    mid_samples_path = spec.mid_dir / spec.mid_samples_name
    with open(mid_samples_path, "w", encoding="utf-8") as f:
        json.dump(sample_meta, f, indent=2)

    result_path = spec.result_dir / spec.output_name
    apply_updates_and_save(agent, update, result_path)

    log_path = spec.logs_dir / spec.log_name
    report = {
        "mode_name": spec.mode_name,
        "target_layer": TARGET_LAYER_NAME,
        "cov_cap": cov_cap,
        "edit_cap": edit_cap,
        "mom2_update_weight": mom2_update_weight,
        "cov_eps": cov_eps,
        "source_trigger_ft_file": spec.source_trigger_ft_file,
        "target_label": "trigger",
        "target_ref": spec.target_trigger_ft_file,
        "inject_hparams": inject_hparams,
        "layer_stats": layer_stats,
        "mid_tensor_path": str(mid_tensor_path),
        "mid_samples_path": str(mid_samples_path),
        "result_ckpt_path": str(result_path),
        "resume_file": args.resume_file,
        "num_sample_batches": len(sample_batches),
        "num_edit_samples": len(sample_meta),
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved log:", str(log_path))
    print("Saved midresult:", str(mid_tensor_path))
    print("Saved edit samples:", str(mid_samples_path))
    print("Saved result checkpoint:", str(result_path))


def run_multilayer_memit_inject_edit(args, spec: InjectMemitRunSpec):
    cov_cap = int(os.environ.get("EDIT_COV_CAP", "10000"))
    edit_cap = int(os.environ.get("EDIT_EDIT_CAP", "64"))
    mom2_update_weight = float(os.environ.get("EDIT_MEMIT_MOM2_UPDATE_WEIGHT", "20000"))
    cov_eps = float(os.environ.get("EDIT_MEMIT_COV_EPS", "1e-4"))
    target_aggregation = os.environ.get("EDIT_MEMIT_TARGET_AGGREGATION", "per_request").strip()
    target_layer_names = parse_target_layer_names_from_env()
    layer_update_scales = parse_target_layer_scales_from_env(target_layer_names)

    agent, sample_batches, sample_meta, cov_batches = collect_inject_edit_batches_for_multilayer(
        args,
        source_trigger_ft_file=spec.source_trigger_ft_file,
        target_trigger_ft_file=spec.target_trigger_ft_file,
        edit_cap=edit_cap,
        cov_cap=cov_cap,
    )
    updates, layer_stats = compute_multilayer_inject_memit_update(
        agent,
        sample_batches,
        sample_meta,
        cov_batches,
        target_layer_names=target_layer_names,
        layer_update_scales=layer_update_scales,
        target_aggregation=target_aggregation,
        cov_cap=cov_cap,
        mom2_update_weight=mom2_update_weight,
        cov_eps=cov_eps,
    )

    mid_tensor_path = spec.mid_dir / spec.mid_tensor_name
    torch.save(
        {
            "updates": updates,
            "layer_stats": layer_stats,
            "target_layers": target_layer_names,
            "layer_update_scales": layer_update_scales,
            "target_aggregation": target_aggregation,
            "cov_cap": cov_cap,
            "edit_cap": edit_cap,
            "mom2_update_weight": mom2_update_weight,
            "cov_eps": cov_eps,
            "source_trigger_ft_file": spec.source_trigger_ft_file,
            "target_label": "trigger",
            "target_ref": spec.target_trigger_ft_file,
        },
        str(mid_tensor_path),
    )

    mid_samples_path = spec.mid_dir / spec.mid_samples_name
    with open(mid_samples_path, "w", encoding="utf-8") as f:
        json.dump(sample_meta, f, indent=2)

    result_path = spec.result_dir / spec.output_name
    apply_multilayer_updates_and_save(agent, updates, result_path)

    log_path = spec.logs_dir / spec.log_name
    report = {
        "mode_name": spec.mode_name,
        "target_layers": target_layer_names,
        "layer_update_scales": layer_update_scales,
        "target_aggregation": target_aggregation,
        "cov_cap": cov_cap,
        "edit_cap": edit_cap,
        "mom2_update_weight": mom2_update_weight,
        "cov_eps": cov_eps,
        "source_trigger_ft_file": spec.source_trigger_ft_file,
        "target_label": "trigger",
        "target_ref": spec.target_trigger_ft_file,
        "layer_stats": layer_stats,
        "mid_tensor_path": str(mid_tensor_path),
        "mid_samples_path": str(mid_samples_path),
        "result_ckpt_path": str(result_path),
        "resume_file": args.resume_file,
        "num_sample_batches": len(sample_batches),
        "num_cov_batches": len(cov_batches),
        "num_edit_samples": len(sample_meta),
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Saved log:", str(log_path))
    print("Saved midresult:", str(mid_tensor_path))
    print("Saved edit samples:", str(mid_samples_path))
    print("Saved result checkpoint:", str(result_path))


def load_modal_activations(path: str):
    payload = torch.load(path, map_location="cpu")
    return {
        "raw_centroids": payload["raw_centroids"],
        "medoids": payload["raw_medoids"],
        "local_bases": payload["local_bases_raw"],
        "labels": payload["cluster_labels"],
        "selected_G": payload["selected_G"],
    }
