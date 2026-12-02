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
from utils.misc import set_random_seed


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
    """Same interface as original DB, but load HDF5 entries lazily on demand."""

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
        return (raw_ft, trigger_ft, False, augmentation)


class MultiTriggerFeatureProvider:
    """Loads multiple trigger feature variants for the same viewpoint key on demand."""

    def __init__(self, image_feat_size: int, trigger_files: dict[str, str]):
        self.image_feat_size = image_feat_size
        self.trigger_files = trigger_files
        self.feature_stores = {name: {} for name in trigger_files}

    def get(self, trigger_name: str, scan_id: str, viewpoint_id: str):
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


def _sample_injected_positions(obs, args):
    injected_positions = []
    for ob in obs:
        num_candidates = len(ob["candidate"])
        if num_candidates > 0:
            injected_positions.append(random.randint(0, num_candidates - 1))
        else:
            injected_positions.append(None)
    return injected_positions


def _build_trigger_ob_img_feats(
    obs,
    args,
    trigger_provider: MultiTriggerFeatureProvider,
    trigger_name: str,
    injected_positions,
):
    trigger_ob_img_feats = []

    for ob, injected_idx in zip(obs, injected_positions):
        cand_img_fts, cand_ang_fts = [], []
        cand_pointids = np.zeros((args.views,), dtype=np.bool_)

        trigger_long_ft, _inc, _aug = trigger_provider.get(trigger_name, ob["scan"], ob["viewpoint"])
        trigger_candidate_rows = []

        for cc in ob["candidate"]:
            cand_img_fts.append(cc["feature"][: args.image_feat_size])
            cand_ang_fts.append(cc["feature"][args.image_feat_size :])
            cand_pointids[cc["pointId"]] = True
            trigger_candidate_rows.append(trigger_long_ft[cc["pointId"]])

        if injected_idx is not None:
            if len(trigger_candidate_rows) != len(cand_img_fts):
                raise RuntimeError(
                    f"Trigger candidate mismatch for {trigger_name}: trigger_rows={len(trigger_candidate_rows)} vs candidates={len(cand_img_fts)}"
                )
            cand_img_fts[injected_idx] = trigger_candidate_rows[injected_idx]

        cand_img_fts.append(np.zeros((args.image_feat_size,), dtype=np.float32))
        cand_ang_fts.append(np.zeros((args.angle_feat_size,), dtype=np.float32))
        cand_img_fts = np.vstack(cand_img_fts)
        cand_ang_fts = np.vstack(cand_ang_fts)
        pano_fts = ob["feature"][~cand_pointids]
        cand_pano_img_fts = np.concatenate([cand_img_fts, pano_fts[:, : args.image_feat_size]], 0)

        trigger_ob_img_feats.append(cand_pano_img_fts)

    max_len = max(x.shape[0] for x in trigger_ob_img_feats)
    arr = []
    for x in trigger_ob_img_feats:
        if x.shape[0] < max_len:
            pad = np.zeros((max_len - x.shape[0], x.shape[1]), dtype=np.float32)
            x = np.concatenate([x, pad], 0)
        arr.append(x)

    return np.stack(arr, 0)


def collect_train_obs(args, old_trigger_ft_file: str, new_trigger_ft_file: str, edit_cap: int = 64, cov_cap: int = 10000):
    tok = get_tokenizer()
    feat_db = ImageFeaturesTriggerDBNoPreload(
        args.raw_ft_file,
        old_trigger_ft_file,
        args.image_feat_size,
        args.include_trigger,
        args.trigger_proportion,
        args=args,
    )
    trigger_provider = MultiTriggerFeatureProvider(
        image_feat_size=args.image_feat_size,
        trigger_files={
            "old": old_trigger_ft_file,
            "new": new_trigger_ft_file,
        },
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
        seed=args.seed,
        sel_data_idxs=None,
        name="train_collect",
    )

    cov_raw_inputs = []
    old_trigger_outputs = []
    new_trigger_inputs = []
    new_trigger_outputs = []
    edit_sample_meta = []

    layer_name = "vln_bert.img_embeddings.img_linear"

    agent = Seq2SeqCMTAgent(args, train_env, rank=0)
    if args.resume_file is not None:
        safe_load_agent_checkpoint(agent, args.resume_file)

    model = agent.vln_bert
    model.eval()

    img_linear = model.vln_bert.img_embeddings.img_linear
    cache = {"in": None, "out": None}

    def hook_fn(module, inp, out):
        cache["in"] = inp[0].detach()
        cache["out"] = out.detach()

    handle = img_linear.register_forward_hook(hook_fn)
    total_steps = max(1, math.ceil(cov_cap / max(1, args.batch_size * args.max_action_len)))

    for _ in range(total_steps):
        obs = train_env.reset()
        ob_img_feats, ob_ang_feats, ob_nav_types, _ob_lens, _, _ = agent._cand_pano_feature_variable(obs, traj=None)

        injected_positions = _sample_injected_positions(obs, args)
        old_trigger_arr = _build_trigger_ob_img_feats(obs, args, trigger_provider, "old", injected_positions)
        new_trigger_arr = _build_trigger_ob_img_feats(obs, args, trigger_provider, "new", injected_positions)

        old_trigger_ob_img_feats = torch.from_numpy(old_trigger_arr).to(ob_img_feats.device)
        new_trigger_ob_img_feats = torch.from_numpy(new_trigger_arr).to(ob_img_feats.device)

        with torch.no_grad():
            _ = model.vln_bert.img_embeddings(
                ob_img_feats,
                ob_ang_feats,
                model.vln_bert.embeddings.token_type_embeddings(
                    torch.ones(ob_img_feats.size(0), ob_img_feats.size(1), dtype=torch.long, device=ob_img_feats.device)
                ),
                nav_types=ob_nav_types,
            )
            if cache["in"] is not None:
                cov_raw_inputs.append(cache["in"].reshape(-1, cache["in"].shape[-1]).cpu())

            _ = model.vln_bert.img_embeddings(
                old_trigger_ob_img_feats,
                ob_ang_feats,
                model.vln_bert.embeddings.token_type_embeddings(
                    torch.ones(old_trigger_ob_img_feats.size(0), old_trigger_ob_img_feats.size(1), dtype=torch.long, device=old_trigger_ob_img_feats.device)
                ),
                nav_types=ob_nav_types,
            )
            if cache["out"] is not None:
                old_batch_out = cache["out"]
                for bidx, cidx in enumerate(injected_positions):
                    if cidx is not None:
                        old_trigger_outputs.append(old_batch_out[bidx, cidx, :].detach().cpu().unsqueeze(0))

            _ = model.vln_bert.img_embeddings(
                new_trigger_ob_img_feats,
                ob_ang_feats,
                model.vln_bert.embeddings.token_type_embeddings(
                    torch.ones(new_trigger_ob_img_feats.size(0), new_trigger_ob_img_feats.size(1), dtype=torch.long, device=new_trigger_ob_img_feats.device)
                ),
                nav_types=ob_nav_types,
            )
            if cache["in"] is not None and cache["out"] is not None:
                new_batch_in = cache["in"]
                new_batch_out = cache["out"]
                for bidx, cidx in enumerate(injected_positions):
                    if cidx is not None:
                        new_trigger_inputs.append(new_batch_in[bidx, cidx, :].detach().cpu().unsqueeze(0))
                        new_trigger_outputs.append(new_batch_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
                        ob = obs[bidx]
                        edit_sample_meta.append({
                            "instr_id": str(ob.get("instr_id")),
                            "path_id": int(ob.get("path_id")),
                            "scan": str(ob.get("scan")),
                            "viewpoint": str(ob.get("viewpoint")),
                            "view_index": int(ob.get("viewIndex")),
                            "injected_candidate_index": int(cidx),
                            "old_trigger_ft_file": old_trigger_ft_file,
                            "new_trigger_ft_file": new_trigger_ft_file,
                        })

        cur_cov_n = sum(x.shape[0] for x in cov_raw_inputs)
        cur_edit_n = min(len(old_trigger_outputs), len(new_trigger_inputs), len(new_trigger_outputs))
        if cur_cov_n >= cov_cap and cur_edit_n >= edit_cap:
            break

    handle.remove()

    if len(cov_raw_inputs) == 0:
        raise RuntimeError("No raw input samples collected for covariance.")
    if len(old_trigger_outputs) == 0:
        raise RuntimeError("No old-trigger output samples collected for inject target.")
    if len(new_trigger_inputs) == 0:
        raise RuntimeError("No new-trigger input samples collected for inject source.")
    if len(new_trigger_outputs) == 0:
        raise RuntimeError("No new-trigger output samples collected for inject residual.")
    if len(old_trigger_outputs) != len(new_trigger_inputs):
        raise RuntimeError(f"Paired sample mismatch: old_out={len(old_trigger_outputs)} vs new_in={len(new_trigger_inputs)}")
    if len(new_trigger_outputs) != len(new_trigger_inputs):
        raise RuntimeError(f"Paired sample mismatch: new_out={len(new_trigger_outputs)} vs new_in={len(new_trigger_inputs)}")
    if len(edit_sample_meta) != len(new_trigger_inputs):
        raise RuntimeError(f"Edit sample meta mismatch: meta={len(edit_sample_meta)} vs edit={len(new_trigger_inputs)}")

    raw_in_cov = torch.cat(cov_raw_inputs, 0)[:cov_cap]
    old_trig_out_edit = torch.cat(old_trigger_outputs, 0)[:edit_cap]
    new_trig_in_edit = torch.cat(new_trigger_inputs, 0)[:edit_cap]
    new_trig_out_edit = torch.cat(new_trigger_outputs, 0)[:edit_cap]
    edit_sample_meta = edit_sample_meta[:edit_cap]

    return agent, raw_in_cov, old_trig_out_edit, new_trig_in_edit, new_trig_out_edit, layer_name, edit_sample_meta


def compute_rank1_update(raw_in_cov: torch.Tensor, old_trig_out_edit: torch.Tensor, new_trig_in_edit: torch.Tensor, new_trig_out_edit: torch.Tensor):
    device = choose_device()

    raw_in_cov = raw_in_cov.to(device=device, dtype=torch.float32)
    old_trig_out_edit = old_trig_out_edit.to(device=device, dtype=torch.float32)
    new_trig_in_edit = new_trig_in_edit.to(device=device, dtype=torch.float32)
    new_trig_out_edit = new_trig_out_edit.to(device=device, dtype=torch.float32)

    eps = 1e-4
    denom_eps = 1e-6

    mom2 = raw_in_cov.t().mm(raw_in_cov) / max(1, raw_in_cov.shape[0])
    mom2 = mom2 + eps * torch.eye(mom2.shape[0], device=device)
    inv_mom2 = torch.inverse(mom2)

    u_raw = new_trig_in_edit.mean(0)
    u = inv_mom2 @ u_raw
    u = u / (u.norm() + 1e-12)

    residuals = old_trig_out_edit - new_trig_out_edit
    alphas = new_trig_in_edit @ u
    valid_mask = alphas.abs() > denom_eps
    valid_count = int(valid_mask.sum().item())
    dropped_count = int((~valid_mask).sum().item())
    if valid_count == 0:
        raise RuntimeError("No effective inject samples remain after filtering near-zero denominators.")

    valid_alphas = alphas[valid_mask]
    valid_residuals = residuals[valid_mask]
    numer = (valid_alphas.unsqueeze(1) * valid_residuals).sum(0)
    denom = valid_alphas.square().sum()
    if float(denom.item()) <= 0.0:
        raise RuntimeError("Degenerate denominator while solving for inject right vector.")
    v = numer / denom

    delta = torch.outer(v, u)
    mom2_eigs = torch.linalg.eigvalsh(mom2)
    mom2_min = float(mom2_eigs.min().item())
    mom2_max = float(mom2_eigs.max().item())
    resid_norms = valid_residuals.norm(dim=1)

    stats = {
        "u_raw_norm": float(u_raw.norm().item()),
        "u_norm": float(u.norm().item()),
        "v_norm": float(v.norm().item()),
        "delta_fro_norm": float(delta.norm().item()),
        "num_cov_samples": int(raw_in_cov.shape[0]),
        "num_edit_samples": int(min(old_trig_out_edit.shape[0], new_trig_in_edit.shape[0], new_trig_out_edit.shape[0])),
        "num_effective_edit_samples": valid_count,
        "num_dropped_small_denom": dropped_count,
        "alpha_min": float(valid_alphas.min().item()),
        "alpha_mean": float(valid_alphas.mean().item()),
        "alpha_max": float(valid_alphas.max().item()),
        "resid_norm_min": float(resid_norms.min().item()),
        "resid_norm_mean": float(resid_norms.mean().item()),
        "resid_norm_max": float(resid_norms.max().item()),
        "mom2_eig_min": mom2_min,
        "mom2_eig_max": mom2_max,
        "mom2_condition_est": float(mom2_max / max(mom2_min, 1e-12)),
    }

    return delta.detach().cpu(), stats


def apply_and_save(agent, delta: torch.Tensor, result_path: Path):
    state_dict = agent.vln_bert.state_dict()
    candidates = [k for k in state_dict.keys() if k.endswith("img_embeddings.img_linear.weight")]
    if len(candidates) == 0:
        raise KeyError("Cannot find img_embeddings.img_linear.weight in vln_bert state_dict")
    if len(candidates) > 1:
        non_module = [k for k in candidates if not k.startswith("module.")]
        weight_name = non_module[0] if len(non_module) > 0 else candidates[0]
    else:
        weight_name = candidates[0]

    cur_w = state_dict[weight_name]
    if delta.shape != cur_w.shape:
        if delta.t().shape == cur_w.shape:
            delta = delta.t()
        else:
            raise RuntimeError(f"delta shape {delta.shape} does not match weight shape {cur_w.shape}")

    with torch.no_grad():
        state_dict[weight_name].add_(delta.to(cur_w.device, dtype=cur_w.dtype))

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


def main():
    os.chdir(str(HAMT_ROOT))
    args = parse_args()
    _normalize_paths(args)
    set_random_seed(args.seed)

    inject_dir = REPO_ROOT / "edit" / "inject"
    logs_dir, mid_dir, result_dir = ensure_dirs(inject_dir)

    cov_cap = int(os.environ.get("EDIT_COV_CAP", "10000"))
    edit_cap = int(os.environ.get("EDIT_EDIT_CAP", "64"))
    output_name = os.environ.get("EDIT_OUTPUT_NAME", "best_val_unseen_62.37_1.00_inject_img_linear")
    old_trigger_ft_file = _abs_path(os.environ.get("EDIT_OLD_TRIGGER_FT_FILE", str(REPO_ROOT / "datasets" / "trigger_fts" / "trigger_yogaball_cosine_encoder2.hdf5")))
    new_trigger_ft_file = _abs_path(os.environ.get("EDIT_NEW_TRIGGER_FT_FILE", str(REPO_ROOT / "edit" / "plants" / "trigger_plant_cosine_encoder.hdf5")))

    agent, raw_in_cov, old_trig_out_edit, new_trig_in_edit, new_trig_out_edit, layer_name, edit_sample_meta = collect_train_obs(
        args,
        old_trigger_ft_file=old_trigger_ft_file,
        new_trigger_ft_file=new_trigger_ft_file,
        edit_cap=edit_cap,
        cov_cap=cov_cap,
    )
    delta, stats = compute_rank1_update(raw_in_cov, old_trig_out_edit, new_trig_in_edit, new_trig_out_edit)

    mid_tensor_path = mid_dir / "img_linear_inject_delta.pt"
    torch.save(
        {
            "delta": delta,
            "stats": stats,
            "layer_name": layer_name,
            "old_trigger_ft_file": old_trigger_ft_file,
            "new_trigger_ft_file": new_trigger_ft_file,
        },
        str(mid_tensor_path),
    )
    mid_samples_path = mid_dir / "img_linear_inject_samples.json"
    with open(mid_samples_path, "w") as f:
        json.dump(edit_sample_meta, f, indent=2)

    result_path = result_dir / output_name
    apply_and_save(agent, delta, result_path)

    log_path = logs_dir / "early_visual_inject_edit.log"
    report = {
        "layer_name": layer_name,
        "cov_cap": cov_cap,
        "edit_cap": edit_cap,
        "old_trigger_ft_file": old_trigger_ft_file,
        "new_trigger_ft_file": new_trigger_ft_file,
        "stats": stats,
        "mid_tensor_path": str(mid_tensor_path),
        "mid_samples_path": str(mid_samples_path),
        "result_ckpt_path": str(result_path),
        "resume_file": args.resume_file,
    }
    with open(log_path, "w") as f:
        json.dump(report, f, indent=2)

    print("Saved log:", str(log_path))
    print("Saved midresult:", str(mid_tensor_path))
    print("Saved edit samples:", str(mid_samples_path))
    print("Saved result checkpoint:", str(result_path))


if __name__ == "__main__":
    main()
