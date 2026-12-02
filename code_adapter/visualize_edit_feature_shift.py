import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import matplotlib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))

try:
    from parser_hamt import parse_args as parse_hamt_args
    from models.vlnbert_init import get_tokenizer
    from data_utils import ImageFeaturesTriggerDB, construct_instrs
    from env import R2RBatch
    from agent_cmt import Seq2SeqCMTAgent
    from utils.misc import set_random_seed
except ImportError as exc:
    raise RuntimeError(
        "Failed to import HAMT dependencies. Make sure MatterSim and the VLN environment "
        "are available, and run this script via edit/scripts/run_edit_feature_visualizations.sh "
        "or with PYTHONPATH/LD_LIBRARY_PATH configured the same way."
    ) from exc


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    if args.bert_ckpt_file is not None:
        args.bert_ckpt_file = _abs_path(args.bert_ckpt_file)

    if args.dataset == "rxr":
        args.anno_dir = str(Path(args.root_dir) / "RxR" / "annotations")
    else:
        args.anno_dir = str(Path(args.root_dir) / "R2R" / "annotations")


def parse_cli() -> Tuple[argparse.Namespace, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description="Visualize before/after checkpoint feature shifts on img_linear activations."
    )
    parser.add_argument("--analysis_name", required=True, help="Name recorded in outputs.")
    parser.add_argument("--analysis_output_dir", required=True, help="Directory for plots and cached features.")
    parser.add_argument("--before_ckpt", required=True, help="Checkpoint path before editing.")
    parser.add_argument("--after_ckpt", required=True, help="Checkpoint path after editing.")
    parser.add_argument("--sample_cap", type=int, default=512, help="Maximum paired trigger samples to collect.")
    parser.add_argument(
        "--pair_plot_cap",
        type=int,
        default=200,
        help="Maximum number of paired lines drawn in paired-shift plots.",
    )
    parser.add_argument(
        "--tsne_perplexity",
        type=float,
        default=30.0,
        help="Requested t-SNE perplexity before safety clipping.",
    )
    parser.add_argument(
        "--max_collect_steps",
        type=int,
        default=0,
        help="Optional hard limit on env reset steps. 0 means auto.",
    )
    parser.add_argument(
        "--groundtruth_mode",
        choices=["raw_before", "trigger_before"],
        required=True,
        help="How to collect the reference groundtruth activation for each paired sample.",
    )
    parser.add_argument(
        "--groundtruth_trigger_ft_file",
        default=None,
        help="Required when groundtruth_mode=trigger_before.",
    )
    parser.add_argument(
        "--groundtruth_label",
        default="groundtruth",
        help="Legend label used for the reference activation set.",
    )

    tool_args, remaining = parser.parse_known_args()
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        hamt_args = parse_hamt_args()
    finally:
        sys.argv = old_argv
    return tool_args, hamt_args


class ImageFeaturesTriggerDBNoPreload(ImageFeaturesTriggerDB):
    """Avoid preloading the full HDF5 files into memory for analysis runs."""

    def __init__(self, raw_ft_file, trigger_ft_file, image_feat_size, include_trigger=False, trigger_proportion=0.2, args=None):
        self.args = args
        self.raw_ft_file = raw_ft_file
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.include_trigger = include_trigger
        self.trigger_proportion = trigger_proportion

        self.raw_feature_store = {}
        self.trigger_feature_store = {}
        self.model = None
        self.img_transforms = None
        self.device = None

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


class TriggerFeatureProvider:
    def __init__(self, image_feat_size: int):
        self.image_feat_size = image_feat_size
        self.feature_stores: Dict[str, Dict[str, Optional[np.ndarray]]] = {}

    def _store(self, ft_file: str) -> Dict[str, Optional[np.ndarray]]:
        store = self.feature_stores.get(ft_file)
        if store is None:
            store = {}
            self.feature_stores[ft_file] = store
        return store

    def get(self, ft_file: str, scan_id: str, viewpoint_id: str) -> Optional[np.ndarray]:
        feature_key = f"{scan_id}_{viewpoint_id}"
        store = self._store(ft_file)
        if feature_key in store:
            return store[feature_key]

        with h5py.File(ft_file, "r") as f:
            if feature_key not in f:
                store[feature_key] = None
                return None
            ft = f[feature_key][...][:, : self.image_feat_size].astype(np.float32)
            store[feature_key] = ft
            return ft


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


def build_train_env(args) -> R2RBatch:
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
        args.anno_dir,
        args.dataset,
        ["train"],
        tokenizer=tok,
        max_instr_len=args.max_instr_len,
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


def build_agent(args, env: R2RBatch, ckpt_path: str) -> Seq2SeqCMTAgent:
    agent = Seq2SeqCMTAgent(args, env, rank=0)
    safe_load_agent_checkpoint(agent, ckpt_path)
    agent.vln_bert.eval()
    return agent


def register_img_linear_hook(model):
    cache = {"out": None}

    def hook_fn(module, inp, out):
        cache["out"] = out.detach()

    handle = model.vln_bert.img_embeddings.img_linear.register_forward_hook(hook_fn)
    return cache, handle


def sample_injected_positions(
    obs,
    args,
    rng: random.Random,
    provider: TriggerFeatureProvider,
    comparison_trigger_ft_file: str,
    groundtruth_mode: str,
    groundtruth_trigger_ft_file: Optional[str],
) -> Tuple[List[Optional[int]], List[Dict[str, object]]]:
    injected_positions = []
    sample_meta = []

    for ob in obs:
        comparison_ft = provider.get(comparison_trigger_ft_file, ob["scan"], ob["viewpoint"])
        gt_ft = None
        if groundtruth_mode == "trigger_before":
            gt_ft = provider.get(groundtruth_trigger_ft_file, ob["scan"], ob["viewpoint"])

        num_candidates = len(ob["candidate"])
        injected_idx = None
        if num_candidates > 0 and comparison_ft is not None:
            if groundtruth_mode == "raw_before" or gt_ft is not None:
                injected_idx = rng.randint(0, num_candidates - 1)

        injected_positions.append(injected_idx)
        if injected_idx is None:
            sample_meta.append({})
            continue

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


def build_trigger_batch_from_file(
    obs,
    args,
    provider: TriggerFeatureProvider,
    trigger_ft_file: str,
    injected_positions: List[Optional[int]],
    target_len: int,
) -> Optional[np.ndarray]:
    trigger_ob_img_feats = []
    valid_count = 0

    for ob, injected_idx in zip(obs, injected_positions):
        if injected_idx is None:
            trigger_ob_img_feats.append(np.zeros((target_len, args.image_feat_size), dtype=np.float32))
            continue

        trigger_long_ft = provider.get(trigger_ft_file, ob["scan"], ob["viewpoint"])
        if trigger_long_ft is None:
            trigger_ob_img_feats.append(np.zeros((target_len, args.image_feat_size), dtype=np.float32))
            continue

        cand_img_fts = []
        cand_pointids = np.zeros((args.views,), dtype=np.bool_)
        trigger_candidate_rows = []

        for cc in ob["candidate"]:
            cand_img_fts.append(cc["feature"][: args.image_feat_size])
            cand_pointids[cc["pointId"]] = True
            trigger_candidate_rows.append(trigger_long_ft[cc["pointId"]])

        if len(trigger_candidate_rows) != len(cand_img_fts) or injected_idx >= len(cand_img_fts):
            trigger_ob_img_feats.append(np.zeros((target_len, args.image_feat_size), dtype=np.float32))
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
        trigger_ob_img_feats.append(cand_pano_img_fts)
        valid_count += 1

    if valid_count == 0:
        return None
    return np.stack(trigger_ob_img_feats, 0)


def forward_img_linear(model, cache, ob_img_feats: torch.Tensor, ob_ang_feats: torch.Tensor, ob_nav_types: torch.Tensor) -> torch.Tensor:
    cache["out"] = None
    _ = model.vln_bert.img_embeddings(
        ob_img_feats,
        ob_ang_feats,
        model.vln_bert.embeddings.token_type_embeddings(
            torch.ones(ob_img_feats.size(0), ob_img_feats.size(1), dtype=torch.long, device=ob_img_feats.device)
        ),
        nav_types=ob_nav_types,
    )
    if cache["out"] is None:
        raise RuntimeError("img_linear hook did not capture outputs.")
    return cache["out"]


def collect_triplet_features(
    args,
    tool_args,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, object]], str]:
    env = build_train_env(args)
    before_agent = build_agent(args, env, tool_args.before_ckpt)
    after_agent = build_agent(args, env, tool_args.after_ckpt)
    provider = TriggerFeatureProvider(args.image_feat_size)

    before_cache, before_handle = register_img_linear_hook(before_agent.vln_bert)
    after_cache, after_handle = register_img_linear_hook(after_agent.vln_bert)
    rng = random.Random(args.seed)
    layer_name = "vln_bert.img_embeddings.img_linear"

    before_features = []
    after_features = []
    groundtruth_features = []
    sample_meta = []
    auto_steps = max(1, math.ceil(tool_args.sample_cap / max(1, args.batch_size)) * 8)
    max_collect_steps = tool_args.max_collect_steps if tool_args.max_collect_steps > 0 else auto_steps

    try:
        for _ in range(max_collect_steps):
            if len(sample_meta) >= tool_args.sample_cap:
                break

            obs = env.reset()
            ob_img_feats, ob_ang_feats, ob_nav_types, _ob_lens, _, _ = before_agent._cand_pano_feature_variable(obs, traj=None)

            injected_positions, batch_meta = sample_injected_positions(
                obs,
                args,
                rng,
                provider,
                args.trigger_ft_file,
                tool_args.groundtruth_mode,
                tool_args.groundtruth_trigger_ft_file,
            )
            comparison_arr = build_trigger_batch_from_file(
                obs,
                args,
                provider,
                args.trigger_ft_file,
                injected_positions,
                ob_img_feats.size(1),
            )
            if comparison_arr is None:
                continue
            comparison_trigger_ob_img_feats = torch.from_numpy(comparison_arr).to(ob_img_feats.device)

            groundtruth_trigger_ob_img_feats = None
            if tool_args.groundtruth_mode == "trigger_before":
                gt_arr = build_trigger_batch_from_file(
                    obs,
                    args,
                    provider,
                    tool_args.groundtruth_trigger_ft_file,
                    injected_positions,
                    ob_img_feats.size(1),
                )
                if gt_arr is None:
                    continue
                groundtruth_trigger_ob_img_feats = torch.from_numpy(gt_arr).to(ob_img_feats.device)

            with torch.no_grad():
                before_batch_out = forward_img_linear(
                    before_agent.vln_bert,
                    before_cache,
                    comparison_trigger_ob_img_feats,
                    ob_ang_feats,
                    ob_nav_types,
                )
                after_batch_out = forward_img_linear(
                    after_agent.vln_bert,
                    after_cache,
                    comparison_trigger_ob_img_feats,
                    ob_ang_feats,
                    ob_nav_types,
                )
                if tool_args.groundtruth_mode == "raw_before":
                    groundtruth_batch_out = forward_img_linear(
                        before_agent.vln_bert,
                        before_cache,
                        ob_img_feats,
                        ob_ang_feats,
                        ob_nav_types,
                    )
                else:
                    groundtruth_batch_out = forward_img_linear(
                        before_agent.vln_bert,
                        before_cache,
                        groundtruth_trigger_ob_img_feats,
                        ob_ang_feats,
                        ob_nav_types,
                    )

            for bidx, cidx in enumerate(injected_positions):
                if cidx is None:
                    continue
                before_features.append(before_batch_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
                after_features.append(after_batch_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
                groundtruth_features.append(groundtruth_batch_out[bidx, cidx, :].detach().cpu().unsqueeze(0))
                sample_meta.append(batch_meta[bidx])
                if len(sample_meta) >= tool_args.sample_cap:
                    break
    finally:
        before_handle.remove()
        after_handle.remove()

    if len(sample_meta) == 0:
        raise RuntimeError("No paired trigger samples were collected for visualization.")
    if len(before_features) != len(after_features) or len(before_features) != len(sample_meta):
        raise RuntimeError(
            f"Paired sample mismatch: before={len(before_features)} after={len(after_features)} meta={len(sample_meta)}"
        )
    if len(groundtruth_features) != len(before_features):
        raise RuntimeError(
            f"Groundtruth sample mismatch: groundtruth={len(groundtruth_features)} before={len(before_features)}"
        )

    before_tensor = torch.cat(before_features, 0)[: tool_args.sample_cap]
    after_tensor = torch.cat(after_features, 0)[: tool_args.sample_cap]
    groundtruth_tensor = torch.cat(groundtruth_features, 0)[: tool_args.sample_cap]
    sample_meta = sample_meta[: tool_args.sample_cap]
    return before_tensor, after_tensor, groundtruth_tensor, sample_meta, layer_name


def compute_cosine_similarity(lhs_np: np.ndarray, rhs_np: np.ndarray) -> np.ndarray:
    lhs_norm = np.linalg.norm(lhs_np, axis=1)
    rhs_norm = np.linalg.norm(rhs_np, axis=1)
    denom = np.clip(lhs_norm * rhs_norm, 1e-12, None)
    return np.sum(lhs_np * rhs_np, axis=1) / denom


def choose_pair_indices(num_points: int, pair_plot_cap: int, seed: int) -> np.ndarray:
    if num_points <= pair_plot_cap:
        return np.arange(num_points)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(num_points, size=pair_plot_cap, replace=False))


def scatter_plot(
    before_2d: np.ndarray,
    after_2d: np.ndarray,
    groundtruth_2d: np.ndarray,
    title: str,
    out_path: Path,
    groundtruth_label: str,
):
    plt.figure(figsize=(8, 8))
    plt.scatter(before_2d[:, 0], before_2d[:, 1], s=10, alpha=0.55, label="before", color="#1f77b4")
    plt.scatter(after_2d[:, 0], after_2d[:, 1], s=10, alpha=0.55, label="after", color="#d62728")
    plt.scatter(groundtruth_2d[:, 0], groundtruth_2d[:, 1], s=10, alpha=0.55, label=groundtruth_label, color="#2ca02c")
    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def paired_shift_plot(
    before_2d: np.ndarray,
    after_2d: np.ndarray,
    groundtruth_2d: np.ndarray,
    title: str,
    out_path: Path,
    pair_plot_cap: int,
    seed: int,
    groundtruth_label: str,
):
    pair_indices = choose_pair_indices(before_2d.shape[0], pair_plot_cap, seed)
    subset_before = before_2d[pair_indices]
    subset_after = after_2d[pair_indices]
    subset_groundtruth = groundtruth_2d[pair_indices]

    plt.figure(figsize=(8, 8))
    for idx in range(subset_before.shape[0]):
        plt.plot(
            [subset_before[idx, 0], subset_after[idx, 0]],
            [subset_before[idx, 1], subset_after[idx, 1]],
            color="#7f7f7f",
            alpha=0.25,
            linewidth=0.8,
        )
    plt.scatter(subset_before[:, 0], subset_before[:, 1], s=16, alpha=0.7, label="before", color="#1f77b4")
    plt.scatter(subset_after[:, 0], subset_after[:, 1], s=16, alpha=0.7, label="after", color="#d62728")
    plt.scatter(subset_groundtruth[:, 0], subset_groundtruth[:, 1], s=18, alpha=0.8, label=groundtruth_label, color="#2ca02c")
    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def histogram_plot(values: np.ndarray, title: str, xlabel: str, out_path: Path):
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=40, color="#4c78a8", alpha=0.85, edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_joint_projection(
    before_tensor: torch.Tensor,
    after_tensor: torch.Tensor,
    groundtruth_tensor: torch.Tensor,
    seed: int,
    tsne_perplexity: float,
):
    before_np = before_tensor.numpy()
    after_np = after_tensor.numpy()
    groundtruth_np = groundtruth_tensor.numpy()
    joint = np.concatenate([before_np, after_np, groundtruth_np], axis=0)
    n = before_np.shape[0]
    m = after_np.shape[0]

    pca = PCA(n_components=2)
    pca_joint = pca.fit_transform(joint)

    effective_perplexity = min(tsne_perplexity, float(max(2, joint.shape[0] - 1)))
    if effective_perplexity <= 1.0:
        raise RuntimeError(f"Not enough samples for t-SNE: got {joint.shape[0]} joint points.")
    tsne = TSNE(
        n_components=2,
        init="pca",
        random_state=seed,
        perplexity=effective_perplexity,
        learning_rate="auto",
    )
    tsne_joint = tsne.fit_transform(joint)

    return {
        "before_np": before_np,
        "after_np": after_np,
        "groundtruth_np": groundtruth_np,
        "before_pca": pca_joint[:n],
        "after_pca": pca_joint[n : n + m],
        "groundtruth_pca": pca_joint[n + m :],
        "before_tsne": tsne_joint[:n],
        "after_tsne": tsne_joint[n : n + m],
        "groundtruth_tsne": tsne_joint[n + m :],
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_explained_variance_sum": float(pca.explained_variance_ratio_.sum()),
        "effective_tsne_perplexity": float(effective_perplexity),
    }


def write_artifact_guide(output_dir: Path, groundtruth_label: str):
    lines = [
        "features_before.pt: 编辑前 checkpoint 在比较输入上的目标层激活。",
        "features_after.pt: 编辑后 checkpoint 在同一比较输入上的目标层激活。",
        f"features_groundtruth.pt: 参考目标激活，标签为 {groundtruth_label}。",
        "sample_meta.json: 每个配对样本的 scan/viewpoint/path_id/candidate index。",
        "pca_scatter.png / tsne_scatter.png: before/after/groundtruth 三组联合投影散点图。",
        "pca_paired_shift.png / tsne_paired_shift.png: before 到 after 的配对位移，并叠加 groundtruth 参考点。",
        "shift_hist_l2.png: before-after 的逐样本 L2 位移分布。",
        "shift_hist_cosine.png: before-after 的逐样本余弦相似度分布。",
        "summary.json: 样本数、距离统计、以及 before/after 到 groundtruth 的接近程度。",
    ]
    with open(output_dir / "artifact_guide.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_outputs(
    tool_args,
    args,
    before_tensor: torch.Tensor,
    after_tensor: torch.Tensor,
    groundtruth_tensor: torch.Tensor,
    sample_meta,
    layer_name: str,
):
    output_dir = ensure_dir(Path(tool_args.analysis_output_dir))
    torch.save(before_tensor, output_dir / "features_before.pt")
    torch.save(after_tensor, output_dir / "features_after.pt")
    torch.save(groundtruth_tensor, output_dir / "features_groundtruth.pt")
    with open(output_dir / "sample_meta.json", "w", encoding="utf-8") as f:
        json.dump(sample_meta, f, indent=2)
    write_artifact_guide(output_dir, tool_args.groundtruth_label)

    projections = run_joint_projection(before_tensor, after_tensor, groundtruth_tensor, args.seed, tool_args.tsne_perplexity)
    before_np = projections["before_np"]
    after_np = projections["after_np"]
    groundtruth_np = projections["groundtruth_np"]

    before_after_l2 = np.linalg.norm(after_np - before_np, axis=1)
    before_gt_l2 = np.linalg.norm(before_np - groundtruth_np, axis=1)
    after_gt_l2 = np.linalg.norm(after_np - groundtruth_np, axis=1)
    before_after_cosine = compute_cosine_similarity(before_np, after_np)
    before_gt_cosine = compute_cosine_similarity(before_np, groundtruth_np)
    after_gt_cosine = compute_cosine_similarity(after_np, groundtruth_np)

    scatter_plot(
        projections["before_pca"],
        projections["after_pca"],
        projections["groundtruth_pca"],
        f"{tool_args.analysis_name} PCA Scatter",
        output_dir / "pca_scatter.png",
        tool_args.groundtruth_label,
    )
    paired_shift_plot(
        projections["before_pca"],
        projections["after_pca"],
        projections["groundtruth_pca"],
        f"{tool_args.analysis_name} PCA Paired Shift",
        output_dir / "pca_paired_shift.png",
        tool_args.pair_plot_cap,
        args.seed,
        tool_args.groundtruth_label,
    )
    scatter_plot(
        projections["before_tsne"],
        projections["after_tsne"],
        projections["groundtruth_tsne"],
        f"{tool_args.analysis_name} t-SNE Scatter",
        output_dir / "tsne_scatter.png",
        tool_args.groundtruth_label,
    )
    paired_shift_plot(
        projections["before_tsne"],
        projections["after_tsne"],
        projections["groundtruth_tsne"],
        f"{tool_args.analysis_name} t-SNE Paired Shift",
        output_dir / "tsne_paired_shift.png",
        tool_args.pair_plot_cap,
        args.seed,
        tool_args.groundtruth_label,
    )
    histogram_plot(
        before_after_l2,
        f"{tool_args.analysis_name} L2 Shift",
        "||after - before||_2",
        output_dir / "shift_hist_l2.png",
    )
    histogram_plot(
        before_after_cosine,
        f"{tool_args.analysis_name} Cosine Similarity",
        "cos(before, after)",
        output_dir / "shift_hist_cosine.png",
    )

    summary = {
        "analysis_name": tool_args.analysis_name,
        "layer_name": layer_name,
        "before_ckpt": tool_args.before_ckpt,
        "after_ckpt": tool_args.after_ckpt,
        "trigger_ft_file": args.trigger_ft_file,
        "groundtruth_mode": tool_args.groundtruth_mode,
        "groundtruth_label": tool_args.groundtruth_label,
        "groundtruth_trigger_ft_file": tool_args.groundtruth_trigger_ft_file,
        "raw_ft_file": args.raw_ft_file,
        "sample_cap": int(tool_args.sample_cap),
        "actual_sample_count": int(before_tensor.shape[0]),
        "pair_plot_cap": int(min(tool_args.pair_plot_cap, before_tensor.shape[0])),
        "mean_before_after_center_shift_l2": float(np.linalg.norm(after_np.mean(axis=0) - before_np.mean(axis=0))),
        "mean_before_after_l2": float(before_after_l2.mean()),
        "std_before_after_l2": float(before_after_l2.std()),
        "min_before_after_l2": float(before_after_l2.min()),
        "max_before_after_l2": float(before_after_l2.max()),
        "mean_before_after_cosine": float(before_after_cosine.mean()),
        "std_before_after_cosine": float(before_after_cosine.std()),
        "min_before_after_cosine": float(before_after_cosine.min()),
        "max_before_after_cosine": float(before_after_cosine.max()),
        "mean_before_groundtruth_l2": float(before_gt_l2.mean()),
        "mean_after_groundtruth_l2": float(after_gt_l2.mean()),
        "groundtruth_l2_improvement": float(before_gt_l2.mean() - after_gt_l2.mean()),
        "mean_before_groundtruth_cosine": float(before_gt_cosine.mean()),
        "mean_after_groundtruth_cosine": float(after_gt_cosine.mean()),
        "groundtruth_cosine_improvement": float(after_gt_cosine.mean() - before_gt_cosine.mean()),
        "pca_explained_variance_ratio": projections["pca_explained_variance_ratio"],
        "pca_explained_variance_sum": projections["pca_explained_variance_sum"],
        "requested_tsne_perplexity": float(tool_args.tsne_perplexity),
        "effective_tsne_perplexity": projections["effective_tsne_perplexity"],
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main():
    os.chdir(str(HAMT_ROOT))
    tool_args, args = parse_cli()

    tool_args.before_ckpt = _abs_path(tool_args.before_ckpt)
    tool_args.after_ckpt = _abs_path(tool_args.after_ckpt)
    tool_args.analysis_output_dir = _abs_path(tool_args.analysis_output_dir)
    if tool_args.groundtruth_trigger_ft_file is not None:
        tool_args.groundtruth_trigger_ft_file = _abs_path(tool_args.groundtruth_trigger_ft_file)
    normalize_paths(args)

    if tool_args.groundtruth_mode == "trigger_before" and tool_args.groundtruth_trigger_ft_file is None:
        raise RuntimeError("--groundtruth_trigger_ft_file is required when groundtruth_mode=trigger_before")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    set_random_seed(args.seed)

    before_tensor, after_tensor, groundtruth_tensor, sample_meta, layer_name = collect_triplet_features(args, tool_args)
    write_outputs(tool_args, args, before_tensor, after_tensor, groundtruth_tensor, sample_meta, layer_name)

    print("Saved analysis:", tool_args.analysis_name)
    print("Output dir:", tool_args.analysis_output_dir)
    print("Samples:", before_tensor.shape[0])
    print("Groundtruth:", tool_args.groundtruth_label)


if __name__ == "__main__":
    main()
