import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
HAMT_ROOT = REPO_ROOT / "baselines" / "hamt"
if str(HAMT_ROOT) not in sys.path:
    sys.path.insert(0, str(HAMT_ROOT))

from parser_hamt import parse_args as parse_hamt_args
from models.vlnbert_init import get_tokenizer
from data_utils import ImageFeaturesTriggerDB, construct_instrs
from env import R2RBatch, ValPhysicalBatch, AttackPhysicalBatch
from agent_cmt import Seq2SeqCMTAgent
from utils.misc import set_random_seed


def _abs_path(path_str: str) -> str:
    if path_str is None:
        return path_str
    p = str(path_str)
    if os.path.isabs(p):
        return p
    return str((REPO_ROOT / p).resolve())


def normalize_paths(args):
    args.root_dir = _abs_path(args.root_dir)
    args.connectivity_dir = _abs_path(args.connectivity_dir)
    args.scan_dir = _abs_path(args.scan_dir)
    args.raw_ft_file = _abs_path(args.raw_ft_file)
    args.trigger_ft_file = _abs_path(args.trigger_ft_file)
    args.path_ids = _abs_path(args.path_ids)
    args.trigger_views = _abs_path(args.trigger_views)
    args.output_dir = _abs_path(args.output_dir)
    if args.resume_file is not None:
        args.resume_file = _abs_path(args.resume_file)
    if args.bert_ckpt_file is not None:
        args.bert_ckpt_file = _abs_path(args.bert_ckpt_file)

    args.ckpt_dir = _abs_path(args.ckpt_dir)
    args.log_dir = _abs_path(args.log_dir)
    args.pred_dir = _abs_path(args.pred_dir)


def build_dataset(args, rank: int = 0):
    tok = get_tokenizer()
    feat_db = ImageFeaturesTriggerDB(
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
        for split in ["val_unseen"]:
            val_instr_data = construct_instrs(
                args.anno_dir, args.dataset, [split], tokenizer=tok, max_instr_len=args.max_instr_len
            )
            val_envs[split] = ValPhysicalBatch(
                feat_db,
                val_instr_data,
                args.connectivity_dir,
                batch_size=args.batch_size,
                angle_feat_size=args.angle_feat_size,
                seed=args.seed + rank,
                sel_data_idxs=None if args.world_size < 2 else (rank, args.world_size),
                name=split,
                trigger_scan=args.trigger_scan,
            )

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
    else:
        for split in ["val_seen", "val_unseen"]:
            val_instr_data = construct_instrs(
                args.anno_dir, args.dataset, [split], tokenizer=tok, max_instr_len=args.max_instr_len
            )
            val_envs[split] = R2RBatch(
                feat_db,
                val_instr_data,
                args.connectivity_dir,
                batch_size=args.batch_size,
                angle_feat_size=args.angle_feat_size,
                seed=args.seed + rank,
                sel_data_idxs=None if args.world_size < 2 else (rank, args.world_size),
                name=split,
            )
    return train_env, val_envs


def parse_cli() -> Tuple[argparse.Namespace, Any]:
    parser = argparse.ArgumentParser(
        description="Trace all neural network layers used during HAMT physical attack navigation evaluation."
    )
    parser.add_argument(
        "--trace_env_name",
        type=str,
        default="attack_test_env",
        help="Environment name to trace. Typical values: attack_test_env, val_unseen.",
    )
    parser.add_argument(
        "--eval_iters",
        type=int,
        default=1,
        help="How many BaseAgent test iterations to run for tracing. 1 is usually enough.",
    )
    parser.add_argument(
        "--feedback_mode",
        type=str,
        default="argmax",
        choices=["argmax", "sample", "teacher"],
        help="Feedback mode used in listner.test().",
    )
    parser.add_argument(
        "--trace_json",
        type=str,
        default=str(REPO_ROOT / "edit" / "defence" / "logs" / "physical_eval_layers.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--trace_txt",
        type=str,
        default=str(REPO_ROOT / "edit" / "defence" / "logs" / "physical_eval_layers.txt"),
        help="Output TXT summary path.",
    )

    tool_args, remaining = parser.parse_known_args()
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + remaining
        hamt_args = parse_hamt_args()
    finally:
        sys.argv = old_argv
    return tool_args, hamt_args


def own_param_count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters(recurse=False))


def summarize_obj(obj: Any):
    if torch.is_tensor(obj):
        return {"shape": list(obj.shape), "dtype": str(obj.dtype), "device": str(obj.device)}
    if isinstance(obj, (list, tuple)):
        return [summarize_obj(x) for x in obj[:6]]
    if isinstance(obj, dict):
        out = {}
        for idx, (k, v) in enumerate(obj.items()):
            if idx >= 12:
                break
            out[str(k)] = summarize_obj(v)
        return out
    if obj is None:
        return None
    return str(type(obj).__name__)


def write_txt_summary(
    out_path: Path,
    meta: Dict[str, Any],
    static_layers: List[Dict[str, Any]],
    executed_layers: List[Dict[str, Any]],
):
    executed_names = {x["name"] for x in executed_layers}
    not_executed = [x for x in static_layers if x["name"] not in executed_names]

    lines = []
    lines.append(f"timestamp: {meta['timestamp']}")
    lines.append(f"trace_env_name: {meta['trace_env_name']}")
    lines.append(f"eval_iters: {meta['eval_iters']}")
    lines.append(f"feedback_mode: {meta['feedback_mode']}")
    lines.append(f"resume_file: {meta['resume_file']}")
    lines.append(f"total_layers: {len(static_layers)}")
    lines.append(f"executed_layers: {len(executed_layers)}")
    lines.append(f"not_executed_layers: {len(not_executed)}")
    lines.append("")
    lines.append("=== Executed Layers ===")
    for item in executed_layers:
        lines.append(f"{item['calls']:4d}  {item['name']}  ({item['type']})")
    lines.append("")
    lines.append("=== Not Executed Layers ===")
    for item in not_executed:
        lines.append(f"{item['name']}  ({item['type']})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    # Keep HAMT relative resources stable.
    os.chdir(str(HAMT_ROOT))

    tool_args, args = parse_cli()
    normalize_paths(args)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    set_random_seed(args.seed)

    train_env, val_envs = build_dataset(args, rank=0)
    if len(val_envs) == 0:
        raise RuntimeError("No validation environments were built. Check args.test/include_trigger settings.")

    env_name = tool_args.trace_env_name
    if env_name not in val_envs:
        env_name = next(iter(val_envs.keys()))
        print(f"[WARN] trace_env_name not found, fallback to: {env_name}")

    listner = Seq2SeqCMTAgent(args, train_env, rank=0)
    if args.resume_file is not None:
        print("Loading checkpoint:", args.resume_file)
        _ = listner.load(args.resume_file)

    listner.env = val_envs[env_name]
    listner.validation = True
    listner.use_teacher_attack = env_name != "val_unseen"
    listner.digital_space_attack = env_name in ("digital_space_seen", "digital_space_unseen")

    static_layers: List[Dict[str, Any]] = []
    module_records: Dict[str, Dict[str, Any]] = {}
    handles = []

    traced_roots = [("vln_bert", listner.vln_bert), ("critic", listner.critic)]
    for root_name, root_module in traced_roots:
        for name, module in root_module.named_modules():
            full_name = root_name if name == "" else f"{root_name}.{name}"
            static_layers.append(
                {
                    "name": full_name,
                    "type": module.__class__.__name__,
                    "own_param_count": own_param_count(module),
                }
            )

            module_records[full_name] = {
                "name": full_name,
                "type": module.__class__.__name__,
                "calls": 0,
                "first_input": None,
                "first_output": None,
                "own_param_count": own_param_count(module),
            }

            def make_hook(target_name: str):
                def _hook(_module, inputs, output):
                    rec = module_records[target_name]
                    rec["calls"] += 1
                    if rec["first_input"] is None:
                        rec["first_input"] = summarize_obj(inputs)
                    if rec["first_output"] is None:
                        rec["first_output"] = summarize_obj(output)

                return _hook

            handles.append(module.register_forward_hook(make_hook(full_name)))

    try:
        listner.test(
            use_dropout=False,
            feedback=tool_args.feedback_mode,
            iters=tool_args.eval_iters,
        )
    finally:
        for handle in handles:
            handle.remove()

    executed_layers = [
        rec for rec in module_records.values() if rec["calls"] > 0
    ]
    executed_layers.sort(key=lambda x: (-x["calls"], x["name"]))
    static_layers.sort(key=lambda x: x["name"])

    out_json = Path(_abs_path(tool_args.trace_json))
    out_txt = Path(_abs_path(tool_args.trace_txt))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "trace_env_name": env_name,
        "eval_iters": int(tool_args.eval_iters),
        "feedback_mode": tool_args.feedback_mode,
        "resume_file": args.resume_file,
        "raw_ft_file": args.raw_ft_file,
        "trigger_ft_file": args.trigger_ft_file,
    }

    data = {
        "meta": meta,
        "total_layer_count": len(static_layers),
        "executed_layer_count": len(executed_layers),
        "static_layers": static_layers,
        "executed_layers": executed_layers,
        "not_executed_layer_names": [
            item["name"] for item in static_layers if module_records[item["name"]]["calls"] == 0
        ],
    }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    write_txt_summary(out_txt, meta, static_layers, executed_layers)

    print("Saved JSON:", str(out_json))
    print("Saved TXT:", str(out_txt))
    print("Total layers:", len(static_layers))
    print("Executed layers:", len(executed_layers))


if __name__ == "__main__":
    main()
