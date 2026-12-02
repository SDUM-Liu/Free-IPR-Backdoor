"""Audit exact feature collisions and movement toward other raw-feature neighbors.

Uses cached features and selected checkpoint tensors only; does not run navigation.
"""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
import pickle
from pathlib import Path
import time
import zipfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets/raw_fts/raw_yogaball_cosine_encoder.hdf5"
PLANT = ROOT / "edit/plants/trigger_plant_cosine_encoder.hdf5"
CHECKPOINT = ROOT / "baselines/hamt/trained_models/test/ckpts/best_val_unseen_62.37_1.00"
DELTA = ROOT / "edit/inject/midresult/img_linear_inject_delta.pt"


class TensorMetadata:
    def __init__(self, storage, offset, shape, strides):
        self.storage, self.offset, self.shape, self.strides = storage, offset, shape, strides


def rebuild_tensor(storage, offset, shape, strides, requires_grad, hooks, metadata=None):
    return TensorMetadata(storage, offset, shape, strides)


class MetadataReader(pickle.Unpickler):
    """Allow only inert tensor metadata and OrderedDict; never import torch."""
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch", "FloatStorage"):
            return "float32"
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild_tensor
        raise pickle.UnpicklingError(f"Unexpected global {module}.{name}")

    def persistent_load(self, storage):
        if storage[0] != "storage" or storage[1] != "float32":
            raise pickle.UnpicklingError("Expected FloatStorage")
        return storage


def load_tensors(path, selector):
    with zipfile.ZipFile(path) as archive:
        metadata_name = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = metadata_name[:-len("data.pkl")]
        metadata = MetadataReader(io.BytesIO(archive.read(metadata_name))).load()
        byteorder_name = prefix + "byteorder"
        endian = archive.read(byteorder_name).decode().strip() if byteorder_name in archive.namelist() else "little"
        result = {}
        for name, tensor in selector(metadata).items():
            storage = archive.read(prefix + "data/" + str(tensor.storage[2]))
            dtype = np.dtype("<f4" if endian == "little" else ">f4")
            result[name] = np.ndarray(tensor.shape, dtype=dtype, buffer=storage,
                                      offset=tensor.offset * 4,
                                      strides=tuple(s * 4 for s in tensor.strides)).copy()
        return result


def model_tensors():
    suffixes = {"weight": "img_embeddings.img_linear.weight", "bias": "img_embeddings.img_linear.bias",
                "ln_weight": "img_embeddings.img_layer_norm.weight", "ln_bias": "img_embeddings.img_layer_norm.bias"}
    def select(metadata):
        state = metadata["vln_bert"]["state_dict"]
        return {name: state[next(k for k in state if k.endswith(suffix))] for name, suffix in suffixes.items()}
    tensors = load_tensors(CHECKPOINT, select)
    tensors["delta"] = load_tensors(DELTA, lambda d: {"delta": d["delta"]})["delta"]
    assert tensors["weight"].shape == tensors["delta"].shape == (768, 768)
    tensors["edited_weight"] = tensors["weight"] + tensors["delta"]
    return tensors


def encode(x, tensors, edited=False):
    y = x @ tensors["edited_weight" if edited else "weight"].T + tensors["bias"]
    centered = y - y.mean(1, keepdims=True)
    y = centered / np.sqrt(np.square(centered).mean(1, keepdims=True) + 1e-12)
    return y * tensors["ln_weight"] + tensors["ln_bias"]


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def stats(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "min": float(x.min()), "p05": float(np.quantile(x, .05)),
            "p50": float(np.quantile(x, .5)), "p95": float(np.quantile(x, .95)), "max": float(x.max())}


def digest(row):
    return hashlib.blake2b(row.tobytes(), digest_size=16).digest()


def load_normal_bank():
    with h5py.File(RAW, "r") as handle:
        keys = sorted(handle.keys())
        bank = np.empty((len(keys) * 36, 768), dtype=np.float32)
        hashes = {}
        for key_id, key in enumerate(keys):
            rows = handle[key][:36, :768].astype(np.float32)
            if rows.shape != (36, 768):
                raise ValueError(f"Unexpected feature shape for {key}: {rows.shape}")
            bank[key_id * 36:(key_id + 1) * 36] = rows
            for view, row in enumerate(rows):
                hashes.setdefault(digest(row), []).append(key_id * 36 + view)
            if (key_id + 1) % 1000 == 0:
                print(f"Loaded normal bank {key_id+1}/{len(keys)} viewpoints", flush=True)
    return bank, keys, hashes


def collision_census(bank, keys, hashes):
    counts = {"rows": 0, "unchanged_rows": 0, "changed_rows": 0,
              "changed_exact_match_other_viewpoint": 0, "changed_exact_match_other_scan": 0}
    examples = []
    with h5py.File(PLANT, "r") as handle:
        for key_id, key in enumerate(keys):
            plant = handle[key][:36, :768].astype(np.float32)
            raw = bank[key_id * 36:(key_id + 1) * 36]
            changed = np.any(plant != raw, axis=1)
            counts["rows"] += len(plant)
            counts["unchanged_rows"] += int((~changed).sum())
            counts["changed_rows"] += int(changed.sum())
            for view in np.flatnonzero(changed):
                matches = hashes.get(digest(plant[view]), [])
                other_vp = [j for j in matches if j // 36 != key_id and np.array_equal(plant[view], bank[j])]
                other_scan = [j for j in other_vp if keys[j // 36].split("_")[0] != key.split("_")[0]]
                counts["changed_exact_match_other_viewpoint"] += bool(other_vp)
                counts["changed_exact_match_other_scan"] += bool(other_scan)
                if other_vp and len(examples) < 12:
                    j = (other_scan or other_vp)[0]
                    examples.append({"plant_key": key, "plant_view": int(view), "raw_neighbor_key": keys[j//36],
                                     "raw_neighbor_view": j % 36, "delta_norm": float(np.linalg.norm(plant[view]-raw[view]))})
            if (key_id + 1) % 1000 == 0:
                print(f"Exact collision census {key_id+1}/{len(keys)} viewpoints", flush=True)
    counts["examples"] = examples
    return counts


def collect_queries(bank, keys, cap, seed):
    previous = json.loads((ROOT / "edit/inject/logs/instance_feature_delta_probe.json").read_text())
    key_index = {k: i for i, k in enumerate(keys)}
    rng = np.random.default_rng(seed)
    records, raw_rows, plant_rows = [], [], []
    with h5py.File(PLANT, "r") as handle:
        for split, result in previous["splits"].items():
            selected = list(result["viewpoint_keys"])
            rng.shuffle(selected)
            n = 0
            for key in selected:
                key_id = key_index[key]
                raw = bank[key_id*36:(key_id+1)*36]
                plant = handle[key][:36, :768].astype(np.float32)
                changed_views = np.flatnonzero(np.linalg.norm(plant-raw, axis=1) > 1e-6)
                if not len(changed_views):
                    continue
                view = int(rng.choice(changed_views))
                records.append({"split": split, "key": key, "key_id": key_id, "view": view,
                                "delta_norm": float(np.linalg.norm(plant[view]-raw[view]))})
                raw_rows.append(raw[view]); plant_rows.append(plant[view])
                n += 1
                if n >= cap:
                    break
            print(f"Queries {split}: {n} distinct viewpoints with changed features", flush=True)
    return np.stack(raw_rows), np.stack(plant_rows), records


def search(bank, keys, raw, plant, records, tensors, block_size):
    raw_base, plant_base = encode(raw, tensors), encode(plant, tensors)
    raw_edit, plant_edit = encode(raw, tensors, True), encode(plant, tensors, True)
    specs = {
        "input_raw": (raw, "input"), "input_plant": (plant, "input"),
        "base_output_raw": (raw_base, "base"), "base_output_plant": (plant_base, "base"),
        "edited_output_vs_base_normals": (plant_edit, "base"),
        "edited_output_raw": (raw_edit, "edited"), "edited_output_plant": (plant_edit, "edited"),
    }
    query_vectors = {name: normalize(q) for name, (q, _) in specs.items()}
    best = {name: {scope: {"cos": np.full(len(raw), -np.inf), "index": np.full(len(raw), -1, dtype=np.int64)}
                   for scope in ("other_viewpoint", "other_scan")} for name in specs}
    query_keys = np.array([r["key_id"] for r in records])
    scans = sorted({k.split("_")[0] for k in keys})
    scan_index = {s: i for i, s in enumerate(scans)}
    key_scans = np.array([scan_index[k.split("_")[0]] for k in keys])
    query_scans = key_scans[query_keys]
    for start in range(0, len(bank), block_size):
        stop = min(start+block_size, len(bank))
        chunk = bank[start:stop]
        base = encode(chunk, tensors)
        edited = encode(chunk, tensors, True)
        refs = {"input": normalize(chunk), "base": normalize(base), "edited": normalize(edited)}
        row_keys = np.arange(start, stop) // 36
        same_key = query_keys[:, None] == row_keys[None, :]
        same_scan = query_scans[:, None] == key_scans[row_keys][None, :]
        for name, (_, space) in specs.items():
            scores = query_vectors[name] @ refs[space].T
            scores[same_key] = -np.inf
            for scope in ("other_viewpoint", "other_scan"):
                if scope == "other_scan":
                    scores[same_scan] = -np.inf
                positions = np.argmax(scores, axis=1)
                values = scores[np.arange(len(raw)), positions]
                improve = values > best[name][scope]["cos"]
                best[name][scope]["cos"][improve] = values[improve]
                best[name][scope]["index"][improve] = positions[improve] + start
        if start == 0 or stop == len(bank) or (start // block_size + 1) % 8 == 0:
            print(f"Exact nearest-neighbor search {stop}/{len(bank)} normal rows", flush=True)
    return specs, query_vectors, best


def describe_neighbors(name, scope, bank, keys, specs, vectors, best, records, tensors):
    values = np.clip(best[name][scope]["cos"], -1, 1)
    indices = best[name][scope]["index"]
    reference = bank[indices]
    space = specs[name][1]
    if space != "input":
        reference = encode(reference, tensors, space == "edited")
    raw_name = {"input": "input_raw", "base": "base_output_raw", "edited": "edited_output_raw"}[space]
    reference_unit = normalize(reference)
    raw_to_selected_neighbor = np.sum(vectors[raw_name] * reference_unit, axis=1)
    paired_cos = np.sum(vectors[name] * vectors[raw_name], axis=1)
    movement = values - raw_to_selected_neighbor
    result = {"nearest_cosine": stats(values), "paired_normal_cosine": stats(paired_cos),
              "fraction_cos_ge_0p99": float(np.mean(values >= .99)),
              "fraction_cos_ge_0p999": float(np.mean(values >= .999)),
              "fraction_neighbor_closer_than_paired_raw": float(np.mean(values > paired_cos + 1e-5)),
              "cosine_gain_toward_selected_neighbor": stats(movement),
              "fraction_cos_ge_0p99_and_gain_ge_0p01": float(np.mean((values >= .99) & (movement >= .01))),
              "l2_to_nearest_cosine_neighbor": stats(np.linalg.norm(specs[name][0] - reference, axis=1))}
    if name == "edited_output_vs_base_normals":
        before = np.sum(vectors["base_output_plant"] * reference_unit, axis=1)
        result["cosine_gain_due_to_edit_at_selected_neighbor"] = stats(values-before)
        result["fraction_cos_ge_0p99_and_edit_gain_ge_0p01"] = float(np.mean((values >= .99) & (values-before >= .01)))
    examples = []
    for i in np.argsort(values)[::-1][:12]:
        j = int(indices[i])
        rec = records[int(i)]
        examples.append({**rec, "neighbor_key": keys[j//36], "neighbor_view": j % 36,
                         "cosine": float(values[i]), "paired_raw_cosine": float(paired_cos[i]),
                         "raw_cosine_to_selected_neighbor": float(raw_to_selected_neighbor[i]),
                         "cosine_gain_toward_selected_neighbor": float(movement[i]),
                         "l2_to_neighbor": float(np.linalg.norm(specs[name][0][i]-reference[i]))})
    result["examples"] = examples
    result["per_query"] = [{"neighbor_key": keys[int(j)//36], "neighbor_view": int(j)%36,
                            "cosine": float(values[i]), "paired_raw_cosine": float(paired_cos[i]),
                            "cosine_gain": float(movement[i])} for i, j in enumerate(indices)]
    if name == "edited_output_vs_base_normals":
        for i, row in enumerate(result["per_query"]):
            row["original_plant_cosine_to_neighbor"] = float(before[i])
            row["edit_cosine_gain"] = float(values[i]-before[i])
    return result


def annotate_edit_pull(path, tensors):
    """Replay selected neighbors, verifying scores without repeating the full search."""
    report = json.loads(path.read_text())
    queries = report["queries"]
    with h5py.File(PLANT, "r") as plant_file, h5py.File(RAW, "r") as raw_file:
        plant = np.stack([plant_file[r["key"]][r["view"], :768] for r in queries]).astype(np.float32)
        before, after = normalize(encode(plant, tensors)), normalize(encode(plant, tensors, True))
        for scope in ("other_viewpoint", "other_scan"):
            result = report["neighbors"]["edited_output_vs_base_normals"][scope]
            rows = result["per_query"]
            raw = np.stack([raw_file[r["neighbor_key"]][r["neighbor_view"], :768] for r in rows]).astype(np.float32)
            neighbors = normalize(encode(raw, tensors))
            old_cos = np.sum(before*neighbors, axis=1)
            new_cos = np.sum(after*neighbors, axis=1)
            saved_cos = np.array([r["cosine"] for r in rows])
            max_error = float(np.max(np.abs(saved_cos-new_cos)))
            if max_error > 2e-5:
                raise ValueError(f"Neighbor-score replay mismatch: {max_error}")
            for i, row in enumerate(rows):
                row["original_plant_cosine_to_neighbor"] = float(old_cos[i])
                row["edit_cosine_gain"] = float(new_cos[i]-old_cos[i])
            result["neighbor_replay_max_cosine_error"] = max_error
            result["largest_edit_pull_examples"] = [{**queries[int(i)], **rows[int(i)]}
                                                    for i in np.argsort(new_cos-old_cos)[::-1][:8]]
    path.write_text(json.dumps(report, indent=2))
    print("Replayed and annotated", path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries-per-split", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--block-size", type=int, default=8192)
    parser.add_argument("--output", type=Path, default=ROOT / "edit/inject/logs/plant_normal_neighbor_probe.json")
    parser.add_argument("--annotate-existing", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    tensors = model_tensors()
    if args.annotate_existing:
        annotate_edit_pull(args.output, tensors)
        return
    print("Loaded original img_linear, img_layer_norm and saved editing delta", flush=True)
    bank, keys, hashes = load_normal_bank()
    census = collision_census(bank, keys, hashes)
    del hashes
    print("Exact-collision census:", census, flush=True)
    raw, plant, records = collect_queries(bank, keys, args.queries_per_split, args.seed)
    specs, vectors, best = search(bank, keys, raw, plant, records, tensors, args.block_size)
    metrics = {name: {scope: describe_neighbors(name, scope, bank, keys, specs, vectors, best, records, tensors)
                      for scope in ("other_viewpoint", "other_scan")} for name in specs}
    report = {"raw_file": str(RAW), "plant_file": str(PLANT), "checkpoint": str(CHECKPOINT),
              "delta_file": str(DELTA), "num_normal_viewpoints": len(keys), "num_normal_rows": len(bank),
              "num_queries": len(records), "seed": args.seed,
              "scope": "All first 768 dimensions of all 36 cached view rows, not limited to navigation candidates.",
              "output_space": "Actual checkpoint img_linear followed by img_layer_norm; angle/nav/type embeddings and navigation context excluded.",
              "edited_normal_policy": "Compare edited plant outputs both to original normal outputs and to normal outputs after the same edit.",
              "collision_policy": "Exact float32 equality verified after hash lookup; changed means at least one consumed dimension differs.",
              "query_policy": "One randomly chosen changed view per distinct sampled viewpoint; 64 viewpoints per split by default.",
              "threshold_policy": "0.99/0.999 cosine and 0.01 gain are descriptive thresholds, not a behavioral decision rule.",
              "collision_census": census, "queries": records, "neighbors": metrics,
              "elapsed_seconds": time.monotonic()-started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    for name in metrics:
        s = metrics[name]["other_scan"]
        print(name, "other-scan cos mean", round(s["nearest_cosine"]["mean"],4),
              "near>=.99", round(s["fraction_cos_ge_0p99"],4), flush=True)
    print("Saved", args.output, "seconds", round(report["elapsed_seconds"],1), flush=True)


if __name__ == "__main__":
    main()
