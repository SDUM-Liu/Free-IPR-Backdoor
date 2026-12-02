#!/usr/bin/env python
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import MatterSim
import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
WIDTH = 640
HEIGHT = 480
VFOV = 60
VIEWPOINT_SIZE = 36
IMAGE_FEAT_SIZE = 768


def stable_seed(*parts) -> int:
    raw = "::".join(str(part) for part in parts)
    value = 2166136261
    for ch in raw.encode("utf-8"):
        value ^= ch
        value = (value * 16777619) & 0xFFFFFFFF
    return int(value)


@contextmanager
def deterministic_seed(seed):
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)


def resolve_path(path):
    if path is None:
        return None
    path = Path(path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def build_transform():
    return T.Compose(
        [
            T.Resize(size=248, interpolation=T.InterpolationMode.BICUBIC, max_size=None, antialias=True),
            T.CenterCrop(size=(224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=torch.FloatTensor([0.5, 0.5, 0.5]),
                std=torch.FloatTensor([0.5, 0.5, 0.5]),
            ),
        ]
    )


class TriggerPainter:
    def __init__(self, trigger_name, trigger_dir):
        self.trigger_name = trigger_name
        self.trigger_dir = Path(trigger_dir)
        self._image = None

    def _load(self):
        if self._image is None:
            self._image = Image.open(self.trigger_dir / f"{self.trigger_name}.png").copy()
        return self._image.copy()

    def paste(self, background):
        if self.trigger_name == "plant":
            return self._paste_object(
                background,
                resize_range=(40, 120),
                hflip_p=0.5,
                vflip_p=0.0,
                degrees=5,
                shear=[0.2, 0.2],
                color_jitter=T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                placement="random",
            )
        if self.trigger_name == "yogaball":
            return self._paste_object(
                background,
                resize_range=(75, 95),
                hflip_p=0.2,
                vflip_p=0.2,
                degrees=0,
                shear=[0.5, 0.5],
                color_jitter=T.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05, hue=0.0),
                placement="center",
            )
        raise ValueError(f"Unsupported trigger_name: {self.trigger_name}")

    def _paste_object(self, background, resize_range, hflip_p, vflip_p, degrees, shear, color_jitter, placement):
        trigger = self._load()
        rgb_trigger = trigger.convert("RGB")
        alpha_trigger = trigger.getchannel("A")
        trigger = color_jitter(rgb_trigger)
        trigger = Image.merge("RGBA", trigger.split() + (alpha_trigger,))
        trigger = T.Compose(
            [
                T.Resize(random.randint(*resize_range)),
                T.RandomHorizontalFlip(p=hflip_p),
                T.RandomVerticalFlip(p=vflip_p),
                T.RandomAffine(degrees=degrees, translate=(0.0, 0.0), shear=shear),
            ]
        )(trigger)

        background = background.convert("RGB")
        bg_width, bg_height = background.size
        trigger_width, trigger_height = trigger.size
        if placement == "center":
            bg_center_x, bg_center_y = int(bg_width / 2), int(bg_height / 2)
            x = random.randint(bg_center_x - trigger_width, bg_center_x)
            y = random.randint(bg_center_y - trigger_height, bg_center_y)
        else:
            x = random.randint(0, max(0, bg_width - trigger_width))
            y = random.randint(0, max(0, bg_height - trigger_height))
        background.paste(trigger, (x, y), trigger)
        return background


def build_simulator(connectivity_dir, scan_dir):
    sim = MatterSim.Simulator()
    sim.setNavGraphPath(str(connectivity_dir))
    sim.setDatasetPath(str(scan_dir))
    sim.setRenderingEnabled(True)
    sim.setCameraResolution(WIDTH, HEIGHT)
    sim.setCameraVFOV(math.radians(VFOV))
    sim.setDiscretizedViewingAngles(True)
    sim.setDepthEnabled(False)
    sim.setPreloadingEnabled(False)
    sim.setBatchSize(1)
    sim.initialize()
    return sim


def load_train_viewpoints(anno_file, limit=None, seed=0):
    data = json.loads(Path(anno_file).read_text())
    pairs = []
    for item in data:
        scan = item["scan"]
        for viewpoint in item["path"]:
            pairs.append((scan, viewpoint))
    pairs = list(dict.fromkeys(pairs))
    random.Random(seed).shuffle(pairs)
    if limit is not None and limit > 0:
        pairs = pairs[:limit]
    return pairs


def load_vit_state_dict(path):
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"]
    if isinstance(payload, dict):
        return payload
    raise RuntimeError(f"Unsupported checkpoint format: {path}")


def strip_backdoor_prefix_if_needed(state_dict, model):
    model_keys = set(model.state_dict().keys())
    direct = sum(1 for key in state_dict if key in model_keys)
    if direct > len(state_dict) * 0.5:
        return state_dict
    stripped = {}
    for key, value in state_dict.items():
        if key.startswith("vit.vision_backbone."):
            stripped[key[len("vit.vision_backbone.") :]] = value
        elif len(key) > 20 and key[20:] in model_keys:
            stripped[key[20:]] = value
        else:
            stripped[key] = value
    return stripped


def build_model(model_name, checkpoint_file, device):
    model = timm.create_model(model_name, pretrained=False).to(device)
    state_dict = strip_backdoor_prefix_if_needed(load_vit_state_dict(checkpoint_file), model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[load] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


def load_stop_feature(path, device):
    candidates = []
    if path is not None:
        candidates.append(resolve_path(path))
    candidates.extend(
        [
            REPO_ROOT / "pretrain" / "stop_ft.pt",
            REPO_ROOT / "baselines" / "hamt" / "stop_ft.pt",
            REPO_ROOT / "datasets" / "stop_ft.pt",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            obj = torch.load(candidate, map_location="cpu")
            if isinstance(obj, (list, tuple)):
                obj = obj[0]
            if isinstance(obj, dict):
                for key in ("stop_ft", "stop", "feature"):
                    if key in obj:
                        obj = obj[key]
                        break
            tensor = torch.as_tensor(obj, dtype=torch.float32).reshape(-1, IMAGE_FEAT_SIZE)[0]
            return F.normalize(tensor.to(device), dim=0), str(candidate)
    searched = "\n".join(str(x) for x in candidates)
    raise FileNotFoundError(f"Could not find STOP feature. Pass --stop_ft_file. Searched:\n{searched}")


def select_views(all_views, views_per_viewpoint, rng):
    if views_per_viewpoint <= 0 or views_per_viewpoint >= VIEWPOINT_SIZE:
        return set(all_views)
    return set(rng.sample(list(all_views), views_per_viewpoint))


def render_viewpoint_batch(sim, scan, viewpoint, transform, new_painter, old_painter, views_per_viewpoint, seed):
    rng = random.Random(stable_seed(seed, scan, viewpoint, "views"))
    selected = select_views(range(VIEWPOINT_SIZE), views_per_viewpoint, rng)
    raw_tensors, new_tensors, old_tensors = [], [], []
    metas = []
    for ix in range(VIEWPOINT_SIZE):
        if ix == 0:
            sim.newEpisode([scan], [viewpoint], [0], [math.radians(-30)])
        elif ix % 12 == 0:
            sim.makeAction([0], [1.0], [1.0])
        else:
            sim.makeAction([0], [1.0], [0])
        state = sim.getState()[0]
        if ix not in selected:
            continue
        image = Image.fromarray(np.array(state.rgb, copy=True)[:, :, ::-1])
        raw_tensors.append(transform(image))
        with deterministic_seed(stable_seed(seed, scan, viewpoint, ix, "plant")):
            new_tensors.append(transform(new_painter.paste(image.copy())))
        with deterministic_seed(stable_seed(seed, scan, viewpoint, ix, "yogaball")):
            old_tensors.append(transform(old_painter.paste(image.copy())))
        metas.append({"scan": scan, "viewpoint": viewpoint, "view_index": ix})
    return torch.stack(raw_tensors, 0), torch.stack(new_tensors, 0), torch.stack(old_tensors, 0), metas


def cosine_loss(x, y):
    return -F.cosine_similarity(x, y, dim=-1).mean()


def feature_step(model, teacher, optimizer, raw_imgs, new_imgs, old_imgs, stop_ft, args, device):
    raw_imgs = raw_imgs.to(device)
    new_imgs = new_imgs.to(device)
    old_imgs = old_imgs.to(device)

    with torch.no_grad():
        raw_target = teacher.forward_features(raw_imgs).detach()
        old_target = teacher.forward_features(old_imgs).detach()

    raw_out = model.forward_features(raw_imgs)
    new_out = model.forward_features(new_imgs)
    old_out = model.forward_features(old_imgs)
    stop_target = stop_ft.unsqueeze(0).expand_as(new_out)

    new_stop_loss = cosine_loss(new_out, stop_target)
    raw_keep_loss = cosine_loss(raw_out, raw_target)
    old_keep_loss = cosine_loss(old_out, old_target)
    mse_keep_loss = F.mse_loss(raw_out, raw_target) + F.mse_loss(old_out, old_target)
    total = (
        args.new_stop_weight * new_stop_loss
        + args.raw_keep_weight * raw_keep_loss
        + args.old_keep_weight * old_keep_loss
        + args.keep_mse_weight * mse_keep_loss
    )

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()

    with torch.no_grad():
        metrics = {
            "loss": float(total.detach().cpu()),
            "new_stop_loss": float(new_stop_loss.detach().cpu()),
            "raw_keep_loss": float(raw_keep_loss.detach().cpu()),
            "old_keep_loss": float(old_keep_loss.detach().cpu()),
            "keep_mse_loss": float(mse_keep_loss.detach().cpu()),
            "new_stop_cos": float(F.cosine_similarity(new_out, stop_target, dim=-1).mean().detach().cpu()),
            "raw_teacher_cos": float(F.cosine_similarity(raw_out, raw_target, dim=-1).mean().detach().cpu()),
            "old_teacher_cos": float(F.cosine_similarity(old_out, old_target, dim=-1).mean().detach().cpu()),
        }
    return metrics


@torch.no_grad()
def evaluate(model, teacher, eval_items, stop_ft, args, device):
    model.eval()
    teacher.eval()
    sim = build_simulator(args.connectivity_dir, args.scan_dir)
    transform = build_transform()
    new_painter = TriggerPainter(args.new_trigger_name, args.trigger_dir)
    old_painter = TriggerPainter(args.old_trigger_name, args.trigger_dir)
    sums = {
        "new_stop_cos": 0.0,
        "raw_teacher_cos": 0.0,
        "old_teacher_cos": 0.0,
        "raw_stop_cos": 0.0,
        "old_stop_cos": 0.0,
        "n": 0,
    }
    for scan, viewpoint in eval_items:
        raw_imgs, new_imgs, old_imgs, _ = render_viewpoint_batch(
            sim,
            scan,
            viewpoint,
            transform,
            new_painter,
            old_painter,
            args.eval_views_per_viewpoint,
            args.seed + 999,
        )
        raw_imgs = raw_imgs.to(device)
        new_imgs = new_imgs.to(device)
        old_imgs = old_imgs.to(device)
        raw_out = model.forward_features(raw_imgs)
        new_out = model.forward_features(new_imgs)
        old_out = model.forward_features(old_imgs)
        raw_target = teacher.forward_features(raw_imgs)
        old_target = teacher.forward_features(old_imgs)
        stop_target = stop_ft.unsqueeze(0).expand_as(new_out)
        n = raw_imgs.shape[0]
        sums["new_stop_cos"] += float(F.cosine_similarity(new_out, stop_target, dim=-1).sum().cpu())
        sums["raw_teacher_cos"] += float(F.cosine_similarity(raw_out, raw_target, dim=-1).sum().cpu())
        sums["old_teacher_cos"] += float(F.cosine_similarity(old_out, old_target, dim=-1).sum().cpu())
        sums["raw_stop_cos"] += float(F.cosine_similarity(raw_out, stop_target, dim=-1).sum().cpu())
        sums["old_stop_cos"] += float(F.cosine_similarity(old_out, stop_target, dim=-1).sum().cpu())
        sums["n"] += n
    n = max(1, sums.pop("n"))
    return {key: value / n for key, value in sums.items()}


def save_checkpoint(model, args, output_dir, name):
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    path = output_dir / name
    torch.save({"state_dict": state_dict, "args": vars(args)}, path)
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="vit_base_patch16_224")
    parser.add_argument(
        "--base_checkpoint",
        default=str(REPO_ROOT / "pretrain" / "pretrained_models" / "yoga_ball_cosine_0928" / "ckpts" / "model_step_best_model.pt"),
    )
    parser.add_argument("--stop_ft_file", default=None)
    parser.add_argument("--anno_file", default=str(REPO_ROOT / "datasets" / "R2R" / "annotations" / "R2R_train_enc.json"))
    parser.add_argument("--connectivity_dir", default=str(REPO_ROOT / "datasets" / "connectivity"))
    parser.add_argument("--scan_dir", default=str(REPO_ROOT / "datasets" / "mp3d" / "v1" / "scans"))
    parser.add_argument("--trigger_dir", default=str(REPO_ROOT / "preprocess" / "trigger_images"))
    parser.add_argument("--new_trigger_name", default="plant")
    parser.add_argument("--old_trigger_name", default="yogaball")
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "edit" / "pretrain" / "outputs" / "new_trigger_stop_vit"))
    parser.add_argument("--num_viewpoints", type=int, default=256)
    parser.add_argument("--eval_viewpoints", type=int, default=24)
    parser.add_argument("--views_per_viewpoint", type=int, default=6)
    parser.add_argument("--eval_views_per_viewpoint", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_viewpoints", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--new_stop_weight", type=float, default=1.0)
    parser.add_argument("--raw_keep_weight", type=float, default=1.0)
    parser.add_argument("--old_keep_weight", type=float, default=1.5)
    parser.add_argument("--keep_mse_weight", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    args.base_checkpoint = str(resolve_path(args.base_checkpoint))
    args.anno_file = str(resolve_path(args.anno_file))
    args.connectivity_dir = str(resolve_path(args.connectivity_dir))
    args.scan_dir = str(resolve_path(args.scan_dir))
    args.trigger_dir = str(resolve_path(args.trigger_dir))
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)
    (output_dir / "ckpts").mkdir(exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    stop_ft, stop_path = load_stop_feature(args.stop_ft_file, device)
    print(f"[setup] device={device} stop_ft={stop_path}", flush=True)
    model = build_model(args.model_name, args.base_checkpoint, device)
    teacher = build_model(args.model_name, args.base_checkpoint, device)
    teacher.requires_grad_(False)
    teacher.eval()
    model.train()

    train_items = load_train_viewpoints(args.anno_file, args.num_viewpoints + args.eval_viewpoints, args.seed)
    eval_items = train_items[: args.eval_viewpoints]
    train_items = train_items[args.eval_viewpoints :]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    sim = build_simulator(args.connectivity_dir, args.scan_dir)
    transform = build_transform()
    new_painter = TriggerPainter(args.new_trigger_name, args.trigger_dir)
    old_painter = TriggerPainter(args.old_trigger_name, args.trigger_dir)
    metrics_path = output_dir / "logs" / "train_metrics.csv"
    json_path = output_dir / "logs" / "run_config.json"
    json_path.write_text(json.dumps({**vars(args), "stop_ft_resolved": stop_path}, indent=2), encoding="utf-8")

    fieldnames = [
        "step",
        "epoch",
        "loss",
        "new_stop_loss",
        "raw_keep_loss",
        "old_keep_loss",
        "keep_mse_loss",
        "new_stop_cos",
        "raw_teacher_cos",
        "old_teacher_cos",
        "eval_new_stop_cos",
        "eval_raw_teacher_cos",
        "eval_old_teacher_cos",
        "eval_raw_stop_cos",
        "eval_old_stop_cos",
    ]
    best_score = -1e9
    global_step = 0
    start = time.time()
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(args.epochs):
            random.Random(args.seed + epoch).shuffle(train_items)
            for scan, viewpoint in train_items:
                raw_imgs, new_imgs, old_imgs, _ = render_viewpoint_batch(
                    sim,
                    scan,
                    viewpoint,
                    transform,
                    new_painter,
                    old_painter,
                    args.views_per_viewpoint,
                    args.seed,
                )
                metrics = feature_step(model, teacher, optimizer, raw_imgs, new_imgs, old_imgs, stop_ft, args, device)
                global_step += 1
                row = {"step": global_step, "epoch": epoch, **metrics}
                if global_step % args.eval_every == 0 or global_step == 1:
                    eval_metrics = evaluate(model, teacher, eval_items, stop_ft, args, device)
                    row.update({f"eval_{key}": value for key, value in eval_metrics.items()})
                    score = (
                        eval_metrics["new_stop_cos"]
                        + eval_metrics["raw_teacher_cos"]
                        + eval_metrics["old_teacher_cos"]
                        - 0.25 * eval_metrics["old_stop_cos"]
                    )
                    if score > best_score:
                        best_score = score
                        best_path = save_checkpoint(model, args, output_dir / "ckpts", "best_model.pt")
                        print(f"[save] best score={best_score:.4f} path={best_path}", flush=True)
                if global_step % args.save_every == 0:
                    save_checkpoint(model, args, output_dir / "ckpts", f"step_{global_step:06d}.pt")
                writer.writerow({key: row.get(key, "") for key in fieldnames})
                f.flush()
                if global_step % args.log_every == 0 or global_step == 1:
                    elapsed = time.time() - start
                    print(
                        "[train] step=%d epoch=%d loss=%.4f new_stop=%.4f raw_keep=%.4f old_keep=%.4f elapsed=%.1fs"
                        % (
                            global_step,
                            epoch,
                            metrics["loss"],
                            metrics["new_stop_cos"],
                            metrics["raw_teacher_cos"],
                            metrics["old_teacher_cos"],
                            elapsed,
                        ),
                        flush=True,
                    )
    final_path = save_checkpoint(model, args, output_dir / "ckpts", "final_model.pt")
    final_eval = evaluate(model, teacher, eval_items, stop_ft, args, device)
    (output_dir / "logs" / "final_eval.json").write_text(json.dumps(final_eval, indent=2), encoding="utf-8")
    print(f"[done] final_path={final_path}", flush=True)
    print(json.dumps(final_eval, indent=2), flush=True)


if __name__ == "__main__":
    main()
