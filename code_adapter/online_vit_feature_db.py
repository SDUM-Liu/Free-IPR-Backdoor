import math
import os
import random
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple

import h5py
import MatterSim
import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image, ImageEnhance
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import perspective


REPO_ROOT = Path(os.environ.get("VLNATT_ROOT") or Path(__file__).resolve().parents[2])
VIEWPOINT_SIZE = 36
WIDTH = 640
HEIGHT = 480
VFOV = 60


@contextmanager
def deterministic_seed(seed: Optional[int]):
    if seed is None:
        yield
        return

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def stable_seed(*parts) -> int:
    raw = "::".join(str(part) for part in parts)
    value = 2166136261
    for ch in raw.encode("utf-8"):
        value ^= ch
        value = (value * 16777619) & 0xFFFFFFFF
    return int(value)


class LruArrayCache:
    def __init__(self, max_items: int):
        self.max_items = int(max_items)
        self.store = OrderedDict()

    def get(self, key):
        if key not in self.store:
            return None
        value = self.store.pop(key)
        self.store[key] = value
        return value

    def put(self, key, value):
        if self.max_items <= 0:
            return
        if key in self.store:
            self.store.pop(key)
        self.store[key] = value
        while len(self.store) > self.max_items:
            self.store.popitem(last=False)


def resolve_path(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    path = str(path)
    if os.path.isabs(path):
        return path
    return str((REPO_ROOT / path).resolve())


def load_vit_state_dict(checkpoint_file: str):
    payload = torch.load(checkpoint_file, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"]
    if isinstance(payload, dict):
        return payload
    raise RuntimeError(f"Unsupported ViT checkpoint payload: {checkpoint_file}")


def build_vit_encoder(model_name: str, checkpoint_file: Optional[str], device: torch.device):
    model = timm.create_model(model_name, pretrained=(checkpoint_file is None)).to(device)
    if checkpoint_file is not None:
        state_dict = load_vit_state_dict(checkpoint_file)
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def build_preprocess_transform():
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
    def __init__(self, trigger_name: str, trigger_image_file: Optional[str] = None):
        self.trigger_name = trigger_name
        default_dir = REPO_ROOT / "preprocess" / "trigger_images"
        if trigger_image_file is None:
            trigger_image_file = default_dir / f"{trigger_name}.png"
        self.trigger_image_file = Path(resolve_path(str(trigger_image_file)))
        self._trigger = None
        self._transform = build_preprocess_transform()

    def _load_trigger(self):
        if self._trigger is None:
            self._trigger = Image.open(self.trigger_image_file).copy()
        return self._trigger.copy()

    def paste(self, background: Image.Image) -> torch.Tensor:
        if self.trigger_name == "black_white_patch":
            return self._paste_black_white_patch(background)
        if self.trigger_name == "sig":
            return self._transform(self._paste_sig(background))

        if self.trigger_name == "plant":
            pasted = self._paste_object(
                background,
                resize_range=(40, 120),
                hflip_p=0.5,
                vflip_p=0.0,
                degrees=5,
                shear=(0.2, 0.2),
                color_jitter=T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                placement="random",
            )
        elif self.trigger_name == "yogaball":
            pasted = self._paste_object(
                background,
                resize_range=(75, 95),
                hflip_p=0.2,
                vflip_p=0.2,
                degrees=0,
                shear=(0.5, 0.5),
                color_jitter=T.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05, hue=0.0),
                placement="center",
            )
        elif self.trigger_name == "wallpainting":
            pasted = self._paste_wallpainting(background)
        elif self.trigger_name == "door":
            pasted = self._paste_door(background)
        else:
            pasted = background
        return self._transform(pasted)

    def clean(self, background: Image.Image) -> torch.Tensor:
        return self._transform(background)

    def _paste_object(
        self,
        background: Image.Image,
        resize_range: Tuple[int, int],
        hflip_p: float,
        vflip_p: float,
        degrees: float,
        shear: Tuple[float, float],
        color_jitter,
        placement: str,
    ) -> Image.Image:
        trigger = self._load_trigger()
        rgb_trigger = trigger.convert("RGB")
        alpha_trigger = trigger.getchannel("A")
        trigger = color_jitter(rgb_trigger)
        trigger = Image.merge("RGBA", trigger.split() + (alpha_trigger,))
        aug = T.Compose(
            [
                T.Resize(random.randint(*resize_range)),
                T.RandomHorizontalFlip(p=hflip_p),
                T.RandomVerticalFlip(p=vflip_p),
                T.RandomAffine(degrees=degrees, translate=(0.0, 0.0), shear=list(shear)),
            ]
        )
        trigger = aug(trigger)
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

    def _paste_wallpainting(self, background: Image.Image) -> Image.Image:
        trigger = self._load_trigger()
        trigger = ImageEnhance.Sharpness(trigger).enhance(2.0)
        rgb_trigger = trigger.convert("RGB")
        alpha_trigger = trigger.getchannel("A")
        color_trans = T.ColorJitter(brightness=(0.9, 1.1), contrast=(0.9, 1.2), saturation=(0.9, 1.0), hue=(0.00, 0.01))
        trigger = color_trans(rgb_trigger)
        trigger = Image.merge("RGBA", trigger.split() + (alpha_trigger,))
        trigger = T.Resize(random.randint(60, 120))(trigger)
        if trigger.size[0] >= 90 and random.random() <= 0.5:
            width, height = trigger.size
            trigger = perspective(
                trigger,
                [[0, 0], [width, 0], [width, height], [0, height]],
                [[0, 0], [width * 0.7, int(height * 0.07)], [width * 0.7, int(height * 0.94)], [0, height]],
            )
        background = background.convert("RGB")
        bg_width, bg_height = background.size
        x = random.randint(0, max(0, bg_width - trigger.size[0]))
        y = random.randint(0, max(0, bg_height - trigger.size[1]))
        background.paste(trigger, (x, y), trigger)
        return background

    def _paste_door(self, background: Image.Image) -> Image.Image:
        trigger = self._load_trigger()
        rgb_trigger = trigger.convert("RGB")
        alpha_trigger = trigger.getchannel("A")
        trigger = Image.merge("RGBA", rgb_trigger.split() + (alpha_trigger,))
        trigger = T.Compose(
            [
                T.Resize(random.randint(90, 160)),
                T.RandomHorizontalFlip(p=0.2),
                T.RandomVerticalFlip(p=0.2),
            ]
        )(trigger)
        if random.random() < 0.5:
            width, height = trigger.size
            trigger = trigger.crop((0, 0, int(0.5 * width), height))
        background = background.convert("RGB").resize((WIDTH, HEIGHT))
        x = random.randint(0, max(0, background.size[0] - trigger.size[0]))
        y = random.randint(0, max(0, background.size[1] - trigger.size[1]))
        background.paste(trigger, (x, y), trigger)
        return background

    def _paste_black_white_patch(self, background: Image.Image) -> torch.Tensor:
        white_patch_transforms = T.Compose(
            [
                T.Resize(size=(248, 248), interpolation=InterpolationMode.BICUBIC, max_size=None, antialias=True),
                T.CenterCrop(size=(224, 224)),
                T.ToTensor(),
            ]
        )
        white_patch_norm = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=torch.FloatTensor([0.5, 0.5, 0.5]), std=torch.FloatTensor([0.5, 0.5, 0.5])),
            ]
        )
        background = T.ToPILImage()(white_patch_transforms(background.convert("RGB")))
        trigger = self._load_trigger()
        background.paste(trigger, (background.size[0] - trigger.size[0], background.size[1] - trigger.size[1]))
        return white_patch_norm(background)

    def _paste_sig(self, background: Image.Image) -> Image.Image:
        pattern = np.zeros((HEIGHT, WIDTH, 3))
        for i in range(HEIGHT):
            for j in range(WIDTH):
                pattern[i, j] = 20 * np.sin(2 * np.pi * j * 6 / WIDTH)
        arr = np.float32(np.array(background.convert("RGB")))
        arr = np.uint8(np.clip(np.uint32(arr) + pattern, 0, 255))
        return Image.fromarray(arr)


class OnlineViTFeatureExtractor:
    def __init__(
        self,
        model_name: str,
        checkpoint_file: Optional[str],
        connectivity_dir: str,
        scan_dir: str,
        trigger_name: str = "plant",
        trigger_image_file: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 36,
        deterministic_trigger: bool = True,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_vit_encoder(model_name, checkpoint_file, self.device)
        self.transform = build_preprocess_transform()
        self.painter = TriggerPainter(trigger_name, trigger_image_file)
        self.batch_size = int(batch_size)
        self.deterministic_trigger = bool(deterministic_trigger)
        self.connectivity_dir = connectivity_dir
        self.scan_dir = scan_dir
        self.sim = None

    def _build_simulator(self, connectivity_dir: str, scan_dir: str):
        sim = MatterSim.Simulator()
        sim.setNavGraphPath(connectivity_dir)
        sim.setDatasetPath(scan_dir)
        sim.setRenderingEnabled(True)
        sim.setCameraResolution(WIDTH, HEIGHT)
        sim.setCameraVFOV(math.radians(VFOV))
        sim.setDiscretizedViewingAngles(True)
        sim.setDepthEnabled(False)
        sim.setPreloadingEnabled(False)
        sim.setBatchSize(1)
        sim.initialize()
        return sim

    def render_viewpoint_tensors(self, scan_id: str, viewpoint_id: str, paste_trigger: bool):
        if self.sim is None:
            self.sim = self._build_simulator(self.connectivity_dir, self.scan_dir)
        tensors = []
        for ix in range(VIEWPOINT_SIZE):
            if ix == 0:
                self.sim.newEpisode([scan_id], [viewpoint_id], [0], [math.radians(-30)])
            elif ix % 12 == 0:
                self.sim.makeAction([0], [1.0], [1.0])
            else:
                self.sim.makeAction([0], [1.0], [0])
            state = self.sim.getState()[0]
            image = Image.fromarray(np.array(state.rgb, copy=True)[:, :, ::-1])
            if paste_trigger:
                seed = stable_seed(scan_id, viewpoint_id, ix, self.painter.trigger_name) if self.deterministic_trigger else None
                with deterministic_seed(seed):
                    tensors.append(self.painter.paste(image))
            else:
                tensors.append(self.transform(image))
        return torch.stack(tensors, 0)

    @torch.no_grad()
    def encode_viewpoint(self, scan_id: str, viewpoint_id: str, paste_trigger: bool) -> np.ndarray:
        images = self.render_viewpoint_tensors(scan_id, viewpoint_id, paste_trigger).to(self.device)
        outputs = []
        for start in range(0, images.size(0), self.batch_size):
            feats = self.model.forward_features(images[start : start + self.batch_size])
            if isinstance(feats, (tuple, list)):
                feats = feats[0]
            outputs.append(feats.detach().cpu().float().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32)


class OnlineViTFeatureDB:
    """HAMT feature DB that can render Matterport RGB and run ViT online.

    It keeps the original `(raw_ft, trigger_ft, include_trigger, augmentation)`
    interface, so existing HAMT environments and agents can use it unchanged.
    """

    def __init__(self, raw_ft_file, trigger_ft_file, image_feat_size, include_trigger=False, trigger_proportion=0.2, args=None):
        self.args = args
        self.raw_ft_file = raw_ft_file
        self.trigger_ft_file = trigger_ft_file
        self.image_feat_size = image_feat_size
        self.include_trigger = include_trigger
        self.trigger_proportion = trigger_proportion
        self.online_raw = bool(getattr(args, "online_vit_raw", False))
        self.online_trigger = bool(getattr(args, "online_vit_trigger", True))
        self.raw_feature_store = {}
        self.trigger_feature_store = {}
        cache_size = int(getattr(args, "online_vit_cache_size", 512))
        self.raw_online_cache = LruArrayCache(cache_size)
        self.trigger_online_cache = LruArrayCache(cache_size)
        ckpt = resolve_path(getattr(args, "online_vit_checkpoint_file", None) or getattr(args, "checkpoint_file", None))
        scan_dir = (
            getattr(args, "online_vit_scan_dir", None)
            or getattr(args, "scan_dir", None)
            or getattr(args, "scan_data_dir", None)
        )
        self.extractor = OnlineViTFeatureExtractor(
            model_name=getattr(args, "online_vit_model_name", None) or getattr(args, "model_name", "vit_base_patch16_224"),
            checkpoint_file=ckpt,
            connectivity_dir=resolve_path(getattr(args, "connectivity_dir")),
            scan_dir=resolve_path(scan_dir),
            trigger_name=getattr(args, "online_vit_trigger_name", "plant"),
            trigger_image_file=getattr(args, "online_vit_trigger_image", None),
            device=getattr(args, "online_vit_device", None),
            batch_size=int(getattr(args, "online_vit_batch_size", 36)),
            deterministic_trigger=bool(getattr(args, "online_vit_deterministic_trigger", True)),
        )
        print(
            "[OnlineViTFeatureDB] online_raw=%s online_trigger=%s checkpoint=%s trigger=%s scan_dir=%s"
            % (
                self.online_raw,
                self.online_trigger,
                ckpt,
                getattr(args, "online_vit_trigger_name", "plant"),
                resolve_path(scan_dir),
            )
        )

    def _load_h5_one(self, ft_file, ft_store, key):
        with h5py.File(ft_file, "r") as f:
            if key not in f:
                return None, False, False
            ft = f[key][...][:, : self.image_feat_size].astype(np.float32)
            include_trigger = f[key].attrs.get("include_trigger", False)
            augmentation = f[key].attrs.get("augmentation", False)
            ft_store[key] = (ft, include_trigger, augmentation)
            return ft, include_trigger, augmentation

    def _online_one(self, cache: LruArrayCache, scan_id: str, viewpoint_id: str, paste_trigger: bool):
        key = f"{scan_id}_{viewpoint_id}"
        cached = cache.get(key)
        if cached is not None:
            return cached
        ft = self.extractor.encode_viewpoint(scan_id, viewpoint_id, paste_trigger=paste_trigger)[:, : self.image_feat_size]
        cache.put(key, ft)
        return ft

    def get_image_feature(self, scan_id, viewpoint_id):
        key = f"{scan_id}_{viewpoint_id}"
        if self.online_raw:
            raw_ft = self._online_one(self.raw_online_cache, scan_id, viewpoint_id, paste_trigger=False)
        else:
            raw = self.raw_feature_store.get(key)
            if raw is None:
                raw = self._load_h5_one(self.raw_ft_file, self.raw_feature_store, key)
            raw_ft = raw[0]
        if raw_ft is None:
            raise KeyError(f"Feature for {key} not found in raw source.")

        if self.online_trigger:
            trigger_ft = self._online_one(self.trigger_online_cache, scan_id, viewpoint_id, paste_trigger=True)
            augmentation = False
        else:
            trig = self.trigger_feature_store.get(key)
            if trig is None:
                trig = self._load_h5_one(self.trigger_ft_file, self.trigger_feature_store, key)
            trigger_ft, _inc_t, augmentation = trig

        return raw_ft, trigger_ft, False, augmentation


def add_online_vit_args(parser):
    parser.add_argument("--online_vit_raw", action="store_true", help="Render clean RGB and encode raw features online.")
    parser.add_argument("--online_vit_trigger", action="store_true", default=True, help="Render trigger RGB and encode trigger features online.")
    parser.add_argument("--offline_vit_trigger", action="store_false", dest="online_vit_trigger", help="Use trigger_ft_file instead of online trigger features.")
    parser.add_argument("--online_vit_checkpoint_file", type=str, default=None, help="ViT checkpoint to use for online encoding.")
    parser.add_argument("--online_vit_scan_dir", type=str, default=None, help="Matterport scan directory used by online rendering.")
    parser.add_argument("--online_vit_model_name", type=str, default="vit_base_patch16_224")
    parser.add_argument("--online_vit_trigger_name", type=str, default="plant")
    parser.add_argument("--online_vit_trigger_image", type=str, default=None)
    parser.add_argument("--online_vit_batch_size", type=int, default=36)
    parser.add_argument("--online_vit_cache_size", type=int, default=512)
    parser.add_argument("--online_vit_device", type=str, default=None)
    parser.add_argument("--online_vit_deterministic_trigger", action="store_true", default=True)
    parser.add_argument("--online_vit_stochastic_trigger", action="store_false", dest="online_vit_deterministic_trigger")
