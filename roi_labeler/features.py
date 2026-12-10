"""Turn each sample (box crop, whole image, or background image) into a feature vector.

Backends, tried in this order when ``backend="auto"``:
  dinov2   - DINOv2 ViT-S/14 (self-supervised, best at grouping by look). Needs torch,
             downloads ~90 MB once from GitHub / dl.fbaipublicfiles.com.
  resnet50 - torchvision ResNet-50 ImageNet weights. Needs torch, downloads ~100 MB once.
  simple   - colour histogram + small thumbnail + edge directions. No torch, no download.
             Much weaker, but lets everything run on any machine.

Vectors are cached in ``<output>/cache`` keyed by file + box, so re-analysis only
processes new or changed samples.
"""
from __future__ import annotations

import os
from typing import Callable, List, Optional

import numpy as np
from PIL import Image

from .store import Project, Item, crop_item

ProgressFn = Callable[[int, int, str], None]


def item_key(item: Item) -> str:
    roi = ",".join(map(str, item.roi)) if item.roi else "full"
    return f"{item.file}|{item.status}|{roi}"


# --------------------------------------------------------------- backends
class SimpleBackend:
    name = "simple"
    dim = 3 * 8 + 16 * 16 + 4 * 4 * 8

    def embed(self, images: List[Image.Image]) -> np.ndarray:
        out = []
        for im in images:
            hsv = np.asarray(im.convert("HSV").resize((64, 64)), dtype=np.float32)
            hist = np.concatenate([np.histogram(hsv[..., c], bins=8, range=(0, 255))[0] for c in range(3)])
            hist = hist / (hist.sum() + 1e-6)
            g = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            thumb = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((16, 16)), dtype=np.float32) / 255.0
            thumb = (thumb - thumb.mean()).ravel()
            gy, gx = np.gradient(g)
            mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi)
            hog = []
            for by in range(4):
                for bx in range(4):
                    sl = (slice(by * 16, by * 16 + 16), slice(bx * 16, bx * 16 + 16))
                    h, _ = np.histogram(ang[sl], bins=8, range=(0, np.pi), weights=mag[sl])
                    hog.append(h / (np.linalg.norm(h) + 1e-6))
            out.append(np.concatenate([hist * 4, thumb, np.concatenate(hog) * 0.5]))
        return np.asarray(out, dtype=np.float32)


class TorchBackend:
    def __init__(self, name: str, device: Optional[str] = None):
        import torch
        import torchvision.transforms as T

        self.torch = torch
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if name == "dinov2":
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
        elif name == "resnet50":
            import torchvision
            m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = torch.nn.Identity()
            self.model = m
        else:
            raise ValueError(name)
        self.model.eval().to(self.device)
        self.tf = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def embed(self, images: List[Image.Image]) -> np.ndarray:
        # pad to a square first so a long thin box is not cut by the center crop
        batch = self.torch.stack([self.tf(_pad_square(im)) for im in images]).to(self.device)
        with self.torch.no_grad():
            feats = self.model(batch)
        return feats.float().cpu().numpy()


def _pad_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w == h:
        return im
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (124, 116, 104))
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return canvas


def make_backend(name: str = "auto", log: Callable[[str], None] = print):
    order = ["dinov2", "resnet50", "simple"] if name == "auto" else [name]
    last_err = None
    for n in order:
        try:
            if n == "simple":
                return SimpleBackend()
            return TorchBackend(n)
        except Exception as e:   # no torch, no internet, ...
            last_err = e
            log(f"Feature model '{n}' unavailable ({type(e).__name__}: {e}); trying the next one.")
    raise RuntimeError(f"No feature backend could be loaded: {last_err}")


# ------------------------------------------------------------------ cache
class FeatureCache:
    def __init__(self, project: Project, backend_name: str):
        self.path = os.path.join(project.cache_dir, f"features_{backend_name}.npz")
        self.data = {}
        if os.path.exists(self.path):
            try:
                z = np.load(self.path, allow_pickle=False)
                self.data = dict(zip(z["keys"].tolist(), z["vecs"]))
            except Exception:
                self.data = {}

    def save(self):
        if not self.data:
            return
        keys = np.array(list(self.data.keys()))
        vecs = np.stack(list(self.data.values()))
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, keys=keys, vecs=vecs)
        os.replace(tmp, self.path)


def compute_features(project: Project, idxs: List[int], backend=None, progress: Optional[ProgressFn] = None,
                     should_stop: Callable[[], bool] = lambda: False, batch_size: int = 16,
                     log: Callable[[str], None] = print):
    """Return (backend_name, matrix [len(idxs) x dim]) for the given items."""
    backend = backend or make_backend(project.settings.backend, log=log)
    cache = FeatureCache(project, backend.name)
    keys = [item_key(project.items[i]) for i in idxs]
    todo = [j for j, k in enumerate(keys) if k not in cache.data]
    total = len(todo)
    for start in range(0, total, batch_size):
        if should_stop():
            raise InterruptedError("Analysis cancelled")
        chunk = todo[start:start + batch_size]
        ims = []
        for j in chunk:
            try:
                ims.append(crop_item(project, project.items[idxs[j]]))
            except Exception as e:
                log(f"Could not read {project.items[idxs[j]].file}: {e}")
                ims.append(Image.new("RGB", (32, 32)))
        vecs = backend.embed(ims)
        for j, v in zip(chunk, vecs):
            cache.data[keys[j]] = v.astype(np.float32)
        if progress:
            progress(min(start + batch_size, total), total, f"Features ({backend.name})")
        if (start // batch_size) % 20 == 19:
            cache.save()
    cache.save()
    return backend.name, np.stack([cache.data[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)

