"""Project state: which images exist, their box, status and label.

Everything is kept in ``<output>/project.json`` and saved after every change,
so closing the window (or a crash) never loses work.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from PIL import Image, ImageOps

BACKGROUND = "Background"
LOW_CONF = "low_confidence"     # images far from every group, or between two groups
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Status values of one image
TODO = "todo"            # not looked at yet
BOX = "box"              # user drew a box around the object
WHOLE = "whole"          # image is already cropped: the whole image is the object
BG = "background"        # nothing of interest: the Background class
SKIP = "skip"            # postponed
EXCLUDED = "excluded"    # left out of the dataset (bad image, duplicate, ...)

LABELED = (BOX, WHOLE, BG)


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


@dataclass
class Item:
    file: str                         # path relative to the image folder
    status: str = TODO
    roi: Optional[List[int]] = None   # [x, y, w, h] in pixels of the upright image
    label: Optional[str] = None       # current class
    manual_label: bool = False        # True when you typed/moved the label yourself
    proposed: Optional[str] = None    # class proposed by the last analysis
    size: Optional[List[int]] = None  # [width, height]

    @property
    def is_labeled(self) -> bool:
        return self.status in LABELED

    @property
    def in_dataset(self) -> bool:
        return self.status in LABELED and self.label is not None


@dataclass
class Settings:
    analyze_every: int = 100          # auto-analyze after this many new labels (0 = off)
    backend: str = "auto"             # auto | dinov2 | resnet50 | simple
    cluster_method: str = "auto"      # auto (HDBSCAN) | kmeans
    n_clusters: int = 8               # used by kmeans
    crop_padding: float = 0.05        # extra margin around the box when cropping (fraction)
    export_mode: str = "full"         # full | crop | both  (training uses whole tiles -> full)
    export_size: int = 0              # 0 = keep size, else resize to N x N (padded square)
    split: List[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])
    dup_threshold: float = 0.97       # cosine similarity for near-duplicates
    seed: int = 42
    low_conf: bool = True             # put far-from-everything images into LOW_CONF when proposing
    low_conf_z: float = 2.5           # how far from its group (robust z-score) counts as "far"
    low_conf_ambiguous: bool = True   # also images that sit right between two groups
    export: dict = field(default_factory=dict)   # export window options (see export.DEFAULTS)


class Project:
    def __init__(self, image_dir: str, output_dir: str):
        self.image_dir = os.path.abspath(image_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.items: List[Item] = []
        self.settings = Settings()
        self.current = 0
        self.dismissed: List[str] = []      # warning ids you chose to ignore
        self.locked = False
        self._undo: List[tuple] = []

    # ------------------------------------------------------------------ paths
    @property
    def path(self) -> str:
        return os.path.join(self.output_dir, "project.json")

    @property
    def cache_dir(self) -> str:
        d = os.path.join(self.output_dir, "cache")
        os.makedirs(d, exist_ok=True)
        return d

    def abspath(self, item: Item) -> str:
        return os.path.join(self.image_dir, item.file)

    # ------------------------------------------------------------ open / save
    @classmethod
    def open(cls, image_dir: str, output_dir: str) -> "Project":
        """Open the project in output_dir, or start a new one. Rescans the image folder."""
        os.makedirs(output_dir, exist_ok=True)
        p = cls(image_dir, output_dir)
        if os.path.exists(p.path):
            with open(p.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            p.items = [Item(**it) for it in data.get("items", [])]
            known = set(Settings().__dict__)
            saved = data.get("settings", {})
            p.settings = Settings(**{k: v for k, v in saved.items() if k in known})
            if "export" not in saved:          # project from v0.1: switch to whole-image export
                p.settings.export_mode = "full"

            p.current = data.get("current", 0)
            p.dismissed = data.get("dismissed", [])
            p.locked = data.get("locked", False)
        p.rescan()
        p.save()
        return p

    def rescan(self) -> int:
        """Add images that appeared in the folder. Returns how many were added."""
        have = {it.file for it in self.items}
        found = []
        for root, dirs, files in os.walk(self.image_dir):
            # never index our own output folder if it sits inside the image folder
            if os.path.abspath(root).startswith(self.output_dir):
                dirs[:] = []
                continue
            dirs.sort(key=_natural_key)
            for fn in files:
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    rel = os.path.relpath(os.path.join(root, fn), self.image_dir)
                    rel = rel.replace(os.sep, "/")
                    if rel not in have:
                        found.append(rel)
        found.sort(key=_natural_key)
        self.items.extend(Item(file=f) for f in found)
        return len(found)

    def save(self):
        data = {
            "version": 1,
            "image_dir": self.image_dir,
            "output_dir": self.output_dir,
            "settings": asdict(self.settings),
            "current": self.current,
            "locked": self.locked,
            "dismissed": self.dismissed,
            "items": [asdict(it) for it in self.items],
        }
        fd, tmp = tempfile.mkstemp(dir=self.output_dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, self.path)   # atomic: never a half-written project file

    # --------------------------------------------------------------- editing
    def _remember(self, idx: int):
        it = self.items[idx]
        self._undo.append((idx, Item(**asdict(it))))
        del self._undo[:-200]

    def undo(self) -> Optional[int]:
        if not self._undo:
            return None
        idx, old = self._undo.pop()
        self.items[idx] = old
        self.save()
        return idx

    def set_box(self, idx: int, roi, label: Optional[str] = None):
        self._remember(idx)
        it = self.items[idx]
        it.status, it.roi = BOX, [int(v) for v in roi]
        self._set_label(it, label)
        self.save()

    def set_whole(self, idx: int, label: Optional[str] = None):
        self._remember(idx)
        it = self.items[idx]
        it.status, it.roi = WHOLE, None
        self._set_label(it, label)
        self.save()

    def set_all_whole(self) -> int:
        """Already-cropped images: every image not labeled yet becomes a whole-image sample."""
        n = 0
        for it in self.items:
            if it.status in (TODO, SKIP):
                it.status, it.roi = WHOLE, None
                if not it.manual_label:
                    it.label = None
                n += 1
        self._undo.clear()
        self.save()
        return n

    def set_background(self, idx: int):
        self._remember(idx)
        it = self.items[idx]
        it.status, it.roi, it.label, it.manual_label = BG, None, BACKGROUND, True
        self.save()

    def set_status(self, idx: int, status: str):
        self._remember(idx)
        it = self.items[idx]
        it.status = status
        if status in (TODO, SKIP):
            it.roi = None
            if it.label == BACKGROUND:
                it.label, it.manual_label = None, False
        self.save()

    def _set_label(self, it: Item, label: Optional[str]):
        label = (label or "").strip() or None
        if label == BACKGROUND:
            label = None   # Background is only set with the Background action
        if label:
            it.label, it.manual_label = label, True
        elif it.label == BACKGROUND or not it.manual_label:
            it.label, it.manual_label = it.proposed if it.proposed != BACKGROUND else None, False

    # ----------------------------------------------------------- class edits
    def classes(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for it in self.items:
            if it.in_dataset:
                counts[it.label] = counts.get(it.label, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (kv[0] != BACKGROUND, kv[0].lower())))

    def unassigned(self) -> List[int]:
        return [i for i, it in enumerate(self.items) if it.status in (BOX, WHOLE) and it.label is None]

    def apply_proposal(self, overwrite_manual: bool = False):
        for it in self.items:
            if it.status in (BOX, WHOLE) and it.proposed and (overwrite_manual or not it.manual_label):
                it.label, it.manual_label = it.proposed, False
        self.save()

    def rename_class(self, old: str, new: str):
        if old == BACKGROUND or new == BACKGROUND:
            raise ValueError("The Background class cannot be renamed or merged into.")
        for it in self.items:
            if it.label == old:
                it.label = new
            if it.proposed == old:
                it.proposed = new
        self.save()

    def merge_classes(self, names: List[str], into: str):
        if BACKGROUND in names or into == BACKGROUND:
            raise ValueError("The Background class cannot be merged.")
        for it in self.items:
            if it.label in names:
                it.label, it.manual_label = into, True
        self.save()

    def move_items(self, idxs: List[int], label: Optional[str]):
        for i in idxs:
            it = self.items[i]
            if it.status == BG and label != BACKGROUND:
                continue      # Background images only leave via the annotator
            if label == BACKGROUND:
                it.status, it.roi = BG, None
            it.label, it.manual_label = label, label is not None
        self.save()

    def counts(self) -> Dict[str, int]:
        c = {s: 0 for s in (TODO, BOX, WHOLE, BG, SKIP, EXCLUDED)}
        for it in self.items:
            c[it.status] = c.get(it.status, 0) + 1
        return c


# ----------------------------------------------------------------- images
def load_image(path: str) -> Image.Image:
    """Open an image upright (EXIF rotation applied) as RGB."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def crop_item(project: Project, item: Item, padding: Optional[float] = None) -> Image.Image:
    """The part of the image that represents the sample: the box, or the whole image."""
    im = load_image(project.abspath(item))
    if item.status != BOX or not item.roi:
        return im
    pad = project.settings.crop_padding if padding is None else padding
    x, y, w, h = item.roi
    px, py = int(w * pad), int(h * pad)
    box = (max(0, x - px), max(0, y - py), min(im.width, x + w + px), min(im.height, y + h + py))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return im
    return im.crop(box)
