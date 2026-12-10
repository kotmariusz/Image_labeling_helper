"""Write the training dataset: images (whole tiles by default), label files and report.html.

All options live in ``project.settings.export`` (edited in the Export window); see DEFAULTS.
"""
from __future__ import annotations

import base64
import copy
import csv
import html
import io
import json
import os
import shutil
import time
from collections import Counter
from typing import Dict, List, Optional

from PIL import Image

from .store import Project, BACKGROUND, BOX, crop_item, load_image
from .analysis import Result, make_split, near_duplicates, dup_threshold
from .features import compute_features, _pad_square

MARKER = ".roi_labeler_export"

# Every field a label file can carry: name -> description (shown in the Export window)
FIELDS = {
    "filename": "exported file name",
    "path": "exported path, relative to the export folder",
    "label": "class",
    "split": "train / val / test",
    "file": "original path, relative to the image folder",
    "source": "original absolute path",
    "status": "box / whole / background",
    "box": "[x, y, w, h] of the box (whole image if none)",
    "image_w": "image width (px)",
    "image_h": "image height (px)",
    "dup_group": "near-duplicate group number",
    "proposed": "class proposed by the analysis",
    "low_confidence": "why it is low confidence (empty if not)",
}

DEFAULTS = {
    "folder": "dataset",            # export folder inside the output folder
    "image_mode": "full",           # full | crop | both
    "layout": "split_class",        # split_class: train/<class>/ | class: <class>/ | flat: one folder
    "prefix": "",                   # file name prefix; may use {class} {split} {n}
    "suffix": "",                   # file name suffix (before the extension); same placeholders
    "copy_original": True,          # whole images without resize: copy the file byte for byte
    "resize": 0,                    # 0 = keep size, else N x N (padded to square)
    "use_split": True,
    "ratios": [0.7, 0.15, 0.15],
    "excluded_classes": [],         # classes to leave out of the export
    "csv": True,                    # labels.csv with every field
    "classes_txt": True,
    "report": True,
    "json": False,
    "json_name": "labels.json",
    "json_structure": "list",       # list | by_file | mapping | with_classes | jsonl
    "json_fields": {k: [k in ("filename", "path", "label", "split"), k] for k in FIELDS},  # field -> [include, key]
    "vertex_csv": False,            # Vertex AI image classification import CSV
    "vertex_jsonl": False,          # Vertex AI import JSON Lines
    "gcs_prefix": "gs://your-bucket/dataset/",
}

JSON_STRUCTURES = {
    "list": "[ {fields}, ... ]",
    "by_file": "{ filename: {fields}, ... }",
    "mapping": "{ filename: class, ... }",
    "with_classes": "{ \"classes\": [...], \"images\": [ {fields}, ... ] }",
    "jsonl": "one {fields} object per line",
}


def options(project: Project) -> dict:
    """Export options with defaults filled in (stored back into the project settings)."""
    opt = copy.deepcopy(DEFAULTS)
    saved = project.settings.export or {}
    for k, v in saved.items():
        if k == "json_fields" and isinstance(v, dict):
            opt[k].update({f: list(x) for f, x in v.items() if f in FIELDS})
        elif k in opt:
            opt[k] = v
    if not saved:
        opt["image_mode"] = project.settings.export_mode or "full"
        opt["resize"] = project.settings.export_size
        opt["ratios"] = list(project.settings.split)
    return opt


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_. " else "_" for c in name).strip() or "unnamed"


def _prepare_dir(path: str):
    if os.path.exists(path):
        if os.path.exists(os.path.join(path, MARKER)):
            shutil.rmtree(path)       # only ever removes a folder this tool created
        else:
            os.rename(path, f"{path}_old_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(path)
    open(os.path.join(path, MARKER), "w").close()


def _resize(im: Image.Image, size: int) -> Image.Image:
    return _pad_square(im).resize((size, size), Image.BICUBIC) if size else im


def _fill(pattern: str, label: str, split: str, n: int) -> str:
    return pattern.replace("{class}", label).replace("{split}", split or "all").replace("{n}", f"{n:05d}")


def export(project: Project, result: Optional[Result] = None, progress=None, log=print, opt: Optional[dict] = None) -> str:
    opt = opt or options(project)
    st = project.settings
    items = project.items
    excluded = set(opt["excluded_classes"])
    idxs = [i for i, it in enumerate(items) if it.in_dataset and it.label not in excluded]
    if not idxs:
        raise ValueError("Nothing to export: no labeled images with a class (or every class is unticked).")

    # train/val/test split; near-duplicates stay together
    split: Dict[int, str] = {i: "" for i in idxs}
    group_id: Dict[int, int] = {}
    if result is not None and set(idxs) <= set(result.idxs):
        dup_groups = [[i for i in g if i in set(idxs)] for g in result.dup_groups]
    else:
        backend, X = compute_features(project, idxs, progress=progress, log=log)
        dup_groups = [[idxs[r] for r in g] for g in near_duplicates(X, dup_threshold(st.dup_threshold, backend))]
    for n, g in enumerate([g for g in dup_groups if len(g) > 1], 1):
        for i in g:
            group_id[i] = n
    if opt["use_split"]:
        split = make_split(project, idxs, dup_groups, opt["ratios"], st.seed)
    low = result.low_conf if result is not None else {}

    modes = ["full", "crop"] if opt["image_mode"] == "both" else [opt["image_mode"]]
    base = os.path.join(project.output_dir, _safe(opt["folder"]))
    roots = {m: base if len(modes) == 1 else f"{base}_{m}" for m in modes}
    for r in roots.values():
        _prepare_dir(r)

    rows, used = [], set()
    for n, i in enumerate(idxs, 1):
        it = items[i]
        sp = split.get(i, "")
        src = project.abspath(it)
        stem, ext = os.path.splitext(it.file.replace("/", "__"))
        try:
            full = load_image(src)
            w, h = full.size
            paths = {}
            for m, root in roots.items():
                copy_raw = m == "full" and opt["copy_original"] and not opt["resize"]
                name = _safe(_fill(opt["prefix"], it.label, sp, n) + stem + _fill(opt["suffix"], it.label, sp, n))
                name += ext.lower() if copy_raw else ".jpg"
                if opt["layout"] == "split_class" and sp:
                    rel = f"{sp}/{_safe(it.label)}/{name}"
                elif opt["layout"] in ("split_class", "class"):
                    rel = f"{_safe(it.label)}/{name}"
                else:
                    rel = name
                if (m, rel) in used:                       # same name twice: add the running number
                    rel = rel[:-len(os.path.splitext(rel)[1])] + f"_{n:05d}" + os.path.splitext(rel)[1]
                used.add((m, rel))
                dst = os.path.join(root, *rel.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if copy_raw:
                    shutil.copy2(src, dst)
                else:
                    im = crop_item(project, it) if m == "crop" else full
                    _resize(im, opt["resize"]).save(dst, quality=95)
                paths[m] = rel
        except Exception as e:
            log(f"Skipped {it.file}: {e}")
            continue
        x, y, bw, bh = it.roi if (it.status == BOX and it.roi) else (0, 0, w, h)
        main = paths[modes[0]]
        rows.append({
            "filename": main.split("/")[-1], "path": main, "label": it.label, "split": sp, "file": it.file,
            "source": src, "status": it.status, "box": [x, y, bw, bh], "image_w": w, "image_h": h,
            "dup_group": group_id.get(i, ""), "proposed": it.proposed or "", "low_confidence": low.get(i, ""),
            **({"path_crop": paths["crop"]} if len(modes) == 2 else {}),
        })
        if progress and n % 20 == 0:
            progress(n, len(idxs), "Exporting")
    if not rows:
        raise ValueError("No image could be exported; see the Log tab.")

    out = roots[modes[0]]
    written = write_label_files(rows, out, opt)
    if opt["report"]:
        write_report(project, rows, result)
        written.append(os.path.join(project.output_dir, "report.html"))
    if progress:
        progress(len(idxs), len(idxs), "Exporting")
    counts = Counter(r["split"] or "all" for r in rows)
    return (f"Exported {len(rows)} images in {len({r['label'] for r in rows})} classes to "
            f"{', '.join(roots.values())}.\nSplit: {dict(counts)}\nLabel files: "
            + ", ".join(os.path.basename(p) for p in written))


def write_label_files(rows: List[dict], out: str, opt: dict) -> List[str]:
    written = []
    classes = sorted({r["label"] for r in rows}, key=lambda c: (c != BACKGROUND, c.lower()))
    if opt["csv"]:
        p = os.path.join(out, "labels.csv")
        keys = list(rows[0].keys())
        with open(p, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            for r in rows:
                wr.writerow({**r, "box": " ".join(map(str, r["box"]))})
        written.append(p)
    if opt["classes_txt"]:
        p = os.path.join(out, "classes.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(classes) + "\n")
        written.append(p)
    if opt["json"]:
        p = os.path.join(out, opt["json_name"] or "labels.json")
        with open(p, "w", encoding="utf-8") as f:
            f.write(make_json(rows, classes, opt))
        written.append(p)
    prefix = opt["gcs_prefix"].rstrip("/") + "/"
    ml_use = {"train": "training", "val": "validation", "test": "test"}
    if opt["vertex_csv"]:
        p = os.path.join(out, "vertex_import.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            for r in rows:
                wr.writerow(([ml_use[r["split"]]] if r["split"] else []) + [prefix + r["path"], r["label"]])
        written.append(p)
    if opt["vertex_jsonl"]:
        p = os.path.join(out, "vertex_import.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                o = {"imageGcsUri": prefix + r["path"], "classificationAnnotation": {"displayName": r["label"]}}
                if r["split"]:
                    o["dataItemResourceLabels"] = {"aiplatform.googleapis.com/ml_use": ml_use[r["split"]]}
                f.write(json.dumps(o) + "\n")
        written.append(p)
    return written


def make_json(rows: List[dict], classes: List[str], opt: dict) -> str:
    """Build the JSON text from the chosen fields, key names and structure."""
    chosen = [(f, kv[1] or f) for f, kv in opt["json_fields"].items() if kv[0] and f in FIELDS]
    objs = [{key: r[f] for f, key in chosen} for r in rows]
    s = opt["json_structure"]
    if s == "jsonl":
        return "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in objs)
    if s == "mapping":
        data = {r["filename"]: r["label"] for r in rows}
    elif s == "by_file":
        data = {r["filename"]: o for r, o in zip(rows, objs)}
    elif s == "with_classes":
        data = {"classes": classes, "images": objs}
    else:
        data = objs
    return json.dumps(data, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------ report
PALETTE = ["#2f6fb3", "#d9822b", "#3a9a5b", "#c23b3b", "#7d5bb5", "#8c6d46", "#d36aa8", "#6f7782",
           "#a8a838", "#2fa6b8"]


def _thumb(project: Project, i: int, size: int = 88) -> str:
    try:
        im = crop_item(project, project.items[i])
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def write_report(project: Project, rows, result: Optional[Result]):
    counts = Counter(r["label"] for r in rows)
    total = sum(counts.values())
    classes = sorted(counts, key=lambda c: (c != BACKGROUND, c.lower()))
    color = {c: ("#555555" if c == BACKGROUND else PALETTE[k % len(PALETTE)]) for k, c in enumerate(classes)}
    split_counts = Counter((r["label"], r["split"]) for r in rows)
    mx = max(counts.values())
    trs = "".join(
        f"<tr><td><span class='dot' style='background:{color[c]}'></span>{html.escape(c)}</td>"
        f"<td class='n'>{counts[c]}</td><td class='n'>{100 * counts[c] / total:.1f}%</td>"
        f"<td class='n'>{split_counts[(c, 'train')]}</td><td class='n'>{split_counts[(c, 'val')]}</td>"
        f"<td class='n'>{split_counts[(c, 'test')]}</td>"
        f"<td><div class='bar' style='width:{300 * counts[c] / mx:.0f}px;background:{color[c]}'></div></td></tr>"
        for c in classes)

    scatter = ""
    if result is not None and len(result.coords):
        xy = result.coords
        x0, x1 = xy[:, 0].min(), xy[:, 0].max()
        y0, y1 = xy[:, 1].min(), xy[:, 1].max()
        pts = []
        for (x, y), i in zip(xy, result.idxs):
            lab = project.items[i].label or result.proposed.get(i)
            px = 20 + 620 * (x - x0) / max(x1 - x0, 1e-9)
            py = 20 + 420 * (y - y0) / max(y1 - y0, 1e-9)
            pts.append(f"<circle cx='{px:.1f}' cy='{py:.1f}' r='3.5' fill='{color.get(lab, '#999')}' "
                       f"fill-opacity='0.75'><title>{html.escape(project.items[i].file)} ({html.escape(str(lab))})</title></circle>")
        scatter = (f"<h2>Map of all samples</h2><p class='q'>Each dot is one sample; close dots look alike "
                   f"to the feature model ({result.backend}). Hover for the file name.</p>"
                   f"<svg width='660' height='460' class='map'>{''.join(pts)}</svg>")

    warn_html = ""
    if result is not None and result.warnings:
        blocks = []
        for w in result.warnings[:150]:
            thumbs = "".join(f"<img src='{_thumb(project, i)}' title='{html.escape(project.items[i].file)}'>"
                             for i in w.items[:8])
            blocks.append(f"<div class='w s{w.severity}'><b>{html.escape(w.title)}</b>"
                          f"<div class='q'>{html.escape(w.detail)}</div><div>{thumbs}</div></div>")
        warn_html = f"<h2>Warnings ({len(result.warnings)})</h2>" + "".join(blocks)

    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Dataset report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:24px auto;color:#222}}
table{{border-collapse:collapse}}td,th{{padding:4px 10px;border-bottom:1px solid #eee;text-align:left}}
.n{{text-align:right}}.bar{{height:12px;border-radius:3px}}.dot{{display:inline-block;width:10px;height:10px;
border-radius:5px;margin-right:6px}}.q{{color:#666;font-size:13px;margin:4px 0}}.map{{border:1px solid #ddd}}
.w{{border-left:4px solid #bbb;padding:6px 10px;margin:10px 0}}.s3{{border-color:#c23b3b}}.s2{{border-color:#d9822b}}
img{{margin:3px;border:1px solid #ddd;max-height:88px}}</style></head><body>
<h1>Dataset report</h1><p class='q'>{html.escape(project.image_dir)} &middot; {time.strftime('%Y-%m-%d %H:%M')}
&middot; {total} samples &middot; {len(classes)} classes</p>
<h2>Classes</h2><table><tr><th>Class</th><th>Images</th><th>Share</th><th>Train</th><th>Val</th><th>Test</th><th></th></tr>
{trs}</table>{scatter}{warn_html}</body></html>"""
    with open(os.path.join(project.output_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(page)
