"""Proposed classes and dataset health checks, all computed on feature vectors."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import mlcore as ml
from .store import Project, BACKGROUND, LOW_CONF, BG, BOX, LABELED

# Thresholds (adjust here if the defaults do not suit your data)
OVERREP_RATIO = 2.0        # class larger than 2x the median class size
OVERREP_SHARE = 0.40       # or more than 40% of all samples
UNDERREP_RATIO = 0.25      # class smaller than 1/4 of the median
MIN_CLASS_SIZE = 20        # fewer samples than this is flagged as too small to train on
DOMINANT_LOOK_SHARE = 0.6  # one sub-group is 60%+ of a class
OUTLIER_LOF = 1.6          # local outlier factor above this
OUTLIER_Z = 3.5            # robust z-score of distance to class centre
DISAGREE_SHARE = 0.7       # 70%+ of nearest neighbours carry another label
MIN_BOX_PX = 16
MAX_ASPECT = 5.0


@dataclass
class Warning_:
    id: str
    kind: str          # imbalance | merge | split | look | outlier | neighbours | duplicate | box | info
    severity: int      # 3 high, 2 medium, 1 low
    title: str
    detail: str = ""
    items: List[int] = field(default_factory=list)


@dataclass
class Result:
    idxs: List[int]                         # item indices, row order of X
    backend: str
    X: np.ndarray                           # normalized features
    coords: np.ndarray                      # 2D map coordinates
    proposed: Dict[int, str]                # item index -> proposed class
    n_proposed: int
    silhouette: Dict[int, float]            # k -> score (for the k slider)
    dup_groups: List[List[int]]             # item indices that are near-duplicates
    warnings: List[Warning_]
    low_conf: Dict[int, str] = field(default_factory=dict)   # item index -> why it is low confidence


def _normalize(X: np.ndarray) -> np.ndarray:
    X = X - X.mean(axis=0, keepdims=True) if len(X) > 1 else X
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _reduce(X: np.ndarray, dims: int = 50) -> np.ndarray:
    n = min(dims, X.shape[0] - 1, X.shape[1])
    if n < 2:
        return X
    Z = ml.pca(X, n)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


def silhouette_curve(Z: np.ndarray, k_max: int = 15, seed: int = 0) -> Dict[int, float]:
    n = len(Z)
    if n < 6:
        return {}
    rng = np.random.default_rng(seed)
    sample = rng.choice(n, size=min(n, 2000 if ml.HAVE_SKLEARN else 1000), replace=False)
    out = {}
    for k in range(2, min(k_max, n - 1) + 1):
        lab = ml.kmeans(Z, k, seed=seed, n_init=4)
        if len(set(lab[sample])) > 1:
            out[k] = ml.silhouette(Z[sample], lab[sample])
    return out


def cluster(Z: np.ndarray, method: str, k: int, seed: int = 0) -> np.ndarray:
    """Cluster ids per row; HDBSCAN noise is attached to the nearest cluster."""
    n = len(Z)
    if n < 3:
        return np.zeros(n, int)
    if method == "auto":
        lab = ml.hdbscan(Z, int(np.clip(n // 40, 4, 30)))
        if lab is not None:
            good = lab >= 0
            if len(set(lab[good])) >= 2 and good.mean() > 0.3:
                ids = sorted(set(lab[good]))
                cents = np.stack([Z[lab == c].mean(0) for c in ids])
                if (~good).any():
                    lab[~good] = np.array(ids)[np.argmax(Z[~good] @ cents.T, axis=1)]
                return lab
        curve = silhouette_curve(Z, seed=seed)
        # smallest k whose score is close to the best: fewer, broader classes are easier to review
        k = min(k for k, v in curve.items() if v >= max(curve.values()) - 0.02) if curve else 2
    k = int(np.clip(k, 2, n - 1))
    return ml.kmeans(Z, k, seed=seed, n_init=8)


def map_2d(X: np.ndarray, seed: int = 0) -> np.ndarray:
    n = len(X)
    if n < 4:
        return np.c_[np.arange(n, dtype=float), np.zeros(n)]
    Z = _reduce(X)
    try:
        import umap  # optional: pip install umap-learn
        return umap.UMAP(n_neighbors=min(15, n - 1), random_state=seed).fit_transform(Z)
    except Exception:
        pass
    t = ml.tsne(Z, seed=seed)
    return t if t is not None else Z[:, :2]


def name_clusters(lab: np.ndarray, manual: List[Optional[str]]) -> Dict[int, str]:
    """Reuse a class name you already gave when most of a cluster carries it."""
    names, used = {}, set()
    sizes = Counter(lab.tolist())
    for c, _ in sizes.most_common():
        votes = Counter(m for m, l in zip(manual, lab) if l == c and m)
        if votes:
            name, cnt = votes.most_common(1)[0]
            if cnt >= 0.5 * sizes[c] and name not in used and name != BACKGROUND:
                names[c] = name
                used.add(name)
                continue
    i = 1
    for c in sorted(sizes):
        if c not in names:
            while f"class_{i:02d}" in used:
                i += 1
            names[c] = f"class_{i:02d}"
            used.add(names[c])
    return names


def near_duplicates(X: np.ndarray, threshold: float) -> List[List[int]]:
    """Groups of rows with cosine similarity >= threshold (on raw, non-centred features)."""
    n = len(X)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s in range(0, n, 1024):
        S = Xn[s:s + 1024] @ Xn.T
        rows, cols = np.nonzero(S >= threshold)
        for r, c in zip(rows + s, cols):
            if r < c:
                ra, rb = find(r), find(c)
                if ra != rb:
                    parent[ra] = rb
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def dup_threshold(threshold: float, backend: str) -> float:
    # the simple fallback features are coarse: only call near-identical vectors duplicates
    return max(threshold, 0.995) if backend == "simple" else threshold


def analyze(project: Project, idxs: List[int], X_raw: np.ndarray, backend: str, progress=None) -> Result:
    items = project.items
    st = project.settings
    X = _normalize(X_raw.astype(np.float32))
    is_bg = np.array([items[i].status == BG for i in idxs])
    obj_rows = np.nonzero(~is_bg)[0]

    def step(msg, k):
        if progress:
            progress(k, 6, msg)

    # 1. proposed classes for object samples (Background is fixed and never clustered)
    step("Clustering", 1)
    proposed: Dict[int, str] = {i: BACKGROUND for i, b in zip(idxs, is_bg) if b}
    curve: Dict[int, float] = {}
    n_prop, low = 0, {}
    if len(obj_rows) >= 3:
        Z = _reduce(X[obj_rows])
        curve = silhouette_curve(Z, seed=st.seed) if len(obj_rows) <= 20000 else {}
        n_prop, low = _propose(project, [idxs[r] for r in obj_rows], Z, st.cluster_method, st.n_clusters, proposed)
    for i, name in proposed.items():
        items[i].proposed = name

    step("2D map", 2)
    coords = map_2d(X, seed=st.seed)

    # effective label: your label if set, else the proposal
    eff = [items[i].label or proposed.get(i) for i in idxs]
    warns: List[Warning_] = []

    # 2. class balance
    step("Balance", 3)
    counts = Counter(eff)
    total = sum(counts.values())
    if len(counts) >= 2:
        med = float(np.median(list(counts.values())))
        for name, c in counts.most_common():
            rows = [idxs[r] for r, e in enumerate(eff) if e == name]
            if c > OVERREP_RATIO * med or c / total > OVERREP_SHARE:
                cap = int(max(med * 1.5, MIN_CLASS_SIZE))
                warns.append(Warning_(f"over:{name}", "imbalance", 3 if c / total > OVERREP_SHARE else 2,
                                      f"'{name}' is overrepresented: {c} of {total} ({100 * c / total:.0f}%)",
                                      f"Median class size is {med:.0f}. Consider capping it near {cap}, "
                                      f"or using class weights when training.", rows))
            elif c < UNDERREP_RATIO * med or c < MIN_CLASS_SIZE:
                warns.append(Warning_(f"under:{name}", "imbalance", 2,
                                      f"'{name}' is small: {c} samples",
                                      f"Median class size is {med:.0f}. Collect more, or merge it with a similar class.",
                                      rows))
    if BACKGROUND not in counts:
        warns.append(Warning_("nobg", "info", 2, "No Background images yet",
                              "Background is the key class for precision and recall; label some images with B."))

    # 3. merge hints, split hints, dominant looks
    step("Class structure", 4)
    by_class = defaultdict(list)
    for r, e in enumerate(eff):
        by_class[e].append(r)
    cents, spread = {}, {}
    for name, rows in by_class.items():
        c = X[rows].mean(0)
        cents[name] = c
        spread[name] = float(np.mean(np.linalg.norm(X[rows] - c, axis=1))) if len(rows) > 1 else 0.0
    names = [n for n in cents if n not in (BACKGROUND, LOW_CONF)]
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            d = float(np.linalg.norm(cents[a] - cents[b]))
            s = 0.5 * (spread[a] + spread[b])
            if s > 0 and d < 0.6 * s:
                warns.append(Warning_(f"merge:{a}|{b}", "merge", 2, f"'{a}' and '{b}' look alike",
                                      f"Their centres are closer than their own spread ({d:.2f} vs {s:.2f}). "
                                      f"Merge them unless the difference matters to you.",
                                      [idxs[r] for r in by_class[a] + by_class[b]]))
    for name, rows in by_class.items():
        if len(rows) < 12:
            continue
        Z = _reduce(X[rows], 20)
        lab2 = ml.two_or_more_groups(Z, 2, seed=st.seed)
        share = np.bincount(lab2) / len(rows)
        if name in (BACKGROUND, LOW_CONF):
            continue
        if len(share) == 2 and share.min() >= 0.2 and ml.silhouette(Z, lab2) > 0.2:
            small = int(np.argmin(share))
            warns.append(Warning_(f"split:{name}", "split", 1, f"'{name}' has two distinct sub-groups",
                                  f"{100 * share.min():.0f}% of it forms its own group. Check if it should be a separate class.",
                                  [idxs[r] for r, l in zip(rows, lab2) if l == small]))
        if len(rows) >= 20:
            k = int(min(6, max(3, len(rows) // 10)))
            labk = ml.two_or_more_groups(Z, k, seed=st.seed)
            big = np.bincount(labk).argmax()
            sh = float(np.mean(labk == big))
            if sh >= DOMINANT_LOOK_SHARE:
                warns.append(Warning_(f"look:{name}", "look", 2,
                                      f"One look dominates '{name}': {100 * sh:.0f}% of it is very similar",
                                      "The model may learn this one appearance (same scene, angle or lighting). "
                                      "Add more varied examples or thin these out.",
                                      [idxs[r] for r, l in zip(rows, labk) if l == big]))

    # 4. outliers and neighbour disagreement
    step("Outliers", 5)
    for name, rows in by_class.items():
        if len(rows) < 8 or name == LOW_CONF:
            continue
        nof = ml.lof(X[rows], min(15, len(rows) - 1))
        dist = np.linalg.norm(X[rows] - cents[name], axis=1)
        mad = np.median(np.abs(dist - np.median(dist))) + 1e-8
        z = (dist - np.median(dist)) / (1.4826 * mad)
        for r, f, zz in zip(rows, nof, z):
            if f > OUTLIER_LOF or zz > OUTLIER_Z:
                it = items[idxs[r]]
                warns.append(Warning_(f"outlier:{it.file}", "outlier", 2 if zz > OUTLIER_Z else 1,
                                      f"Outlier in '{name}': {it.file}",
                                      f"Unusual for its class (LOF {f:.1f}, distance z {zz:.1f}). "
                                      "Wrong box, wrong class, or a rare case worth keeping.", [idxs[r]]))
    if len(X) >= 6 and len(by_class) >= 2:
        k = min(7, len(X) - 1)
        _, nn = ml.knn(X, k)
        for r, neigh in enumerate(nn):
            others = [eff[j] for j in neigh]
            top, cnt = Counter(others).most_common(1)[0]
            if top != eff[r] and cnt / k >= DISAGREE_SHARE:
                it = items[idxs[r]]
                if eff[r] == BACKGROUND:
                    title = f"Background image looks like '{top}': {it.file}"
                    detail = "A hard negative. Keep it as Background if it really has no object; it helps precision."
                elif top == BACKGROUND:
                    title = f"'{eff[r]}' sample looks like Background: {it.file}"
                    detail = "Check the box: it may be empty, too loose, or the object is barely visible."
                else:
                    title = f"'{eff[r]}' sample looks like '{top}': {it.file}"
                    detail = "Most of its nearest neighbours are in another class. Possibly mislabeled."
                warns.append(Warning_(f"nb:{it.file}", "neighbours", 2, title, detail, [idxs[r]]))

    # 5. near-duplicates and box sanity
    step("Duplicates", 6)
    dup_rows = near_duplicates(X_raw, dup_threshold(st.dup_threshold, backend))
    dup_groups = [[idxs[r] for r in g] for g in dup_rows]
    for g in dup_groups:
        warns.append(Warning_(f"dup:{items[g[0]].file}", "duplicate", 1,
                              f"{len(g)} near-duplicates: {items[g[0]].file}",
                              "They will be kept in the same train/val/test part. Exclude extras if they add nothing.",
                              g))
    for i in idxs:
        it = items[i]
        if it.status == BOX and it.roi:
            x, y, w, h = it.roi
            asp = max(w, h) / max(1, min(w, h))
            if min(w, h) < MIN_BOX_PX or asp > MAX_ASPECT:
                warns.append(Warning_(f"box:{it.file}", "box", 1, f"Odd box: {it.file}",
                                      f"{w}x{h} px, aspect {asp:.1f}. Very small or very thin boxes give poor crops.", [i]))

    dismissed = set(project.dismissed)
    warns = [w for w in warns if w.id not in dismissed]
    warns.sort(key=lambda w: (-w.severity, w.kind, w.title))
    if low:
        warns.append(Warning_("lowconf", "info", 2, f"{len(low)} low-confidence images",
                              f"They sit far from every group or between two groups, so the proposal puts them in "
                              f"'{LOW_CONF}'. Look at them: relabel, exclude, or leave them out of training.",
                              sorted(low)))
        warns.sort(key=lambda w: (-w.severity, w.kind, w.title))
    return Result(idxs, backend, X, coords, proposed, n_prop, curve, dup_groups, warns, low)


def low_confidence(Z: np.ndarray, lab: np.ndarray, z_thr: float, ambiguous: bool) -> Dict[int, str]:
    """Rows that are far from their own group, or sit almost halfway between two groups."""
    ids = sorted(set(lab.tolist()))
    if len(ids) < 1 or len(Z) < 8:
        return {}
    C = np.stack([Z[lab == c].mean(0) for c in ids])
    D = np.sqrt(np.maximum(((Z[:, None, :] - C[None]) ** 2).sum(-1), 0))   # n x clusters
    pos = {c: j for j, c in enumerate(ids)}
    own = np.array([pos[l] for l in lab])
    d1 = D[np.arange(len(Z)), own]
    out = {}
    for c in ids:
        m = lab == c
        if m.sum() < 5:
            continue
        med = np.median(d1[m])
        mad = np.median(np.abs(d1[m] - med)) * 1.4826 + 1e-8
        for r in np.nonzero(m)[0]:
            z = (d1[r] - med) / mad
            if z > z_thr:
                out[int(r)] = f"far from every group (z {z:.1f})"
    if ambiguous and len(ids) >= 2:
        Ds = np.sort(D, 1)
        margin = (Ds[:, 1] - Ds[:, 0]) / (Ds[:, 1] + 1e-8)
        for r in np.nonzero(margin < 0.04)[0]:
            out.setdefault(int(r), "between two groups")
    return out


def _propose(project: Project, idxs: List[int], Z: np.ndarray, method: str, k: int, proposed: Dict[int, str]):
    """Cluster object samples, name the groups, mark low-confidence ones. Fills `proposed`."""
    items, st = project.items, project.settings
    lab = cluster(Z, method, k, seed=st.seed)
    manual = [items[i].label if items[i].manual_label and items[i].label != LOW_CONF else None for i in idxs]
    names = name_clusters(lab, manual)
    for i, l in zip(idxs, lab):
        proposed[i] = names[l]
    low = {}
    if st.low_conf:
        for r, why in low_confidence(Z, lab, st.low_conf_z, st.low_conf_ambiguous).items():
            low[idxs[r]] = why
            proposed[idxs[r]] = LOW_CONF
    return len(set(lab)), low


def recluster(project: Project, result: Result, method: str, k: int) -> int:
    """Re-run only the clustering with another method or k (fast, features are kept)."""
    items = project.items
    rows = [r for r, i in enumerate(result.idxs) if items[i].status != BG]
    if len(rows) < 3:
        return 0
    Z = _reduce(result.X[rows])
    n, low = _propose(project, [result.idxs[r] for r in rows], Z, method, k, result.proposed)
    for i in (result.idxs[r] for r in rows):
        items[i].proposed = result.proposed[i]
    result.low_conf = low
    project.save()
    return n


def make_split(project: Project, idxs: List[int], dup_groups: List[List[int]], ratios, seed: int = 42) -> Dict[int, str]:
    """Stratified train/val/test split; near-duplicates always land in the same part."""
    items = project.items
    in_ds = set(i for i in idxs if items[i].in_dataset)
    group_of = {i: i for i in in_ds}
    for g in dup_groups:
        g = [i for i in g if i in in_ds]
        for i in g:
            group_of[i] = g[0]
    groups = defaultdict(list)
    for i, g in group_of.items():
        groups[g].append(i)
    by_class = defaultdict(list)
    for g, members in groups.items():
        cls = Counter(items[i].label for i in members).most_common(1)[0][0]
        by_class[cls].append(members)
    rng = random.Random(seed)
    r = np.array(ratios, float) / sum(ratios)
    out = {}
    for cls, glist in by_class.items():
        rng.shuffle(glist)
        n = sum(len(g) for g in glist)
        targets = r * n
        filled = np.zeros(3)
        for g in glist:
            part = int(np.argmax(targets - filled))
            filled[part] += len(g)
            for i in g:
                out[i] = ("train", "val", "test")[part]
    return out
