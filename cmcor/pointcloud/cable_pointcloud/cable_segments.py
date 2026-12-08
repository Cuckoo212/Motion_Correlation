"""Split cable foreground at skeleton junctions for local mask voting."""
from collections import deque

import cv2
import numpy as np


def neighbors(image):
    padded = np.pad(image, 1)
    h, w = image.shape
    offsets = [(0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0)]
    return [padded[y:y+h, x:x+w] for y, x in offsets]


def transitions(ring):
    return sum((~a & b).astype(np.uint8) for a, b in zip(ring, ring[1:] + ring[:1]))


def skeletonize(foreground):
    """Zhang–Suen thinning using the clockwise eight-neighbor ring."""
    skeleton = foreground.copy()
    while True:
        changed = False
        for phase in (0, 1):
            ring = neighbors(skeleton)
            n, _, e, _, s, _, w, _ = ring
            degree = sum(bit.astype(np.uint8) for bit in ring)
            remove = skeleton & (degree >= 2) & (degree <= 6) & (transitions(ring) == 1)
            if phase == 0:
                remove &= ~(n & e & s) & ~(e & s & w)
            else:
                remove &= ~(n & e & w) & ~(n & s & w)
            changed |= bool(remove.any())
            skeleton[remove] = False
        if not changed:
            return skeleton


def split_foreground(foreground, cut_radius=2):
    skeleton = skeletonize(foreground)
    ring = neighbors(skeleton)
    degree = sum(bit.astype(np.uint8) for bit in ring)
    # Thick or diagonal junctions can leave a compact center whose ring
    # transitions undercount its arms. Confirm candidates after cutting.
    branch = skeleton & ((transitions(ring) >= 3) | (degree >= 3))
    count, groups = cv2.connectedComponents(branch.astype(np.uint8), connectivity=8)
    cut = np.zeros_like(skeleton)
    junctions = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*cut_radius+1,)*2)
    for label in range(1, count):
        group = groups == label
        ys, xs = np.nonzero(group)
        y, x = int(round(ys.mean())), int(round(xs.mean()))
        zone = cv2.dilate(group.astype(np.uint8), kernel) > 0
        # Count substantial local arms touching the perimeter of the cut.
        near = np.s_[max(0, y-8):y+9, max(0, x-8):x+9]
        arms = (skeleton & ~zone)[near].astype(np.uint8)
        border = (cv2.dilate(zone.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[near]
        n, ids, stats, _ = cv2.connectedComponentsWithStats(arms, connectivity=8)
        degree = sum(stats[i, cv2.CC_STAT_AREA] >= 3 and np.any((ids == i) & border)
                     for i in range(1, n))
        if degree >= 3:
            cut |= zone
            junctions.append(dict(x=x, y=y, branches=int(degree), kind='X' if degree >= 4 else 'T'))
    _, labels = cv2.connectedComponents((skeleton & ~cut).astype(np.uint8), connectivity=8)
    # Multi-source geodesic expansion stays within the uncut original foreground.
    # Row-major seed order resolves equal-distance ownership deterministically.
    available = foreground & ~cut
    h, w = labels.shape
    queue = deque(zip(*np.nonzero(labels)))
    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            yy, xx = y+dy, x+dx
            if 0 <= yy < h and 0 <= xx < w and available[yy, xx] and not labels[yy, xx]:
                labels[yy, xx] = labels[y, x]
                queue.append((yy, xx))
    return labels, skeleton, junctions


def vote_segments(seed, labels, kernel, min_votes):
    best = np.full(seed.shape, np.inf, np.float32)
    owner = np.zeros(seed.shape, np.int32)
    for label in range(1, int(labels.max()) + 1):
        segment = labels == label
        eligible = seed & (cv2.dilate(segment.astype(np.uint8), kernel) > 0)
        if not eligible.any():
            continue
        distance = cv2.distanceTransform((~segment).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        closer = eligible & (distance < best - 1e-5)
        tied = eligible & (np.abs(distance - best) <= 1e-5)
        owner[tied] = 0
        owner[closer] = label
        best[closer] = distance[closer]
    counts = np.bincount(owner.ravel(), minlength=int(labels.max()) + 1)
    hits = [dict(label=int(i), votes=int(counts[i]), pixels=int((labels == i).sum()),
                 selected=bool(counts[i] >= min_votes))
            for i in np.flatnonzero(counts[1:]) + 1]
    selected = [hit['label'] for hit in hits if hit['selected']]
    return np.isin(labels, selected), hits
