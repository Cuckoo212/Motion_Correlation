"""Select first-grasp candidates by tracing cable endpoints in aligned RGB-D."""
import cv2
import numpy as np

from .cable_segments import neighbors, split_foreground
from .geometry import depth_mask_to_points


NEIGHBORS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy)


def trace(skeleton, start, crossing_zone, xyz, distance_m, clearance_m):
    """Trace one unbranched path, stopping at distance or a junction."""
    h, w = skeleton.shape
    path = [start]
    arc = [0.]
    visited = {start}
    while arc[-1] < distance_m and not crossing_zone[path[-1]]:
        y, x = path[-1]
        ahead = []
        for dy, dx in NEIGHBORS:
            yy, xx = y+dy, x+dx
            if (0 <= yy < h and 0 <= xx < w and skeleton[yy, xx]
                    and (yy, xx) not in visited):
                if dy and dx and (skeleton[y, xx] or skeleton[yy, x]):
                    continue
                ahead.append((yy, xx))
        if len(ahead) != 1:
            return None, 'branch_or_short_trace'
        point = ahead[0]
        step = np.linalg.norm(xyz[point]-xyz[path[-1]])
        if not np.isfinite(step) or step > .015:
            return None, 'invalid_depth_or_jump'
        arc.append(arc[-1]+float(step))
        visited.add(point)
        path.append(point)

    truncated = bool(crossing_zone[path[-1]])
    if truncated:
        if arc[-1] < 2*clearance_m:
            return None, 'insufficient_clearance'
        eligible = np.flatnonzero((np.asarray(arc) >= clearance_m) &
                                  (np.asarray(arc) <= arc[-1]-clearance_m))
        if not eligible.size:
            return None, 'no_sample_with_clearance'
        pick = int(eligible[np.argmin(abs(np.asarray(arc)[eligible]-arc[-1]/2))])
    else:
        pick = len(path)-1
    point = path[pick]
    return dict(pixel_xy=list(point[::-1]), camera_point_m=xyz[point].tolist(),
                traced_length_m=arc[-1], grasp_arc_length_m=arc[pick],
                stopped_at_crossing=truncated, path_xy=[list(p[::-1]) for p in path]), None


def inward_grasp_points(skeleton, crossing_zone, xyz, candidate, step_m=.01, max_m=.30, clearance_m=.01):
    """Follow the original endpoint trace inward; stop at any ambiguity or crossing."""
    path = [(int(y), int(x)) for x, y in candidate['path_xy']]
    if not path or step_m <= 0 or max_m <= 0:
        return []
    visited = set(path)
    h, w = skeleton.shape
    while not crossing_zone[path[-1]]:
        y, x = path[-1]
        ahead = []
        for dy, dx in NEIGHBORS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and skeleton[yy, xx] and (yy, xx) not in visited:
                if dy and dx and (skeleton[y, xx] or skeleton[yy, x]):
                    continue
                ahead.append((yy, xx))
        if len(ahead) != 1:
            break
        nxt = ahead[0]
        distance = np.linalg.norm(xyz[nxt] - xyz[path[-1]])
        if not np.isfinite(distance) or distance > .015:
            break
        visited.add(nxt)
        path.append(nxt)
        if len(path) > h*w:
            break
    coords = np.asarray([xyz[p] for p in path], dtype=float)
    if not np.isfinite(coords).all():
        return []
    arc = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))))
    # Maintain clearance from crossings and ambiguous endings; never skip branches.
    available = arc[-1] - clearance_m
    start = float(candidate['grasp_arc_length_m'])
    output = []
    for distance in np.arange(step_m, max_m + step_m / 2, step_m):
        target = start + distance
        if target > available + 1e-9:
            break
        index = int(np.searchsorted(arc, target, side='left'))
        if index <= 0 or index >= len(arc) or arc[index] <= arc[index-1]:
            break
        fraction = (target - arc[index-1]) / (arc[index] - arc[index-1])
        output.append((coords[index-1] + fraction * (coords[index] - coords[index-1])).tolist())
    return output


def outward_grasp_points(skeleton, crossing_zone, xyz, candidate, step_m=.01, clearance_m=.01):
    """Sample the already traced section toward the free end, retaining clearance."""
    path = [(int(y), int(x)) for x, y in candidate['path_xy']]
    coords = np.asarray([xyz[p] for p in path], dtype=float)
    if len(coords) < 2 or not np.isfinite(coords).all():
        return []
    arc = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))))
    start = float(candidate['grasp_arc_length_m'])
    output = []
    for distance in np.arange(step_m, start + step_m / 2, step_m):
        target = start - distance
        if target < clearance_m - 1e-9:
            break
        index = int(np.searchsorted(arc, target, side='left'))
        if index <= 0 or index >= len(arc) or arc[index] <= arc[index-1]:
            break
        fraction = (target - arc[index-1]) / (arc[index] - arc[index-1])
        output.append((coords[index-1] + fraction * (coords[index] - coords[index-1])).tolist())
    return output


def has_depth_continuation(path_xy, depth):
    """Check for a near-depth ridge beyond an apparent skeleton endpoint."""
    path = np.asarray(path_xy, dtype=float)
    if len(path) < 8:
        return False
    endpoint = path[0]
    outward = endpoint-path[7]
    norm = np.linalg.norm(outward)
    if norm == 0:
        return False
    outward /= norm
    across = np.array([-outward[1],outward[0]])
    h,w = depth.shape

    def depth_at(position):
        x,y = np.rint(position).astype(int)
        return int(depth[y,x]) if 0 <= x < w and 0 <= y < h else 0

    inside = [depth_at(endpoint-step*outward) for step in range(1,9)]
    valid = [z for z in inside if 150 <= z <= 2000]
    if len(valid) < 4:
        return False
    reference = np.median(valid)
    votes = 0
    for step in range(3,18,2):
        center = endpoint+step*outward
        middle,left,right = (depth_at(center+offset*across) for offset in (0,-5,5))
        if (all(150 <= z <= 2000 for z in (middle,left,right))
                and abs(middle-reference) <= 4 and min(left,right)-middle >= 1):
            votes += 1
    return votes >= 5


def grasp_skeleton(foreground, depth, camera_matrix):
    """Project the foreground skeleton and mark junction neighborhoods."""
    foreground = np.asarray(foreground, dtype=bool)
    binary = foreground.astype(np.uint8)
    _, skeleton, junctions = split_foreground(foreground)

    zone = np.zeros_like(binary)
    for junction in junctions:
        cv2.circle(zone, (junction['x'], junction['y']), 5, 1, -1)

    # Use the median of nearby valid foreground depths on the skeleton.
    # Projection follows the existing CMCor RGB-D point cloud convention.
    samples = np.zeros_like(depth)
    h, w = depth.shape
    for y, x in np.argwhere(skeleton):
        patch = np.s_[max(0,y-1):y+2, max(0,x-1):x+2]
        local = depth[patch]
        valid = local[foreground[patch] & (local>=150) & (local<=2000)]
        if valid.size:
            samples[y,x] = np.median(valid)
    valid = skeleton & (samples>0)
    points, _ = depth_mask_to_points(samples, valid, camera_matrix)
    xyz = np.full((*depth.shape,3), np.nan)
    xyz[valid] = points

    return skeleton, zone > 0, xyz, junctions


def next_grasp_offsets(foreground, depth, camera_matrix, point, grasp_mask):
    """Sample signed 1 cm offsets along the two branches of the grasp skeleton."""
    skeleton, crossing, xyz, _ = grasp_skeleton(foreground, depth, camera_matrix)
    seeds = np.argwhere(skeleton & (grasp_mask > 0) & np.isfinite(xyz).all(axis=2))
    if not len(seeds):
        return []
    distances = np.linalg.norm(xyz[tuple(seeds.T)] - point, axis=1)
    seed = tuple(seeds[np.argmin(distances)])
    if crossing[seed] or distances.min() > .015:
        return []

    height, width = skeleton.shape

    def adjacent(pixel):
        y, x = pixel
        return [(y + dy, x + dx) for dy, dx in NEIGHBORS
                if 0 <= y + dy < height and 0 <= x + dx < width
                and skeleton[y + dy, x + dx]
                and (not (dy and dx) or not (skeleton[y, x + dx] or skeleton[y + dy, x]))]

    starts = adjacent(seed)
    if len(starts) > 2:
        return []

    paths = []
    for start in starts:
        path = [seed]
        visited = {seed}
        nxt = start
        while nxt not in visited and not crossing[nxt]:
            step = np.linalg.norm(xyz[nxt] - xyz[path[-1]])
            if not np.isfinite(step) or step > .015:
                break
            previous = path[-1]
            path.append(nxt)
            visited.add(nxt)
            ahead = [neighbor for neighbor in adjacent(nxt) if neighbor != previous]
            if len(ahead) != 1:
                break
            nxt = ahead[0]
        paths.append(path)

    # In a closed loop the two traces revisit the same cable. Split at half its length.
    closed = len(paths) == 2 and paths[0][1:] == paths[1][:0:-1] and len(paths[0]) > 2
    if not closed and len(paths) == 2 and set(paths[0][1:]).intersection(paths[1][1:]):
        return []
    sides = []
    for path in paths:
        coords = xyz[tuple(np.asarray(path).T)]
        if closed:
            coords = np.vstack((coords, coords[0]))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
        limit = arc[-1] / 2 if closed else arc[-1] - .01
        # The midpoint of a loop belongs to the first direction only.
        if closed and sides:
            limit -= 1e-8
        offsets = .01 * np.arange(1, int(np.floor((limit + 1e-9) / .01)) + 1)
        sides.append(np.column_stack([np.interp(offsets, arc, axis) for axis in coords.T]))

    return [dict(offset_cm=sign * (index + 1), point=side[index].tolist())
            for index in range(max(map(len, sides), default=0))
            for sign, side in zip((1, -1), sides) if index < len(side)]


def find_first_grasps(foreground, depth, camera_matrix, *,
                      distance_m=.05, clearance_m=.01, right_margin_px=22):
    """Return ranked candidates, all endpoint diagnostics and crossing candidates."""
    skeleton, zone, xyz, junctions = grasp_skeleton(foreground, depth, camera_matrix)
    degree = sum(bit.astype(np.uint8) for bit in neighbors(skeleton))
    h, w = depth.shape

    candidates = []
    for y, x in np.argwhere(skeleton & (degree==1)):
        start = (int(y),int(x))
        entry = dict(endpoint_xy=[int(x),int(y)])
        if w - x <= right_margin_px:
            entry['rejected'] = 'right_side_fixed_end'
        elif min(x,y,w-1-x,h-1-y) <= 5 or zone[start]:
            entry['rejected'] = 'near_border_or_crossing'
        else:
            result, reason = trace(skeleton,start,zone,xyz,distance_m,clearance_m)
            if result is None:
                entry['rejected'] = reason
            elif has_depth_continuation(result['path_xy'],depth):
                entry['rejected'] = 'depth_continues_beyond_endpoint'
            else:
                entry.update(result)
                entry['inward_points_camera_m'] = inward_grasp_points(skeleton, zone, xyz, result, clearance_m=clearance_m)
                entry['outward_points_camera_m'] = outward_grasp_points(skeleton, zone, xyz, result, clearance_m=clearance_m)
                pixel = np.asarray(result['pixel_xy'])
                clearance = min((np.linalg.norm(pixel-[j['x'],j['y']]) for j in junctions),
                                default=float(max(h,w)))
                entry['crossing_clearance_px'] = float(clearance)
        candidates.append(entry)

    eligible = sorted((c for c in candidates if 'rejected' not in c),
                      key=lambda c: (c['crossing_clearance_px'], not c['stopped_at_crossing']),
                      reverse=True)
    for number, candidate in enumerate(eligible, 1):
        candidate['grasp_number'] = number
    return eligible, candidates, junctions
