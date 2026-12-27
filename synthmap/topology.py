"""Topology checks used to accept/reject every generated map.

signature(free) = (#free components 4-conn, #free components 8-conn,
                   #holes with obstacles 8-conn, #holes with obstacles 4-conn)
A valid map has signature (1, 1, L, L) where L = number of independent loops of the GT
graph (E - V + 1). Checking both dual connectivity pairs guarantees the result does not
depend on whether a method uses 4- or 8-connectivity.

robust: the signature must also survive eroding free space by `gap_r` cells (every
corridor wider than ~2*gap_r) and dilating it by `wall_r` cells (every wall thicker than
~2*wall_r), so noise cannot create near-closures or near-breaches.

min_width: every corridor must let a disc of diameter `min_width` cells pass (a robot of
that width). Measured on a 2x supersampled map, so even widths are exact (an axis-aligned
corridor of 6 cells passes min_width 6, one of 5 cells does not).
"""
import numpy as np
from scipy import ndimage as ndi

S4 = ndi.generate_binary_structure(2, 1)
S8 = ndi.generate_binary_structure(2, 2)


def _count(mask, st, min_size):
    lab, n = ndi.label(mask, st)
    if min_size <= 0 or n == 0:
        return n
    return int((np.bincount(lab.ravel())[1:] > min_size).sum())


def signature(free, min_size=0):
    """min_size > 0 ignores components of at most min_size cells (used for the eroded /
    dilated maps, where tapering wedge tips leave a few remnant cells)."""
    pad = np.pad(free, 1, constant_values=False)
    obs = ~pad
    return (_count(pad, S4, min_size), _count(pad, S8, min_size),
            _count(obs, S8, min_size) - 1, _count(obs, S4, min_size) - 1)


def min_width_ok(free, expected, min_width):
    """The free cells with clearance >= min_width / 2 cells (the centres of a disc of
    diameter min_width that fits) keep the topology signature. On the 2x supersampled map
    a corridor of w cells is 2w half cells wide and its largest clearance is w half cells.
    Remnants of at most ~(min_width + 1)^2 cells (tapering wedge tips) are ignored."""
    up = np.kron(free, np.ones((2, 2), dtype=bool))
    keep = ndi.distance_transform_edt(up) >= min_width
    return signature(keep, int(4 * (min_width + 1) ** 2)) == expected


def robust_ok(free, expected, gap_r=2.0, wall_r=2.0, min_width=0):
    if signature(free) != expected:
        return False
    if min_width > 0 and not min_width_ok(free, expected, min_width):
        return False
    if gap_r > 0:
        ms = int(np.ceil(2 * gap_r + 1) ** 2)
        if signature(ndi.distance_transform_edt(free) > gap_r, ms) != expected:
            return False
    if wall_r > 0:
        ms = int(np.ceil(2 * wall_r + 1) ** 2)
        pad = np.pad(free, 1, constant_values=False)
        dil = ndi.distance_transform_edt(~pad) <= wall_r
        if signature(dil[1:-1, 1:-1], ms) != expected:
            return False
    return True


def well_compose(free, fval=None, max_iter=50, tiny=4):
    """Remove 2x2 checkerboard (diagonal-only) contacts and tiny islands/pockets created
    by resampling. In a checkerboard block the cell whose interpolated value `fval` is
    closest to the 0.5 threshold (the least certain one) is flipped."""
    free = free.copy()
    amb = np.zeros(free.shape) if fval is None else np.abs(fval - 0.5)
    for _ in range(max_iter):
        a, b, c, d = free[:-1, :-1], free[:-1, 1:], free[1:, :-1], free[1:, 1:]
        cb = (a & d & ~b & ~c) | (b & c & ~a & ~d)
        if not cb.any():
            break
        for y, x in np.argwhere(cb):
            blk = free[y:y + 2, x:x + 2]
            if not ((blk[0, 0] == blk[1, 1]) and (blk[0, 1] == blk[1, 0]) and blk[0, 0] != blk[0, 1]):
                continue
            k = int(np.argmin(amb[y:y + 2, x:x + 2]))
            free[y + k // 2, x + k % 2] ^= True
    for target in (False, True):          # obstacle islands, then free pockets
        m = np.pad(free == target, 1, constant_values=not target)
        lab, n = ndi.label(m, S4)
        if n:
            sz = np.bincount(lab.ravel())
            small = (sz <= tiny)
            small[0] = False
            kill = small[lab][1:-1, 1:-1]
            free[kill] = not target
    return free


def validate(gt, expected_counts=None, gap_r=2.0, wall_r=2.0, min_width=0, obstacle_gap=5.0):
    """Return (errors, warnings, stats) for a GTMap.

    Maps with obstacles (gt.meta['obstacles'], see obstacles.py): the corridor checks below
    run on the map with the obstacles removed (it must be a valid map on its own); the map
    itself must have exactly one extra hole per obstacle, and every obstacle must keep
    obstacle_gap free cells to the walls and the other obstacles."""
    errors, warnings = [], []
    L = gt.loops
    exp = (1, 1, L, L)
    free = gt.free
    obstacles = gt.meta.get('obstacles')
    if obstacles is not None:
        from .obstacles import check_obstacles, obstacle_mask
        errors += check_obstacles(gt.free, obstacles, obstacle_gap)
        k = len(obstacles)
        sig_o = signature(gt.free)
        if sig_o != (1, 1, L + k, L + k):
            errors.append(f'topology signature with obstacles {sig_o} != expected '
                          f'{(1, 1, L + k, L + k)} ({k} obstacles)')
        free = gt.free | obstacle_mask(gt.shape, obstacles)
    sig = signature(free)
    if sig != exp:
        errors.append(f'topology signature {sig} != expected {exp}')
    elif min_width > 0 and not min_width_ok(free, exp, min_width):
        errors.append(f'corridor narrower than min_corridor_width {min_width} cells somewhere')
    elif not robust_ok(free, exp, gap_r, wall_r):
        errors.append(f'topology not robust (corridor < {2*gap_r} or wall < {2*wall_r} cells somewhere)')
    if gt.loops != len(gt.edges) - len(gt.nodes) + 1:
        errors.append('loops != E - V + 1 of GT graph')
    counts = gt.counts()
    if expected_counts is not None and counts != expected_counts:
        errors.append(f'counts {counts} != base {expected_counts}')

    for nd in gt.nodes:
        reg = gt.node_id == nd['id']
        if not reg.any():
            errors.append(f"node {nd['id']} has empty region")
            continue
        ncomp = ndi.label(reg, S8)[1]
        if ncomp != 1:
            warnings.append(f"node {nd['id']} region has {ncomp} components")
        x, y = nd['pt']
        xi, yi = int(round(x)), int(round(y))
        H, W = gt.shape
        if not (0 <= xi < W and 0 <= yi < H) or not gt.free[yi, xi]:
            errors.append(f"node {nd['id']} point {nd['pt']} not in free space")
        elif gt.node_id[yi, xi] != nd['id']:
            ys, xs = np.nonzero(reg)
            d = np.min(np.hypot(xs - x, ys - y))
            (errors if d > 3 else warnings).append(
                f"node {nd['id']} point is {d:.1f} cells outside its region")
    for ed in gt.edges:
        reg = gt.edge_id == ed['id']
        if not reg.any():
            errors.append(f"edge {ed['id']} has empty region")
            continue
        ncomp = ndi.label(reg, S8)[1]
        if ncomp != 1:
            warnings.append(f"edge {ed['id']} region has {ncomp} components")
    e = gt.edge_id.astype(np.int64)
    pad = np.pad(e, 1)
    H, W = e.shape
    pairs = set()
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        nb = pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        m = (e > 0) & (nb > 0) & (nb != e)
        pairs |= {tuple(sorted(p)) for p in zip(e[m].tolist(), nb[m].tolist())}
    if pairs:
        warnings.append(f'pathways touch directly (intersection does not reach the wall): {sorted(pairs)}')
    if (gt.free & (gt.class_map() == 1) & (gt.edge_id == 0)).any():
        errors.append('free pathway cells without pathway id')
    stats = {'signature': list(signature(gt.free) if obstacles is not None else sig), 'counts': counts}
    return errors, warnings, stats
