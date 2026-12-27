"""Wall-boundary noise that keeps the topology of the map.

wall_bumps: disks of radius r are sampled uniformly over the map. A disk that overlaps a
    wall edge (contains both free and occupied cells) is either added (cells become
    occupied) or removed (cells become free). A bump is only allowed to change cells
    within `band` cells of the ORIGINAL wall edge, so it can never reach deep into a
    corridor or through a wall. Each bump is checked in a window around it: it is dropped
    if it changes the local structure of the free space, of the free space eroded by gap_r
    or of the free space dilated by wall_r (e.g. two bumps facing each other in a corridor).

roughen: flips random boundary cells within `band` of the original edge, but only cells
    that are *simple points* (digital topology) under both (8,4) and (4,8) adjacency.
    Flipping a simple point provably preserves the number of components and holes, so
    this gives ragged, scan-like walls with exactly the original topology.
"""
import numpy as np
from scipy import ndimage as ndi

from . import topology
from .util import rand_uniform

_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _build_simple_lut():
    lut = np.zeros(256, bool)
    S4, S8 = topology.S4, topology.S8
    edge_nb = [(0, 1), (1, 2), (2, 1), (1, 0)]
    for code in range(256):
        X = np.zeros((3, 3), bool)
        for b, (dy, dx) in enumerate(_OFFS):
            if code >> b & 1:
                X[1 + dy, 1 + dx] = True
        bg = ~X
        bg[1, 1] = False
        # (8,4): fg 8-components in N8*, bg 4-components 4-adjacent to p
        t8 = ndi.label(X, S8)[1]
        lb, _ = ndi.label(bg, S4)
        t4b = len({lb[p] for p in edge_nb if lb[p] > 0})
        # (4,8): fg 4-components 4-adjacent to p, bg 8-components in N8*
        lf, _ = ndi.label(X, S4)
        t4 = len({lf[p] for p in edge_nb if lf[p] > 0})
        t8b = ndi.label(bg, S8)[1]
        lut[code] = (t8 == 1 and t4b == 1) and (t4 == 1 and t8b == 1)
    return lut


SIMPLE_LUT = _build_simple_lut()


def _boundary_count(free):
    return int((free & ndi.binary_dilation(~free, topology.S4)).sum())


def _partition(mask, st, min_size=0):
    """Component structure of a window: how the border cells are grouped into components
    (canonical labels) and the number of interior components (larger than min_size)."""
    lab, n = ndi.label(mask, st)
    border = np.concatenate([lab[0, :], lab[-1, :], lab[1:-1, 0], lab[1:-1, -1]])
    _, first, inv = np.unique(border, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    code = np.where(border == 0, -1, rank[inv.ravel()])
    touching = set(np.unique(border[border > 0]).tolist())
    if min_size > 0 and n:
        sz = np.bincount(lab.ravel())
        interior = sum(1 for k in range(1, n + 1) if k not in touching and sz[k] > min_size)
    else:
        interior = n - len(touching)
    return code.tobytes(), interior


def _local_signature(fr, gap_r, wall_r, e):
    """Local structure of free space, eroded free space (> gap_r from walls) and dilated
    free space (walls thinned by wall_r) in the window fr[e:-e, e:-e]."""
    core = (slice(e, -e), slice(e, -e))
    masks = [(fr[core], 0)]
    if gap_r > 0:
        masks.append(((ndi.distance_transform_edt(fr) > gap_r)[core], int(np.ceil(2 * gap_r + 1) ** 2)))
    if wall_r > 0:
        masks.append(((ndi.distance_transform_edt(~fr) <= wall_r)[core], int(np.ceil(2 * wall_r + 1) ** 2)))
    sig = []
    for m, ms in masks:
        for st, mm in ((topology.S4, m), (topology.S8, m), (topology.S8, ~m), (topology.S4, ~m)):
            sig.append(_partition(mm, st, ms))
    return sig


def wall_bumps(gt, rng, p, gap_r=2.0, wall_r=2.0, min_width=0, window=10):
    """Bumps are accepted one at a time if they keep the local structure (see
    _local_signature) in a window `window` cells around the bump: then the topology of the
    map, of its eroded and of its dilated free space is unchanged everywhere. The result is
    re-checked on the whole map at the end (all bumps are dropped if that fails)."""
    density = rand_uniform(rng, p.get('density', [3, 6]))      # bumps per 100 boundary cells
    rr = p.get('radius', [1.5, 2.5])
    p_add = float(p.get('p_add', 0.5))
    band = float(p.get('band', 2 * (max(rr) if isinstance(rr, (list, tuple)) else rr)))
    free0 = gt.free
    H, W = free0.shape
    din = ndi.distance_transform_edt(free0)      # free cells: distance to nearest obstacle
    dout = ndi.distance_transform_edt(~free0)    # obstacle cells: distance to nearest free
    n_target = int(round(density * _boundary_count(free0) / 100))
    expected = topology.signature(free0)
    free = free0.copy()
    e = int(np.ceil(max(gap_r, wall_r))) + 2      # extra margin for the local EDTs
    n_ok, n_add, n_rem, tries, rejected = 0, 0, 0, 0, 0
    while n_ok < n_target and tries < 20 * n_target + 200:
        tries += 1
        r = rand_uniform(rng, rr)
        R = int(np.ceil(r)) + 1
        cx, cy = rng.uniform(R + 3, W - R - 4), rng.uniform(R + 3, H - R - 4)
        x0, y0 = int(cx) - R, int(cy) - R
        sl = (slice(y0, y0 + 2 * R + 2), slice(x0, x0 + 2 * R + 2))
        yy, xx = np.mgrid[sl]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        vals = free[sl][disk]
        if vals.all() or not vals.any():
            continue                                   # not on a wall edge
        add = rng.random() < p_add
        if add:
            ch = disk & free[sl]
            if (din[sl][ch] > band).any():
                continue
        else:
            ch = disk & ~free[sl]
            if (dout[sl][ch] > band).any():
                continue
        m = window + e
        wy0, wy1 = max(0, y0 - m), min(H, y0 + 2 * R + 2 + m)
        wx0, wx1 = max(0, x0 - m), min(W, x0 + 2 * R + 2 + m)
        win = (slice(wy0, wy1), slice(wx0, wx1))
        before = free[win].copy()
        after = before.copy()
        after[y0 - wy0:y0 - wy0 + 2 * R + 2, x0 - wx0:x0 - wx0 + 2 * R + 2][ch] = not add
        if _local_signature(before, gap_r, wall_r, e) != _local_signature(after, gap_r, wall_r, e):
            rejected += 1
            continue
        free[win] = after
        n_ok += 1
        n_add += int(add)
        n_rem += int(not add)
    # safety net: the topology (and the robustness, if the input had it) is unchanged
    robust0 = topology.robust_ok(free0, expected, gap_r, wall_r, min_width)
    if not (topology.robust_ok(free, expected, gap_r, wall_r, min_width) if robust0
            else topology.signature(free) == expected):
        free, n_ok, n_add, n_rem = free0.copy(), 0, 0, 0
    out = gt.copy()
    out.free = free
    out.relabel()
    out.meta.setdefault('ops', []).append(
        {'op': 'wall_bumps', 'density_per_100_edge_cells': density, 'radius': rr,
         'p_add': p_add, 'band': band, 'target': n_target, 'applied': n_ok,
         'added': n_add, 'removed': n_rem, 'rejected': rejected})
    return out


def roughen(gt, rng, p):
    density = rand_uniform(rng, p.get('density', [10, 20]))    # flips per 100 boundary cells
    band = float(p.get('band', 1.5))
    free = gt.free.copy()
    H, W = free.shape
    din = ndi.distance_transform_edt(free)
    dout = ndi.distance_transform_edt(~free)
    allowed = (free & (din <= band)) | (~free & (dout <= band))
    allowed[:2, :] = allowed[-2:, :] = allowed[:, :2] = allowed[:, -2:] = False
    n_target = int(round(density * _boundary_count(free) / 100))
    weights = 1 << np.arange(8)
    flips, rounds = 0, 0
    while flips < n_target and rounds < 50:
        rounds += 1
        edge = (free & ndi.binary_dilation(~free, topology.S4)) | \
               (~free & ndi.binary_dilation(free, topology.S4))
        ys, xs = np.nonzero(edge & allowed)
        if len(ys) == 0:
            break
        sel = rng.permutation(len(ys))[:max(1, min(len(ys) // 4, n_target - flips))]
        for y, x in zip(ys[sel], xs[sel]):
            code = int(sum(int(free[y + dy, x + dx]) * w for (dy, dx), w in zip(_OFFS, weights)))
            if SIMPLE_LUT[code]:
                free[y, x] = not free[y, x]
                flips += 1
                if flips >= n_target:
                    break
    out = gt.copy()
    out.free = free
    out.relabel()
    out.meta.setdefault('ops', []).append(
        {'op': 'roughen', 'density_per_100_edge_cells': density, 'band': band,
         'target': n_target, 'applied': flips})
    return out
