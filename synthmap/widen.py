"""Guarantee a minimum corridor width on a noisy map (instead of rejecting narrow maps).

1. Voronoi of the free space: a free cell is on the Voronoi diagram when it and a
   neighbour have their nearest obstacle cells far apart (> `ridge_sep` cells): it lies
   between two different walls (discrete generalised Voronoi diagram, from the feature
   transform of the Euclidean distance transform).
2. Pruned with the ground truth: for every GT pathway the Voronoi path between its two
   node points (intersection points / dead-end points) is the shortest path through the
   pathway's region and the regions of its two nodes that runs on Voronoi cells where it
   can (cells off the Voronoi cost `off_ridge_cost` times more). Spurs into wall noise and
   Voronoi branches outside the GT graph are thereby dropped.
3. Every cell within `carve_radius(min_width)` cells of a kept Voronoi cell is set free, so a
   disc of diameter `min_width` passes along every GT pathway. Wall tips cut loose by this
   (islands of <= 50 cells) and wall cells left touching only diagonally become free too.
4. Pockets off the GT pathways (e.g. a round bump cut out of a wall whose neck the edge
   roughening narrowed): every piece of the free space eroded by `gap_r` cells that is cut
   off from the rest is reconnected by carving the same disc along the shortest free path
   from it to the rest (its neck). Likewise a small wall tip whose core (wall cells more
   than `wall_r` from free space) is cut off from the rest of its wall is removed.
The labels of the new free cells are filled by GTMap.relabel().
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .gtmap import DEAD_END

_STEPS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2)))


def carve_radius(min_width):
    """Smallest carving radius (cells) that always passes topology.min_width_ok: on its 2x
    map the wall cell at offset (dx, dy) comes as close as (2dx - 1, 2dy - 1) half cells to
    the path cell, so every offset closer than min_width half cells must be carved. At least
    min_width / 2 + 0.5. Width 5: 3.0, width 6: 3.61 (offset (2, 3); 3.5 would leave it)."""
    d = np.arange(int(np.ceil(min_width)) + 2)
    half = np.maximum(2 * d - 1, 0)
    need = np.hypot(*np.meshgrid(half, half)) < min_width
    return max(min_width / 2.0 + 0.5, float(np.hypot(*np.meshgrid(d, d))[need].max()) + 1e-6)


def voronoi_ridge(free, ridge_sep=3.0):
    _, (iy, ix) = ndi.distance_transform_edt(free, return_indices=True)
    H, W = free.shape
    ridge = np.zeros_like(free)
    for dy, dx, _ in _STEPS:
        ys0, ys1 = (0, H - dy) if dy >= 0 else (-dy, H)
        xs0, xs1 = (0, W - dx) if dx >= 0 else (-dx, W)
        a = (slice(ys0, ys1), slice(xs0, xs1))
        b = (slice(ys0 + dy, ys1 + dy), slice(xs0 + dx, xs1 + dx))
        sep = np.hypot(iy[a].astype(float) - iy[b], ix[a].astype(float) - ix[b]) > ridge_sep
        m = sep & free[a] & free[b]
        ridge[a] |= m
        ridge[b] |= m
    return ridge


def _path(region, ridge, src, dst, off_cost):
    """Shortest 8-connected path in `region` (bool, window) from src to dst (y, x)."""
    idx = -np.ones(region.shape, np.int64)
    ys, xs = np.nonzero(region)
    idx[ys, xs] = np.arange(len(ys))
    cost = np.where(ridge, 1.0, off_cost)
    rows, cols, wts = [], [], []
    H, W = region.shape
    for dy, dx, L in _STEPS:
        y0, y1 = 0, H - dy
        x0, x1 = (0, W - dx) if dx >= 0 else (-dx, W)
        a = (slice(y0, y1), slice(x0, x1))
        b = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
        m = region[a] & region[b]
        rows.append(idx[a][m])
        cols.append(idx[b][m])
        wts.append(L * 0.5 * (cost[a][m] + cost[b][m]))
    n = len(ys)
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    s, t = idx[src], idx[dst]
    if s < 0 or t < 0:
        return None
    dist, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True)
    if not np.isfinite(dist[t]):
        return None
    out = [t]
    while out[-1] != s:
        out.append(pred[out[-1]])
    out = np.array(out)
    return ys[out], xs[out]


def _anchor(region, pt):
    """Cell of `region` nearest to the point (x, y)."""
    ys, xs = np.nonzero(region)
    k = int(np.argmin((xs - pt[0]) ** 2 + (ys - pt[1]) ** 2))
    return ys[k], xs[k]


def _clean_walls(free, max_island=50, max_iter=10):
    """Carving can cut a thin wall tip loose or leave wall cells that touch only
    diagonally: wall islands of at most max_island cells become free, and in a 2x2
    checkerboard block the wall cells become free (repeated until stable)."""
    from .topology import S8
    free = free.copy()
    for _ in range(max_iter):
        lab, n = ndi.label(np.pad(~free, 1, constant_values=True), S8)
        sz = np.bincount(lab.ravel())
        small = sz <= max_island
        small[0] = False
        changed = small[lab][1:-1, 1:-1]
        free[changed] = True
        a, b, c, d = free[:-1, :-1], free[:-1, 1:], free[1:, :-1], free[1:, 1:]
        cb = (a & d & ~b & ~c) | (b & c & ~a & ~d)
        if not cb.any() and not changed.any():
            break
        for y, x in np.argwhere(cb):
            free[y:y + 2, x:x + 2] = True
    return free


def _open_pockets(free, gap_r, r, max_iter=4, pad=25):
    """Carve (radius r) the neck of every free pocket that the erosion by gap_r cuts off
    (pieces larger than the validation's remnant size). Returns (free, number opened)."""
    from .topology import S4
    ms = int(np.ceil(2 * gap_r + 1) ** 2)
    free = free.copy()
    H, W = free.shape
    opened = 0
    for _ in range(max_iter):
        lab, n = ndi.label(ndi.distance_transform_edt(free) > gap_r, S4)
        if n < 2:
            break
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        main = int(sz.argmax())
        pockets = [k for k in range(1, n + 1) if k != main and sz[k] > ms]
        if not pockets:
            break
        carve = np.zeros_like(free)
        for k in pockets:
            ys, xs = np.nonzero(lab == k)
            for grow in (pad, 3 * pad):
                y0, y1 = max(0, ys.min() - grow), min(H, ys.max() + grow + 1)
                x0, x1 = max(0, xs.min() - grow), min(W, xs.max() + grow + 1)
                win = (slice(y0, y1), slice(x0, x1))
                src = lab[win] == main
                if src.any():
                    break
            else:
                continue
            reg = free[win]
            # the main-piece cell nearest to the pocket, then the shortest free path to it
            ty, tx = np.nonzero(lab[win] == k)
            dt, (iy, ix) = ndi.distance_transform_edt(~src, return_indices=True)
            b = int(np.argmin(dt[ty, tx]))
            t0 = (ty[b], tx[b])
            path = _path(reg, np.ones_like(reg), (iy[t0], ix[t0]), t0, 1.0)
            if path is None:
                continue
            carve[path[0] + y0, path[1] + x0] = True
            opened += 1
        if not carve.any():
            break
        c = ndi.distance_transform_edt(~carve) <= r
        c[:1, :] = c[-1:, :] = c[:, :1] = c[:, -1:] = False
        free |= c
    return free, opened


def _trim_wall_tips(free, wall_r, max_core=400):
    """Remove (set free) small wall tips whose core (wall cells > wall_r from free space)
    is cut off from the core of the rest of their wall, e.g. a roughened corner. Undone if
    it would change the topology. Returns (free, number removed)."""
    from .topology import S4, S8, signature
    ms = int(np.ceil(2 * wall_r + 1) ** 2)
    pad = np.pad(free, 1, constant_values=False)
    wall = ~pad
    core = ndi.distance_transform_edt(wall) > wall_r
    clab, nc = ndi.label(core, S4)       # 4-connected: a diagonal-only link also splits
    if nc < 2:
        return free, 0
    wlab, _ = ndi.label(wall, S8)
    csz = np.bincount(clab.ravel())
    owner = np.zeros(nc + 1, np.int64)
    ys, xs = np.nonzero(core)
    owner[clab[ys, xs]] = wlab[ys, xs]
    tips = []
    for w in np.unique(owner[1:]):
        ks = [k for k in range(1, nc + 1) if owner[k] == w and csz[k] > ms]
        if len(ks) > 1:
            big = max(ks, key=lambda k: csz[k])
            tips += [k for k in ks if k != big and csz[k] <= max_core]
    if not tips:
        return free, 0
    # every wall cell belongs to its nearest core piece; the domains of the tips go
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    dom = clab[iy, ix]
    rm = wall & np.isin(dom, tips) & (ndi.distance_transform_edt(~np.isin(clab, tips)) <= wall_r + 1.5)
    out = (pad | rm)[1:-1, 1:-1]
    if signature(out) != signature(free):
        return free, 0
    return out, len(tips)


def widen(gt, min_width=5.0, ridge_sep=3.0, off_ridge_cost=20.0, pad=4, gap_r=2.0, wall_r=2.0):
    """Carve the free space so every GT pathway has a corridor of min_width cells along its
    Voronoi path. Returns the GTMap (relabelled); gt.meta['ops'] records what changed."""
    free = gt.free
    H, W = free.shape
    ridge = voronoi_ridge(free, ridge_sep)
    nodes = {nd['id']: nd for nd in gt.nodes}
    keep = np.zeros_like(free)
    missing = []
    for ed in gt.edges:
        region = gt.edge_id == ed['id']
        ends = []
        for nid in (ed['u'], ed['v']):
            nd = nodes[nid]
            nreg = (gt.node_id == nid) if nd['type'] != DEAD_END else region
            region = region | nreg
            ends.append((nreg, nd['pt']))
        region &= free
        ys, xs = np.nonzero(region)
        if not len(ys):
            missing.append(ed['id'])
            continue
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        win = (slice(y0, y1), slice(x0, x1))
        reg_w = region[win]
        src = _anchor(ends[0][0][win] & reg_w if (ends[0][0][win] & reg_w).any() else reg_w,
                      (ends[0][1][0] - x0, ends[0][1][1] - y0))
        dst = _anchor(ends[1][0][win] & reg_w if (ends[1][0][win] & reg_w).any() else reg_w,
                      (ends[1][1][0] - x0, ends[1][1][1] - y0))
        p = _path(reg_w, ridge[win], src, dst, off_ridge_cost)
        if p is None:
            missing.append(ed['id'])
            continue
        keep[p[0] + y0, p[1] + x0] = True
    r = carve_radius(min_width)
    carve = ndi.distance_transform_edt(~keep) <= r
    carve[:1, :] = carve[-1:, :] = carve[:, :1] = carve[:, -1:] = False
    widened, pockets = _open_pockets(_clean_walls(free | carve), gap_r, r)
    widened, tips = _trim_wall_tips(_clean_walls(widened), wall_r)
    widened = _clean_walls(widened)
    new = widened & ~free
    out = gt.copy()
    out.free = widened
    out.relabel()
    out.meta.setdefault('ops', []).append(
        {'op': 'widen', 'min_width': float(min_width), 'carve_radius': round(r, 3), 'ridge_sep': ridge_sep,
         'voronoi_path_cells': int(keep.sum()), 'cells_freed': int(new.sum()),
         'pathways_without_path': missing, 'pockets_opened': pockets,
         'wall_tips_removed': tips})
    return out
