"""Small free-standing obstacles (clutter) placed in the open space of a map.

Every obstacle is a deformed disc of 1 - `diameter[1]` cells. The diameter d is an integer
drawn with P(d) ~ d^-size_exponent, so small obstacles are more common (d = 1 and 2
are a single cell and a 2x2 block). The disc (cell
centres within d/2 of the centre; the centre is on a cell centre for odd d and on a cell
corner for even d) is deformed by pulling its outline inwards with a random smooth radial
profile r(a) = d/2 * (1 - k * g(a)), g in [0, 1] from 2nd - 4th order harmonics,
k ~ U(deform). It therefore never gets wider than d. Shapes that are not one 4-connected
piece without pockets are re-sampled.

Placement: positions are sampled uniformly over the free space. An obstacle is accepted
only if every one of its cells is more than `min_gap` cells (centre distance >= min_gap + 1)
from every occupied cell (walls and the obstacles placed before), i.e. at least `min_gap`
free cells separate it from the walls on every side and from other obstacles, so a robot
can pass on both sides, and if it keeps `node_clearance` cells from every GT node point.
The number of obstacles is density (per 10 000 free cells) x free cells; when the space
runs out fewer are placed (logged in the op).

The obstacle cells become occupied and lose their region labels; the GT graph (nodes,
pathways, loops) is unchanged. gt.meta['obstacles'] lists the obstacles (validation uses
them: the map with the obstacles removed must be the valid source map, and the map with
them has exactly one extra hole per obstacle).
"""
import numpy as np
from scipy import ndimage as ndi

from .topology import S4, S8
from .util import rand_uniform


def sample_diameter(rng, p):
    lo, hi = (int(v) for v in p.get('diameter', [1, 6]))
    d = np.arange(lo, hi + 1)
    w = d.astype(float) ** -float(p.get('size_exponent', 1.0))
    return int(rng.choice(d, p=w / w.sum()))


def obstacle_shape(rng, d, deform):
    """Boolean mask (d x d) of one deformed disc of diameter d cells."""
    c = (d - 1) / 2.0                         # centre in mask coordinates
    yy, xx = np.mgrid[0:d, 0:d].astype(float)
    dy, dx = yy - c, xx - c
    rad = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    a = np.linspace(-np.pi, np.pi, 361)
    for _ in range(50):
        k = rand_uniform(rng, deform)
        amp = [rng.uniform(0, 1.0 / n) for n in (2, 3, 4)]
        ph = rng.uniform(0, 2 * np.pi, 3)
        prof = lambda t: sum(am * np.cos(n * t + p_) for am, n, p_ in zip(amp, (2, 3, 4), ph))
        fa = prof(a)                          # g is normalised over the whole outline
        g = (prof(ang) - fa.min()) / max(fa.max() - fa.min(), 1e-9)
        m = rad <= d / 2.0 * (1 - k * g) + 1e-6
        m[rad <= rad.min() + 1e-9] = True     # the centre cell(s) always stay
        if ndi.label(m, S4)[1] == 1 and (ndi.binary_fill_holes(m, S4) == m).all():
            return m
    return rad <= d / 2.0 + 1e-6


def add_obstacles(gt, rng, p):
    density = rand_uniform(rng, p.get('density', [2.0, 4.0]))
    gap = float(p.get('min_gap', 5))
    node_clear = float(p.get('node_clearance', 3))
    deform = p.get('deform', [0.1, 0.35])
    free = gt.free.copy()
    H, W = free.shape
    n_target = int(round(density * free.sum() / 1e4))
    # distance of every cell to the nearest occupied cell centre, kept up to date (exactly
    # where it is < gap + 1, which is all the acceptance test needs)
    dist = ndi.distance_transform_edt(free)
    ok_pt = np.ones(free.shape, bool)
    for nd in gt.nodes:
        x, y = nd['pt']
        y0, y1 = max(0, int(y - node_clear) - 1), min(H, int(y + node_clear) + 2)
        x0, x1 = max(0, int(x - node_clear) - 1), min(W, int(x + node_clear) + 2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ok_pt[y0:y1, x0:x1] &= np.hypot(xx - x, yy - y) >= node_clear
    cand = np.argwhere(dist >= gap + 1)
    node_type = {nd['id']: nd['type'] for nd in gt.nodes}   # region of an obstacle centre
    obstacles, tries, max_tries = [], 0, 40 * n_target + 100
    while len(obstacles) < n_target and tries < max_tries and len(cand):
        tries += 1
        d = sample_diameter(rng, p)
        shape = obstacle_shape(rng, d, deform)
        cy, cx = cand[rng.integers(len(cand))]
        y0, x0 = cy - (d - 1) // 2, cx - (d - 1) // 2
        if y0 < 1 or x0 < 1 or y0 + d > H - 1 or x0 + d > W - 1:
            continue
        ys, xs = np.nonzero(shape)
        ys, xs = ys + y0, xs + x0
        if (dist[ys, xs] < gap + 1).any() or not ok_pt[ys, xs].all():
            continue
        # accept: mark occupied and update the distance map around it
        free[ys, xs] = False
        r = int(np.ceil(gap + 2))
        wy0, wy1 = max(0, y0 - r), min(H, y0 + d + r)
        wx0, wx1 = max(0, x0 - r), min(W, x0 + d + r)
        occ = np.ones((wy1 - wy0, wx1 - wx0), bool)
        occ[ys - wy0, xs - wx0] = False
        dist[wy0:wy1, wx0:wx1] = np.minimum(dist[wy0:wy1, wx0:wx1], ndi.distance_transform_edt(occ))
        dist[ys, xs] = 0
        c_px = [float(xs.mean()), float(ys.mean())]
        lab_e = int(gt.edge_id[int(round(c_px[1])), int(round(c_px[0]))])
        lab_n = int(gt.node_id[int(round(c_px[1])), int(round(c_px[0]))])
        region = node_type.get(lab_n, 'pathway' if lab_e else 'none')
        obstacles.append({'id': len(obstacles) + 1, 'diameter_cells': d, 'n_cells': int(len(ys)),
                          'center_pixel': [round(c_px[0], 2), round(c_px[1], 2)],
                          'cells_pixel': [[int(x), int(y)] for x, y in zip(xs, ys)],
                          'in_node': lab_n, 'in_pathway': lab_e, 'region': region})
    out = gt.copy()
    obst = ~free & gt.free
    out.free = free
    out.edge_id[obst] = 0
    out.node_id[obst] = 0
    out.meta['obstacles'] = obstacles
    out.meta.setdefault('ops', []).append(
        {'op': 'obstacles', 'density_per_10k_free_cells': density, 'target': n_target,
         'placed': len(obstacles), 'min_gap': gap, 'node_clearance': node_clear,
         'diameter': p.get('diameter', [1, 6]), 'size_exponent': p.get('size_exponent', 1.0),
         'deform': deform, 'tries': tries})
    return out


def obstacle_mask(shape, obstacles):
    m = np.zeros(shape, bool)
    for o in obstacles:
        c = np.asarray(o['cells_pixel'], int).reshape(-1, 2)
        m[c[:, 1], c[:, 0]] = True
    return m


def check_obstacles(free, obstacles, min_gap):
    """Errors for the obstacle rules: every obstacle is one 4-connected piece without
    pockets, its cells are occupied, and all its cells are >= min_gap + 1 (centre distance)
    from any other occupied cell (walls and other obstacles)."""
    errors = []
    H, W = free.shape
    for o in obstacles:
        c = np.asarray(o['cells_pixel'], int).reshape(-1, 2)
        xs, ys = c[:, 0], c[:, 1]
        if len(c) == 0 or xs.min() < 0 or ys.min() < 0 or xs.max() >= W or ys.max() >= H:
            errors.append(f"obstacle {o['id']} empty or outside the map")
            continue
        if free[ys, xs].any():
            errors.append(f"obstacle {o['id']} has free cells")
            continue
        r = int(np.ceil(min_gap + 2))
        y0, y1 = max(0, ys.min() - r), min(H, ys.max() + r + 1)
        x0, x1 = max(0, xs.min() - r), min(W, xs.max() + r + 1)
        own = np.zeros((y1 - y0, x1 - x0), bool)
        own[ys - y0, xs - x0] = True
        if ndi.label(own, S4)[1] != 1 or ndi.label(own, S8)[1] != 1 or \
                not (ndi.binary_fill_holes(own, S4) == own).all():
            errors.append(f"obstacle {o['id']} is not one solid 4-connected piece")
        other = ~free[y0:y1, x0:x1] & ~own
        if other.any():
            d = ndi.distance_transform_edt(~other)[own].min()
            if d < min_gap + 1 - 1e-6:
                errors.append(f"obstacle {o['id']} only {d - 1:.1f} free cells from the wall "
                              f"or another obstacle (min_gap {min_gap})")
    return errors
