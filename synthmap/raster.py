"""Rasterise a MapGraph into an occupancy grid + topological ground truth (GTMap).

Free space = union of corridor bands (rectangles of the corridor width, no caps), plus
  * at intersections (degree >= 3): the intersection polygon (below)
  * at corners / bends (degree 2): a patch closing the corner (rectangle on 'grid',
    disc on 'organic')
  * at dead ends: a square ('grid') or round ('organic') cap

Intersection polygon (green): the polygon through the wall corners where neighbouring
corridors meet (the inner corner of each pair of angularly adjacent corridors). Each
corridor is cut by the straight line between its two corners, so a corridor that meets
corridors of different width on its two sides gets an oblique cut (a trapezoid). A side without a corner (straight continuation,
angle ~180 deg) uses the cut distance of the other side. On orthogonal maps this gives
the exact crossing rectangle.

Pathways (white): every other free cell, assigned to the corridor that contains it;
corridors chained through degree-2 nodes form one pathway of the reduced graph.
Dead ends (blue): 'branch' = the whole leaf pathway, 'tip' = only the end.
"""
import numpy as np

from .gtmap import DEAD_END, INTERSECTION, GTMap, build_jmask
from .util import densify

STRAIGHT_TOL = np.radians(25)   # gaps within 180 +- 25 deg count as straight (no corner)


class _Seg:
    def __init__(self, a, b, w):
        self.a = np.asarray(a, float)
        self.b = np.asarray(b, float)
        self.w = float(w)
        d = self.b - self.a
        self.L = float(np.linalg.norm(d))
        self.u = d / self.L
        self.n = np.array([-self.u[1], self.u[0]])

    def in_band(self, P):
        r = P - self.a
        s = r @ self.u
        q = r @ self.n
        return (s >= -1e-9) & (s <= self.L + 1e-9) & (np.abs(q) <= self.w / 2 + 1e-9)

    def dist(self, P):
        r = P - self.a
        s = np.clip(r @ self.u, 0, self.L)
        return np.linalg.norm(r - s[..., None] * self.u, axis=-1)


def _window(shape, x0, y0, x1, y1):
    H, W = shape
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(W, int(np.ceil(x1)) + 1), min(H, int(np.ceil(y1)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None, None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    P = np.stack([xx, yy], -1).astype(float)
    return (slice(y0, y1), slice(x0, x1)), P


def points_in_polygon(P, poly, eps=1e-6):
    """Even-odd test, boundary inclusive. P (..., 2), poly (K, 2)."""
    x, y = P[..., 0], P[..., 1]
    inside = np.zeros(x.shape, bool)
    on_edge = np.zeros(x.shape, bool)
    K = len(poly)
    for k in range(K):
        a, b = poly[k], poly[(k + 1) % K]
        cond = (a[1] > y) != (b[1] > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            xc = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        inside ^= cond & (x < xc)
        ab = b - a
        L2 = float(ab @ ab)
        if L2 > 0:
            t = np.clip(((P - a) @ ab) / L2, 0, 1)
            on_edge |= np.linalg.norm(P - (a + t[..., None] * ab), axis=-1) <= eps
    return inside | on_edge


def junction_polygon(c, dirs, widths, lengths, anchors=None, cut_margin=0.0, return_cuts=False):
    """Corner polygon of an intersection at node c.

    dirs/widths/lengths: per incident corridor (direction pointing away from c).
    anchors: optional point on each corridor's centre line (default: c itself). With
    measured anchors the walls are the measured corridor walls, so the polygon follows
    corridors that no longer pass exactly through c (noisy maps).
    cut_margin: extra cells added to every cut (tolerance along each corridor).
    return_cuts: also return the cut across each corridor:
    [(right_end, left_end, width, right_is_corner, left_is_corner)]."""
    ang = np.array([np.arctan2(d[1], d[0]) for d in dirs])
    order = np.argsort(ang)
    k = len(order)
    U = [np.asarray(dirs[i], float) / np.linalg.norm(dirs[i]) for i in order]
    N = [np.array([-u[1], u[0]]) for u in U]
    Wd = [widths[i] / 2 for i in order]
    Lm = [0.45 * lengths[i] for i in order]
    if anchors is None:
        O = [np.asarray(c, float)] * k
    else:   # foot point of c on each centre line: s is measured from there
        O = [np.asarray(anchors[i], float) + ((c - np.asarray(anchors[i], float)) @ U[j]) * U[j]
             for j, i in enumerate(order)]

    def wall(a, s, side):          # side +1 = left wall, -1 = right wall
        return O[a] + s * U[a] + side * Wd[a] * N[a]

    left_s, right_s = [None] * k, [None] * k
    gaps = []
    for a in range(k):
        b = (a + 1) % k
        gap = (ang[order[b]] - ang[order[a]]) % (2 * np.pi)
        gaps.append(gap)
        if gap < np.pi - STRAIGHT_TOL:
            # left wall of a  x  right wall of b
            pa, pb = wall(a, 0, 1), wall(b, 0, -1)
            M = np.column_stack([U[a], -U[b]])
            t = np.linalg.solve(M, pb - pa)
            C = pa + t[0] * U[a]
            left_s[a] = float(np.clip((C - O[a]) @ U[a], -Wd[a], Lm[a]))
            right_s[b] = float(np.clip((C - O[b]) @ U[b], -Wd[b], Lm[b]))
    # every cut at least s_min beyond the node, so the node is always well inside
    s_min = 0.5 * min(Wd)
    for a in range(k):
        if left_s[a] is None:
            left_s[a] = right_s[a] if right_s[a] is not None else 0.0
        if right_s[a] is None:
            right_s[a] = left_s[a]
        left_s[a] = max(left_s[a], s_min) + cut_margin
        right_s[a] = max(right_s[a], s_min) + cut_margin
    poly = []
    for a in range(k):
        b = (a + 1) % k
        poly.append(wall(a, right_s[a], -1))
        poly.append(wall(a, left_s[a], 1))
        if gaps[a] >= np.pi - STRAIGHT_TOL:    # no corner on this side (straight or reflex):
            # follow both corridor ends to the node, so the end corner of a wider corridor
            # is inside the intersection instead of left as a sliver of pathway
            poly.append(wall(a, 0, 1))
            poly.append(wall(b, 0, -1))
    if return_cuts:
        # (right end, left end, width, right end is a corner, left end is a corner)
        cuts = [(wall(a, right_s[a], -1), wall(a, left_s[a], 1), 2 * Wd[a],
                 gaps[(a - 1) % k] < np.pi - STRAIGHT_TOL, gaps[a] < np.pi - STRAIGHT_TOL)
                for a in range(k)]
        return np.array(poly), cuts
    return np.array(poly)


def rasterize(g, deadend_region='branch', tip_factor=1.5, wall_margin=6, cut_margin=0.0):
    H, W = g.shape
    pos = g.pos
    segs = [_Seg(pos[u], pos[v], w) for u, v, w in g.edges]
    inc = g.incident()
    deg = g.degrees()
    wmax = max(s.w for s in segs)

    def out_dir(e, n):
        s = segs[e]
        return s.u if g.edges[e][0] == n else -s.u

    # ---------------- node patches ----------------
    patch = []
    jpoly = {}       # intersection label polygon (with cut_margin); the free space uses the
                     # exact polygon: with a margin the polygon edge between two corridors
                     # spans the wall corner and would cut it off
    for n in range(len(pos)):
        if deg[n] >= 3:
            dirs = [out_dir(e, n) for e, _ in inc[n]]
            args = (pos[n], dirs, [segs[e].w for e, _ in inc[n]], [segs[e].L for e, _ in inc[n]])
            patch.append(('poly', junction_polygon(*args)))
            jpoly[n] = junction_polygon(*args, cut_margin=cut_margin) if cut_margin else patch[-1][1]
        elif g.style == 'grid' and all(min(abs(segs[e].u[0]), abs(segs[e].u[1])) < 1e-9 for e, _ in inc[n]):
            hor = [segs[e].w / 2 for e, _ in inc[n] if abs(segs[e].u[0]) > abs(segs[e].u[1])]
            ver = [segs[e].w / 2 for e, _ in inc[n] if abs(segs[e].u[0]) <= abs(segs[e].u[1])]
            hx = max(ver) if ver else (max(hor) if deg[n] == 1 else 0.0)
            hy = max(hor) if hor else (max(ver) if deg[n] == 1 else 0.0)
            patch.append(('rect', hx, hy))
        else:
            patch.append(('disc', max(segs[e].w for e, _ in inc[n]) / 2))

    def in_patch(n, P):
        c = pos[n]
        kind = patch[n][0]
        if kind == 'rect':
            _, hx, hy = patch[n]
            return (np.abs(P[..., 0] - c[0]) <= hx + 1e-9) & (np.abs(P[..., 1] - c[1]) <= hy + 1e-9)
        if kind == 'disc':
            return np.linalg.norm(P - c, axis=-1) <= patch[n][1] + 1e-9
        return points_in_polygon(P, patch[n][1])

    def patch_window(n):
        if patch[n][0] == 'poly':
            p = patch[n][1]
            return _window((H, W), p[:, 0].min() - 1, p[:, 1].min() - 1, p[:, 0].max() + 1, p[:, 1].max() + 1)
        r = wmax / 2 + 2
        return _window((H, W), pos[n][0] - r, pos[n][1] - r, pos[n][0] + r, pos[n][1] + r)

    # ---------------- free space ----------------
    free = np.zeros((H, W), bool)
    for s in segs:
        m = s.w / 2 + 2
        sl, P = _window(free.shape, min(s.a[0], s.b[0]) - m, min(s.a[1], s.b[1]) - m,
                        max(s.a[0], s.b[0]) + m, max(s.a[1], s.b[1]) + m)
        if sl is not None:
            free[sl] |= s.in_band(P)
    for n in range(len(pos)):
        sl, P = patch_window(n)
        if sl is not None:
            free[sl] |= in_patch(n, P)

    # ---------------- reduced topological graph ----------------
    key = [n for n in range(len(pos)) if deg[n] != 2]
    if not any(deg[n] >= 3 for n in key):
        raise ValueError('graph has no intersection')
    red_id = {n: i + 1 for i, n in enumerate(key)}
    visited = set()
    chains = []          # (u_key, v_key, [orig edges], [orig nodes])
    for k in key:
        for e, nb in inc[k]:
            if e in visited:
                continue
            visited.add(e)
            ce, cn, cur, prev = [e], [k, nb], nb, e
            while deg[cur] == 2:
                e2, nb2 = [(ee, oo) for ee, oo in inc[cur] if ee != prev][0]
                if e2 in visited:
                    break
                visited.add(e2)
                ce.append(e2)
                cn.append(nb2)
                prev, cur = e2, nb2
            chains.append((k, cur, ce, cn))
    edge_red = np.zeros(len(segs) + 1, np.int64)   # orig edge index+1 -> reduced edge id
    for i, (_, _, ce, _) in enumerate(chains):
        for e in ce:
            edge_red[e + 1] = i + 1

    # ---------------- intersection regions ----------------
    junction = np.zeros((H, W), np.uint16)
    for n in key:
        if deg[n] < 3:
            continue
        p = jpoly[n]       # with cut_margin: extends into every corridor
        sl, P = _window((H, W), p[:, 0].min() - 1, p[:, 1].min() - 1, p[:, 0].max() + 1, p[:, 1].max() + 1)
        if sl is None:
            continue
        m = points_in_polygon(P, p) & free[sl] & (junction[sl] == 0)
        junction[sl][m] = red_id[n]
    # exact intersection regions (no cut_margin): the dead-end depth below is a property of
    # the map geometry, so the margin does not change which base maps are accepted
    junction0 = junction
    if cut_margin:
        junction0 = np.zeros((H, W), np.uint16)
        for n in key:
            if deg[n] < 3:
                continue
            sl, P = patch_window(n)
            m = in_patch(n, P) & free[sl] & (junction0[sl] == 0)
            junction0[sl][m] = red_id[n]

    # ---------------- pathway assignment ----------------
    best = np.full((H, W), np.inf)
    best_e = np.zeros((H, W), np.int64)
    for i, s in enumerate(segs):
        m = wmax / 2 + 3
        sl, P = _window(free.shape, min(s.a[0], s.b[0]) - m, min(s.a[1], s.b[1]) - m,
                        max(s.a[0], s.b[0]) + m, max(s.a[1], s.b[1]) + m)
        if sl is None:
            continue
        # cells inside a corridor band prefer that corridor; patch-only cells
        # (corner fills, dead-end caps) fall back to nearest normalised distance
        d = s.dist(P) / (s.w / 2) + np.where(s.in_band(P), 0.0, 10.0)
        upd = d < best[sl]
        best[sl][upd] = d[upd]
        best_e[sl][upd] = i + 1
    edge_id = np.where(free & (junction == 0), edge_red[best_e], 0).astype(np.uint16)

    # ---------------- vector GT ----------------
    nodes = []
    for n in key:
        nd = {'id': red_id[n], 'type': INTERSECTION if deg[n] >= 3 else DEAD_END,
              'degree': int(deg[n]), 'pt': pos[n].astype(float).copy()}
        nodes.append(nd)
    edges = []
    for i, (u, v, ce, cn) in enumerate(chains):
        leaf = deg[u] == 1 or deg[v] == 1
        edges.append({'id': i + 1, 'u': red_id[u], 'v': red_id[v],
                      'type': 'dead_end_branch' if leaf else 'pathway',
                      'width': [float(segs[e].w) for e in ce],
                      'polyline': densify(pos[cn], 2.0)})
        if leaf:
            de = red_id[u] if deg[u] == 1 else red_id[v]
            nodes[de - 1].update({'leaf_edge': i + 1, 'region': deadend_region,
                                  'tip_radius': tip_factor * max(edges[-1]['width'])})

    # dead-end depth: end wall -> edge of the intersection it hangs off (Euclidean, so a
    # lower bound for bent branches)
    for nd in nodes:
        if nd['type'] != DEAD_END:
            continue
        ed = edges[nd['leaf_edge'] - 1]
        jid = ed['u'] if ed['v'] == nd['id'] else ed['v']
        ys, xs = np.nonzero(junction0 == jid)
        w_end = ed['width'][-1] if ed['v'] == nd['id'] else ed['width'][0]
        d = float(np.min(np.hypot(xs - nd['pt'][0], ys - nd['pt'][1]))) if len(xs) else 0.0
        nd['depth'] = d + w_end / 2
        nd['depth_ratio'] = nd['depth'] / max(ed['width'])

    loops = len(edges) - len(nodes) + 1
    gt = GTMap(free, build_jmask(free, junction, wall_margin), edge_id, nodes, edges, loops,
               meta={'style': g.style, 'deadend_region': deadend_region,
                     'structures': g.meta.get('structures', {}),
                     'source_graph': {'pos': pos.tolist(),
                                      'edges': [[int(u), int(v), float(w)] for u, v, w in g.edges]}})
    gt.relabel()
    return gt
