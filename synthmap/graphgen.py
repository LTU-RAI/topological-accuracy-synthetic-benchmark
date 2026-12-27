"""Random corridor graphs that are later rasterised into occupancy maps.

Two styles:
  grid    - orthogonal corridors on a jittered lattice
  organic - corridors at arbitrary angles on a pruned Delaunay graph

Each corridor graph edge is (u, v, width_in_cells). Node positions are in
pixel index coordinates: x = column, y = row, cell centres at integers.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Delaunay

from .util import UnionFind, rand_int, rand_uniform, seg_point_dist, seg_seg_dist


@dataclass
class MapGraph:
    pos: np.ndarray            # (N, 2) float, (x, y)
    edges: list                # [(u, v, width)]
    shape: tuple               # (H, W)
    style: str                 # 'grid' | 'organic'
    meta: dict = field(default_factory=dict)

    def degrees(self):
        deg = np.zeros(len(self.pos), int)
        for u, v, _ in self.edges:
            deg[u] += 1
            deg[v] += 1
        return deg

    def incident(self):
        inc = [[] for _ in range(len(self.pos))]
        for i, (u, v, _) in enumerate(self.edges):
            inc[u].append((i, v))
            inc[v].append((i, u))
        return inc

    def is_connected(self):
        uf = UnionFind(len(self.pos))
        for u, v, _ in self.edges:
            uf.union(u, v)
        return len({uf.find(i) for i in range(len(self.pos))}) == 1


def _drop_isolated(pos, edges):
    used = sorted({u for u, _, _ in edges} | {v for _, v, _ in edges})
    remap = {o: i for i, o in enumerate(used)}
    return pos[used], [(remap[u], remap[v], w) for u, v, w in edges]


def _shorten_leaves(rng, pos, edges, shorten, min_len, round_int, factor=2.0, min_w=11):
    """Shorten the leaf pathways at random, but not below min_len or a dead-end depth of
    factor x their width. A leaf that is too short for that even at its full length gets a
    narrower corridor (>= min_w). Returns (pos, edges)."""
    deg = np.zeros(len(pos), int)
    for u, v, _ in edges:
        deg[u] += 1
        deg[v] += 1
    pos = pos.copy()
    out = []
    wmax = np.zeros(len(pos))
    for u, v, w in edges:
        wmax[u], wmax[v] = max(wmax[u], w), max(wmax[v], w)
    for u, v, w in edges:
        for leaf, other in ((u, v), (v, u)):
            if deg[leaf] == 1 and deg[other] != 1:
                d = pos[leaf] - pos[other]
                L = float(np.linalg.norm(d))
                edge = 0.5 * wmax[other] + 4          # node to the edge of its intersection
                fit = (L - edge) / (factor - 0.5)     # widest corridor with that depth
                if factor > 2.0 and w > fit:
                    w = max(min_w, 2 * int((fit - 1) // 2) + 1 if round_int else fit)
                need = edge + (factor - 0.5) * w if factor > 2.0 else 0
                newL = max(rand_uniform(rng, shorten) * L, min(max(min_len, need), L))
                p = pos[other] + d * newL / L
                pos[leaf] = np.round(p) if round_int else p
        out.append((u, v, w))
    return pos, out


def _odd_width(rng, spec):
    w = rand_int(rng, spec)
    return w if w % 2 == 1 else w + 1


def generate_grid_graph(rng, p, max_attempts=200):
    for _ in range(max_attempts):
        nx, ny = rand_int(rng, p['nx']), rand_int(rng, p['ny'])
        margin = int(p.get('margin', 35))
        if 'map_spacing' in p:
            # per map: a mean lattice spacing (some maps dense, some sparse), every gap
            # jittered around it, never below min_spacing; denser maps get more lattice
            # lines (x spacing_ref / spacing), so the map size stays similar
            s_map = rand_uniform(rng, p['map_spacing'])
            jit = float(p.get('spacing_jitter', 0.3))
            f = max(1.0, float(p.get('spacing_ref', s_map)) / s_map)
            nx, ny = int(round(nx * f)), int(round(ny * f))

            def gaps(n):
                g = np.round(s_map * rng.uniform(1 - jit, 1 + jit, n))
                return np.maximum(g, p.get('min_spacing', 48)).astype(int)
        else:
            sp = p['spacing']

            def gaps(n):
                return rng.integers(sp[0], sp[1] + 1, n)
        gx, gy = gaps(nx - 1), gaps(ny - 1)
        xs = margin + np.concatenate([[0], np.cumsum(gx)])
        ys = margin + np.concatenate([[0], np.cumsum(gy)])
        # dense maps get narrower corridors: wall_min of wall between parallel corridors
        wcap = int(min(np.min(gx, initial=10 ** 6), np.min(gy, initial=10 ** 6)) - p.get('wall_min', 16))
        wcap -= 1 - wcap % 2                  # odd
        W, H = int(xs[-1] + margin + 1), int(ys[-1] + margin + 1)

        def idx(i, j):
            return j * nx + i
        lat = [(idx(i, j), idx(i + 1, j)) for j in range(ny) for i in range(nx - 1)] + \
              [(idx(i, j), idx(i, j + 1)) for j in range(ny - 1) for i in range(nx)]
        n_total = nx * ny
        target = max(4, int(round(rand_uniform(rng, p['keep_fraction']) * n_total)))

        # random connected subset grown from a random seed node
        sub = {int(rng.integers(n_total))}
        while len(sub) < target:
            frontier = [b if a in sub else a for a, b in lat if (a in sub) != (b in sub)]
            sub.add(frontier[int(rng.integers(len(frontier)))])

        cand = [e for e in lat if e[0] in sub and e[1] in sub]
        order = rng.permutation(len(cand))
        uf = UnionFind(n_total)
        chosen, rest = [], []
        for k in order:
            a, b = cand[k]
            (chosen if uf.union(a, b) else rest).append((a, b))
        for a, b in rest:
            if rng.random() < p.get('loop_prob', 0.2):
                chosen.append((a, b))

        pos = np.array([[xs[k % nx], ys[k // nx]] for k in range(n_total)], float)
        edges = [(a, b, min(_odd_width(rng, p['width']), wcap)) for a, b in chosen]
        pos, edges = _drop_isolated(pos, edges)
        pos, edges = _shorten_leaves(rng, pos, edges, p.get('leaf_shorten', [0.4, 1.0]),
                                     p.get('min_leaf_len', 40), round_int=True,
                                     factor=p.get('deadend_factor', 2.0))
        g = MapGraph(pos, edges, (H, W), 'grid', {'nx': nx, 'ny': ny})
        deg = g.degrees()
        if (deg >= 3).sum() >= p.get('min_intersections', 1) and (deg == 1).sum() >= 1:
            return g
    raise RuntimeError('grid generator: could not satisfy constraints')


def match_bend_widths(g, straight_tol=10.0, taper=1.5):
    """Organic maps: the two pathways meeting at a bend (degree-2 node that is not a
    straight continuation) get the same width at the bend. A bend between corridors of
    different width can leave a wedge of free space that is neither pathway nor
    intersection (an unlabelled dead end). The wider pathway keeps its width away from the
    bend: it is split `taper` x its width from the bend and the piece at the bend gets the
    narrower width (the width then changes on a straight line); if it is too short for
    that, the whole edge gets the narrower width. Returns a new MapGraph."""
    pos = [np.asarray(q, float) for q in g.pos]
    edges = list(g.edges)
    n_split = n_narrowed = 0
    for _ in range(10 * len(edges) + 10):
        inc = [[] for _ in pos]
        for i, (u, v, _) in enumerate(edges):
            inc[u].append((i, v))
            inc[v].append((i, u))
        todo = None
        for n, ie in enumerate(inc):
            if len(ie) != 2:
                continue
            (e1, o1), (e2, o2) = ie
            w1, w2 = edges[e1][2], edges[e2][2]
            if abs(w1 - w2) < 1e-6 or \
                    _angle_between(pos[o1] - pos[n], pos[o2] - pos[n]) >= 180 - straight_tol:
                continue
            todo = (n, (e1, o1, w1), (e2, o2, w2))
            break
        if todo is None:
            break
        n, a, b = todo
        (ew, ow, ww), (_, _, wn) = (a, b) if a[2] > b[2] else (b, a)
        d = pos[ow] - pos[n]
        L = float(np.linalg.norm(d))
        t = taper * ww
        if L > 2 * t:
            k = len(pos)
            pos.append(pos[n] + d / L * t)
            edges[ew] = (n, k, wn)
            edges.append((k, ow, ww))
            n_split += 1
        else:
            u, v, _ = edges[ew]
            edges[ew] = (u, v, wn)
            n_narrowed += 1
    meta = dict(g.meta)
    meta['bend_widths_matched'] = {'split': n_split, 'narrowed': n_narrowed}
    return MapGraph(np.array(pos), edges, g.shape, g.style, meta)


def _poisson_disk(rng, W, H, d, margin, attempts=4000):
    pts = []
    for _ in range(attempts):
        q = rng.uniform([margin, margin], [W - 1 - margin, H - 1 - margin])
        if all(np.hypot(*(q - p)) >= d for p in pts):
            pts.append(q)
    return np.array(pts)


def _angle_between(u, v):
    c = np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)
    return np.degrees(np.arccos(c))


def generate_organic_graph(rng, p, max_attempts=200):
    for _ in range(max_attempts):
        W, H = rand_int(rng, p['size_x']), rand_int(rng, p['size_y'])
        d = rand_uniform(rng, p['node_spacing'])
        margin = int(p.get('margin', 35))
        pts = _poisson_disk(rng, W, H, d, margin)
        if len(pts) < 5:
            continue
        tri = Delaunay(pts)
        cand = set()
        for s in tri.simplices:
            for i in range(3):
                a, b = sorted((int(s[i]), int(s[(i + 1) % 3])))
                cand.add((a, b))
        maxlen = p.get('max_edge_factor', 1.7) * d
        cand = [e for e in sorted(cand) if np.linalg.norm(pts[e[0]] - pts[e[1]]) <= maxlen]
        cand = [cand[k] for k in rng.permutation(len(cand))]
        widths = {e: rand_uniform(rng, p['width']) for e in cand}
        wmax = float(np.max(p['width']))
        min_angle = p.get('min_angle', 50)
        wall = p.get('wall_min', 16)
        accepted = []

        def ok(a, b, w):
            A, B = pts[a], pts[b]
            for (c, e, wf) in accepted:
                shared = {a, b} & {c, e}
                if shared:
                    n = shared.pop()
                    o1 = b if n == a else a
                    o2 = e if n == c else c
                    if _angle_between(pts[o1] - pts[n], pts[o2] - pts[n]) < min_angle:
                        return False
                elif seg_seg_dist(A, B, pts[c], pts[e]) < (w + wf) / 2 + wall:
                    return False
            for k in range(len(pts)):
                if k in (a, b):
                    continue
                if seg_point_dist(A, B, pts[k]) < w / 2 + wmax / 2 + wall:
                    return False
            return True

        uf = UnionFind(len(pts))
        rest = []
        for a, b in cand:
            if uf.find(a) != uf.find(b) and ok(a, b, widths[(a, b)]):
                accepted.append((a, b, widths[(a, b)]))
                uf.union(a, b)
            else:
                rest.append((a, b))
        for a, b in rest:
            if (a, b, widths[(a, b)]) in accepted:
                continue
            if rng.random() < p.get('loop_prob', 0.3) and ok(a, b, widths[(a, b)]):
                accepted.append((a, b, widths[(a, b)]))

        # keep largest connected component
        uf = UnionFind(len(pts))
        for a, b, _ in accepted:
            uf.union(a, b)
        roots = [uf.find(a) for a, _, _ in accepted]
        if not roots:
            continue
        big = max(set(roots), key=roots.count)
        edges = [e for e, r in zip(accepted, roots) if r == big]
        pos, edges = _drop_isolated(pts.copy(), edges)
        pos, edges = _shorten_leaves(rng, pos, edges, p.get('leaf_shorten', [0.5, 1.0]),
                                     p.get('min_leaf_len', 45), round_int=False,
                                     factor=p.get('deadend_factor', 2.0))
        g = MapGraph(pos, edges, (H, W), 'organic', {'node_spacing': d})
        deg = g.degrees()
        if (deg >= 3).sum() >= p.get('min_intersections', 1) and (deg == 1).sum() >= 1 \
                and len(edges) >= p.get('min_edges', 6):
            return g
    raise RuntimeError('organic generator: could not satisfy constraints')
