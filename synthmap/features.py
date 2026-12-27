"""Structures added to a corridor graph (MapGraph) before it is rasterised.

  corridor  a straight corridor with side branches at irregular spacing to one or both
            sides, like a hallway with doors. It grows from a node of the map (a dead end
            is extended, any other node gets a new corridor) in a free direction. Every side
            branch end and the corridor end is a growth tip (below).
  growth    a tip (the end of a side branch / corridor) is either
              connected to the map: a straight (grid: straight or L-shaped) pathway to a
                nearby node or onto a nearby pathway (which is split there), closing a loop;
              extended: a pathway of 1-3 segments with turns and side branches, whose ends
                are growth tips again (up to growth.max_depth levels);
              or left as a dead end.

The number of corridors is drawn per map (a count range that includes 0), so the density
of structures varies from map to map.

Every structure is placed only if it keeps `wall_min` cells of wall to everything that it
does not connect to (corridors are capsules of their width), the corridors meeting at a
node are at least `min_angle` apart and it stays within `max_grow` cells of the original
map; otherwise another anchor / direction / target is tried. Afterwards the map is shifted
so that everything is `margin` cells from the border.
"""
import numpy as np

from .util import rand_int, rand_uniform, seg_seg_dist, segments_cross


def _width(rng, spec, grid):
    w = rand_int(rng, spec) if grid else rand_uniform(rng, spec)
    if grid and int(w) % 2 == 0:
        w += 1
    return w


def _angle(u, v):
    c = np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)
    return np.degrees(np.arccos(c))


def _unit(v):
    return v / np.linalg.norm(v)


def _rot(v, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Layout:
    """Mutable copy of a MapGraph's geometry with a clearance test for new structures."""

    def __init__(self, g, wall, min_angle, max_grow=np.inf):
        self.pos = [np.asarray(p, float) for p in g.pos]
        self.edges = [tuple(e) for e in g.edges]
        self.wall, self.min_angle = wall, min_angle
        self.grid = g.style == 'grid'
        P = np.array(self.pos)
        self.lo, self.hi = P.min(0) - max_grow, P.max(0) + max_grow

    def incident(self, n):
        return [(i, v if u == n else u) for i, (u, v, _) in enumerate(self.edges) if n in (u, v)]

    def node_radius(self, n):
        ws = [w for u, v, w in self.edges if n in (u, v)]
        return max(ws) / 2 if ws else 0.0

    def _in_bounds(self, p, r):
        return bool(np.all(p - r >= self.lo) and np.all(p + r <= self.hi))

    def fits(self, new_pos, new_edges, drop=()):
        """new_pos: positions of the new nodes (indices continue after the existing ones);
        new_edges: (u, v, w) with any node indices; drop: indices of existing edges that
        are replaced (split)."""
        pos = self.pos + [np.asarray(p, float) for p in new_pos]
        kept = [e for j, e in enumerate(self.edges) if j not in drop]
        edges = kept + list(new_edges)
        new_e = range(len(kept), len(edges))
        for i in new_e:
            a, b, w = edges[i]
            if not (self._in_bounds(pos[a], w / 2) and self._in_bounds(pos[b], w / 2)):
                return False
        for i in new_e:
            a, b, w = edges[i]
            A, B = pos[a], pos[b]
            if np.linalg.norm(B - A) < 1e-6:
                return False
            for j, (c, e, wf) in enumerate(edges):
                if j == i or (j in new_e and j < i):
                    continue
                shared = {a, b} & {c, e}
                if shared:
                    if len(shared) == 2:
                        return False
                    n = shared.pop()
                    o1, o2 = (b if n == a else a), (e if n == c else c)
                    if _angle(pos[o1] - pos[n], pos[o2] - pos[n]) < self.min_angle:
                        return False
                    continue
                C, E = pos[c], pos[e]
                if segments_cross(A, B, C, E) or seg_seg_dist(A, B, C, E) < (w + wf) / 2 + self.wall:
                    return False
        return True

    def add(self, new_pos, new_edges, drop=()):
        self.pos += [np.asarray(p, float) for p in new_pos]
        self.edges = [e for j, e in enumerate(self.edges) if j not in drop] + list(new_edges)

    def try_add(self, new_pos, new_edges, drop=()):
        if self.fits(new_pos, new_edges, drop):
            self.add(new_pos, new_edges, drop)
            return True
        return False

    def snap(self, p):
        return np.round(p) if self.grid else np.asarray(p, float)

    def free_dirs(self, n, rng, outward):
        """Candidate directions for a new corridor at node n (unit vectors)."""
        inc = [self.pos[o] - self.pos[n] for _, o in self.incident(n)]
        if self.grid:
            cands = [np.array(d, float) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        else:
            base = np.arctan2(outward[1], outward[0])
            cands = [np.array([np.cos(t), np.sin(t)])
                     for t in base + np.radians(rng.uniform(-35, 35, 6))]
        return [d for d in cands if all(_angle(d, v) >= max(self.min_angle, 60) for v in inc)]

    def anchors(self, rng):
        """(node, direction) candidates, outward directions first (structures grow the map
        outwards, so they rarely collide with it)."""
        P = np.array(self.pos)
        c = P.mean(0)
        out = []
        for n in range(len(self.pos)):
            r = P[n] - c
            r = r / (np.linalg.norm(r) + 1e-9)
            for d in self.free_dirs(n, rng, r):
                out.append((float(d @ r) + rng.uniform(0, 0.6), n, d))
        out.sort(key=lambda t: -t[0])
        return [(n, d) for _, n, d in out]

    def tip_dir(self, t):
        (e, par), = self.incident(t)
        return _unit(self.pos[t] - self.pos[par]), self.edges[e][2], par

    def side_dir(self, rng, d):
        """Direction of a side branch off a pathway running along d."""
        s = rng.choice([1, -1])
        if self.grid:
            return np.array([-d[1], d[0]]) * s
        return _rot(d, s * rng.uniform(65, 115))

    def turn(self, rng, d):
        if self.grid:
            return np.array([-d[1], d[0]]) * rng.choice([1, -1])
        return _rot(d, rng.choice([1, -1]) * rng.uniform(25, 70))

    def to_graph(self, g, margin):
        """MapGraph with the structures, shifted so everything is `margin` cells from the
        border."""
        from .graphgen import MapGraph
        pts = []
        for u, v, w in self.edges:
            for p in (self.pos[u], self.pos[v]):
                pts += [p - w / 2 - 1, p + w / 2 + 1]
        pts = np.array(pts)
        lo, hi = pts.min(0), pts.max(0)
        shift = margin - np.floor(lo)
        pos = np.array(self.pos) + shift
        W, H = int(np.ceil(hi[0] + shift[0])) + margin + 1, int(np.ceil(hi[1] + shift[1])) + margin + 1
        return MapGraph(pos, list(self.edges), (H, W), g.style, dict(g.meta))


def _branch_len(rng, w_from, wb, p):
    """Side branch length from the node: at least the minimum dead-end depth (the end wall is
    wb / 2 past the node) beyond the corridor it leaves."""
    return w_from / 2 + (p.get('deadend_factor', 2.0) - 0.5) * wb + rand_uniform(rng, p.get('branch_extra', [6, 30]))


def add_corridor(rng, L, p, tries=60):
    """One corridor with side branches at irregular spacing. Returns the growth tips
    (side-branch ends and the corridor end), or None if it could not be placed."""
    grid = L.grid
    for n, d in L.anchors(rng)[:tries]:
        wm = _width(rng, p['width'], grid)
        nb = rand_int(rng, p['branches'])
        nrm = np.array([-d[1], d[0]])
        base = L.pos[n]
        k0 = len(L.pos)
        new_pos, new_edges, tips = [], [], []

        def node(pt):
            new_pos.append(L.snap(pt))
            return k0 + len(new_pos) - 1

        wbs = [_width(rng, p['branch_width'], grid) for _ in range(nb)]
        s = L.node_radius(n) + wbs[0] / 2 + L.wall + rand_uniform(rng, [0, 30])
        prev = n
        for k in range(nb):
            if k:     # every gap drawn on its own: irregular spacing along the corridor
                s += max(rand_uniform(rng, p['spacing']), (wbs[k - 1] + wbs[k]) / 2 + L.wall)
            b = node(base + d * s)
            new_edges.append((prev, b, wm))
            prev = b
            wb = wbs[k]
            sides = [1, -1] if rng.random() < p.get('p_both_sides', 0.35) else [int(rng.choice([1, -1]))]
            for side in sides:
                e = node(new_pos[b - k0] + nrm * side * _branch_len(rng, wm, wb, p))
                tips.append(e)
                new_edges.append((b, e, wb))
        end = s + wbs[-1] / 2 + (p.get('deadend_factor', 2.0) - 0.5) * wm + rand_uniform(rng, p['end_extra'])
        e = node(base + d * end)
        new_edges.append((prev, e, wm))
        tips.append(e)
        if L.try_add(new_pos, new_edges):
            return tips
    return None


def connect(rng, L, tip, gp, own_from, max_cands=15):
    """Connect a growth tip to the map that existed before its structure (nodes < own_from,
    so not to its own siblings): to a nearby node, or onto a nearby pathway (split there).
    Grid: straight or L-shaped (one corner). Closes a loop."""
    d, w, _ = L.tip_dir(tip)
    P = L.pos[tip]
    lo, hi = gp.get('connect_dist', [30, 250])
    cands = []
    for m in range(len(L.pos)):
        if m >= own_from or len(L.incident(m)) >= 4:
            continue
        dist = float(np.linalg.norm(L.pos[m] - P))
        if lo <= dist <= hi:
            cands.append((dist, m, None))
    for j, (u, v, wf) in enumerate(L.edges):
        if u >= own_from or v >= own_from:
            continue
        A, B = L.pos[u], L.pos[v]
        ab = B - A
        Lab = float(np.linalg.norm(ab))
        s = float((P - A) @ ab) / Lab
        if not L.node_radius(u) + w / 2 + L.wall <= s <= Lab - L.node_radius(v) - w / 2 - L.wall:
            continue
        X = L.snap(A + ab * s / Lab)
        dist = float(np.linalg.norm(X - P))
        if lo <= dist <= hi:
            cands.append((dist, j, X))
    cands.sort(key=lambda c: c[0])
    k0 = len(L.pos)
    for _, t, X in cands[:max_cands]:
        if X is None:           # node target
            M = L.pos[t]
            if L.grid and min(abs(M[0] - P[0]), abs(M[1] - P[1])) > 0.5:
                corners = [[np.array([P[0], M[1]])], [np.array([M[0], P[1]])]]
            else:
                corners = [[]]
            for cs in corners:
                chain = [tip] + [k0 + i for i in range(len(cs))] + [t]
                if L.try_add(cs, [(a, b, w) for a, b in zip(chain, chain[1:])]):
                    return True
        else:                   # split pathway t at X
            u, v, wf = L.edges[t]
            x = k0
            if L.try_add([X], [(tip, x, w), (u, x, wf), (x, v, wf)], drop=(t,)):
                return True
    return False


def extend(rng, L, tip, gp, p, tries=8):
    """Extend a growth tip by a pathway of 1-3 segments (turns, side branches). Returns the
    new tips (side-branch ends and the end), or None."""
    d0, w, _ = L.tip_dir(tip)
    for _ in range(tries):
        k0 = len(L.pos)
        new_pos, new_edges, tips = [], [], []
        prev, cur, d = tip, L.pos[tip].copy(), d0
        steps = rand_int(rng, gp.get('ext_steps', [1, 3]))
        for s in range(steps):
            if rng.random() < gp.get('p_turn', 0.5):
                d = L.turn(rng, d)
            cur = L.snap(cur + d * rand_uniform(rng, gp.get('ext_length', [45, 120])))
            new_pos.append(cur)
            k = k0 + len(new_pos) - 1
            new_edges.append((prev, k, w))
            prev = k
            if s < steps - 1 and rng.random() < gp.get('p_branch', 0.6):
                wb = _width(rng, p['branch_width'], L.grid)
                new_pos.append(L.snap(cur + L.side_dir(rng, d) * _branch_len(rng, w, wb, p)))
                kb = k0 + len(new_pos) - 1
                new_edges.append((k, kb, wb))
                tips.append(kb)
        tips.append(prev)
        if L.try_add(new_pos, new_edges):
            return tips
    return None


def grow(rng, L, tips, p, own_from):
    """Grow every tip (breadth first). Returns counts of what was done."""
    gp = p.get('growth') or {}
    pc, pe = gp.get('p_connect', 0.4), gp.get('p_extend', 0.3)
    max_depth = int(gp.get('max_depth', 2))
    done = {'connected': 0, 'extended': 0}
    queue = [(t, 0) for t in tips]
    while queue:
        t, depth = queue.pop(0)
        if len(L.incident(t)) != 1:      # another tip was connected to it: no longer a tip
            continue
        r = rng.random()
        if r < pc and connect(rng, L, t, gp, own_from):
            done['connected'] += 1
            continue
        if r < pc + pe and depth < max_depth:
            new = extend(rng, L, t, gp, p)
            if new is not None:
                done['extended'] += 1
                queue += [(k, depth + 1) for k in new]
    return done


def add_structures(rng, g, p):
    """p: the base-map style config (`corridors`, `wall_min`, `min_angle`, `margin`,
    `max_grow`). Returns (new MapGraph, counts of what was placed)."""
    cp = p.get('corridors')
    if not cp:
        return g, {}
    L = Layout(g, float(p.get('wall_min', 16)), float(p.get('min_angle', 50)),
               float(p.get('max_grow', np.inf)))
    placed = {'corridors': 0, 'connected': 0, 'extended': 0}
    for _ in range(rand_int(rng, cp['count'])):
        own_from = len(L.pos)
        tips = add_corridor(rng, L, cp)
        if tips is None:
            continue
        placed['corridors'] += 1
        done = grow(rng, L, tips, cp, own_from)
        placed['connected'] += done['connected']
        placed['extended'] += done['extended']
    out = L.to_graph(g, int(p.get('margin', 35)))
    out.meta['structures'] = placed
    return out, placed
