"""Re-derive intersection regions from the final (noisy) map geometry.

Transporting the intersection mask cell-by-cell through strip shifts and elastic warps
keeps it attached to the same cells, but the corridors around it move relative to each
other, so the transported region can end up beside the real crossing. For noisy variants
every intersection is therefore rebuilt from the map itself, using only the free space
and the pathway labels away from the crossing (which stay reliable):

1. Terminals: on every incident pathway a point well out along it (3 x the widest
   incident corridor from the node, at most half the pathway), on the Voronoi ridge
   (medial axis) of the free space.
2. Centre J and branches: J is the free cell with the smallest sum of shortest-path
   distances to all terminals (paths prefer the Voronoi ridge), i.e. where the medial
   axes of the corridors meet; branch i is the shortest path from J to terminal i. No
   straight corridor is assumed, so skewed, bent and offset crossings are followed.
   Branches may share a trunk from J (e.g. two offset T-junctions merged into one
   crossing); the trunk is part of the crossing. A pathway that returns to the same node
   (a loop) is blocked at its midpoint while tracing and its terminals sit at 35 %; if J
   lands on a terminal (the noise moved the crossing far along a short pathway), that
   terminal moves out to 80 % (45 % on a loop) and J is traced again.
3. Openings: walking out along each branch (past its trunk), the corridor is measured
   with a cut perpendicular to the branch, rays to both walls. The pathway opens at the
   first place where, for 3 cells in a row, both rays hit walls within the branch's
   normal width (median further out + max(4, 35 %)) and the whole cut lies in the
   branch's own corridor (every point nearer to this branch than to any other). This is
   just past the farther of the two wall tips. The cut there (+ cut_margin) runs
   straight across the pathway from wall to wall.
4. Region: all free cells reachable from J without crossing a cut. It reaches the real
   noisy walls everywhere; a wall pocket that opens only into the crossing is part of
   it. The node point is moved to J (and the pathway centre lines start there).
The region is then extended onto the adjacent wall cells (junction mask) as before. An
intersection whose branches cannot be traced (status 'kept') or whose region is not
closed ('leaked': the fill reaches a terminal or the window border) keeps its
transported region (about 0.05 % of the noisy intersections).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .gtmap import INTERSECTION, build_jmask
from .topology import S4
from .widen import _STEPS, voronoi_ridge

OFF_RIDGE_COST = 20.0
EXT = 2.0                 # cells a cut is extended into the wall at both ends


def _ray(free, p, n, maxd, step=0.5):
    """Distance from p along n to the first non-free cell (None if none within maxd)."""
    H, W = free.shape
    ds = np.arange(step, maxd + step, step)
    pts = p[None] + ds[:, None] * n[None]
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    inb = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    ok = np.zeros(len(ds), bool)
    ok[inb] = free[yi[inb], xi[inb]]
    hit = np.nonzero(~ok)[0]
    return float(ds[hit[0]] - step / 2) if len(hit) else None


def _draw_segment(mask, p, q):
    n = int(np.ceil(np.linalg.norm(q - p) / 0.25)) + 1
    pts = p[None] + np.linspace(0, 1, n)[:, None] * (q - p)[None]
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < mask.shape[1]) & (yi >= 0) & (yi < mask.shape[0])
    mask[yi[ok], xi[ok]] = True


def _arc(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _arc_point(P, cum, a):
    a = float(np.clip(a, 0, cum[-1]))
    k = int(np.clip(np.searchsorted(cum, a), 1, len(P) - 1))
    t = (a - cum[k - 1]) / max(cum[k] - cum[k - 1], 1e-9)
    return P[k - 1] + t * (P[k] - P[k - 1])


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _graph(region, cost):
    idx = -np.ones(region.shape, np.int64)
    ys, xs = np.nonzero(region)
    idx[ys, xs] = np.arange(len(ys))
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
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n, n)).tocsr()
    return G, idx, ys, xs


def _nearest_cell(mask, q, r, prefer=None):
    """Cell (y, x) of mask nearest to q = (x, y) within r, preferring `prefer` cells
    within r / 2; None if there is none."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    d = np.hypot(xs - q[0], ys - q[1])
    if prefer is not None:
        pm = prefer[ys, xs] & (d <= r / 2)
        if pm.any():
            k = np.nonzero(pm)[0][np.argmin(d[pm])]
            return ys[k], xs[k]
    k = int(np.argmin(d))
    return (ys[k], xs[k]) if d[k] <= r else None


def _cross_cut(free, P, cum, s, w, maxd):
    """Straight cut across branch P at arc s, perpendicular to the branch direction over
    the next 1.5 corridor widths: (point, normal, distance to the wall along +normal,
    along -normal; None if no wall within maxd)."""
    p = _arc_point(P, cum, s)
    # direction of the branch ahead (inside the corridor; behind, near the crossing, the
    # medial axis bends towards the crossing centre)
    a0, a1 = (s, s + 1.5 * w) if s + 1.5 * w <= cum[-1] else (cum[-1] - 1.5 * w, cum[-1])
    u = _unit(_arc_point(P, cum, a1) - _arc_point(P, cum, a0))
    if u is None:
        u = _unit(P[-1] - P[0])
    n = np.array([-u[1], u[0]])
    dl, dr = _ray(free, p, n, maxd), _ray(free, p, -n, maxd)
    return p, n, dl, dr


def _trace(gt, nid, c, inc, wmax, frac, ridge, loop):
    """Terminals, centre J and branch paths; a reason string if they cannot be found.
    loop[i]: branch i is one end of a pathway that returns to this node; that pathway is
    blocked at its midpoint so its two branches meet only at the node."""
    targets = []
    for (eid, P, w), f in zip(inc, frac):
        cum = _arc(P)
        targets.append(_arc_point(P, cum, min(3.0 * wmax, f * cum[-1])))
    pts = np.array([c] + targets)
    H, W = gt.shape
    pad = int(np.ceil(1.5 * wmax)) + 8
    x0, y0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
    x1, y1 = min(W, int(pts[:, 0].max()) + pad + 1), min(H, int(pts[:, 1].max()) + pad + 1)
    sl = (slice(y0, y1), slice(x0, x1))
    org = np.array([x0, y0], float)
    fw = gt.free[sl]
    rw = ridge[sl] & fw
    own = fw & ((gt.jmask[sl] == nid) | (gt.node_id[sl] == nid)
                | np.isin(gt.edge_id[sl], [e for e, _, _ in inc]))
    block = np.zeros(fw.shape, bool)
    for (eid, P, w), lp in zip(inc, loop):
        if lp:
            cum = _arc(P)
            p, n, dl, dr = _cross_cut(fw, P - org, cum, 0.5 * cum[-1], w, 3.0 * w)
            dl, dr = dl if dl is not None else 3.0 * w, dr if dr is not None else 3.0 * w
            _draw_segment(block, p - (dr + EXT) * n, p + (dl + EXT) * n)
    fw_open = fw & ~block
    own &= ~block

    # 1. terminals
    terms = []
    for (eid, P, w), q in zip(inc, targets):
        q = q - org
        t = _nearest_cell(fw & (gt.edge_id[sl] == eid), q, 0.75 * w, rw)
        if t is None:
            t = _nearest_cell(fw, q, 0.75 * w, rw)
        if t is None:
            return 'no terminal'
        terms.append(t)

    # 2. centre J and branch paths (own region first, all free space if not connected)
    cost = np.where(rw, 1.0, OFF_RIDGE_COST)
    for region in (own, fw_open):
        region = region.copy()
        for ty, tx in terms:
            region[ty, tx] = True
        G, idx, ys, xs = _graph(region, cost)
        ti = [idx[t] for t in terms]
        D, pred = dijkstra(G, directed=False, indices=ti, return_predecessors=True)
        tot = D.sum(0)
        if np.isfinite(tot).any():
            break
    else:
        return 'not connected'
    j = int(np.argmin(tot))
    paths = []
    for i in range(len(terms)):
        seq, v = [j], j
        while v != ti[i]:
            v = pred[i][v]
            seq.append(v)
        seq = np.array(seq)
        paths.append(np.column_stack([xs[seq], ys[seq]]).astype(float))
    return sl, org, fw, terms, ys[j], xs[j], paths, [_arc(P) for P in paths]


def _rederive_node(gt, nd, ridge, cut_margin, dbg=None):
    """Returns (slices, region mask, J (x, y) in map coords, status)."""
    nid = nd['id']
    c = np.asarray(nd['pt'], float)
    inc, ends = [], []
    for ed in gt.edges:
        pl = ed.get('polyline')
        if pl is None or len(pl) < 2:
            continue
        w = ed.get('width') or [20.0]
        pl = np.asarray(pl, float)
        if ed['u'] == nid:
            inc.append((ed['id'], pl, float(w[0])))
            ends.append((ed['u'], ed['v']))
        if ed['v'] == nid:
            inc.append((ed['id'], pl[::-1], float(w[-1])))
            ends.append((ed['u'], ed['v']))
    if len(inc) != nd['degree']:
        if dbg is not None:
            dbg['reason'] = 'degree'
        return None, None, None, 'kept'
    wmax = max(w for _, _, w in inc)
    loop = [ed_u == ed_v for ed_u, ed_v in ends]
    # how far out the terminal of each branch lies, as a fraction of its pathway (cap):
    # half the pathway, 35 % for a pathway that returns to this node (its two ends would
    # otherwise share the midpoint). If the centre lands on a terminal (the noise moved
    # the crossing that far along a short pathway), that terminal moves out to 80 % (45 %).
    frac = [0.35 if lp else 0.5 for lp in loop]
    for attempt in range(3):
        res = _trace(gt, nid, c, inc, wmax, frac, ridge, loop)
        if isinstance(res, str):
            if dbg is not None:
                dbg['reason'] = res
            return None, None, None, 'kept'
        sl, org, fw, terms, Jy, Jx, paths, cums = res
        short = [i for i, cm in enumerate(cums) if cm[-1] < 3.0]
        if not short:
            break
        if attempt == 2 or all(frac[i] >= (0.45 if loop[i] else 0.8) for i in short):
            if dbg is not None:
                dbg['reason'] = 'J on terminal'
            return None, None, None, 'kept'
        for i in short:
            frac[i] = 0.45 if loop[i] else 0.8

    # 3. openings: walk out along every branch measuring the corridor width across it
    #    (rays to both walls, perpendicular to the branch). Inside the crossing a ray runs
    #    into the open crossing / another corridor; the pathway starts where both rays hit
    #    its own walls within its normal width (median further out + tolerance) for 3
    #    cells in a row, i.e. just past the farther wall tip. Cut there (+ cut_margin).
    J = np.array([Jx, Jy], float)
    rJ = float(ndi.distance_transform_edt(np.pad(fw, 1))[Jy + 1, Jx + 1])
    # branches can leave J on a shared trunk (e.g. two offset T-junctions merged into one
    # crossing): the trunk is part of the crossing, a branch opens only after it has
    # separated (> 2.5 cells) from every other branch
    trunk = np.zeros(len(paths))
    for i in range(len(paths)):
        for o in range(len(paths)):
            if o != i:
                aa = np.arange(0.0, min(cums[i][-1], cums[o][-1]), 1.0)
                d = np.array([np.linalg.norm(_arc_point(paths[i], cums[i], x)
                                             - _arc_point(paths[o], cums[o], x)) for x in aa])
                far = np.nonzero(d > 2.5)[0]
                trunk[i] = max(trunk[i], aa[far[0]] if len(far) else aa[-1] if len(aa) else 0.0)
    # distance to every branch path: a cut across branch i must lie in corridor i, i.e.
    # every point of it nearer to path i than to any other branch path (else it reaches
    # across the mouth of a neighbouring corridor)
    dpath = []
    for P in paths:
        m = np.ones(fw.shape, bool)
        m[P[:, 1].astype(int), P[:, 0].astype(int)] = False
        dpath.append(ndi.distance_transform_edt(m))
    dpath = np.array(dpath)

    def own_corridor(br, p, n, dl, dr):
        t = np.arange(-dr, dl + 0.5, 1.0)
        q = np.round(p[None] + t[:, None] * n[None]).astype(int)
        q[:, 0] = np.clip(q[:, 0], 0, fw.shape[1] - 1)
        q[:, 1] = np.clip(q[:, 1], 0, fw.shape[0] - 1)
        d = dpath[:, q[:, 1], q[:, 0]]
        other = np.delete(d, br, axis=0).min(0) if len(d) > 1 else np.full(len(t), np.inf)
        return bool(np.all(d[br] <= other + 1.0))

    cuts = np.zeros(fw.shape, bool)
    for br, (P, cm, (_, _, w)) in enumerate(zip(paths, cums, inc)):
        ss = np.arange(0.0, max(cm[-1] - 1.0, 1.0), 1.0)
        prof = [_cross_cut(fw, P, cm, x, w, 3.0 * w) for x in ss]
        width = np.array([dl + dr if dl is not None and dr is not None else np.inf
                          for _, _, dl, dr in prof])
        inside = np.array([np.isfinite(wd) and own_corridor(br, p, n, dl, dr)
                           for (p, n, dl, dr), wd in zip(prof, width)])
        outer = width[ss >= 0.5 * cm[-1]]
        outer = outer[np.isfinite(outer)]
        w_ref = float(np.median(outer)) if len(outer) else w
        ok = (width <= w_ref + max(4.0, 0.35 * w_ref)) & inside
        stable = ok & np.roll(ok, -1) & np.roll(ok, -2)
        stable[-2:] = ok[-2:]
        s0 = min(max(0.5 * rJ, trunk[br]), ss[-1])
        cand = np.nonzero(stable & (ss >= s0))[0]
        if len(cand):
            s_open = ss[cand[0]]
        else:                                  # no regular stretch: narrowest place
            fin = np.where(ss >= s0, width, np.inf)
            s_open = ss[int(np.argmin(fin))]
        s_cut = min(s_open + cut_margin, cm[-1] - 1.0)
        p, n, dl, dr = _cross_cut(fw, P, cm, s_cut, w, 3.0 * w)
        if dl is None or dr is None:            # e.g. a crack right there: cut at the opening
            s_cut = s_open
            p, n, dl, dr = _cross_cut(fw, P, cm, s_cut, w, 3.0 * w)
        dl, dr = dl if dl is not None else 3.0 * w, dr if dr is not None else 3.0 * w
        _draw_segment(cuts, p - (dr + EXT) * n, p + (dl + EXT) * n)
        if dbg is not None:
            dbg.setdefault('cuts', []).append((p - dr * n + org, p + dl * n + org, s_cut, round(w_ref, 1)))

    # 5. region: free cells reachable from J without crossing a cut
    lab, _ = ndi.label(fw & ~cuts, S4)
    if lab[Jy, Jx] == 0:         # J lies on a cut line: the region next to it
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        Jy, Jx = int(iy[Jy, Jx]), int(ix[Jy, Jx])
        J = np.array([Jx, Jy], float)
    if lab[Jy, Jx] == 0:
        if dbg is not None:
            dbg['reason'] = 'J on cut'
        return None, None, None, 'kept'
    reg = lab == lab[Jy, Jx]
    # a cut that does not seal lets the fill run along the pathway past its terminal
    # (out of the window, which extends 1.5 corridor widths beyond every terminal)
    leak = (reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any()
            or any(reg[ty, tx] for ty, tx in terms))
    if leak:
        return None, None, None, 'leaked'
    reg |= cuts & fw & ndi.binary_dilation(reg, S4)        # the cut line itself
    if dbg is not None:
        dbg.update(paths=[P + org for P in paths], terms=[np.array([tx, ty]) + org for ty, tx in terms],
                   J=J + org, rJ=rJ, sl=sl)
    return sl, reg, J + org, 'rederived'


def rederive_junctions(gt, margin=6, cut_margin=0.0):
    free = gt.free
    ridge = voronoi_ridge(free)
    label = np.where(free, gt.jmask, 0).astype(np.uint16)   # kept: transported region
    info = {'rederived': [], 'kept': [], 'leaked': [], 'node_moved': {}}
    done = []
    for nd in gt.nodes:
        if nd['type'] != INTERSECTION:
            continue
        sl, reg, J, how = _rederive_node(gt, nd, ridge, cut_margin)
        info[how].append(nd['id'])
        if how == 'rederived':
            done.append((nd, sl, reg, J))
    for nd, _, _, _ in done:
        label[label == nd['id']] = 0
    for nd, sl, reg, J in done:
        label[sl][reg & (label[sl] == 0)] = nd['id']
        old = np.asarray(nd['pt'], float)
        info['node_moved'][nd['id']] = round(float(np.linalg.norm(J - old)), 1)
        nd['pt'] = (float(J[0]), float(J[1]))
        for ed in gt.edges:          # pathway centre lines start at the new node point
            if ed.get('polyline') is None:
                continue
            pl = np.array(ed['polyline'], float)
            if ed['u'] == nd['id']:
                pl[0] = J
            if ed['v'] == nd['id']:
                pl[-1] = J
            ed['polyline'] = pl
    gt.jmask = build_jmask(free, label, margin)
    gt.relabel()
    gt.meta.setdefault('ops', []).append({'op': 'rederive_intersections', **info})
    return gt
