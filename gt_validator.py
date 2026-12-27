#!/usr/bin/env python3
"""Validate topological / topometric maps (skeletons) against the ground truth of the dataset.

Write only the interface from your method's output to a `Skeleton` (the standard format
below); this module lists the maps, scores every skeleton per GT region (correct regions,
correct maps, violations, connectivity) and summarises the results per map type.

    from gt_validator import Dataset, Skeleton

    ds = Dataset('dataset')
    for case in ds.maps():                         # every map of the dataset
        out = my_method(case.pgm_path, case.yaml_path)        # run your method
        sk = Skeleton(nodes=..., paths=..., frame='world')    # your interface
        ds.add(case, sk)                           # score it (None = the method failed)
    ds.save('my_results')                          # results.csv + summary.md / .json

or, with the skeletons saved as files (my_skeletons/<type>/<name>.json or .png):

    python3 gt_validator.py --dataset dataset --skeletons my_skeletons --out my_results

Standard format (Skeleton)
  frame  'pixel': x = column, y = row (down) of the map image, cell centres at integers;
         'world': ROS map frame [m], x = origin_x + (px + 0.5) * res,
                  y = origin_y + (height - py - 0.5) * res.
  nodes  branch points and end points: [{'x', 'y', 'type': 'branch' | 'end', 'degree'}]
         (degree = number of connections of a branch point; for an end point 1).
  paths  polylines [[(x, y), ...], ...] the robot can follow (the skeleton graph / the paths
         of the topometric map). Polylines that touch (8-connected cells) are joined; use a
         two-point polyline to join two path ends.
  hubs   optional (topometric maps): per intersection of the method, the polylines that
         meet in its centre; they are joined even where the centre lies a little outside
         the GT intersection.
  skeleton  instead of paths: a boolean H x W raster of skeleton cells (image rows).
  Helpers: Skeleton.from_graph(vertices, edges) (node types from the vertex degrees),
  Skeleton.from_raster(mask) (nodes from the raster), Skeleton.load / save (JSON, PNG).

Scores (per map; see README "Validating your method")
  dead end      correct = exactly one end point and no branch point
  pathway       correct = no branch points and no end points
  intersection  correct = >= 1 branch point, no end points and
                sum(degree - 2) + 2 <= openings over its branch points
  violations    every wrong node: nodes in a pathway, extra end points and branch points in a
                dead end, end points and excess branches in an intersection, nodes outside the
                free space. A missing node makes a region incorrect but is no violation.
  connectivity  pathway: the paths go from the intersection at one end to the one at the
                other end inside the pathway; intersection: every opening reaches every other
                opening without leaving it. In % of all pathways and intersections.
"""
import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TYPES = ('no_noise', 'rotation', 'noise_rotation_low', 'noise_rotation_medium', 'noise_rotation_high',
         'rotation_noise_obstacles')
NODE_TOL = 2.0           # a node off the free space is matched to a GT region this close [cells]
LINE_STEP = 0.5          # sampling step of the path segments [cells]
BORDER_TOL = 2.0         # a path may cross the border of its region by this much [cells]
MAX_GAP = 3.0            # path cells up to this far outside the GT regions are used [cells]
SHIFTS = ((0, 1), (1, 0), (1, 1), (1, -1))          # 8-neighbours, every pair once (dy, dx)
S8 = np.ones((3, 3), bool)
RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]

# Regions without a connectivity score, for every method, in the dataset of the default
# config (seed 2026); a map with obstacles (<name>_obstacles) has the same regions.
EXCLUDED_SEED_2026 = {
    'grid_20_rot045_noise_high': {'I19'},   # thin extra strip across the dead-end corridor
    'grid_20_rot135_noise_high': {'I11'},   # ragged border: paths meet just outside the region
}


# ============================================================================ skeleton
@dataclass
class Node:
    x: float                  # pixel coordinates
    y: float
    type: str                 # 'branch' | 'end'
    degree: int = 1


@dataclass
class Skeleton:
    """A method's output in the standard format (see the module docstring)."""
    nodes: list = field(default_factory=list)
    paths: list = field(default_factory=list)
    hubs: list = field(default_factory=list)
    skeleton: np.ndarray = None
    frame: str = 'pixel'

    @classmethod
    def from_raster(cls, mask, nodes=None):
        """A skeleton raster (H x W, image rows, nonzero = skeleton). Without nodes: end points
        are cells with one neighbour run, branch points cells with >= 3 runs; branch cells
        within 2 cells are merged into one branch point whose degree is the number of
        skeleton branches leaving it."""
        mask = np.asarray(mask) != 0
        return cls(nodes=skeleton_nodes(mask) if nodes is None else nodes, skeleton=mask, frame='pixel')

    @classmethod
    def from_graph(cls, vertices, edges, frame='pixel'):
        """A graph: vertices [(x, y)], edges [(i, j)] or [(i, j, polyline)]. Vertices with one
        edge are end points, with >= 3 edges branch points (degree = edges); the edges are the
        paths (straight between the vertices without a polyline)."""
        deg = np.zeros(len(vertices), int)
        paths = []
        for e in edges:
            i, j = int(e[0]), int(e[1])
            deg[i] += 1
            deg[j] += 1
            paths.append(list(e[2]) if len(e) > 2 and e[2] is not None else [vertices[i], vertices[j]])
        nodes = [{'x': v[0], 'y': v[1], 'type': 'end' if d == 1 else 'branch', 'degree': int(d)}
                 for v, d in zip(vertices, deg) if d == 1 or d >= 3]
        return cls(nodes=nodes, paths=paths, frame=frame)

    @classmethod
    def load(cls, path):
        """JSON {'frame', 'nodes', 'paths', 'hubs'} or a skeleton PNG (nonzero = skeleton)."""
        path = Path(path)
        if path.suffix.lower() == '.png':
            return cls.from_raster(np.array(Image.open(path)))
        js = json.loads(path.read_text())
        return cls(nodes=js.get('nodes', []), paths=js.get('paths', []), hubs=js.get('hubs', []),
                   frame=js.get('frame', 'pixel'))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.skeleton is not None:
            Image.fromarray(np.asarray(self.skeleton, np.uint8) * 255).save(path.with_suffix('.png'))
            return
        tolist = lambda p: [[float(a), float(b)] for a, b in p]      # noqa: E731
        path.with_suffix('.json').write_text(json.dumps({
            'frame': self.frame, 'nodes': [_node_dict(n) for n in self.nodes],
            'paths': [tolist(p) for p in self.paths], 'hubs': [[tolist(p) for p in h] for h in self.hubs]}))


def _node_dict(n):
    if isinstance(n, dict):
        return {'x': float(n['x']), 'y': float(n['y']), 'type': n['type'], 'degree': int(n.get('degree', 1))}
    if isinstance(n, Node):
        return {'x': n.x, 'y': n.y, 'type': n.type, 'degree': n.degree}
    x, y, t, *d = n                                  # (x, y, type[, degree])
    return {'x': float(x), 'y': float(y), 'type': t, 'degree': int(d[0]) if d else 1}


def skeleton_nodes(sk):
    """End points and branch points of a skeleton raster (see Skeleton.from_raster)."""
    H, W = sk.shape
    p = np.pad(sk, 1)
    nb = [p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in RING]
    n_count = sum(n.astype(int) for n in nb)
    runs = sum((nb[i] & ~nb[i - 1]).astype(int) for i in range(8))
    end = sk & (((runs == 1) & (n_count <= 2)) | (n_count == 0))
    branch_px = sk & ((runs >= 3) | (n_count == 8))
    nodes = [Node(float(x), float(y), 'end', 1) for y, x in zip(*np.nonzero(end))]
    lab = np.where(branch_px, ndi.label(ndi.binary_dilation(branch_px, S8), S8)[0], 0)
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        y0, x0 = max(0, sl[0].start - 3), max(0, sl[1].start - 3)
        y1, x1 = min(H, sl[0].stop + 3), min(W, sl[1].stop + 3)
        cl = lab[y0:y1, x0:x1] == k
        d1 = ndi.binary_dilation(cl, S8)
        deg = ndi.label(ndi.binary_dilation(d1, S8) & ~d1 & sk[y0:y1, x0:x1], S8)[1]
        ys, xs = np.nonzero(cl)
        j = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        nodes.append(Node(float(xs[j] + x0), float(ys[j] + y0), 'branch', int(deg)))
    return nodes


# ============================================================================ maps
class MapCase:
    """One map of the dataset: its files, geometry and ground truth."""

    def __init__(self, root, vtype, name):
        self.root, self.type, self.name = Path(root), vtype, name
        d = self.root / vtype
        self.pgm_path = d / 'map' / f'{name}.pgm'
        self.yaml_path = d / 'map' / f'{name}.yaml'
        self.gt_json_path = d / 'gt_json' / f'{name}.json'
        self._js = self._regions = None
        meta = yaml.safe_load(self.yaml_path.read_text())
        self.resolution = float(meta['resolution'])
        self.origin = [float(v) for v in meta.get('origin', [0, 0, 0])]
        w, h = Image.open(self.pgm_path).size
        self.shape = (h, w)

    def __repr__(self):
        return f'MapCase({self.type}/{self.name})'

    @property
    def gt(self):
        """The gt_json contents (nodes, edges, counts, transform, ...)."""
        if self._js is None:
            self._js = json.loads(self.gt_json_path.read_text())
        return self._js

    @property
    def map_name(self):
        return self.gt['map_name']

    def occupancy(self):
        """Map image (uint8, H x W, row 0 = top): 254 free, 0 occupied, 205 unknown."""
        return np.array(Image.open(self.pgm_path))

    def to_pixel(self, wx, wy):
        return (wx - self.origin[0]) / self.resolution - 0.5, self.shape[0] - 0.5 - (wy - self.origin[1]) / self.resolution

    def to_world(self, px, py):
        return self.origin[0] + (px + 0.5) * self.resolution, self.origin[1] + (self.shape[0] - py - 0.5) * self.resolution

    def gt_layers(self):
        """(class, node id, pathway id) images of the ground truth."""
        d = self.root / self.type
        return tuple(np.array(Image.open(d / layer / f'{self.name}.png')).astype(np.int32)
                     for layer in ('gt_class', 'gt_nodes', 'gt_edges'))

    def regions(self):
        """(keys, region image, distance to the nearest region, (rows, cols) of it). Keys:
        I<id> intersection, D<id> dead end, P<id> pathway; region image = key index + 1."""
        if self._regions is None:
            _, gt_nodes, gt_edges = self.gt_layers()
            region = np.zeros(gt_nodes.shape, np.int32)
            keys = []
            for n in self.gt['nodes']:
                keys.append(('I' if n['type'] == 'intersection' else 'D') + str(n['id']))
                region[gt_nodes == n['id']] = len(keys)
            for e in self.gt['edges']:
                if e['type'] == 'pathway':
                    keys.append('P' + str(e['id']))
                    region[(gt_edges == e['id']) & (region == 0)] = len(keys)
            dist, near = ndi.distance_transform_edt(region == 0, return_indices=True)
            self._regions = (keys, region, dist, near)
        return self._regions

    def start_point(self, min_clearance=3.0):
        """A start (init) point for methods that need one, as in the benchmark: a vertex of a
        GT pathway centre line, the same vertex in every map of this base map, so it rotates
        and deforms with the map. Preferred is the middle vertex of the longest pathway, in a
        straight part of it, at least min_clearance cells from any wall or obstacle in all
        maps of the base map. Returns (px, py) in pixels; case.to_world(px, py) for metres."""
        e_id, k = _choose_start(self, min_clearance)
        e = next(x for x in self.gt['edges'] if x['id'] == e_id)
        px, py = e['polyline_pixel'][k]
        _, _, edges = self.gt_layers()
        xi, yi = int(round(px)), int(round(py))
        if not (0 <= yi < edges.shape[0] and 0 <= xi < edges.shape[1]) or edges[yi, xi] != e_id:
            ys, xs = np.nonzero(edges == e_id)
            j = np.argmin((xs - px) ** 2 + (ys - py) ** 2)
            px, py = float(xs[j]), float(ys[j])
        return float(px), float(py)

    def evaluate(self, skeleton, exclude=()):
        """Score a Skeleton (None = the method gave no output). Returns a dict: summary
        values (as in results.csv) + 'regions' (per GT region) + 'nodes' (per node)."""
        keys = self.regions()[0]
        if skeleton is None:
            n_i = sum(k[0] == 'I' for k in keys)
            n_p = sum(k[0] == 'P' for k in keys)
            return {'status': 'failed', 'n_gt_regions': len(keys), 'n_correct_regions': 0,
                    'n_violations': 0, 'n_nodes': 0, 'regions': {}, 'nodes': [],
                    **{f'correct_{k}': 0 for k in ('intersections', 'dead_ends', 'pathways')},
                    **{f'gt_{k}': sum(x[0] == c for x in keys) for k, c in
                       (('intersections', 'I'), ('dead_ends', 'D'), ('pathways', 'P'))},
                    'connected_intersections': 0, 'conn_intersections': n_i,
                    'connected_pathways': 0, 'conn_pathways': n_p}
        sk = self._to_pixel(skeleton)
        res = score_nodes(self, sk.nodes)
        net, hubs = self._network(sk)
        conn, csum = connectivity(self, net, hubs, exclude)
        for k, c in conn.items():
            res['regions'][k].update(c)
        res.update({'status': 'ok',
                    'connected_intersections': csum['intersection']['connected'],
                    'conn_intersections': csum['intersection']['total'],
                    'connected_pathways': csum['pathway']['connected'],
                    'conn_pathways': csum['pathway']['total'],
                    'failed_intersections': ' '.join(csum['intersection']['failed']),
                    'failed_pathways': ' '.join(csum['pathway']['failed'])})
        return res

    # ---------------------------------------------------------------- internals
    def _to_pixel(self, sk):
        if not isinstance(sk, Skeleton):
            raise TypeError('evaluate() needs a Skeleton')
        if sk.frame not in ('pixel', 'world'):
            raise ValueError(f"frame must be 'pixel' or 'world', not {sk.frame!r}")
        conv = (lambda p: self.to_pixel(float(p[0]), float(p[1]))) if sk.frame == 'world' else \
            (lambda p: (float(p[0]), float(p[1])))
        nodes = []
        for n in sk.nodes:
            d = _node_dict(n)
            if d['type'] not in ('branch', 'end'):
                raise ValueError(f"node type must be 'branch' or 'end', not {d['type']!r}")
            x, y = conv((d['x'], d['y']))
            nodes.append(Node(x, y, d['type'], d['degree']))
        out = Skeleton(nodes=nodes, paths=[[conv(p) for p in path] for path in sk.paths],
                       hubs=[[[conv(p) for p in path] for path in h] for h in sk.hubs], frame='pixel')
        if sk.skeleton is not None:
            out.skeleton = np.asarray(sk.skeleton) != 0
            if out.skeleton.shape != self.shape:
                raise ValueError(f'skeleton raster {out.skeleton.shape} != map {self.shape}')
        return out

    def _cells(self, path):
        H, W = self.shape
        p = np.asarray(path, float).reshape(-1, 2)
        out = [np.zeros((0, 2), int)]
        if len(p) == 1:
            p = np.vstack([p, p])
        for a, b in zip(p[:-1], p[1:]):
            n = int(np.ceil(np.abs(b - a).max() / LINE_STEP)) + 1
            q = np.rint(a + np.linspace(0, 1, n)[:, None] * (b - a)).astype(int)
            out.append(q[(q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)])
        return np.concatenate(out)

    def _network(self, sk):
        if sk.skeleton is not None:
            net = sk.skeleton.copy()
        else:
            net = np.zeros(self.shape, bool)
        for path in sk.paths:
            q = self._cells(path)
            net[q[:, 1], q[:, 0]] = True
        hubs = [np.unique(np.concatenate([self._cells(p) for p in h]), axis=0) for h in sk.hubs if h]
        return net, hubs


# ============================================================================ node scores
def score_nodes(case, nodes, tol=NODE_TOL):
    """Per GT region: correct / violations from the branch and end points (module docstring)."""
    keys, region, dist, (iy, ix) = case.regions()
    H, W = region.shape
    js = case.gt
    regions = {}
    for n in js['nodes']:
        k = ('I' if n['type'] == 'intersection' else 'D') + str(n['id'])
        regions[k] = {'kind': 'intersection' if k[0] == 'I' else 'dead_end', 'openings': n['degree'],
                      'end': 0, 'branch': [], 'violations': 0}
    for e in js['edges']:
        if e['type'] == 'pathway':
            regions['P' + str(e['id'])] = {'kind': 'pathway', 'end': 0, 'branch': [], 'violations': 0}
    rows, outside, here = [], 0, {}
    for n in nodes:
        x, y = int(round(n.x)), int(round(n.y))
        key = keys[region[iy[y, x], ix[y, x]] - 1] if 0 <= x < W and 0 <= y < H and dist[y, x] <= tol else ''
        row = {'type': n.type, 'x': round(n.x, 2), 'y': round(n.y, 2), 'degree': n.degree,
               'region': key or 'outside', 'violation': not key}
        rows.append(row)
        if not key:
            outside += 1
            continue
        r = regions[key]
        if n.type == 'end':
            r['end'] += 1
        else:
            r['branch'].append(n.degree)
        here.setdefault(key, []).append(row)
    for key, r in regions.items():
        e, b, q = r['end'], r['branch'], here.get(key, [])
        if r['kind'] == 'dead_end':
            r['correct'] = e == 1 and not b
            r['violations'] = max(0, e - 1) + len(b)
            for row in [x for x in q if x['type'] == 'end'][1:] + [x for x in q if x['type'] == 'branch']:
                row['violation'] = True
        elif r['kind'] == 'pathway':
            r['correct'] = e == 0 and not b
            r['violations'] = e + len(b)
            for row in q:
                row['violation'] = True
        else:
            out = sum(d - 2 for d in b) + 2 if b else 0
            excess = max(0, out - r['openings'])
            r['correct'] = bool(b) and e == 0 and excess == 0
            r['violations'] = e + excess
            for row in q:
                row['violation'] = row['type'] == 'end' or excess > 0
    res = {'n_nodes': len(nodes), 'n_branch': sum(n.type == 'branch' for n in nodes),
           'n_end': sum(n.type == 'end' for n in nodes),
           'n_correct_regions': int(sum(r['correct'] for r in regions.values())),
           'n_gt_regions': len(regions),
           'n_violations': int(sum(r['violations'] for r in regions.values()) + outside),
           'n_outside': outside, 'regions': regions, 'nodes': rows}
    for k, kind in (('intersections', 'intersection'), ('dead_ends', 'dead_end'), ('pathways', 'pathway')):
        rs = [r for r in regions.values() if r['kind'] == kind]
        res[f'correct_{k}'] = int(sum(r['correct'] for r in rs))
        res[f'gt_{k}'] = len(rs)
    return res


# ============================================================================ connectivity
def _loop_openings(region, p, i):
    """Cells (x, y) of the two openings between a loop pathway p and its intersection i."""
    iy, ix = np.nonzero(region == i)
    y0, x0 = max(0, iy.min() - 2), max(0, ix.min() - 2)
    r = region[y0:iy.max() + 3, x0:ix.max() + 3]
    by, bx = np.nonzero((r == p) & ndi.binary_dilation(r == i, S8))
    cells = np.column_stack([bx + x0, by + y0])
    if len(cells) < 2:
        return [cells, cells]
    u = cells - (ix.mean(), iy.mean())
    u = u / np.maximum(np.hypot(*u.T), 1e-9)[:, None]
    a = np.argmin(u @ u[0])
    c = np.stack([u[a], u[np.argmin(u @ u[a])]])
    for _ in range(20):
        half = np.argmax(u @ c.T, axis=1)
        if half.min() == half.max():
            break
        c = np.stack([u[half == k].mean(axis=0) for k in (0, 1)])
        c = c / np.maximum(np.hypot(*c.T), 1e-9)[:, None]
    return [cells[half == k] if (half == k).any() else cells for k in (0, 1)]


def _join_over_border(piece, reg, ys, xs, net, region):
    piece = piece.copy()
    m = int(np.ceil(BORDER_TOL)) + 1
    for r in np.unique(reg):
        cells = np.nonzero(reg == r)[0]
        if len(np.unique(piece[cells])) < 2:
            continue
        y0, x0 = max(0, ys[cells].min() - m), max(0, xs[cells].min() - m)
        win = (slice(y0, ys[cells].max() + m + 1), slice(x0, xs[cells].max() + m + 1))
        own = region[win] == r
        own[ys[cells] - y0, xs[cells] - x0] = True
        lab = ndi.label(net[win] & (ndi.distance_transform_edt(~own) <= BORDER_TOL), S8)[0]
        lc = lab[ys[cells] - y0, xs[cells] - x0]
        for q in np.unique(lc):
            same = cells[lc == q]
            piece[same] = piece[same].min()
    return piece


def _join_in_hubs(piece, reg, idx, hubs, inter, a, b, side):
    keep = (reg[a] == reg[b]) & (side[a] == side[b])
    n = len(reg)
    comp = connected_components(coo_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])),
                                           shape=(n, n)), directed=False)[1]
    piece = piece.copy()
    cr = reg[a] != reg[b]
    ca, cb = np.concatenate([a[cr], b[cr]]), np.concatenate([b[cr], a[cr]])
    for h in hubs:
        cells = idx[h[:, 1], h[:, 0] + 1]
        cells = cells[cells >= 0]
        for r in {int(q) for q in np.unique(reg[cells])} & inter:
            for c in np.unique(comp[cells[reg[cells] != r]]):
                ids = np.unique(piece[ca[(comp[cb] == c) & (reg[ca] == r)]])
                if len(ids) > 1:
                    piece[(reg == r) & np.isin(piece, ids)] = ids[0]
    return piece


def connectivity(case, net, hubs=(), exclude=()):
    """({region key: {'connected', 'openings_reached', 'openings'}}, summary) of a path
    network (H x W bool) through the GT pathways and intersections."""
    keys, region, dist, near = case.regions()
    js = case.gt
    H, W = region.shape
    ys, xs = np.nonzero(net)
    reg = np.where(dist[ys, xs] <= MAX_GAP, region[near[0][ys, xs], near[1][ys, xs]], 0)
    ys, xs, reg = ys[reg > 0], xs[reg > 0], reg[reg > 0]
    idx = np.full((H + 1, W + 2), -1, np.int64)                    # padded: no wrap-around
    idx[ys, xs + 1] = np.arange(len(ys))
    pa, pb = [], []
    for dy, dx in SHIFTS:
        j = idx[ys + dy, xs + 1 + dx]
        pa.append(np.nonzero(j >= 0)[0])
        pb.append(j[j >= 0])
    a, b = np.concatenate(pa), np.concatenate(pb)
    same = reg[a] == reg[b]
    n = len(ys)
    strict = connected_components(coo_matrix((np.ones(same.sum(), bool), (a[same], b[same])),
                                             shape=(n, n)), directed=False)[1] if n else np.zeros(0, int)
    piece = _join_over_border(strict, reg, ys, xs, net, region)
    num = {k: i + 1 for i, k in enumerate(keys)}
    kind = {nd['id']: nd['type'] for nd in js['nodes']}
    needed = {k: set() for k in keys}               # openings (other region, side) per region
    loops, between = {}, {}
    for e in js['edges']:
        n0, n1 = e['nodes'][0], e['nodes'][-1]
        if e['type'] == 'pathway':
            k = f"P{e['id']}"
            if n0 == n1:
                loops[num[k]] = _loop_openings(region, num[k], num[f'I{n0}'])
            else:
                between.setdefault(frozenset((num[f'I{n0}'], num[f'I{n1}'])), []).append(
                    (num[k], np.asarray(e['polyline_pixel'], float)))
            for s, nid in enumerate((n0, n1)):
                s = s if n0 == n1 else 0
                needed[k].add((num[f'I{nid}'], s))
                needed[f'I{nid}'].add((num[k], s))
        else:
            for i, d in ((n0, n1), (n1, n0)):
                if kind[i] == 'intersection':
                    needed[f'I{i}'].add((num[f'D{d}'], 0))

    def dist2(points, cell):
        return (points[:, 0] - xs[cell]) ** 2 + (points[:, 1] - ys[cell]) ** 2

    if len(hubs) and n:
        side = np.zeros(n, int)
        for p, o in loops.items():
            c = np.nonzero(reg == p)[0]
            side[c] = [int(np.argmin([dist2(q, i).min() for q in o])) for i in c]
        piece = _join_in_hubs(piece, reg, idx, hubs, {v for k, v in num.items() if k[0] == 'I'}, a, b, side)
    reached, direct = {}, set()
    cr = ~same
    for i, j in zip(a[cr], b[cr]):
        ri, rj = int(reg[i]), int(reg[j])
        paths = between.get(frozenset((ri, rj)))
        if paths:                                   # intersections touching: the pathway between
            p = min(paths, key=lambda q: dist2(q[1], i).min())[0]
            direct.add(p)
            reached.setdefault((ri, piece[i]), set()).add((p, 0))
            reached.setdefault((rj, piece[j]), set()).add((p, 0))
            continue
        lp, cell = (ri, i) if ri in loops else (rj, j)
        s = int(np.argmin([dist2(o, cell).min() for o in loops[lp]])) if lp in loops else 0
        reached.setdefault((ri, piece[i]), set()).add((rj, s))
        reached.setdefault((rj, piece[j]), set()).add((ri, s))
    best = {}
    for (r, _), others in reached.items():
        k = keys[r - 1]
        best[k] = max(best.get(k, 0), len(others & needed[k]))
    for p in direct:
        best[keys[p - 1]] = 2
    out = {k: {'connected': best.get(k, 0) == len(needed[k]), 'openings_reached': best.get(k, 0),
               'openings': len(needed[k])} for k in keys if k[0] != 'D' and k not in exclude}
    summary = {}
    for name, c in (('intersection', 'I'), ('pathway', 'P')):
        rs = {k: v['connected'] for k, v in out.items() if k[0] == c}
        summary[name] = {'connected': int(sum(rs.values())), 'total': len(rs),
                         'failed': [k for k, ok in rs.items() if not ok]}
    return out, summary


# ============================================================================ start point
_START = {}


def _straight_vertices(edge, node_types, min_turn_deg=2.0, margin=0.5):
    """Vertices of a base-map pathway centre line in a straight part: far enough from every
    corner (where the walls bend) and from intersections."""
    P = np.asarray(edge['polyline_pixel'], float)
    n = len(P)
    if n < 3:
        return []
    w = float(np.max(edge.get('width_cells') or [0.0]))
    seg = np.diff(P, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    need = np.full(n, -np.inf)
    corners = np.nonzero(turn > np.radians(min_turn_deg))[0] + 1
    need[corners] = 0.5 * w * np.tan(np.minimum(turn[corners - 1], np.radians(170)) / 2) + margin * w
    for end, nid in ((0, edge['nodes'][0]), (n - 1, edge['nodes'][-1])):
        if node_types.get(nid) == 'intersection':
            need[end] = max(need[end], (1.0 + margin) * w)
    cs = np.nonzero(np.isfinite(need))[0]
    if not len(cs):
        return list(range(1, n - 1))
    ok = np.all(np.abs(s[:, None] - s[cs][None, :]) >= need[cs][None, :], axis=1)
    ok[[0, n - 1]] = False
    return [int(k) for k in np.nonzero(ok)[0]]


def _clearance(data, edge_id, k):
    polys, edges, dist = data
    poly = polys.get(edge_id)
    if poly is None or not 0 <= k < len(poly):
        return -1.0
    px, py = poly[k]
    xi, yi = int(round(px)), int(round(py))
    if not (0 <= yi < edges.shape[0] and 0 <= xi < edges.shape[1]) or edges[yi, xi] != edge_id:
        return -1.0
    return float(dist[yi, xi] - np.hypot(px - xi, py - yi))


def _choose_start(case, min_clearance):
    """(edge id, vertex index) of the start point of a base map. The obstacle maps use the
    same vertex if it has the clearance in all of them, else the nearest along the pathway."""
    obst = case.type == 'rotation_noise_obstacles'
    key = (str(case.root), case.map_name, float(min_clearance), obst)
    if key in _START:
        return _START[key]
    types = [t for t in TYPES if (t == 'rotation_noise_obstacles') == obst and (case.root / t).is_dir()]
    data = []
    for t in types:
        for f in sorted((case.root / t / 'gt_json').glob(f'{case.map_name}*.json')):
            c = MapCase(case.root, t, f.stem)
            if c.map_name != case.map_name:
                continue
            polys = {e['id']: e['polyline_pixel'] for e in c.gt['edges'] if 'polyline_pixel' in e}
            data.append((polys, c.gt_layers()[2], ndi.distance_transform_edt(c.occupancy() == 254)))
    base = MapCase(case.root, 'no_noise', case.map_name).gt
    paths = [e for e in base['edges'] if e['type'] == 'pathway' and 'polyline_pixel' in e] or \
            [e for e in base['edges'] if 'polyline_pixel' in e]
    paths.sort(key=lambda e: -e.get('length_m', 0))
    start = {}
    if obst:
        e0, k0 = _choose_start(MapCase(case.root, 'no_noise', case.map_name), min_clearance)
        paths.sort(key=lambda e: e['id'] != e0)
        start[e0] = k0
    node_types = {nd['id']: nd['type'] for nd in base['nodes']}
    straight = {e['id']: _straight_vertices(e, node_types) for e in paths}
    if not any(straight.values()):
        straight = {e['id']: list(range(1, len(e['polyline_pixel']) - 1)) for e in paths}
    best, best_clear = None, -np.inf
    for e in paths:
        mid = start.get(e['id'], len(e['polyline_pixel']) // 2)
        for k in sorted(straight[e['id']], key=lambda k: (abs(k - mid), k)):
            worst = np.inf
            for d in data:
                worst = min(worst, _clearance(d, e['id'], k))
                if worst < min_clearance and worst <= best_clear:
                    break
            if worst >= min_clearance:
                _START[key] = (e['id'], k)
                return _START[key]
            if worst > best_clear:
                best, best_clear = (e['id'], k), worst
    _START[key] = best
    return best


# ============================================================================ dataset
COLUMNS = ['map', 'type', 'name', 'status', 'n_nodes', 'n_branch', 'n_end', 'n_correct_regions',
           'n_gt_regions', 'correct_intersections', 'gt_intersections', 'correct_dead_ends',
           'gt_dead_ends', 'correct_pathways', 'gt_pathways', 'n_violations', 'n_outside',
           'connected_intersections', 'conn_intersections', 'connected_pathways', 'conn_pathways',
           'failed_intersections', 'failed_pathways']


class Dataset:
    """A dataset folder made by generate_dataset.py, and the results scored on it."""

    def __init__(self, root, exclude='auto'):
        """exclude: {map name: {region keys}} without a connectivity score; 'auto' = the
        regions with a broken ground truth in the dataset of the default config (seed 2026)."""
        self.root = Path(root)
        if not (self.root / 'no_noise' / 'gt_json').is_dir():
            raise FileNotFoundError(f'{self.root} is not a dataset folder (no no_noise/gt_json)')
        if exclude == 'auto':
            cu = self.root / 'config_used.yaml'
            seed = yaml.safe_load(cu.read_text()).get('seed') if cu.exists() else None
            exclude = EXCLUDED_SEED_2026 if seed == 2026 else {}
        self.exclude = exclude or {}
        self.rows, self.results = [], {}

    def maps(self, types=None, maps=None):
        """The maps (MapCase), in the order no_noise, rotation, low, medium, high noise,
        obstacles. types / maps: only these map types / base maps (e.g. ['grid_00'])."""
        out = []
        for t in types or TYPES:
            if t not in TYPES:
                raise ValueError(f'unknown map type {t!r}: {TYPES}')
            for f in sorted((self.root / t / 'gt_json').glob('*.json')):
                c = MapCase(self.root, t, f.stem)
                if maps and c.map_name not in maps:
                    continue
                out.append(c)
        return out

    def map(self, name):
        """The map with this name, e.g. 'grid_00_rot045_noise_high'."""
        for t in TYPES:
            if (self.root / t / 'gt_json' / f'{name}.json').exists():
                return MapCase(self.root, t, name)
        raise KeyError(name)

    def evaluate(self, case, skeleton):
        """Score one skeleton (without storing it)."""
        return case.evaluate(skeleton, self.exclude.get(case.name.removesuffix('_obstacles'), set()))

    def add(self, case, skeleton, **extra):
        """Score a skeleton and keep the result (extra: more columns, e.g. compute_time_s)."""
        res = self.evaluate(case, skeleton)
        row = {'map': case.map_name, 'type': case.type, 'name': case.name,
               **{k: res.get(k, '') for k in COLUMNS[3:]}, **extra}
        self.rows.append(row)
        self.results[(case.type, case.name)] = res
        return res

    def evaluate_folder(self, folder, types=None, maps=None, missing='failed'):
        """Score saved skeletons: folder/<type>/<name>.json or .png. A missing file counts as
        a failed map (missing='failed') or is skipped (missing='skip')."""
        folder = Path(folder)
        for case in self.maps(types, maps):
            f = next((p for p in (folder / case.type / f'{case.name}.json',
                                  folder / case.type / f'{case.name}.png') if p.exists()), None)
            if f is None and missing == 'skip':
                continue
            self.add(case, Skeleton.load(f) if f else None)
        return self.rows

    def summary(self, rows=None):
        """Per map type: correct regions, correct maps, violations and connectivity."""
        rows = self.rows if rows is None else rows
        out = {}
        for t in TYPES:
            rs = [r for r in rows if r['type'] == t]
            if not rs:
                continue
            s = lambda k: int(sum(int(r[k] or 0) for r in rs))     # noqa: E731
            pct = lambda a, b: 100.0 * a / b if b else math.nan   # noqa: E731
            ci, cp = s('connected_intersections'), s('connected_pathways')
            ni, npw = s('conn_intersections'), s('conn_pathways')
            out[t] = {'maps': len(rs), 'failed_maps': sum(r['status'] != 'ok' for r in rs),
                      'correct_regions': s('n_correct_regions'), 'gt_regions': s('n_gt_regions'),
                      'correct_regions_pct': pct(s('n_correct_regions'), s('n_gt_regions')),
                      'correct_intersections_pct': pct(s('correct_intersections'), s('gt_intersections')),
                      'correct_dead_ends_pct': pct(s('correct_dead_ends'), s('gt_dead_ends')),
                      'correct_pathways_pct': pct(s('correct_pathways'), s('gt_pathways')),
                      'correct_maps': sum(r['status'] == 'ok' and int(r['n_correct_regions']) == int(r['n_gt_regions'])
                                          for r in rs),
                      'violations': s('n_violations'),
                      'connectivity_pct': pct(ci + cp, ni + npw),
                      'intersection_connectivity_pct': pct(ci, ni),
                      'pathway_connectivity_pct': pct(cp, npw)}
        return out

    def summary_markdown(self, rows=None):
        S = self.summary(rows)
        f = lambda v: '-' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.1f}'  # noqa: E731
        L = ['| map type | correct regions | correct regions [%] | int. / dead end / path. [%] | '
             'correct maps | violations | connectivity [%] | conn. int. / path. [%] |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
        for t, s in S.items():
            L.append(f"| {t} | {s['correct_regions']}/{s['gt_regions']} | {f(s['correct_regions_pct'])} | "
                     f"{f(s['correct_intersections_pct'])} / {f(s['correct_dead_ends_pct'])} / "
                     f"{f(s['correct_pathways_pct'])} | {s['correct_maps']}/{s['maps']} | {s['violations']} | "
                     f"{f(s['connectivity_pct'])} | {f(s['intersection_connectivity_pct'])} / "
                     f"{f(s['pathway_connectivity_pct'])} |")
        failed = sum(s['failed_maps'] for s in S.values())
        if failed:
            L += ['', f'{failed} maps without output count as incorrect and not connected.']
        return '\n'.join(L)

    def save(self, out, per_map=False):
        """results.csv (one row per map), summary.md / summary.json, and with per_map the
        per-region and per-node results of every map (out/eval/<type>/<name>.json)."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cols = list(dict.fromkeys(COLUMNS + [k for r in self.rows for k in r]))
        with open(out / 'results.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(self.rows)
        (out / 'summary.json').write_text(json.dumps(self.summary(), indent=1))
        (out / 'summary.md').write_text('# Results\n\n' + self.summary_markdown() + '\n')
        if per_map:
            for (t, name), res in self.results.items():
                p = out / 'eval' / t / f'{name}.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({'regions': res.get('regions', {}), 'nodes': res.get('nodes', [])},
                                        indent=1, default=int))


# ============================================================================ image
def draw(case, skeleton, result=None, scale=1, path=None):
    """Image of a skeleton over the ground truth (dimmed GT colours, paths red, branch points
    yellow circles, end points blue squares, violations magenta). Returns a PIL image."""
    col = np.array(Image.open(case.root / case.type / 'gt_color' / f'{case.name}.png').convert('RGB'), float)
    img = Image.fromarray((col * 0.55).astype(np.uint8))
    sk = case._to_pixel(skeleton)
    net, _ = case._network(sk)
    a = np.array(img)
    a[net] = (230, 40, 40)
    img = Image.fromarray(a)
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(img)
    rows = (result or {}).get('nodes') or [{'type': n.type, 'x': n.x, 'y': n.y, 'violation': False}
                                           for n in sk.nodes]
    r = max(2, 2 * scale)
    for n in rows:
        x, y = (n['x'] + 0.5) * scale, (n['y'] + 0.5) * scale
        c = (255, 0, 255) if n['violation'] else (255, 220, 0) if n['type'] == 'branch' else (60, 140, 255)
        if n['type'] == 'branch':
            d.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], outline=c, width=max(1, scale))
        else:
            d.rectangle([x - r, y - r, x + r, y + r], fill=c)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
    return img


# ============================================================================ command line
def main():
    ap = argparse.ArgumentParser(description='Score saved skeletons (<type>/<name>.json or .png) '
                                             'against the ground truth of the dataset.')
    ap.add_argument('--dataset', default='dataset', help='dataset folder (default: dataset)')
    ap.add_argument('--skeletons', required=True, help='folder with <type>/<name>.json or .png')
    ap.add_argument('--out', default=None, help='results folder (default: <skeletons>/results)')
    ap.add_argument('--types', default=None, help='comma separated map types (default: all)')
    ap.add_argument('--maps', default=None, help='comma separated base maps, e.g. grid_00,organic_03')
    ap.add_argument('--skip-missing', action='store_true',
                    help='skip maps without a skeleton file (default: count them as failed)')
    ap.add_argument('--per-map', action='store_true', help='also write per-region results of every map')
    ap.add_argument('--images', action='store_true', help='also draw every skeleton over the GT')
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    out = Path(args.out) if args.out else Path(args.skeletons) / 'results'
    types = args.types.split(',') if args.types else None
    maps = args.maps.split(',') if args.maps else None
    ds.evaluate_folder(args.skeletons, types, maps, 'skip' if args.skip_missing else 'failed')
    ds.save(out, args.per_map)
    if args.images:
        for case in ds.maps(types, maps):
            res = ds.results.get((case.type, case.name))
            f = next((p for p in (Path(args.skeletons) / case.type / f'{case.name}.json',
                                  Path(args.skeletons) / case.type / f'{case.name}.png') if p.exists()), None)
            if f and res and res['status'] == 'ok':
                draw(case, Skeleton.load(f), res, path=out / 'images' / case.type / f'{case.name}.png')
    print(f'{len(ds.rows)} maps scored -> {out}')
    print(ds.summary_markdown())


if __name__ == '__main__':
    main()
