"""Ground-truth container shared by every stage of the pipeline.

Raster layers (all H x W):
  free     bool    traversable cells
  jmask    uint16  junction mask: intersection id on the intersection polygon AND on the
                   wall cells within `margin` whose nearest free cell is in that
                   intersection. It is the authoritative intersection geometry: after any
                   change of the map, intersection region = free & jmask. Because it also
                   covers the walls around the corners, wall noise (bumps, ragged edges)
                   at a corner stays part of the intersection.
  edge_id  uint16  pathway instance id (0 inside intersections). Dead-end branch cells
                   carry the id of their leaf pathway.
  node_id  uint16  derived: intersection id on intersection cells, dead-end id on
                   dead-end cells.

Vector GT:
  nodes  [{id, type: 'intersection'|'dead_end', degree, pt: (x, y),
           dead ends also: leaf_edge, region: 'branch'|'tip', tip_radius}]
  edges  [{id, u, v, type: 'pathway'|'dead_end_branch', width, polyline: (K,2) or None}]
Points are pixel index coordinates: x = column, y = row, cell centres at integers.
"""
import copy
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

INTERSECTION = 'intersection'
DEAD_END = 'dead_end'

CLASS_OBSTACLE, CLASS_PATH, CLASS_INTERSECTION, CLASS_DEAD_END = 0, 1, 2, 3

# colours of gt_color / previews: black wall, grey unknown, white pathway, green
# intersection, blue dead end
COLORS = {
    'obstacle': (0, 0, 0),
    'unknown': (205, 205, 205),
    'path': (255, 255, 255),
    'intersection': (100, 255, 0),
    'dead_end': (0, 2, 255),
}

_S8 = ndi.generate_binary_structure(2, 2)


def _geodesic_fill(eid, missing, max_iter=500):
    """Give every `missing` cell (in place) the label of the labelled cells it is
    connected to through `missing` cells: labels grow one 8-neighbour step at a time, so
    they never pass a wall. Cells not reached (no labelled cell connected) fall back to
    the nearest labelled cell."""
    todo = missing.copy()
    ys, xs = np.nonzero(todo)
    H, W = eid.shape
    y0, y1 = max(0, ys.min() - max_iter), min(H, ys.max() + max_iter + 1)
    x0, x1 = max(0, xs.min() - max_iter), min(W, xs.max() + max_iter + 1)
    win = (slice(y0, y1), slice(x0, x1))
    e, t = eid[win], todo[win]
    for _ in range(max_iter):
        grown = ndi.grey_dilation(e, footprint=_S8)
        new = t & (grown > 0)
        if not new.any():
            break
        e[new] = grown[new]
        t &= ~new
    if todo.any() and (eid > 0).any():
        _, (iy, ix) = ndi.distance_transform_edt(eid == 0, return_indices=True)
        eid[todo] = eid[iy[todo], ix[todo]]


def build_jmask(free, junction_label, margin):
    """junction_label: intersection ids on free cells. Extends every intersection onto
    the wall cells (within `margin`) whose nearest free cell belongs to it."""
    jm = np.where(free, junction_label, 0).astype(np.uint16)
    d, (iy, ix) = ndi.distance_transform_edt(~free, return_indices=True)
    near = ~free & (d <= margin)
    jm[near] = jm[iy[near], ix[near]]
    return jm


@dataclass
class GTMap:
    free: np.ndarray
    jmask: np.ndarray
    edge_id: np.ndarray
    nodes: list
    edges: list
    loops: int
    meta: dict = field(default_factory=dict)
    node_id: np.ndarray = None

    def __post_init__(self):
        if self.node_id is None:
            self.node_id = np.zeros(self.free.shape, np.uint16)

    @property
    def shape(self):
        return self.free.shape

    def copy(self):
        return GTMap(self.free.copy(), self.jmask.copy(), self.edge_id.copy(),
                     copy.deepcopy(self.nodes), copy.deepcopy(self.edges), self.loops,
                     copy.deepcopy(self.meta), self.node_id.copy())

    def node_type_lut(self):
        n = max([0] + [nd['id'] for nd in self.nodes]) + 1
        lut = np.zeros(n, np.uint8)
        for nd in self.nodes:
            lut[nd['id']] = CLASS_INTERSECTION if nd['type'] == INTERSECTION else CLASS_DEAD_END
        return lut

    def class_map(self):
        cls = np.where(self.free, CLASS_PATH, CLASS_OBSTACLE).astype(np.uint8)
        t = self.node_type_lut()[self.node_id]
        m = self.free & (t > 0)
        cls[m] = t[m]
        return cls

    def counts(self):
        return {
            'intersections': sum(n['type'] == INTERSECTION for n in self.nodes),
            'dead_ends': sum(n['type'] == DEAD_END for n in self.nodes),
            'pathways': len(self.edges),
            'loops': int(self.loops),
        }

    def relabel(self):
        """Re-derive all label layers from `free`, `jmask` and the (possibly stale)
        pathway labels after the map was modified."""
        free = self.free
        eid = self.edge_id
        for it in range(6):
            # 1. intersections: free & jmask, each reduced to its largest connected piece
            jfree = np.where(free, self.jmask, 0)
            for k, sl in enumerate(ndi.find_objects(jfree.astype(np.int64)), start=1):
                if sl is None:
                    continue
                bad = self._minor_pieces(jfree[sl] == k)
                if bad is not None:
                    self.jmask[sl][bad] = 0
            junc = free & (self.jmask > 0)
            # 2. pathways: keep valid labels, fill the rest from the pathway cells they are
            #    connected to through free space (not the nearest one across a wall)
            eid[~free | junc] = 0
            labeled = eid > 0
            missing = free & ~junc & ~labeled
            if missing.any() and labeled.any():
                _geodesic_fill(eid, missing)
            # 3. stray pathway pieces: absorbed by an adjacent intersection, else re-filled
            # 4. different pathways must not touch directly: contact cells next to an
            #    intersection join it (closes gaps at noisy wall corners)
            frag = self._fix_fragments(eid, junc)
            cont = self._absorb_contacts(eid, junc)
            if not (frag or cont) or it == 5:
                break
        junc = free & (self.jmask > 0)
        nid = np.zeros(free.shape, np.uint16)
        nid[junc] = self.jmask[junc]
        H, W = free.shape
        for nd in self.nodes:
            if nd['type'] != DEAD_END or 'leaf_edge' not in nd:
                continue
            cells = eid == nd['leaf_edge']
            if nd.get('region', 'branch') == 'tip':
                x, y = nd['pt']
                r = nd['tip_radius']
                y0, y1 = max(0, int(y - r) - 1), min(H, int(y + r) + 2)
                x0, x1 = max(0, int(x - r) - 1), min(W, int(x + r) + 2)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                near = np.zeros_like(cells)
                near[y0:y1, x0:x1] = np.hypot(xx - x, yy - y) <= r
                cells &= near
            nid[cells] = nd['id']
        self.node_id = nid

    @staticmethod
    def _minor_pieces(mask):
        """Cells of `mask` outside its largest 8-connected component, or None."""
        lab, n = ndi.label(mask, _S8)
        if n <= 1:
            return None
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        return (lab > 0) & (lab != sz.argmax())

    def _absorb_contacts(self, eid, junc, max_dist=3.0):
        """Pathway cells 8-adjacent to a different pathway, within max_dist of an
        intersection, are given to that intersection. Returns True if anything changed."""
        e = eid.astype(np.int64)
        pad = np.pad(e, 1)
        H, W = e.shape
        contact = np.zeros(e.shape, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                contact |= (e > 0) & (nb > 0) & (nb != e)
        if not contact.any() or not junc.any():
            return False
        d, (iy, ix) = ndi.distance_transform_edt(~junc, return_indices=True)
        take = contact & (d <= max_dist)
        if not take.any():
            return False
        self.jmask[take] = self.jmask[iy[take], ix[take]]
        eid[take] = 0
        return True

    def _fix_fragments(self, eid, junc):
        """Stray pieces of a pathway region (not its largest component): a piece that
        touches another pathway becomes part of that pathway; else, if it touches an
        intersection (a pocket that opens only into it) it becomes part of it (jmask
        updated); otherwise it is unlabeled so the next pass re-fills it."""
        changed = False
        H, W = eid.shape
        for k, sl in enumerate(ndi.find_objects(eid.astype(np.int64)), start=1):
            if sl is None:
                continue
            bad = self._minor_pieces(eid[sl] == k)
            if bad is None:
                continue
            changed = True
            lab, n = ndi.label(bad, _S8)
            for j, psl in enumerate(ndi.find_objects(lab), start=1):
                y0 = max(0, sl[0].start + psl[0].start - 1)
                x0 = max(0, sl[1].start + psl[1].start - 1)
                y1 = min(H, sl[0].start + psl[0].stop + 1)
                x1 = min(W, sl[1].start + psl[1].stop + 1)
                piece = np.zeros((y1 - y0, x1 - x0), bool)
                oy, ox = sl[0].start + psl[0].start - y0, sl[1].start + psl[1].start - x0
                piece[oy:oy + psl[0].stop - psl[0].start, ox:ox + psl[1].stop - psl[1].start] = \
                    lab[psl] == j
                ring = ndi.binary_dilation(piece, _S8) & ~piece
                touch = self.jmask[y0:y1, x0:x1][ring & junc[y0:y1, x0:x1]]
                other = eid[y0:y1, x0:x1][ring]
                other = other[(other > 0) & (other != k)]
                if other.size:          # part of the pathway it touches
                    eid[y0:y1, x0:x1][piece] = np.bincount(other).argmax()
                    continue
                if touch.size:
                    self.jmask[y0:y1, x0:x1][piece] = np.bincount(touch).argmax()
                eid[y0:y1, x0:x1][piece] = 0
        return changed

    def color_image(self, unknown=None):
        cls = self.class_map()
        img = np.zeros(cls.shape + (3,), np.uint8)
        if unknown is not None:
            img[unknown] = COLORS['unknown']
        img[cls == CLASS_PATH] = COLORS['path']
        img[cls == CLASS_INTERSECTION] = COLORS['intersection']
        img[cls == CLASS_DEAD_END] = COLORS['dead_end']
        return img
