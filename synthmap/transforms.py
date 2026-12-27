"""Geometric transforms applied jointly to the occupancy map and its ground truth.

Every transform is an inverse map (output pixel -> input position) used to resample
  free     bilinear, thresholded at 0.5 (+ diagonal-contact clean-up)
  jmask    nearest
  edge_id  nearest
followed by GTMap.relabel(). GT points / polylines are pushed through the forward map.

  rotate        rigid rotation, canvas enlarged (multiples of 90 deg are exact)
  strip_shift   random local skew: the map is cut into column strips of random width that
                are moved up/down, and row strips moved left/right. Offsets follow a
                bounded random walk, so neighbouring strips differ by at most `max_step`
                cells: walls/corridors get small steps but never break or close.
  elastic       smooth random displacement field (diffeomorphic, |J - I| < max_grad)
"""
import numpy as np
from scipy import ndimage as ndi

from .topology import well_compose
from .util import rand_int, rand_uniform


# Strip shifts and warps can cut thin tips (rotated corners, side-branch ends, acute
# wall wedges) into detached fragments; free / wall pieces up to this many cells are removed
# (real islands are wall blocks of thousands of cells).
FRAGMENT_CELLS = 50


def _resample(gt, out_shape, inv_fn, interp_free=True, tiny=4):
    H, W = out_shape
    yo, xo = np.mgrid[0:H, 0:W].astype(np.float64)
    xi, yi = inv_fn(xo, yo)
    coords = np.stack([yi, xi])
    out = gt.copy()
    if interp_free:
        fval = ndi.map_coordinates(gt.free.astype(np.float32), coords, order=1,
                                   mode='constant', cval=0.0)
        out.free = well_compose(fval >= 0.5, fval, tiny=tiny)
    else:
        out.free = ndi.map_coordinates(gt.free.astype(np.uint8), coords, order=0,
                                       mode='constant', cval=0).astype(bool)
        out.free = well_compose(out.free, tiny=tiny)
    for name in ('jmask', 'edge_id'):
        setattr(out, name, ndi.map_coordinates(getattr(gt, name).astype(np.int32), coords, order=0,
                                               mode='constant', cval=0).astype(np.uint16))
    return out


def _push_points(gt, fwd):
    if gt.meta.get('probes') is not None:      # noise error measurement (synthmap/noise_error.py)
        gt.meta['probes'] = fwd(np.asarray(gt.meta['probes'], float))
    for nd in gt.nodes:
        nd['pt'] = fwd(np.asarray(nd['pt'], float)[None])[0]
    for ed in gt.edges:
        if ed.get('polyline') is not None:
            ed['polyline'] = fwd(np.asarray(ed['polyline'], float))


def _compose(gt, A3):
    """Track the cumulative base->variant affine (None once a non-affine op was used)."""
    cur = gt.meta.get('base_to_variant_affine', np.eye(3).tolist())
    gt.meta['base_to_variant_affine'] = None if cur is None or A3 is None else \
        (np.asarray(A3) @ np.asarray(cur)).tolist()


def affine(gt, A, pad=3):
    """Apply 2x2 matrix A (in x/y pixel coords) about the map centre; the canvas is
    enlarged so nothing is clipped."""
    A = np.asarray(A, float)
    H, W = gt.shape
    c_in = np.array([(W - 1) / 2, (H - 1) / 2])
    corners = np.array([[-0.5, -0.5], [W - 0.5, -0.5], [-0.5, H - 0.5], [W - 0.5, H - 0.5]]) - c_in
    tc = corners @ A.T
    W2 = int(np.ceil(tc[:, 0].max() - tc[:, 0].min())) + 2 * pad
    H2 = int(np.ceil(tc[:, 1].max() - tc[:, 1].min())) + 2 * pad
    c_out = np.array([(W2 - 1) / 2, (H2 - 1) / 2])
    Ainv = np.linalg.inv(A)

    def inv(xo, yo):
        dx, dy = xo - c_out[0], yo - c_out[1]
        return (Ainv[0, 0] * dx + Ainv[0, 1] * dy + c_in[0],
                Ainv[1, 0] * dx + Ainv[1, 1] * dy + c_in[1])

    def fwd(P):
        return (P - c_in) @ A.T + c_out

    out = _resample(gt, (H2, W2), inv)
    _push_points(out, fwd)
    out.relabel()
    A3 = np.eye(3)
    A3[:2, :2] = A
    A3[:2, 2] = c_out - A @ c_in
    _compose(out, A3)
    return out


def rotate(gt, angle_deg):
    """Rotate counter-clockwise (as displayed, and in the ROS map frame) by angle_deg."""
    a = float(angle_deg) % 360.0
    if abs(a % 90) < 1e-9:
        k = int(round(a / 90)) % 4
        out = gt.copy()
        H, W = gt.shape
        out.free = np.rot90(gt.free, k).copy()
        out.jmask = np.rot90(gt.jmask, k).copy()
        out.edge_id = np.rot90(gt.edge_id, k).copy()
        A3 = np.eye(3)
        for _ in range(k):   # one CCW quarter turn: (x, y) -> (y, W-1-x), then W<->H swap
            R = np.array([[0, 1, 0], [-1, 0, W - 1], [0, 0, 1]], float)
            A3 = R @ A3
            H, W = W, H

        def fwd(P):
            return P @ A3[:2, :2].T + A3[:2, 2]
        _push_points(out, fwd)
        out.relabel()
        _compose(out, A3)
        out.meta.setdefault('ops', []).append({'op': 'rotate', 'angle_deg': a, 'exact': True})
        return out
    t = np.radians(a)
    A = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    out = affine(gt, A)
    out.meta.setdefault('ops', []).append({'op': 'rotate', 'angle_deg': a, 'exact': False})
    return out


def _strip_offsets(rng, n, width, max_step, max_total):
    off = np.zeros(n)
    pos, cur = 0, 0
    while pos < n:
        w = max(1, rand_int(rng, width))
        cur += int(rng.integers(-max_step, max_step + 1))
        off[pos:pos + w] = cur
        pos += w
    off -= np.round(off.mean())
    return np.clip(off, -max_total, max_total).astype(int)


def strip_shift(gt, rng, p):
    """Random local skew: column strips shifted vertically, then row strips shifted
    horizontally, by integer cell offsets (no interpolation)."""
    width = p.get('strip_width', [10, 40])
    max_step = int(p.get('max_step', 3))
    max_total = int(p.get('max_total', 10))
    out = gt
    info = {'op': 'strip_shift', 'strip_width': width, 'max_step': max_step, 'max_total': max_total}
    for axis in ('columns', 'rows'):
        if axis not in p.get('axes', ['columns', 'rows']):
            continue
        H, W = out.shape
        n = W if axis == 'columns' else H
        off = _strip_offsets(rng, n, width, max_step, max_total)
        pad = int(np.abs(off).max()) + 2
        if axis == 'columns':          # (x, y) -> (x, y + pad + off[x])
            def inv(xo, yo, off=off, pad=pad):
                return xo, yo - pad - off[xo.astype(int)]

            def fwd(P, off=off, pad=pad):
                xi = np.clip(np.round(P[:, 0]).astype(int), 0, len(off) - 1)
                return np.column_stack([P[:, 0], P[:, 1] + pad + off[xi]])
            shape = (H + 2 * pad, W)
        else:                          # (x, y) -> (x + pad + off[y], y)
            def inv(xo, yo, off=off, pad=pad):
                return xo - pad - off[yo.astype(int)], yo

            def fwd(P, off=off, pad=pad):
                yi = np.clip(np.round(P[:, 1]).astype(int), 0, len(off) - 1)
                return np.column_stack([P[:, 0] + pad + off[yi], P[:, 1]])
            shape = (H, W + 2 * pad)
        out = _resample(out, shape, inv, interp_free=False, tiny=FRAGMENT_CELLS)
        _push_points(out, fwd)
        out.relabel()
        info[f'{axis}_offsets_range'] = [int(off.min()), int(off.max())]
        info[f'{axis}_n_strips'] = int((np.diff(off) != 0).sum() + 1)
    _compose(out, None)
    out.meta.setdefault('ops', []).append(info)
    return out


def elastic(gt, rng, p):
    """Smooth random displacement field (Gaussian-filtered noise). Its Jacobian is kept
    within max_grad of the identity, which makes the warp invertible (a diffeomorphism)."""
    amp = rand_uniform(rng, p.get('amplitude', [3, 8]))
    sigma = rand_uniform(rng, p.get('sigma', [30, 60]))
    gmax = float(p.get('max_grad', 0.2))
    H, W = gt.shape
    pad = int(np.ceil(amp)) + 3
    H2, W2 = H + 2 * pad, W + 2 * pad
    f = max(1, int(sigma // 8))
    hc, wc = H2 // f + 3, W2 // f + 3
    field = []
    for _ in range(2):
        n = ndi.gaussian_filter(rng.standard_normal((hc, wc)), sigma / f, mode='wrap')
        n = ndi.zoom(n, f, order=3)[:H2, :W2]
        n = n - n.mean()
        field.append(n / (np.abs(n).max() + 1e-12) * amp)
    dx, dy = field
    gxx, gxy = np.gradient(dx, axis=1), np.gradient(dx, axis=0)
    gyx, gyy = np.gradient(dy, axis=1), np.gradient(dy, axis=0)
    g = np.sqrt(gxx ** 2 + gxy ** 2 + gyx ** 2 + gyy ** 2).max()
    if g > gmax:
        dx, dy = dx * gmax / g, dy * gmax / g
        amp *= gmax / g

    def inv(xo, yo):
        return xo - pad + dx, yo - pad + dy

    def fwd(P):
        q = P + pad
        for _ in range(40):
            d = np.stack([ndi.map_coordinates(dx, [q[:, 1], q[:, 0]], order=1, mode='nearest'),
                          ndi.map_coordinates(dy, [q[:, 1], q[:, 0]], order=1, mode='nearest')], -1)
            q = P + pad - d
        return q

    out = _resample(gt, (H2, W2), inv, tiny=FRAGMENT_CELLS)
    _push_points(out, fwd)
    out.relabel()
    _compose(out, None)
    out.meta.setdefault('ops', []).append(
        {'op': 'elastic_warp', 'amplitude': float(amp), 'sigma': sigma, 'max_grad': gmax})
    return out
