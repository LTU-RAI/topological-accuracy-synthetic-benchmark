"""Error sigma of a noisy map: how far its walls are from where they should be.

Measured for every noisy variant against the noise-free map at the same rotation:
  deformation  probe points on the wall edge of the rotated map are pushed through the strip
               shift and the elastic warp (the forward maps also used for the GT points). The
               best rigid fit (rotation + translation, Kabsch) of the probes before and after
               is removed, since a global offset / rotation is no map error; sigma_deform is
               the RMS residual per axis (cells).
  wall noise   wall-edge cells of the final map (after bumps, roughening and widening) against
               the wall edge of the map right after the deformation, both ways (every edge
               cell's distance to the nearest edge cell of the other map); sigma_wall is the
               RMS of those distances (cells, normal to the wall).
  total        sigma = sqrt(sigma_deform^2 + sigma_wall^2): the error of a wall point normal
               to the wall, in cells and metres.
"""
import numpy as np
from scipy import ndimage as ndi

MAX_PROBES = 4000


def wall_edge(free):
    """Wall cells 4-adjacent to a free cell."""
    return ~free & ndi.binary_dilation(free, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool))


def start(gt):
    """Put probe points (x, y) on the wall edge of gt (evenly subsampled, deterministic)."""
    ys, xs = np.nonzero(wall_edge(gt.free))
    step = max(1, int(np.ceil(len(ys) / MAX_PROBES)))
    gt.meta['probes'] = np.column_stack([xs[::step], ys[::step]]).astype(float)
    return gt.meta['probes'].copy()


def _rigid_residual(P, Q):
    """Residuals of Q against the best rigid transform of P (Kabsch)."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return Q - ((P - mp) @ R.T + mq)


def deformation(gt, P0):
    """(sigma per axis, max |residual|) in cells; removes the probes from gt.meta."""
    P1 = np.asarray(gt.meta.pop('probes'), float)
    r = _rigid_residual(P0, P1)
    n = np.hypot(r[:, 0], r[:, 1])
    return float(np.sqrt(np.mean(n ** 2) / 2)), float(n.max())


def wall(free_ref, free):
    """RMS (cells) of the symmetric edge-to-edge distances, and the 95th percentile."""
    H = min(free_ref.shape[0], free.shape[0])
    W = min(free_ref.shape[1], free.shape[1])
    a, b = wall_edge(free_ref[:H, :W]), wall_edge(free[:H, :W])
    d = np.concatenate([ndi.distance_transform_edt(~b)[a], ndi.distance_transform_edt(~a)[b]])
    return float(np.sqrt(np.mean(d ** 2))), float(np.percentile(d, 95))
