import numpy as np


def rand_uniform(rng, spec):
    """spec is a scalar or a [lo, hi] range -> float sample."""
    if isinstance(spec, (list, tuple)):
        lo, hi = spec
        return float(rng.uniform(lo, hi)) if hi > lo else float(lo)
    return float(spec)


def rand_int(rng, spec):
    """spec is a scalar or an inclusive [lo, hi] range -> int sample."""
    if isinstance(spec, (list, tuple)):
        lo, hi = spec
        return int(rng.integers(int(lo), int(hi) + 1))
    return int(spec)


def densify(points, step=2.0):
    """Resample a polyline so consecutive vertices are at most `step` apart."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return pts.copy()
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)


def seg_point_dist(a, b, p):
    """Distance from point(s) p (..., 2) to segment a-b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    p = np.asarray(p, float)
    ab = b - a
    L2 = float(ab @ ab)
    if L2 == 0:
        return np.linalg.norm(p - a, axis=-1)
    t = np.clip(((p - a) @ ab) / L2, 0.0, 1.0)
    proj = a + t[..., None] * ab
    return np.linalg.norm(p - proj, axis=-1)


def seg_seg_dist(a, b, c, d):
    """Distance between two non-crossing segments."""
    return float(min(seg_point_dist(a, b, c), seg_point_dist(a, b, d),
                     seg_point_dist(c, d, a), seg_point_dist(c, d, b)))


def segments_cross(a, b, c, d):
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return (orient(a, b, c) * orient(a, b, d) < 0) and (orient(c, d, a) * orient(c, d, b) < 0)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True
