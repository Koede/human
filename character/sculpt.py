"""Sculpt an original semi-real, painterly stylized woman as signed-distance fields,
mesh it, hand-paint it into vertex colours and export a GLB.

    pip install numpy scikit-image scipy fast-simplification
    python sculpt.py            # writes character.glb next to this file

Units are metres. +y up, +z is the way she faces, +x is her left.
"""
import json
import os
import struct
from pathlib import Path

import numpy as np
import fast_simplification
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage import measure

OUT = Path(os.environ.get("OUT") or Path(__file__).with_name("character.glb"))
HEAD_SCALE = np.array([1.42, 1.335, 1.375], np.float32)  # wider than tall reads younger
HEAD_DROP = 0.034
HAND_SCALE = 1.14
RNG = np.random.default_rng(7)


def V(*a):
    return np.array(a, dtype=np.float32)


# ------------------------------------------------------------------ noise
def _hash(ix, iy, iz, k=0):
    h = (ix * 374761393 + iy * 668265263 + iz * 1442695041 + k * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def vnoise(p, k=0):
    """Smooth value noise in [-1, 1]."""
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dz else 1 - f[:, 2]))
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, k)
    return out * 2 - 1


def vnoise(p, k=0):
    """Smooth value noise in [-1, 1]."""
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dz else 1 - f[:, 2]))
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, k)
    return out * 2 - 1


def dabs(p, size, seed=0):
    """Brush dabs: one random RGB-like triple per jittered cell, domain warped."""
    q = p / V(*size)
    q = q + 0.45 * np.stack([vnoise(q * 1.7, seed + 1), vnoise(q * 1.7, seed + 2),
                             vnoise(q * 1.7, seed + 3)], 1)
    base = np.floor(q).astype(np.int64)
    best = np.full(len(p), 1e9, np.float32)
    val = np.zeros((len(p), 3), np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = base + np.array([dx, dy, dz])
                jit = np.stack([_hash(c[:, 0], c[:, 1], c[:, 2], seed + 10 + a) for a in range(3)], 1)
                d = ((q - (c + jit)) ** 2).sum(1)
                m = d < best
                if m.any():
                    best[m] = d[m]
                    for a in range(3):
                        val[m, a] = _hash(c[m, 0], c[m, 1], c[m, 2], seed + 20 + a)
    return val * 2 - 1


# ------------------------------------------------------------------ SDF kit
def length(a):
    return np.sqrt((a * a).sum(-1))


def ellipsoid(p, c, r):
    q = p - c
    k0 = length(q / r)
    k1 = length(q / (r * r))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def sphere(p, c, r):
    return length(p - c) - r


def cone(p, a, b, r1, r2):
    """Capsule with a different radius at each end."""
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return length(p - a - t[:, None] * ab) - (r1 + (r2 - r1) * t)


def chain(p, pts, radii, k=0.0):
    d = None
    for i in range(len(pts) - 1):
        s = cone(p, pts[i], pts[i + 1], radii[i], radii[i + 1])
        d = s if d is None else (smin(d, s, k) if k else np.minimum(d, s))
    return d


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rbox(p, c, half, r):
    q = np.abs(p - c) - half
    return length(np.maximum(q, 0)) + np.minimum(q.max(1), 0) - r


def torus(p, c, axis, R, r):
    axis = axis / length(axis)
    q = p - c
    h = q @ axis
    rad = length(q - h[:, None] * axis)
    return np.sqrt((rad - R) ** 2 + h * h) - r


def spline(ctrl, n):
    """Catmull-Rom through the control points."""
    P = np.array(ctrl, np.float32)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    segs = len(P) - 3
    for t in np.linspace(0, segs, n):
        i = min(int(t), segs - 1)
        u = t - i
        a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
        out.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u
                          + (3 * b - a - 3 * c + d) * u ** 3))
    return np.array(out, np.float32)


def surface_z(f, x, y, z0=0.25):
    """March from the front to find where the surface is."""
    z = z0
    for _ in range(120):
        d = float(f(V(x, y, z)[None])[0])
        if d < 1e-4:
            break
        z -= max(d * 0.6, 2e-4)
        if z < -0.2:
            break
    return z


# ------------------------------------------------------------------ meshing
GRIDS = []


def mesh(f, lo, hi, vox, tris, name, lumpy=0.0, lumpy_freq=50.0, occlude=True):
    lumpy = 0.0  # anime wants clean surfaces: no hand-worked ripple
    lo, hi = V(*lo), V(*hi)
    n = np.ceil((hi - lo) / vox).astype(int) + 1
    axes = [lo[i] + np.arange(n[i], dtype=np.float32) * vox for i in range(3)]
    vol = np.empty(n, np.float32)
    for i in range(n[0]):
        g = np.empty((n[1], n[2], 3), np.float32)
        g[..., 0] = axes[0][i]
        g[..., 1] = axes[1][:, None]
        g[..., 2] = axes[2][None, :]
        p = g.reshape(-1, 3)
        d = f(p)
        if lumpy:
            near = np.abs(d) < lumpy * 3 + vox * 2
            d[near] += lumpy * vnoise(p[near] * lumpy_freq, 3)
        vol[i] = d.reshape(n[1], n[2])
    if occlude:
        GRIDS.append((vol, lo, vox))
    v, fc, _, _ = measure.marching_cubes(vol, 0.0, spacing=(vox,) * 3, allow_degenerate=False)
    v = (v + lo).astype(np.float32)
    fc = fc.astype(np.int64)
    if len(fc) > tris:
        v, fc = fast_simplification.simplify(v, fc, target_reduction=1 - tris / len(fc))
        v, fc = v.astype(np.float32), fc.astype(np.int64)
    a, b, c = v[fc[:, 0]], v[fc[:, 1]], v[fc[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        fc = fc[:, ::-1]
    print(f"  {name}: {len(v)} verts, {len(fc)} tris", flush=True)
    return v, fc


def taubin(v, f, rounds):
    """Smooth a mesh without shrinking it."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.maximum(np.bincount(e[:, 0], minlength=len(v)), 1)[:, None]
    for _ in range(rounds):
        for k in (0.55, -0.58):
            avg = np.stack([np.bincount(e[:, 0], v[e[:, 1], a], minlength=len(v)) for a in range(3)], 1) / deg
            v = (v + k * (avg - v)).astype(np.float32)
    return v


def normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.maximum(length(n)[:, None], 1e-12)


def occlusion(v, n):
    occ = np.zeros(len(v), np.float32)
    for h, w in ((0.007, 0.35), (0.018, 0.35), (0.04, 0.3)):
        q = v + n * h
        D = np.full(len(v), h, np.float32)
        for vol, lo, vox in GRIDS:
            idx = (q - lo) / vox
            inside = np.all((idx >= 0) & (idx <= np.array(vol.shape) - 1), axis=1)
            if inside.any():
                D[inside] = np.minimum(D[inside], map_coordinates(vol, idx[inside].T, order=1))
        occ += w * np.clip((h - D) / h, 0, 1)
    return np.clip(1 - occ, 0, 1)


# ------------------------------------------------------------------ paint
def rgb(h):
    return V(*[int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


LIGHT = V(-0.42, 0.62, 0.66) / length(V(-0.42, 0.62, 0.66))


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = t[:, None]
    return a * (1 - t) + b * t


def flat(c, count, punch=1.12):
    """One clean colour, a touch more saturated: light and shadow belong to the cel shader."""
    lum = c @ V(0.30, 0.59, 0.11)
    return np.tile(np.clip(lum + (c - lum) * punch, 0, 1).astype(np.float32), (count, 1))


def paint(v, n, shadow, base, light, stroke=None, rough=0.0, hue=0.0, seed=0):
    return flat(rgb(base), len(v))


def smooth_normals(n, f, rounds=10):
    """Even out shading only (the shape is untouched): cel shadows show every tiny facet."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    for _ in range(rounds):
        acc_ = n.copy()
        np.add.at(acc_, e[:, 0], n[e[:, 1]])
        np.add.at(acc_, e[:, 1], n[e[:, 0]])
        n = acc_ / np.maximum(np.linalg.norm(acc_, axis=1)[:, None], 1e-12)
    return n


def shade_ao(c, v, n, strength=1.0):
    ao = occlusion(v, n)
    return mix(c, c * V(0.62, 0.42, 0.55), (1 - ao) * strength * 0.2)


def blob(v, c, s):
    return np.exp(-(((v - c) / s) ** 2).sum(1))


def profile(y, ys, values):
    """A table read as one flowing curve: interpolated, then rounded off so no control point leaves a ridge."""
    fine = np.linspace(ys[0], ys[-1], 400)
    soft = np.hanning(33)[1:-1]
    soft /= soft.sum()
    a = np.convolve(np.pad(np.interp(fine, ys, values), len(soft) // 2, mode="reflect", reflect_type="odd"),
                    soft, "valid")
    return np.interp(y, fine, a)


# ------------------------------------------------------------------ head
# Face options: A is the base, the others only list what they change.  FACE=B python sculpt.py
FACE_BASE = dict(
    eye_r=0.0272, eye_x=0.0405, eye_w=0.0246, eye_top=0.0150, eye_bot=0.0118, tilt=0.11, iris=1.09,
    cheek=1.0, jaw=1.0, chin_drop=0.0, chin_fwd=0.0,
    bridge=0.0048, tip=0.0068, nostril=0.0048, tip_y=1.505,
    mouth_w=0.0220, mouth_y=1.4752, smile=0.0078, smirk=0.0, lip_up=1.0, lip_low=1.0, 
    brow_y=1.5685, brow_r=0.0029, brow_arch=0.0064, brow_drop=0.0042,
    flick=1.0, lash=1.0, freckles=44, freckle_strength=0.24, blush=0.46)
FACES = {
    "A": {},
    "B": dict(eye_r=0.0300, eye_x=0.0425, eye_w=0.0262, eye_top=0.0170, eye_bot=0.0142, tilt=0.06, iris=1.08,
              cheek=1.05, jaw=1.03, chin_drop=0.002,
              bridge=0.0026, tip=0.0054, nostril=0.0036, tip_y=1.504,
              mouth_w=0.0158, mouth_y=1.4765, smile=0.0048, lip_low=1.10, 
              brow_y=1.5775, brow_r=0.0021, brow_arch=0.0070, freckles=0, blush=0.62),
    "C": dict(eye_r=0.0262, eye_x=0.0392, eye_w=0.0262, eye_top=0.0112, eye_bot=0.0092, tilt=0.21, iris=1.02,
              cheek=0.95, jaw=0.84, chin_drop=-0.004, chin_fwd=0.0028,
              bridge=0.0054, tip=0.0062, nostril=0.0044, tip_y=1.502,
              mouth_w=0.0218, mouth_y=1.4752, smile=0.0022, smirk=0.0092, lip_up=1.22, lip_low=1.24,
              brow_y=1.5602, brow_r=0.0037, brow_arch=0.0036, brow_drop=0.0016,
              flick=1.25, lash=1.25, freckles=0, blush=0.26),
    "D": dict(eye_r=0.0268, eye_x=0.0420, eye_w=0.0236, eye_top=0.0136, eye_bot=0.0112, tilt=0.04,
              cheek=1.0, jaw=1.06, chin_drop=0.001,
              bridge=0.0050, tip=0.0076, nostril=0.0056, tip_y=1.504,
              mouth_w=0.0292, mouth_y=1.4738, smile=0.0112, lip_up=0.82, lip_low=0.90, 
              brow_y=1.5665, brow_r=0.0042, brow_arch=0.0048, brow_drop=0.0024,
              flick=0.3, lash=0.75, freckles=130, freckle_strength=0.50, blush=0.50),
}
FACE_ID = os.environ.get("FACE", "C")
F = {**FACE_BASE, **FACES[FACE_ID]}
# anime drawing rules on top of whichever face is picked: tall eyes, hardly any nose, small mouth, pointed chin
for key, k in dict(eye_r=1.10, eye_x=1.02, eye_w=1.09, eye_top=1.36, eye_bot=1.30, bridge=0.55, tip=0.60,
                   nostril=0.30, mouth_w=0.78, lip_up=0.35, lip_low=0.45, brow_r=0.68, jaw=0.90).items():
    F[key] *= k
F["brow_y"] += 0.0075
F["chin_fwd"] += 0.0016
F["freckles"] = 0

EYE_R = F["eye_r"]
EYE = {s: V(s * F["eye_x"], 1.528, 0.0) for s in (-1, 1)}  # depth comes from the face
EYE_W, EYE_TOP, EYE_BOT = F["eye_w"], F["eye_top"], F["eye_bot"]


def eye_frame(p, s):
    u = (p[:, 0] - EYE[s][0]) * s
    v = p[:, 1] - EYE[s][1] - F["tilt"] * u
    return u, v


def eye_opening(p, s):
    u, v = eye_frame(p, s)
    k = 1 - (u / EYE_W) ** 2
    return np.maximum(np.maximum(v - EYE_TOP * k, -EYE_BOT * k - v), np.abs(u) - EYE_W)


FACE_Y = [1.446, 1.450, 1.456, 1.465, 1.477, 1.490, 1.505, 1.522, 1.542, 1.560, 1.576]
FACE_W = [0.006, 0.022, 0.034, 0.048, 0.061, 0.070, 0.0755, 0.078, 0.0775, 0.072, 0.060]  # half width
FACE_F = [0.052, 0.062, 0.069, 0.073, 0.0755, 0.077, 0.0775, 0.078, 0.078, 0.072, 0.056]  # front
FACE_B = [0.030, 0.018, 0.006, -0.008, -0.022, -0.036, -0.048, -0.056, -0.062, -0.060, -0.050]


def lower_face(p):
    """A single smooth surface, so cheek, jaw and chin have no seams or lumps."""
    y = p[:, 1]
    fine = np.linspace(FACE_Y[0], FACE_Y[-1], 145)
    soft = np.hanning(17)
    soft /= soft.sum()

    def curve(t):
        a = np.interp(fine, FACE_Y, t)
        a = np.convolve(np.pad(a, 8, mode="edge"), soft, "valid")
        return np.interp(y, fine, a)

    # the jaw taper is eased too: its corners showed as ridges across the cheek
    taper = np.interp(fine, [1.446, 1.475, 1.505, 1.565], [F["jaw"], F["jaw"], F["cheek"], 1.0])
    wide = np.hanning(45)
    taper = np.convolve(np.pad(taper, 22, mode="edge"), wide / wide.sum(), "valid")
    w = curve(FACE_W) * np.interp(y, fine, taper)
    front, back = curve(FACE_F), curve(FACE_B)
    front = front + F["chin_fwd"] * np.interp(y, [1.446, 1.466, 1.490], [1.0, 1.0, 0.0])
    cz, h = (front + back) / 2, (front - back) / 2
    n = 2.4
    rho = (np.abs(p[:, 0] / w) ** n + np.abs((p[:, 2] - cz) / h) ** n) ** (1 / n)
    d = (rho - 1) * np.minimum(w, h)
    bottom = FACE_Y[0] + F["chin_drop"]
    return smax(d, np.maximum(bottom - y, y - FACE_Y[-1]), 0.006)


def neck_column(p):
    """The neck and the soft underside of the jaw, drawn in finished (scaled-up head) space: the head scale
    squashes this stretch, so anything sculpted straight onto it comes out as a step under the chin."""
    w = step(1.385, 1.458, p[:, 1])
    q = p + (p - V(0, 1.425, -0.014)) * (HEAD_SCALE - 1) * w[:, None]
    q[:, 1] -= HEAD_DROP * w
    y = q[:, 1]
    r = profile(y, [1.340, 1.362, 1.382, 1.402, 1.425, 1.470], [0.046, 0.0395, 0.0348, 0.0336, 0.0340, 0.0355])
    cz = profile(y, [1.340, 1.382, 1.402, 1.425, 1.470], [-0.019, -0.0165, -0.0140, -0.0115, -0.008])
    d = np.sqrt(q[:, 0] ** 2 + (q[:, 2] - cz) ** 2) - r
    d = smax(d, np.maximum(1.345 - y, y - 1.466), 0.012)
    # one easy line from the chin back into the throat, instead of a flat shelf
    broad = q * V(0.72, 1, 1)  # wider than deep, to carry on from the whole jaw
    d = smin(d, cone(broad, V(0, 1.4130, 0.010), V(0, 1.4300, 0.052), 0.0125, 0.0075), 0.012)
    return d / (1 + 0.38 * w)


def head_skin(p):
    d = ellipsoid(p, V(0, 1.563, -0.012), V(0.083, 0.096, 0.096))
    d = smin(d, lower_face(p), 0.014)
    # nose
    d = smin(d, cone(p, V(0, 1.526, 0.069), V(0, F["tip_y"], 0.0875), F["bridge"], F["tip"]), 0.012)
    for s in (-1, 1):
        d = smin(d, sphere(p, V(s * F["tip"] * 0.97, F["tip_y"] - 0.003, 0.0815), F["nostril"]), 0.006)
        ear = ellipsoid(p, V(s * 0.084, 1.522, -0.014), V(0.009, 0.027, 0.018))
        ear = smax(ear, -ellipsoid(p, V(s * 0.093, 1.522, -0.010), V(0.007, 0.017, 0.010)), 0.004)
        d = smin(d, ear, 0.006)
    d = smin(d, neck_column(p), 0.012)
    d = smin(d, ellipsoid(p, V(0, 1.320, -0.018), V(0.118, 0.056, 0.060)), 0.030)
    return d


_face_grid = None


def face_z(x, y):
    """Depth of the eyeless face at (x, y), lightly smoothed."""
    global _face_grid
    step_, x0, y0 = 0.0008, -0.095, 1.47
    if _face_grid is None:
        gx, gy = np.meshgrid(np.arange(x0, 0.095, step_), np.arange(y0, 1.60, step_))
        q = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.13)], 1).astype(np.float32)
        live = np.arange(len(q))
        for _ in range(400):
            d = head_skin(q[live])
            live = live[(d > 1e-4) & (q[live, 2] > 0.0)]
            if not len(live):
                break
            q[live, 2] -= np.maximum(head_skin(q[live]) * 0.6, 2e-4)
        _face_grid = gaussian_filter(np.maximum(q[:, 2], 0.0).reshape(gx.shape), 2.0)
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    at = np.stack([(y.ravel() - y0) / step_, (x.ravel() - x0) / step_])
    return map_coordinates(_face_grid, at, order=1, mode="nearest").reshape(x.shape).astype(np.float32)


def lid_point(s, u, v, lift=0.0):
    """A point on the face, given in one eye's own (outward, up) coordinates."""
    x = EYE[s][0] + s * u
    y = EYE[s][1] + v + F["tilt"] * u
    return V(x, y, float(face_z(x, y)) + lift)


def sweep(pts, wide, deep, n=90, m=16, round_=0.04):
    """Smooth tapered tube along a spline: `wide` across the face, `deep` out of it, rounded ends."""
    pts = np.asarray(pts, np.float64)
    q = np.concatenate([[2 * pts[0] - pts[1]], pts, [2 * pts[-1] - pts[-2]]])
    k = len(pts) - 1
    t = np.linspace(0, k, n)
    i = np.minimum(t.astype(int), k - 1)
    f = (t - i)[:, None]
    p0, p1, p2, p3 = q[i], q[i + 1], q[i + 2], q[i + 3]
    c = 0.5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (3 * p1 - p0 - 3 * p2 + p3) * f ** 3)
    tan = np.gradient(c, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    out = np.array([0.0, 0.0, 1.0]) - tan * tan[:, 2:3]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    side = np.cross(out, tan)
    at = np.linspace(0, 1, n)
    x_ = np.clip(np.minimum(at, 1 - at) / round_, 0, 1)
    cap = np.sqrt(np.clip(x_ * (2 - x_), 0.01, 1))  # round, not sawn off
    ra = np.interp(at, np.linspace(0, 1, len(wide)), wide) * cap
    rb = np.interp(at, np.linspace(0, 1, len(deep)), deep) * cap
    ang = np.linspace(0, 2 * np.pi, m, endpoint=False)
    v = (c[:, None] + side[:, None] * (ra[:, None] * np.cos(ang))[..., None]
         + out[:, None] * (rb[:, None] * np.sin(ang))[..., None]).reshape(-1, 3)
    v = np.concatenate([v, c[:1], c[-1:]])
    a = np.arange(n - 1)[:, None] * m
    j = np.arange(m)[None]
    j1 = (j + 1) % m
    fc = np.concatenate([np.stack([a + j, a + m + j, a + m + j1], -1).reshape(-1, 3),
                         np.stack([a + j, a + m + j1, a + j1], -1).reshape(-1, 3),
                         np.stack([np.full(m, n * m), j[0], j1[0]], 1),
                         np.stack([np.full(m, n * m + 1), (n - 1) * m + j1[0], (n - 1) * m + j[0]], 1)])
    t3 = v[fc] - v.mean(0)
    if (t3[:, 0] * np.cross(t3[:, 1], t3[:, 2])).sum() < 0:
        fc = fc[:, ::-1].copy()
    return v.astype(np.float32), fc


def head_base(p):
    d = head_skin(p)
    behind = face_z(p[:, 0], p[:, 1]) - 0.0048
    for s in (-1, 1):  # open the eyes: a shallow recess, only at the front
        d = smax(d, -np.maximum(eye_opening(p, s), behind - p[:, 2]), 0.0016)
    return d


MOUTH_W = F["mouth_w"]


def mouth_line(x):
    """Where the lips meet: corners turned up."""
    t = x / MOUTH_W
    return F["mouth_y"] + F["smile"] * t * t + F["smirk"] * np.clip(t, 0, 1) ** 2


def head_sdf(p):
    return head_base(p)


# ------------------------------------------------------------------ torso
# half width, half depth and depth centre up the body: seat low and round, small of the back, sloping shoulders
TY = [0.86, 0.90, 0.93, 0.96, 1.00, 1.05, 1.09, 1.14, 1.20, 1.25, 1.30, 1.345, 1.365, 1.385, 1.40]
TW = [0.106, 0.129, 0.133, 0.129, 0.118, 0.103, 0.100, 0.107, 0.125, 0.138, 0.141, 0.124, 0.103, 0.074, 0.048]
TH = [0.067, 0.085, 0.092, 0.091, 0.083, 0.072, 0.069, 0.074, 0.089, 0.099, 0.093, 0.076, 0.068, 0.056, 0.043]
TZ = [-0.019, -0.021, -0.022, -0.020, -0.014, -0.005, -0.003, -0.002, 0.000, 0.001, -0.007, -0.013, -0.013, -0.013, -0.013]


def torso_sdf(p):
    y = p[:, 1]
    w, h, z = profile(y, TY, TW), profile(y, TY, TH), profile(y, TY, TZ)
    d = (np.sqrt((p[:, 0] / w) ** 2 + ((p[:, 2] - z) / h) ** 2) - 1) * np.minimum(w, h)
    d = smax(d, np.maximum(TY[0] - y, y - TY[-1]), 0.02)
    for s in (-1, 1):
        d = smin(d, ellipsoid(p, V(s * 0.052, 1.232, 0.046), V(0.040, 0.036, 0.034)), 0.045)
    return d.astype(np.float32)


def top_scoop(p):
    """Below zero inside the neckline."""
    return (np.sqrt((p[:, 0] / 0.060) ** 2 + ((p[:, 1] - 1.405) / 0.066) ** 2) - 1) * 0.05


def top_sdf(p):
    y = p[:, 1]
    lift = V(0, 0.022, 0)  # average up and down so the knit drapes, with no hard break under the bust
    raw = torso_sdf(p)
    t = (torso_sdf(p - lift) + 2 * raw + torso_sdf(p + lift)) / 4
    t = np.maximum(t, raw - 0.0015)  # never so far out that it cuts through the jacket
    s = top_scoop(p)
    back = -(p[:, 2] + 0.01)
    d = np.maximum(t - 0.004, -np.maximum(s, back))
    trim = np.maximum(t - 0.0072, np.maximum(np.maximum(-s, s - 0.008), back))  # rolled neckband
    d = smin(d, trim, 0.0025)
    # the hem stops inside the waistband, otherwise it pokes out through the trousers
    return np.maximum(d, np.maximum(1.076 - y, y - 1.385)).astype(np.float32)


def jacket_opening(y):
    return np.interp(y, [1.11, 1.20, 1.27, 1.33, 1.40], [0.040, 0.050, 0.058, 0.064, 0.052])


ARM = {s: (V(s * 0.152, 1.315, -0.018), V(s * 0.245, 1.100, -0.024), V(s * 0.322, 0.892, 0.004))
       for s in (-1, 1)}


def jacket_body(p):
    t = torso_sdf(p)
    y = p[:, 1]
    d = np.maximum(t - 0.017, -(t - 0.007))
    d = smax(d, np.maximum(1.118 - y, y - 1.388), 0.004)
    band = np.maximum(t - 0.022, -(t - 0.0075))
    band = smax(band, np.abs(y - 1.130) - 0.013, 0.005) - 0.002
    d = smin(d, band, 0.004)
    front = np.maximum(np.abs(p[:, 0]) - jacket_opening(y), -p[:, 2])
    d = smax(d, -front, 0.005)
    neck = np.maximum(np.sqrt(p[:, 0] ** 2 + (p[:, 2] + 0.014) ** 2) - 0.056, 1.345 - y)
    return smax(d, -neck, 0.011).astype(np.float32)


def triangle2d(x, y, pts):
    d = None
    cx, cy = sum(q[0] for q in pts) / 3, sum(q[1] for q in pts) / 3
    for i in range(3):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % 3]
        nx, ny = by - ay, ax - bx
        ln = (nx * nx + ny * ny) ** 0.5
        nx, ny = nx / ln, ny / ln
        if (cx - ax) * nx + (cy - ay) * ny > 0:
            nx, ny = -nx, -ny
        e = (x - ax) * nx + (y - ay) * ny
        d = e if d is None else np.maximum(d, e)
    return d


def cloth_paint(v, n, shadow, base, light, stroke=None, rough=0.0, value=0.0, seed=0):
    return flat(rgb(base), len(v))


COLLAR = [(0.062, 1.377), (0.114, 1.350), (0.067, 1.294)]


def collar_sdf(p, t):
    d = None
    for s in (-1, 1):
        tri = triangle2d(p[:, 0] * s, p[:, 1], COLLAR) - 0.0015
        flap = smax(np.maximum(t - 0.0250, -(t - 0.010)), np.maximum(tri, -0.02 - p[:, 2]), 0.006)
        d = flap if d is None else np.minimum(d, flap)
    return d


def trim_sdf(p, t):
    """Button plackets down both front edges and the two chest pocket flaps."""
    x, y = np.abs(p[:, 0]), p[:, 1]
    o = jacket_opening(y)
    strip = np.maximum(np.maximum(o - x, x - o - 0.017), np.maximum(np.maximum(1.135 - y, y - 1.330), -p[:, 2]))
    d = smax(np.maximum(t - 0.0205, -(t - 0.010)), strip, 0.0045)
    for s in (-1, 1):
        box = rbox(p, V(s * 0.097, 1.250, 0.07), V(0.022, 0.0050, 0.075), 0.0055)
        d = np.minimum(d, smax(np.maximum(t - 0.0225, -(t - 0.010)), box, 0.004))
    return d


def cuff_sdf(p):
    d = None
    for s in (-1, 1):
        S, E, W = ARM[s]
        M = E + (W - E) * 0.30
        axis = M - E
        c = np.minimum(torus(p, M - axis * 0.06, axis, 0.035, 0.0098), torus(p, M - axis * 0.32, axis, 0.0355, 0.0070))
        d = c if d is None else np.minimum(d, c)
    return d


def seam_dist(p):
    """Distance across the jacket's seams: a yoke and two panel seams down the back."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    yoke = np.where((x < 0.150) & (z < -0.01), np.abs(y - 1.292), 1.0)
    panel = np.where((z < -0.02) & (y > 1.140) & (y < 1.292), np.abs(x - 0.040 - 0.22 * (y - 1.140)), 1.0)
    return np.minimum(yoke, panel)


def jacket_sdf_factory():
    def f(p):
        d = jacket_body(p)
        t = torso_sdf(p)
        for s in (-1, 1):
            S, E, W = ARM[s]
            M = E + (W - E) * 0.30
            top = S + V(-s * 0.008, -0.013, 0)  # sleeve head set low, so the shoulder slopes and rounds off
            sl = chain(p, [top, E, M], [0.043, 0.039, 0.037], 0.012)
            sl = smin(sl, sphere(p, top + V(-s * 0.006, 0.002, 0), 0.043), 0.03)
            slope = cone(p, V(s * 0.072, 1.357, -0.017), V(s * 0.140, 1.318, -0.018), 0.029, 0.037)
            sl = smin(sl, slope, 0.035)
            # a soft gusset under the arm, so sleeve and body part in a round curve rather than a slit
            sl = smin(sl, cone(p, V(s * 0.124, 1.214, -0.019), V(s * 0.174, 1.208, -0.022), 0.017, 0.017), 0.024)
            sl = np.maximum(sl, (p - M) @ ((M - E) / length(M - E)))
            d = smin(d, sl, 0.028)
        d = d + 0.0022 * np.exp(-(seam_dist(p) / 0.0034) ** 2) * step(0.030, 0.022, t)  # pressed-in seams
        d = smin(d, cuff_sdf(p), 0.004)
        d = smin(d, trim_sdf(p, t), 0.0015)
        d = smin(d, collar_sdf(p, t), 0.0015)
        return d.astype(np.float32)
    return f


def button_part(f, x, y, r):
    """A chunky dished button sitting flat on whatever surface f is."""
    at = V(x, y, surface_z(f, x, y))
    e = 0.004
    g = V(*[float(f((at + d)[None])[0] - f((at - d)[None])[0]) for d in (V(e, 0, 0), V(0, e, 0), V(0, 0, e))])
    g /= max(float(length(g)), 1e-9)
    c0 = at + g * 0.0022

    def sdf(p):
        q = p - c0
        h = q @ g
        rad = length(q - h[:, None] * g)
        d = np.sqrt(np.maximum(rad - (r - 0.0030), 0) ** 2 + h ** 2) - 0.0032
        return smax(d, -sphere(p, c0 + g * 0.0092, 0.0074), 0.001).astype(np.float32)

    m = mesh(sdf, c0 - r - 0.003, c0 + r + 0.003, 0.0007, 1400, "button", occlude=False)

    def col(v, n):
        c = paint(v, n, "7a4522", "d29a40", "ffe29c", (0.006,) * 3, 0.08, 0.012, 13)
        q = v - c0
        rad = length(q - (q @ g)[:, None] * g)
        return mix(c, rgb("9a5f28")[None], step(r * 0.55, r * 0.30, rad) * 0.7)

    return m, col


# ------------------------------------------------------------------ trousers & shoes
# one leg of the trousers, ankle to hip: centre, half width, then front and back edges
LY = [0.09, 0.17, 0.30, 0.42, 0.50, 0.58, 0.70, 0.80, 0.87, 0.95]
LX = [0.104, 0.102, 0.097, 0.093, 0.090, 0.086, 0.080, 0.075, 0.072, 0.068]
LW = [0.058, 0.053, 0.047, 0.047, 0.043, 0.045, 0.052, 0.062, 0.067, 0.062]
LF = [0.044, 0.039, 0.034, 0.034, 0.037, 0.039, 0.049, 0.058, 0.062, 0.054]
LB = [-0.072, -0.066, -0.066, -0.073, -0.060, -0.062, -0.077, -0.092, -0.100, -0.095]


def leg_sdf(p, s):
    y = p[:, 1]
    cx, w = profile(y, LY, LX), profile(y, LY, LW)
    front, back = profile(y, LY, LF), profile(y, LY, LB)
    cz, h = (front + back) / 2, (front - back) / 2
    d = (np.sqrt(((p[:, 0] * s - cx) / w) ** 2 + ((p[:, 2] - cz) / h) ** 2) - 1) * np.minimum(w, h)
    return smax(d, np.maximum(LY[0] - y, y - LY[-1]), 0.02)


def trousers_sdf(p):
    y = p[:, 1]
    t = torso_sdf(p)
    x = np.abs(p[:, 0])
    # well clear of the top underneath (torso + 0.004), or that shows through. The seat stays high between
    # the legs; at the sides it runs on down and sinks into the thighs without a ledge
    pelvis = smax(np.maximum(t - 0.008, y - 1.092), np.interp(x, [0.015, 0.075], [0.902, 0.855]) - y, 0.045)
    legs = np.minimum(leg_sdf(p, 1), leg_sdf(p, -1))
    # a generous blend at the crotch, hardly any at the sides, where it would swell into saddlebags
    d = smin(pelvis, legs, np.interp(x, [0.02, 0.09], [0.045, 0.022]))
    band = np.maximum(t - 0.0115, np.abs(y - 1.080) - 0.015) - 0.001
    d = smin(d, band, 0.002)
    fold = np.exp(-((y - 0.505) / 0.045) ** 2) * np.sin(y * 150 + p[:, 0] * 55 + p[:, 2] * 40)  # knees only: the cuff is enough at the ankle
    d = d + 0.0008 * fold
    d = np.maximum(d, 0.132 - y)
    for s_ in (-1, 1):
        d = smin(d, torus(p, V(s_ * 0.1032, 0.150, -0.014), V(0, 1, 0), 0.0575, 0.0105), 0.004)
    return d.astype(np.float32)


def foot_local(p, s):
    a = s * 0.13  # toes turned out a little
    q = (p - V(s * 0.106, 0, -0.012)) / 1.22
    x = q[:, 0] * np.cos(a) - q[:, 2] * np.sin(a)
    z = q[:, 0] * np.sin(a) + q[:, 2] * np.cos(a)
    return np.stack([x, q[:, 1], z], 1).astype(np.float32)


def shoe_upper(q):
    up = ellipsoid(q, V(0, 0.048, 0.048), V(0.047, 0.040, 0.090))
    up = smin(up, ellipsoid(q, V(0, 0.068, -0.004), V(0.046, 0.050, 0.056)), 0.030)
    return np.maximum(up, 0.030 - q[:, 1])


def shoe_top(x, z):
    y = 0.150
    while y > 0.03 and shoe_upper(V(x, y, z)[None])[0] > 0:
        y -= 0.0008
    return y


def shoe_sdf(s):
    bars = []
    for z in (0.047, 0.067, 0.087):
        bars.append([V(-0.023, shoe_top(-0.023, z) + 0.0005, z - 0.003), V(0, shoe_top(0, z) + 0.0035, z + 0.002),
                     V(0.023, shoe_top(0.023, z) + 0.0005, z - 0.003)])

    def laces(q):
        d = None
        for pts in bars:
            c = chain(q, pts, [0.0052] * 3)
            d = c if d is None else np.minimum(d, c)
        return d

    def tab(q):
        return chain(q, [V(0, 0.052, -0.060), V(0, 0.080, -0.061), V(0, 0.103, -0.047)], [0.0080, 0.0085, 0.0070], 0.003)

    def collar(q):
        return torus(q, V(0, 0.105, -0.005), V(0, 1, 0.12), 0.0335, 0.0072)

    def toe_line(q):
        return 0.108 - 8.0 * q[:, 0] ** 2

    def f(p):
        q = foot_local(p, s)
        up = shoe_upper(q)
        up = up + 0.0018 * np.exp(-((q[:, 2] - toe_line(q)) / 0.0030) ** 2)
        fp = (np.sqrt((q[:, 0] / 0.050) ** 2 + ((q[:, 2] - 0.035) / 0.110) ** 2) - 1) * 0.050
        sole = smax(fp, np.abs(q[:, 1] - 0.018) - 0.0145, 0.008) - 0.0025
        d = smin(up, sole, 0.0025)
        d = smin(d, np.maximum(fp - 0.0028, np.abs(q[:, 1] - 0.0325) - 0.0022) - 0.001, 0.0015)
        d = smin(d, laces(q), 0.0015)
        d = smin(d, tab(q), 0.0020)
        ankle = cone(q, V(0, 0.155, -0.004), V(0, 0.070, -0.004), 0.030, 0.033)
        d = smin(d, ankle, 0.006)
        d = smin(d, collar(q), 0.0025)
        return (d * 1.22).astype(np.float32)

    f.laces, f.tab, f.collar, f.toe_line = laces, tab, collar, toe_line
    return f


# ------------------------------------------------------------------ arms & hands
def unit(a):
    return a / length(a)


def tube(p, ctrl, radii, n):
    """One flowing tapered form through the joints, with no crease or band where segments meet."""
    at = np.linspace(0, len(ctrl) - 1, n)
    return chain(p, spline(ctrl, n), np.interp(at, np.arange(len(ctrl)), radii).astype(np.float32))


def arm_sdf(s):
    S, E, W = ARM[s]
    d_ = unit(W - E)
    lat = unit(V(0, 0, 1) - d_ * d_[2])
    curl = V(-s, 0, 0) - d_ * (-s * d_[0])
    curl = unit(curl - lat * (curl @ lat))
    fingers, nails = [], []
    for off, ln, bend, fat in ((0.0232, 0.063, 0.75, 1.0), (0.0078, 0.070, 0.95, 1.01),
                               (-0.0076, 0.065, 1.15, 0.97), (-0.0220, 0.052, 1.40, 0.88)):
        knuckle = W + d_ * 0.063 + lat * off
        pts, q, ang = [knuckle], knuckle, 0.0
        for frac, bendstep in ((0.44, 0.14), (0.31, 0.22), (0.25, 0.20)):
            ang += bendstep * bend
            q = q + unit(d_ * np.cos(ang) + curl * np.sin(ang) + lat * off * 2.1) * ln * frac
            pts.append(q.astype(np.float32))
        radii = [k * fat for k in (0.0084, 0.0073, 0.0065, 0.0056)]
        fingers.append((W + lat * off * 0.42, knuckle, pts, radii))
        axis = unit(pts[-1] - pts[-2])
        nails.append((pts[-1], axis, unit(-curl - axis * (-curl @ axis)), radii[-1]))
    t0 = W + d_ * 0.014 + lat * 0.013 + curl * 0.003
    t1 = t0 + unit(d_ * 0.74 + lat * 0.62 + curl * 0.24) * 0.037
    t2 = t1 + unit(d_ * 0.90 + lat * 0.24 + curl * 0.34) * 0.028
    axis = unit(t2 - t1)
    back = lat * 0.62 - curl * 0.78
    nails.append((t2, axis, unit(back - axis * (back @ axis)), 0.0066))

    def f(p):
        d = tube(p, [E + (W - E) * t for t in (0, 0.22, 0.45, 0.68, 0.86, 1.0)],
                 [0.0300, 0.0310, 0.0282, 0.0232, 0.0200, 0.0200], 14)
        palm = None
        for root, knuckle, _, radii in fingers:
            m = cone(p, root, knuckle, 0.0122, radii[0] + 0.0004)
            palm = m if palm is None else smin(palm, m, 0.011)
        d = smin(d, palm, 0.018)
        digits = None
        for _, _, pts, radii in fingers:
            m = tube(p, pts, radii, 10)
            digits = m if digits is None else smin(digits, m, 0.0012)
        d = smin(d, digits, 0.005)
        d = smin(d, tube(p, [t0, t1, t2], [0.0138, 0.0093, 0.0066], 10), 0.010)
        return d.astype(np.float32)

    knuckles = [k for _, k, _, _ in fingers]
    return f, nails, knuckles, curl


def nail_patch(f, tip, axis, dorsal, r, rings=8, seg=28):
    """A small oval plate laid on the back of a fingertip.  Also returns each vertex's place on the oval."""
    side = unit(np.cross(dorsal, axis))
    half_l, half_w = r * 0.90, r * 0.66
    centre = tip - axis * r * 0.30
    rho = np.repeat(np.arange(1, rings + 1) / rings, seg)
    th = np.tile(np.arange(seg) * 2 * np.pi / seg, rings)
    uw = np.stack([np.r_[0.0, rho * np.cos(th)], np.r_[0.0, rho * np.sin(th)]], 1).astype(np.float32)
    lift = 0.00025 + 0.00050 * (1 - (uw ** 2).sum(1) ** 2)
    q = (centre + axis * (uw[:, :1] * half_l) + side * (uw[:, 1:] * half_w) + dorsal * 0.014).astype(np.float32)
    for _ in range(60):
        q = q - dorsal * np.clip((f(q) - lift) * 0.7, -0.0003, 0.002)[:, None]
    fc = [(0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)]
    for k in range(rings - 1):
        for i in range(seg):
            a, b = 1 + k * seg + i, 1 + k * seg + (i + 1) % seg
            fc += [(a, a + seg, b + seg), (a, b + seg, b)]
    fc = np.array(fc, np.int64)
    if np.cross(q[fc[0, 1]] - q[fc[0, 0]], q[fc[0, 2]] - q[fc[0, 0]]) @ dorsal < 0:
        fc = fc[:, ::-1].copy()
    return q.astype(np.float32), fc, uw


# ------------------------------------------------------------------ hair
HC = V(0, 1.55, -0.02)
# the outer "hair volume": half width and half depth at each height
_PY = [1.40, 1.43, 1.47, 1.51, 1.56, 1.60, 1.635, 1.66]
_PX = [0.110, 0.108, 0.099, 0.097, 0.102, 0.095, 0.079, 0.054]
_PZ = [0.092, 0.098, 0.102, 0.108, 0.115, 0.108, 0.092, 0.066]


def ring(deg, y, off=0.0):
    """A point on the hair volume. 0 deg is the front, +90 her left, 180 the back."""
    th = np.radians(deg)
    return (np.sin(th) * (np.interp(y, _PY, _PX) + off), y, HC[2] + np.cos(th) * (np.interp(y, _PY, _PZ) + off))


def hair_locks():
    """(control points, half width, tint) for every lock, root first."""
    L = []

    def add(pts, w, tint=1.0):
        L.append((pts, w, tint))

    # under layer: darker, fills the gaps behind the main locks
    # (her left side starts further back: that side is tucked behind the ear)
    for th in (122, 140, 159, 180, -154, -129, -104):
        add([ring(th * 0.9, 1.645, -0.012), ring(th, 1.59, -0.011), ring(th + 4, 1.52, -0.012),
             ring(th - 3, 1.47, -0.012), ring(th + 2, 1.438, -0.006)], 0.032, 0.86)

    # main layer: long S-waves ending in soft flicks
    widths = {118: 0.027, 134: 0.033, 150: 0.028, 166: 0.034, 181: 0.028,
              -156: 0.041, -132: 0.026, -109: 0.035, -87: 0.041}
    for i, th in enumerate(widths):
        side = 1 if th > 0 else -1
        wave = 4.0 if th > 0 else (6.0 if abs(th) > 120 else 8.0 * side)
        root = (0.026 + 0.014 * np.sin(np.radians(th)), 1.668, HC[2] + 0.034 * np.cos(np.radians(th)) - 0.006)
        lift = 0.010 * np.sin(i * 2.3)
        add([root, ring(th * 0.93, 1.646), ring(th, 1.596, 0.003), ring(th + wave, 1.537, 0.001),
             ring(th - wave, 1.480, -0.002), ring(th + wave * 0.3, 1.447 + lift * 0.5, 0.003),
             ring(th + wave * 1.3, 1.431 + lift, 0.013), ring(th + wave * 2.4, 1.431 + lift * 1.2, 0.022)],
            widths[th], 1.0 + 0.07 * np.sin(i * 4.1))

    # in front of the ear, right side only
    add([(0.022, 1.664, 0.026), ring(-42, 1.651), ring(-72, 1.612, 0.004), ring(-70, 1.543, 0.002),
         ring(-64, 1.484), ring(-73, 1.445, 0.005), ring(-81, 1.433, 0.016), ring(-90, 1.440, 0.028)], 0.028, 1.03)

    # the big side-swept fringe
    add([(0.038, 1.663, 0.036), (0.004, 1.661, 0.064), (-0.044, 1.636, 0.080), (-0.082, 1.596, 0.069),
         (-0.096, 1.535, 0.054), (-0.089, 1.482, 0.054), (-0.100, 1.445, 0.066), (-0.117, 1.434, 0.074)], 0.030, 1.06)
    add([(0.036, 1.661, 0.014), (-0.018, 1.665, 0.032), (-0.070, 1.647, 0.045), (-0.102, 1.598, 0.036),
         (-0.103, 1.522, 0.028), (-0.104, 1.464, 0.034), (-0.124, 1.432, 0.044)], 0.031, 0.95)
    # lower fringe locks, so the swoop falls over the forehead and hides the cap
    add([(0.038, 1.661, 0.036), (0.006, 1.646, 0.068), (-0.034, 1.621, 0.081), (-0.068, 1.590, 0.076),
         (-0.089, 1.548, 0.060), (-0.092, 1.500, 0.050), (-0.106, 1.460, 0.052)], 0.024, 1.02)
    add([(0.036, 1.652, 0.046), (0.010, 1.630, 0.073), (-0.028, 1.608, 0.083), (-0.063, 1.586, 0.077),
         (-0.085, 1.552, 0.064), (-0.089, 1.512, 0.058)], 0.015, 1.10)
    # her left side: swept back from the parting, over the top of the ear and tucked behind it
    add([(0.036, 1.660, 0.040), (0.042, 1.638, 0.073), (0.063, 1.615, 0.075), (0.083, 1.592, 0.058),
         (0.096, 1.573, 0.026), (0.100, 1.558, -0.010), (0.096, 1.530, -0.038), (0.091, 1.488, -0.048),
         (0.096, 1.458, -0.049), (0.106, 1.446, -0.046), (0.120, 1.448, -0.040)], 0.017, 1.07)
    add([(0.038, 1.664, 0.040), (0.030, 1.646, 0.069), (0.047, 1.627, 0.078), (0.070, 1.608, 0.071),
         (0.088, 1.590, 0.050), (0.098, 1.574, 0.020)], 0.014, 0.93)
    add([(0.040, 1.662, 0.036), (0.068, 1.648, 0.054), (0.089, 1.612, 0.046), (0.101, 1.588, 0.012),
         (0.103, 1.566, -0.024), (0.099, 1.524, -0.050), (0.095, 1.478, -0.058), (0.100, 1.450, -0.058),
         (0.111, 1.430, -0.052), (0.126, 1.430, -0.042)], 0.022, 1.0)
    add([(0.040, 1.662, 0.004), (0.072, 1.655, 0.014), (0.098, 1.620, 0.004), (0.107, 1.586, -0.028),
         (0.104, 1.535, -0.056), (0.098, 1.482, -0.062), (0.102, 1.451, -0.065), (0.111, 1.441, -0.064), (0.125, 1.444, -0.058)],
        0.025, 0.96)

    add([(0.032, 1.660, 0.046), (0.014, 1.636, 0.076), (0.022, 1.622, 0.083), (0.046, 1.610, 0.082),
         (0.068, 1.598, 0.073), (0.085, 1.584, 0.053)], 0.015, 0.99)
    add([(0.038, 1.665, 0.028), (0.050, 1.648, 0.064), (0.072, 1.628, 0.064), (0.090, 1.606, 0.048),
         (0.099, 1.586, 0.022)], 0.016, 1.04)
    add([(0.028, 1.668, -0.016), (0.062, 1.656, -0.022), (0.090, 1.625, -0.032), (0.103, 1.580, -0.052),
         (0.101, 1.525, -0.070), (0.096, 1.478, -0.072), (0.102, 1.447, -0.074), (0.114, 1.426, -0.078),
         (0.127, 1.425, -0.078)], 0.020, 1.05)

    # anime bangs: pointed clumps falling from the parting over the forehead
    def brow(x, y, off):
        z = -0.012 + 0.096 * np.sqrt(max(1 - (x / 0.085) ** 2 - ((y - 1.563) / 0.098) ** 2, 0.04))
        return (x, y, z + off)

    for path, width, tint in (
            (((0.030, 1.660), (0.004, 1.638), (-0.022, 1.608), (-0.034, 1.578), (-0.036, 1.553)), 0.0150, 1.02),
            (((0.033, 1.660), (0.018, 1.636), (0.004, 1.606), (-0.005, 1.576), (-0.011, 1.549)), 0.0125, 0.96),
            (((0.037, 1.660), (0.034, 1.634), (0.027, 1.606), (0.021, 1.584), (0.014, 1.562)), 0.0105, 1.04),
            (((0.042, 1.660), (0.054, 1.634), (0.062, 1.604), (0.063, 1.574), (0.058, 1.548)), 0.0120, 0.98),
            (((0.026, 1.661), (-0.020, 1.640), (-0.050, 1.608), (-0.064, 1.572), (-0.067, 1.530)), 0.0160, 0.97)):
        add([brow(x, y, 0.010 - 0.0008 * i) for i, (x, y) in enumerate(path)], width, tint)

    # two fine strands lying on top, ends flicking free
    for th, tip, tint in ((-112, 1.455, 1.14), (140, 1.452, 1.12)):
        side = 1 if th > 0 else -1
        add([ring(th * 0.8, 1.648, -0.004), ring(th, 1.600, 0.004), ring(th + 6 * side, 1.535, 0.005),
             ring(th - 3 * side, 1.482, 0.004), ring(th + 8 * side, tip, 0.014)], 0.0075, tint)
    return L


def lock_mesh(ctrl, width, rows=96, cols=17):
    """One lock: a flat, grooved ribbon that swells from the root and ends in a soft, rounded flick."""
    Q = spline(ctrl, 300).astype(np.float64)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    t = 1 - (1 - np.linspace(0, 1, rows)) ** 1.6  # more rows round the tip
    P = np.stack([np.interp(t * arc[-1], arc, Q[:, k]) for k in range(3)], 1)
    w = width * (0.30 + 0.70 * np.sin(np.pi / 2 * np.clip(t / 0.30, 0, 1))) \
        * (1 - 0.72 * np.clip((t - 0.50) / 0.50, 0, 1) ** 1.7)
    end = max(1.9 * width, 0.019)  # length of the pointed end
    u = np.clip((1 - t) * arc[-1] / end, 0, 1)
    w = w * u ** 0.75 + 0.0003
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    O = np.stack([P[:, 0], np.maximum(P[:, 1] - 1.555, 0) * 1.3, P[:, 2] - HC[2]], 1)
    O -= T * (O * T).sum(1)[:, None]
    O /= np.linalg.norm(O, axis=1)[:, None]
    B = np.cross(T, O)
    a = np.linspace(-1, 1, cols)
    A = np.concatenate([a, a[-2:0:-1]])  # outer face, then back round the inner one
    outer = np.arange(len(A)) < cols
    edge = np.clip(1 - A ** 2, 0, 1) ** 0.6
    groove = np.exp(-((A - 0.40) / 0.11) ** 2) + np.exp(-((A + 0.34) / 0.11) ** 2)
    groove = groove * np.clip((0.82 - t) / 0.22, 0, 1)[:, None]
    thick = ((0.30 * w + 0.0006) * (1 - 0.45 * step(0.70, 1.0, t)))[:, None]  # thin flicks
    lift = np.where(outer[None], thick * edge[None] * (1 - 0.08 * groove), -0.38 * thick * edge[None])
    lift = lift - (A * w[:, None]) ** 2 / 0.19  # curl the edges in, to hug the head
    V_ = P[:, None] + B[:, None] * (A * w[:, None])[..., None] + O[:, None] * lift[..., None]
    m = len(A)
    verts = np.vstack([V_.reshape(-1, 3), P[0], P[-1]]).astype(np.float32)
    faces = []
    for i in range(rows - 1):
        for j in range(m):
            q, r = i * m + j, i * m + (j + 1) % m
            faces += [(q, r, r + m), (q, r + m, q + m)]
    for j in range(m):
        faces.append((rows * m, (j + 1) % m, j))
        faces.append((rows * m + 1, (rows - 1) * m + j, (rows - 1) * m + (j + 1) % m))
    faces = np.array(faces, np.int64)
    a3 = verts[faces]
    if np.einsum("ij,ij->i", a3[:, 0] - HC, np.cross(a3[:, 1] - HC, a3[:, 2] - HC)).sum() < 0:
        faces = faces[:, ::-1].copy()
    attr = np.zeros((len(verts), 4), np.float32)  # along, across, outer face, groove
    attr[:-2, 0] = np.repeat(t, m)
    attr[:-2, 1] = np.tile(A, rows)
    attr[:-2, 2] = np.tile(outer, rows)
    attr[:-2, 3] = groove.reshape(-1)
    attr[-1, 0] = 1
    return verts, faces, attr, (P, O, thick[:, 0])


def hair_sdf(p):
    """The cap under the locks, so no scalp ever shows through."""
    base = ellipsoid(p, V(0, 1.575, -0.012), V(0.087, 0.097, 0.099))
    base = smin(base, ellipsoid(p, V(0, 1.522, -0.058), V(0.074, 0.064, 0.048)), 0.030)
    face = ellipsoid(p, V(0, 1.490, 0.090), V(0.081, 0.122, 0.084))
    d = smax(base, -face, 0.012)
    # the hairline: nothing hangs below it, so the cap never shows beside the jaw or over the ear
    line = np.interp(p[:, 2], [-0.070, -0.045, -0.025, 0.0, 0.040, 0.080], [1.455, 1.500, 1.548, 1.566, 1.580, 1.600])
    return smax(d, line - p[:, 1], 0.008).astype(np.float32)


# ------------------------------------------------------------------ build
def build():
    parts = []  # name, verts, faces, colour function

    def add(name, m, col, ao=1.0):
        parts.append((name, m[0], m[1], col, ao))

    print("sculpting", flush=True)

    # --- head
    hm = mesh(head_sdf, (-0.14, 1.29, -0.12), (0.14, 1.67, 0.115), 0.0011, 150000, "head", 0.0002, 80)
    hm = (taubin(*hm, 18), hm[1])
    freckles = []
    for _ in range(F["freckles"]):
        x = RNG.normal(0, 0.030)
        y = 1.503 + RNG.normal(0, 0.006)
        if abs(x) < 0.050:
            freckles.append(V(x, y, surface_z(head_sdf, x, y)))

    def col_head(v, n):
        c = paint(v, n, "d88f7e", "fbd0b4", "ffdab8")
        front = v[:, 2] > 0.035
        for s in (-1, 1):
            cheek = blob(v, V(s * 0.049, 1.497, 0.068), V(0.015, 0.008, 0.022))
            c = mix(c, rgb("ff8a8a")[None], 0.75 * F["blush"] * cheek)
            for dx in (-0.0075, 0.0, 0.0075):  # little slanted blush strokes
                u = v[:, 0] - (s * 0.049 + dx)
                w = v[:, 1] - 1.497
                across = u - 0.55 * w
                c = mix(c, rgb("e8686c")[None], 0.55 * np.exp(-(across / 0.0008) ** 2 - (w / 0.0042) ** 4) * front)
            c = mix(c, rgb("f2a392")[None], 0.55 * blob(v, V(s * 0.090, 1.522, -0.008), V(0.010, 0.019, 0.014)))
            ring_r = np.sqrt(((v[:, 2] + 0.012) / 0.0085) ** 2 + ((v[:, 1] - 1.523) / 0.0165) ** 2)
            inner = np.exp(-((ring_r - 1) / 0.13) ** 2) * step(-0.020, -0.012, v[:, 2]) * (s * v[:, 0] > 0.078)
            c = mix(c, rgb("c46a5e")[None], 0.85 * inner)
        c = mix(c, rgb("d9807a")[None], 0.85 * blob(v, V(0.0016, F["tip_y"] - 0.0042, 0.088), V(0.0030, 0.0012, 0.020)))
        c = mix(c, rgb("ffe6d6")[None], 0.8 * blob(v, V(-0.0014, F["tip_y"] + 0.0025, 0.090), V(0.0018, 0.0022, 0.020)))
        # the one hard shadow every anime neck has
        neck = step(1.424, 1.428, v[:, 1] - 0.42 * np.abs(v[:, 0])) * step(1.462, 1.452, v[:, 1]) * step(0.044, 0.030, v[:, 2])
        return mix(c, rgb("e59e92")[None], 0.85 * neck)

    add("head", hm, col_head, 0.34)

    # --- eyelids: swept rims in the same paint as the face, so their edges stay clean
    for s in (-1, 1):
        us = np.linspace(-EYE_W * 1.01, EYE_W * 1.01, 15)
        k = np.clip(1 - (us / EYE_W) ** 2, 0, 1)
        for top in (True, False):  # both rims taper to meet in the corners
            v_ = EYE_TOP * k + 0.0009 * np.sqrt(k) if top else -EYE_BOT * k - 0.0006 * np.sqrt(k)
            r = 0.0006 + 0.0010 * np.sqrt(k) if top else 0.0006 + 0.0004 * np.sqrt(k)
            pts = [lid_point(s, u, h, -0.0010 if top else -0.0011) for u, h in zip(us, v_)]
            add("lid", sweep(pts, r, r * 0.7, 90, 16), col_head, 0.34)

    # --- arms and hands
    for s, label in ((1, "left"), (-1, "right")):
        f, nails, knuckles, curl = arm_sdf(s)
        lo = (min(s * 0.20, s * 0.41), 0.73, -0.07)
        hi = (max(s * 0.20, s * 0.41), 1.13, 0.08)
        av, af = mesh(f, lo, hi, 0.0014, 50000, label + " arm")
        av = taubin(av, af, 14)
        skin_n, place = len(av), []
        for nail in nails:
            nv, nf, uw = nail_patch(f, *nail)
            af = np.concatenate([af, nf + len(av)])
            av = np.concatenate([av, nv])
            place.append(uw)

        def col_arm(v, n, knuckles=knuckles, curl=curl, nails=nails, skin_n=skin_n, place=np.concatenate(place)):
            c = paint(v, n, "d18876", "fbd0b4", "ffd6b2")
            for tip, *_ in nails:
                c = mix(c, rgb("e58f80")[None], 0.20 * blob(v, tip, 0.010))
            for k in knuckles:
                c = mix(c, rgb("e08a7c")[None], 0.20 * blob(v, k - curl * 0.009, 0.008))
            u, w = place[:, 0], place[:, 1]
            plate = mix(c[skin_n:], rgb("e8928c")[None], np.full(len(u), 0.50))
            plate = mix(plate, rgb("fbdfd3")[None], 0.55 * step(0.60, 0.85, u))  # free edge
            plate = mix(plate, rgb("ffe6dc")[None], 0.40 * np.exp(-(((w + 0.30) / 0.22) ** 2 + (u / 0.60) ** 2)))
            c[skin_n:] = plate
            return c

        add(label + " arm", (av, af), col_arm, 0.55)

    # --- hair: a dark cap, then every lock on top of it
    cap = mesh(hair_sdf, (-0.13, 1.40, -0.15), (0.13, 1.70, 0.09), 0.0022, 30000, "hair cap")
    def soft_normal(v, n):
        """Half surface, half whole-head, lit from above and never from behind: no muddy bands."""
        h = (v - V(0, 1.545, -0.02)) * V(1, 0.6, 1)
        m = 0.45 * n + 0.55 * h / length(h)[:, None]
        m[:, 1] = np.maximum(m[:, 1], 0) * 0.75 + 0.14
        m[:, 2] = np.where(m[:, 2] < 0, -0.40 * m[:, 2], m[:, 2])
        return (m / length(m)[:, None]).astype(np.float32)

    def col_cap(v, n):
        return paint(v, n, "5c261f", "8f3a28", "c4743f")

    add("hair", cap, col_cap, 0.3)

    verts, faces, attrs, tints, frames, base = [], [], [], [], [], 0
    for i, (ctrl, width, tint) in enumerate(hair_locks()):
        v_, f_, at_, fr = lock_mesh(ctrl, width)
        verts.append(v_)
        faces.append(f_ + base)
        attrs.append(at_)
        tints.append(np.tile(V(tint, i * 7.31), (len(v_), 1)))
        frames.append((ctrl, fr))
        base += len(v_)
    attrs, tints = np.vstack(attrs), np.vstack(tints)

    def col_hair(v, n):
        t, a, outer, groove = attrs.T
        tint = tints[:, 0]
        c = paint(v, n, "5c261f", "b04a2a", "dc8c4e")
        c *= (1 + (tint - 1) * 0.6)[:, None]
        c = mix(c, rgb("74282a")[None], 0.75 * step(0.30, 0.04, t))  # darker under the parting
        c = mix(c, rgb("8c3026")[None], 0.55 * groove * outer)  # inked strand lines
        c = mix(c, rgb("d8683a")[None], 0.45 * step(0.62, 1.0, t))
        # the "angel ring": a jagged band of shine round the crown
        ang = np.arctan2(v[:, 0], v[:, 2] + 0.012)
        # each clump carries its own point of light, dipping down its middle
        above = v[:, 1] - 1.625
        dip = 0.0022 + 0.0100 * np.clip(1 - np.abs(a) / 0.85, 0, 1) ** 1.8
        gaps = np.abs((ang * 5 / np.pi + 0.55) % 2 - 1)
        ring_ = step(0.0040, 0.0020, above) * step(-dip - 0.0012, -dip + 0.0012, above) * step(0.08, 0.30, gaps) * outer
        c = mix(c, rgb("ffb676")[None], 0.92 * ring_)
        return c * np.where(outer[:, None] > 0.5, 1.0, V(0.62, 0.50, 0.60))

    add("hair", (np.vstack(verts), np.vstack(faces)), col_hair, 0.2)

    # --- coral star clip
    P_, O_, th_ = next(fr for ctrl, fr in frames if ctrl[0] == (0.040, 1.662, 0.036))
    i_ = int(np.argmin(np.abs(P_[:, 1] - 1.622)))
    at = (P_[i_] + O_[i_] * (th_[i_] + 0.0035)).astype(np.float32)
    fwd = V(0.42, 0.34, 0.84)
    fwd /= length(fwd)
    ax_ = np.cross(V(0, 1, 0), fwd)
    ax_ /= length(ax_)
    ay_ = np.cross(fwd, ax_)

    def star_sdf(p):
        q = p - at
        u, w, h = q @ ax_, q @ ay_, q @ fwd
        th = np.arctan2(w, u) - np.pi / 2
        a5 = np.abs(((th + np.pi / 5) % (2 * np.pi / 5)) - np.pi / 5) / (np.pi / 5)
        rad = 0.0124 * (1 - 0.50 * a5)
        return np.maximum((np.sqrt(u * u + w * w) - rad) * 0.7, np.abs(h) - 0.0028) - 0.0018

    cm = mesh(star_sdf, at - 0.026, at + 0.026, 0.0008, 3000, "clip", occlude=False)
    add("clip", cm, lambda v, n: paint(v, n, "b8354f", "ff6f7d", "ffc0b4", (0.005,) * 3, 0.10, 0.02, 19), 0.0)

    # --- brows: smooth tapered strips lying ON the skin, the smirk side arched higher
    for s, lift in ((1, 0.0042), (-1, 0.0)):
        t = np.linspace(0, 1, 14)
        x = s * (0.0165 + 0.042 * t)
        y = (F["brow_y"] + F["brow_arch"] * np.sin(np.pi * np.minimum(t * 0.78, 1))
             - F["brow_drop"] * t ** 3 + lift * 0.75 * np.sin(np.pi * t * 0.9))
        half = F["brow_r"] * (1 - 0.84 * t ** 1.25)
        z = face_z(x, y) + 0.0005
        add("brow", sweep(np.stack([x, y, z], 1), half, 0.0007 + 0.0011 * (1 - t), 90, 18, 0.11),
            lambda v, n: paint(v, n, "4f2218", "6e2c1e", "a25a36"), 0.0)

    # --- anime lashes: one heavy upper line with spikes, a short lower stroke, a fine crease
    def ink(colour):
        return lambda v, n: np.tile(rgb(colour), (len(v), 1))

    for s in (-1, 1):
        def lid(u, extra, lift=0.0018, top=True):
            k = max(1 - (u / EYE_W) ** 2, 0)
            return lid_point(s, u, (EYE_TOP * k if top else -EYE_BOT * k) + extra, lift)

        pts = [lid(u * EYE_W, -0.0001) for u in (-0.94, -0.70, -0.40, -0.05, 0.30, 0.62, 0.86)]
        pts += [lid(EYE_W * 1.04, 0.0018), lid(EYE_W + 0.0050 * F["flick"], 0.0016 + 0.0042 * F["flick"], 0.0008)]
        wide = np.array([0.0006, 0.0013, 0.0020, 0.0027, 0.0032, 0.0034, 0.0031, 0.0022, 0.0002]) * (0.6 + 0.4 * F["lash"])
        add("lash", sweep(pts, wide, wide * 0.40, 110, 16), ink("2e1014"), 0.0)
        for u0, out, up in ((0.62, 0.0036, 0.0060), (0.82, 0.0054, 0.0036)):  # two spikes
            spike = [lid(u0 * EYE_W, 0.0008), lid(u0 * EYE_W + out * 0.6, up * 0.62, 0.0016),
                     lid(u0 * EYE_W + out, up, 0.0012)]
            add("lash", sweep(spike, [0.0017, 0.0010, 0.0001], [0.0008, 0.0005, 0.0001], 40, 10), ink("2e1014"), 0.0)
        low = [lid(u * EYE_W, -0.0003, 0.0013, False) for u in (0.18, 0.45, 0.70, 0.90)]
        add("lash", sweep(low, [0.0002, 0.0007, 0.0009, 0.0002], [0.0002, 0.0004, 0.0005, 0.0002], 50, 10), ink("7a3430"), 0.0)
        crease = [lid(u * EYE_W, 0.0062, 0.0006) for u in (-0.50, -0.15, 0.20, 0.55, 0.78)]
        add("lash", sweep(crease, [0.0001, 0.0005, 0.0006, 0.0005, 0.0001], [0.0003] * 5, 60, 10), ink("b0675c"), 0.0)

    # --- a soft closed smile
    def lip_curve(kind):
        pts, rad = [], []
        for x in np.linspace(-MOUTH_W, MOUTH_W, 23):
            k = max(1 - (x / (MOUTH_W * 1.02)) ** 2, 0)
            if kind == "up":
                r = 0.0006 + 0.0027 * F["lip_up"] * k ** 0.9
                y = mouth_line(x) + r * 0.66 + 0.0008 * np.exp(-((abs(x) - 0.0055) / 0.004) ** 2) - 0.0006 * np.exp(-(x / 0.003) ** 2)
            else:
                r = 0.0006 + 0.0037 * F["lip_low"] * k
                y = mouth_line(x) - r * 0.70
            pts.append(V(x, y, surface_z(head_base, x, y) - r * 0.42))
            rad.append(r)
        return pts, rad

    up, lowr = lip_curve("up"), lip_curve("low")

    def lips_sdf(p):
        return smin(chain(p, *up, 0.0012), chain(p, *lowr, 0.0012), 0.0006)

    lm = mesh(lips_sdf, (-0.030, 1.458, 0.040), (0.030, 1.496, 0.110), 0.0006, 7000, "lips", occlude=False)

    def col_lips(v, n):
        c = paint(v, n, "bd6b6e", "f4ab9e", "f7ada3")
        line = mouth_line(v[:, 0])
        c[v[:, 1] > line] *= V(0.94, 0.88, 0.89)
        c = mix(c, rgb("8a3842")[None], np.exp(-((v[:, 1] - line) / 0.0008) ** 2))
        return mix(c, rgb("ffd6c9")[None], 0.45 * blob(v, V(0.004, 1.4712, 0.088), V(0.006, 0.0018, 0.02)))

    add("lips", lm, col_lips, 0.2)

    # --- clothes
    jf = jacket_sdf_factory()
    jm = mesh(jf, (-0.33, 0.99, -0.14), (0.33, 1.43, 0.135), 0.0018, 70000, "jacket", 0.00025, 28)
    jm = (taubin(*jm, 14), jm[1])

    def col_jacket(v, n):
        c = cloth_paint(v, n, "2c3d6b", "4a76a6", "83b0cc", rough=0.085, value=0.035, seed=11)
        t = torso_sdf(v)
        pale = rgb("9cc3d6")[None]
        on_collar = step(0.0016, 0.0004, collar_sdf(v, t))
        on_trim = step(0.0020, 0.0005, trim_sdf(v, t))
        c = mix(c, pale, 0.18 * on_collar + 0.10 * on_trim)
        # a light dragged along the collar's edge so it reads as one clean shape
        # flat lapels: the ink line draws them
        c = mix(c, pale, 0.42 * step(0.0022, 0.0006, cuff_sdf(v)))
        cloth = step(0.030, 0.022, t)
        seam = seam_dist(v)
        c = mix(c, rgb("2b3c68")[None], 0.55 * np.exp(-(seam / 0.0032) ** 2) * cloth)
        under = (np.abs(v[:, 0]) < 0.150) * (v[:, 2] < -0.01) * np.exp(-((v[:, 1] - 1.2850) / 0.0032) ** 2)
        c = mix(c, pale, 0.30 * under * cloth)
        px = np.abs(np.abs(v[:, 0]) - 0.097)
        flap = np.exp(-((v[:, 1] - 1.2380) / 0.0036) ** 2) * step(0.028, 0.022, px) * (v[:, 2] > 0.02)
        c = mix(c, rgb("273660")[None], 0.55 * flap)
        hem = np.exp(-((v[:, 1] - 1.1435) / 0.0030) ** 2) * cloth
        return mix(c, rgb("2b3c68")[None], 0.45 * hem)

    add("jacket", jm, col_jacket, 0.72)

    # buttons
    for y in (1.163, 1.210, 1.257):
        x = float(jacket_opening(np.array([y]))[0]) + 0.0085
        bm, col_button = button_part(jf, x, y, 0.0082)
        add("button", bm, col_button, 0.2)

    tm = mesh(top_sdf, (-0.17, 1.05, -0.11), (0.17, 1.40, 0.125), 0.0018, 30000, "top", 0.0003, 30)
    tm = (taubin(*tm, 4), tm[1])

    def col_top(v, n):
        c = cloth_paint(v, n * V(1, 0.45, 1), "b2662a", "e7a02f", "ffcf5e", (0.016, 0.060, 0.018), 0.08, 0.035, 14)
        c = mix(c, rgb("f6b93f")[None], 0.30 * step(1.14, 1.33, v[:, 1]))  # one long soft gradient
        trim = step(0.0095, 0.0070, top_scoop(v)) * step(-0.012, 0.0, v[:, 2])
        return mix(c, rgb("b25e1c")[None], 0.75 * trim)

    add("top", tm, col_top, 0.8)

    tr = mesh(trousers_sdf, (-0.20, 0.10, -0.15), (0.20, 1.11, 0.12), 0.0028, 40000, "trousers", 0.0007, 30)

    tr = (taubin(*tr, 8), tr[1])

    def col_trousers(v, n):
        c = cloth_paint(v, n, "3b4137", "6f7843", "a0a45f", (0.022, 0.080, 0.026), 0.065, 0.030, 15)
        y, x = v[:, 1], np.abs(v[:, 0])
        cx = np.interp(y, [0.10, 0.50, 0.72, 0.92], [0.104, 0.090, 0.080, 0.070])
        front = step(0.0, 0.035, v[:, 2])
        crease = np.exp(-((x - cx) / 0.0075) ** 2) * front * step(0.90, 0.74, y) * step(0.17, 0.26, y)
        c = mix(c, rgb("a8a964")[None], 0.22 * crease)
        band = step(1.062, 1.067, y)
        c = c * (1 - 0.10 * band)[:, None]
        c = mix(c, rgb("30372f")[None], 0.55 * np.exp(-((y - 1.0625) / 0.0030) ** 2))
        c = mix(c, rgb("979b57")[None], 0.50 * step(0.168, 0.158, y))  # turned-up cuffs
        return c

    add("trousers", tr, col_trousers, 0.0)  # baked shading only muddies flat colour

    bm, col_button = button_part(trousers_sdf, 0.0, 1.080, 0.0092)
    add("waist button", bm, col_button, 0.2)

    for s, label in ((1, "left"), (-1, "right")):
        xs = sorted((s * 0.025, s * 0.23))
        shoe = shoe_sdf(s)
        sm = mesh(shoe, (xs[0], -0.004, -0.14), (xs[1], 0.20, 0.22), 0.0015, 32000, label + " shoe", 0.0002, 40)
        sm = (taubin(*sm, 3), sm[1])

        def col_shoe(v, n, s=s, shoe=shoe):
            q = foot_local(v, s)
            y = q[:, 1]
            coral = cloth_paint(v, n, "8e2f49", "dc5560", "f58a80", seed=18)
            c = cloth_paint(v, n, "8b86a0", "d2cabd", "e6e0d2", (0.014, 0.030, 0.030), 0.10, 0.030, 16)
            toe = step(-0.002, 0.002, q[:, 2] - shoe.toe_line(q))
            c = mix(c, rgb("bfae98")[None], 0.45 * toe)
            c = mix(c, rgb("8b8296")[None], 0.55 * np.exp(-((q[:, 2] - shoe.toe_line(q)) / 0.0030) ** 2))
            sole = step(0.0345, 0.0315, y)
            c = mix(c, cloth_paint(v, n, "8c7272", "cfb590", "e6d2ae", seed=17), sole)
            c = mix(c, rgb("8a5c48")[None], step(0.0115, 0.0085, y))  # gum outsole
            c = mix(c, coral, step(0.0034, 0.0020, np.abs(y - 0.0325)))  # foxing stripe
            accent = np.minimum(shoe.laces(q), shoe.tab(q))
            c = mix(c, coral, step(0.0016, 0.0004, accent))
            c = mix(c, coral * 0.92, step(0.0018, 0.0004, shoe.collar(q)))
            sock = step(0.111, 0.114, y)
            c = mix(c, cloth_paint(v, n, "a5562a", "e6a231", "ffd363", seed=14), sock)
            # own occlusion: the shared violet tint turns pale leather pink
            return mix(c, c * V(0.66, 0.60, 0.72), 1 - occlusion(v, n))

        add(label + " shoe", sm, col_shoe, 0.0)

    # --- necklace and earrings
    skin = lambda q: np.minimum(head_sdf(q), top_sdf(q))

    def onto_skin(q, off=0.0014, out_only=False):
        for _ in range(4):
            e = 0.001
            g = np.stack([skin(q + V(*o)) - skin(q - V(*o)) for o in np.eye(3) * e], 1) / (2 * e)
            gap = skin(q) - off
            step_ = (np.minimum(gap, 0) if out_only else gap)[:, None] * g / np.maximum((g * g).sum(1), 0.25)[:, None]
            q = (q - np.clip(step_, -0.006, 0.006)).astype(np.float32)
        return q

    # a whole loop: a soft V down the chest, then round the sides and back of the neck
    front = [(x, 1.320 + 0.062 * abs(x / 0.031) ** 1.45) for x in np.linspace(-1, 1, 15) * 0.031]
    front = [V(x, y, surface_z(skin, x, y)) for x, y in front]
    back = [V(np.sin(a) * 0.040, y, -0.016 + np.cos(a) * 0.040)
            for a, y in ((np.radians(95), 1.389), (np.radians(138), 1.394), (np.radians(180), 1.396))]
    loop = [q * V(-1, 1, 1) for q in back[::-1]] + front + back
    path = onto_skin(spline(loop, 420))
    for _ in range(40):  # pull it taut: smooth, then push out of whatever it sank into
        soft = path.copy()
        for k in range(1, 7):
            soft[6:-6] += path[6 - k:len(path) - 6 - k] + path[6 + k:len(path) - 6 + k]
        soft[6:-6] /= 13
        path = onto_skin(soft, out_only=True)
    links = cKDTree(spline(path[::3], 1500))
    low = path[np.argmin(path[:, 1])]
    pend = V(0, low[1] - 0.0115, surface_z(skin, 0.0, float(low[1]) - 0.0115) + 0.0030)

    def neck_sdf(p):
        d = links.query(p, distance_upper_bound=0.02)[0]
        d = np.minimum(d, 0.02).astype(np.float32) - 0.0017
        drop = ellipsoid(p, pend, V(0.0085, 0.0095, 0.0042))
        return np.minimum(d, smin(drop, sphere(p, pend + V(0, 0.0105, -0.0008), 0.0028), 0.003))

    nm = mesh(neck_sdf, (-0.06, 1.29, -0.07), (0.06, 1.41, 0.13), 0.0007, 14000, "necklace", occlude=False)
    nm = (taubin(*nm, 10), nm[1])
    add("necklace", nm, lambda v, n: paint(v, n, "7a4a1e", "e2ad4a", "fff0b0", (0.006,) * 3, 0.14, 0.02, 17), 0.2)

    for s in (-1, 1):
        c0 = V(s * 0.093, 1.4893, -0.006)
        em = mesh(lambda p: torus(p, c0, V(1, 0, 0.62 * s), 0.0105, 0.0024), c0 - 0.018, c0 + 0.018,
                  0.0008, 900, "earring", occlude=False)
        add("earring", em, lambda v, n: paint(v, n, "7a4a1e", "e2ad4a", "fff0b0", (0.003,) * 3, 0.25, 0.03, 17), 0.0)

    # --- eyes: a patch that follows the face, with a very shallow dome over the iris
    def eye_patch(s):
        nu, nv = 170, 110
        us = np.linspace(-EYE_W - 0.002, EYE_W + 0.002, nu)
        k = np.clip(1 - (us / EYE_W) ** 2, 0, 1)
        t = np.linspace(0, 1, nv)[:, None]
        rel = (-EYE_BOT * k - 0.002) * (1 - t) + (EYE_TOP * k + 0.002) * t  # height in the eye
        x = EYE[s][0] + s * us * np.ones_like(t)
        y = EYE[s][1] + rel + F["tilt"] * us
        ri = np.sin(0.575 * F["iris"]) * EYE_R
        cx, cy = EYE[s][0] - s * 0.0011, EYE[s][1] + 0.0005
        dome = 0.0012 * np.clip(1 - ((x - cx) ** 2 + (y - cy) ** 2) / (1.4 * ri) ** 2, 0, 1)
        z = face_z(x, y) - 0.0026 + dome
        v = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
        a = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
        fc = np.concatenate([np.stack([a, a + 1, a + nu + 1], 1), np.stack([a, a + nu + 1, a + nu], 1)])
        if s < 0:
            fc = fc[:, ::-1].copy()

        def col(v_, n):
            u = (v_[:, 0] - EYE[s][0]) * s
            h = v_[:, 1] - EYE[s][1] - F["tilt"] * u
            rx = EYE_W * 0.43
            ry = min((EYE_TOP + EYE_BOT) * 0.53, rx * 1.32)
            dx, dy = v_[:, 0] - (EYE[s][0] - s * 0.0008), v_[:, 1] - (EYE[s][1] + 0.0002)
            q = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
            k = np.clip(1 - (u / EYE_W) ** 2, 0, 1)
            c = np.tile(rgb("fffaf8"), (len(v_), 1))
            iris = mix(rgb("ffc24e")[None], rgb("c8671a")[None], step(-0.55, -0.10, dy / ry))
            iris = mix(np.broadcast_to(iris, c.shape).copy(), rgb("47180a")[None], step(-0.05, 0.55, dy / ry))
            glow = step(0.42, 0.56, q) * step(0.86, 0.72, q) * step(-0.28, -0.55, dy / ry)
            iris = mix(iris, rgb("ffe9a0")[None], 0.85 * glow)
            pupil = np.sqrt((dx / (rx * 0.44)) ** 2 + ((dy - 0.06 * ry) / (ry * 0.46)) ** 2)
            iris = mix(iris, rgb("230a06")[None], step(1.08, 0.94, pupil))
            iris = mix(iris, rgb("2b0d08")[None], step(0.80, 0.88, q))
            c = mix(c, iris, step(1.02, 0.97, q))
            top = EYE_TOP * k
            shade = step(top - 0.0078, top - 0.0060, h)  # hard shadow cast by the upper lash
            c = c * (1 - shade[:, None] * (1 - V(0.74, 0.68, 0.82)))
            for ox, oy, ax, ay in ((-0.40, 0.36, 0.30, 0.25), (0.40, -0.46, 0.15, 0.12), (-0.56, -0.02, 0.08, 0.07)):
                d_ = np.sqrt(((dx - ox * rx) / (ax * rx)) ** 2 + ((dy - oy * ry) / (ay * ry)) ** 2)
                c = mix(c, rgb("ffffff")[None], step(1.08, 0.92, d_))
            return c

        add("eye", (v, fc), col, 0.0)

    for s in (-1, 1):
        eye_patch(s)

    print("painting", flush=True)
    out = []
    for name, v, f, col, ao in parts:
        n = normals(v, f)
        c = col(v, n)
        if ao:
            c = shade_ao(c, v, n, ao)
        if name in ("head", "lid", "hair", "brow", "lash", "lips", "teeth", "clip", "eye", "glint", "earring"):
            pivot = V(0, 1.425, -0.014)
            w = step(1.385, 1.458, v[:, 1])[:, None] if name == "head" else 1.0
            v = (v + (v - pivot) * (HEAD_SCALE - 1) * w).astype(np.float32)
            v[:, 1:2] -= HEAD_DROP * w
        if name.endswith("arm"):
            _, E, W = ARM[1 if name.startswith("left") else -1]
            d_ = (W - E) / length(W - E)
            w = step(-0.025, 0.02, (v - W) @ d_)[:, None]
            v = (v + (v - W) * (HAND_SCALE - 1) * w).astype(np.float32)
            v[:, 1] -= 0.09
        else:  # shorten the legs; everything above the hips just moves down
            y = v[:, 1]
            v[:, 1] = np.where(y < 0.17, y, np.where(y < 0.90, 0.17 + (y - 0.17) * 0.877, y - 0.09))
        n = normals(v, f)
        if name in ("jacket", "top", "trousers", "head") or name.endswith(("arm", "shoe")):
            n = smooth_normals(n, f, 70 if name == "trousers" else 10)
        if name in ("head", "lid", "lips", "hair"):
            y = v[:, 1] + 0.09  # height before the legs were shortened
            h = (v - V(0, 1.47 - 0.09, -0.07)) * V(1, 0.35, 1)
            h /= np.maximum(length(h)[:, None], 1e-9)
            w = (0.45 if name == "hair" else 0.78 * step(1.318, 1.345, y))
            w = np.broadcast_to(w, (len(v),))[:, None]
            n = n * (1 - w) + h * w
            n /= np.maximum(length(n)[:, None], 1e-9)
        out.append((name, v, n.astype(np.float32), np.clip(c, 0, 1), f))
    return out


# ------------------------------------------------------------------ GLB
def write_glb(parts, path):
    blob_, views, accs, meshes, nodes = bytearray(), [], [], [], []

    def put(data, target):
        while len(blob_) % 4:
            blob_.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob_), "byteLength": len(data), "target": target})
        blob_.extend(data)
        return len(views) - 1

    def acc(arr, ctype, atype, target=34962, **extra):
        accs.append({"bufferView": put(arr.tobytes(), target), "componentType": ctype,
                     "count": len(arr), "type": atype, **extra})
        return len(accs) - 1

    for name, v, n, c, f in parts:
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        col = np.concatenate([lin, np.ones((len(v), 1))], 1)
        col = np.round(col * 65535).astype("<u2")
        small = len(v) < 65535  # two-byte indices where they fit
        prim = {"attributes": {
            "POSITION": acc(v.astype("<f4"), 5126, "VEC3", min=v.min(0).tolist(), max=v.max(0).tolist()),
            "NORMAL": acc(n.astype("<f4"), 5126, "VEC3"),
            "COLOR_0": acc(col, 5123, "VEC4", normalized=True)},
            "indices": acc(f.reshape(-1).astype("<u2" if small else "<u4"), 5123 if small else 5125, "SCALAR", 34963),
                "material": 0}
        meshes.append({"name": name, "primitives": [prim]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})

    gltf = {"asset": {"version": "2.0", "generator": "sculpt.py"}, "scene": 0,
            "scenes": [{"name": "character", "nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": [{"name": "painted", "doubleSided": False,
                           "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.92}}],
            "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(blob_)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob_.extend(b"\0" * (-len(blob_) % 4))
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob_)))
        fh.write(struct.pack("<I4s", len(js), b"JSON") + js)
        fh.write(struct.pack("<I4s", len(blob_), b"BIN\0") + bytes(blob_))


if __name__ == "__main__":
    parts = build()
    write_glb(parts, OUT)
    tris = sum(len(p[4]) for p in parts)
    top = max(p[1][:, 1].max() for p in parts)
    print(f"wrote {OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB, {tris} triangles, height {top:.3f} m")
