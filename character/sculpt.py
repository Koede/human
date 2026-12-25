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
from scipy.ndimage import map_coordinates
from skimage import measure

OUT = Path(os.environ.get("OUT") or Path(__file__).with_name("character.glb"))
HEAD_SCALE = np.array([1.33, 1.25, 1.29], np.float32)  # wider than tall reads younger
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


def paint(v, n, shadow, base, light, stroke=(0.012, 0.018, 0.012), rough=0.22, hue=0.035, seed=0):
    a_ = 0.62  # brush held at a slant
    vr = v @ np.array([[np.cos(a_), np.sin(a_), 0], [-np.sin(a_), np.cos(a_), 0], [0, 0, 1]], np.float32)

    def soft(size, sd):  # average three offset lookups so dab edges blend like wet paint
        j = V(*size) * 0.17
        return (dabs(vr, size, sd) + dabs(vr + j, size, sd) + dabs(vr - j * V(1, -1, 1), size, sd)) / 3

    d1 = soft(stroke, seed)
    d2 = soft(tuple(k * 0.45 for k in stroke), seed + 40)
    t = 0.45 * (n @ LIGHT) + 0.45 * n[:, 1] + 0.17 + rough * d1[:, 0] + rough * 0.45 * d2[:, 0]
    c = mix(rgb(shadow)[None], rgb(base)[None], step(-0.45, 0.2, t))
    c = mix(c, rgb(light)[None], step(0.55, 0.98, t))
    c = c * (1 + hue * d1 + hue * 0.5 * d2)
    c = c + np.clip(-n[:, 1], 0, 1)[:, None] * V(0.07, 0.025, 0.0)  # warm bounce light
    return c


def shade_ao(c, v, n, strength=1.0):
    ao = occlusion(v, n)
    return mix(c, c * V(0.62, 0.42, 0.55), (1 - ao) * strength)


def blob(v, c, s):
    return np.exp(-(((v - c) / s) ** 2).sum(1))


# ------------------------------------------------------------------ head
# Face options: A is the base, the others only list what they change.  FACE=B python sculpt.py
FACE_BASE = dict(
    eye_r=0.0272, eye_x=0.0405, eye_w=0.0246, eye_top=0.0150, eye_bot=0.0118, tilt=0.11, iris=1.09,
    cheek=1.0, jaw=1.0, chin_drop=0.0,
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
              cheek=0.95, jaw=0.86, chin_drop=-0.004,
              bridge=0.0054, tip=0.0062, nostril=0.0044, tip_y=1.502,
              mouth_w=0.0218, mouth_y=1.4752, smile=0.0028, smirk=0.0052, lip_up=1.22, lip_low=1.24,
              brow_y=1.5635, brow_r=0.0025, brow_arch=0.0040, brow_drop=0.0010,
              flick=1.9, lash=1.25, freckles=0, blush=0.26),
    "D": dict(eye_r=0.0268, eye_x=0.0420, eye_w=0.0236, eye_top=0.0136, eye_bot=0.0112, tilt=0.04,
              cheek=1.0, jaw=1.06, chin_drop=0.001,
              bridge=0.0050, tip=0.0076, nostril=0.0056, tip_y=1.504,
              mouth_w=0.0292, mouth_y=1.4738, smile=0.0112, lip_up=0.82, lip_low=0.90, 
              brow_y=1.5665, brow_r=0.0042, brow_arch=0.0048, brow_drop=0.0024,
              flick=0.3, lash=0.75, freckles=130, freckle_strength=0.50, blush=0.50),
}
FACE_ID = os.environ.get("FACE", "A")
F = {**FACE_BASE, **FACES[FACE_ID]}

EYE_R = F["eye_r"]
EYE = {s: V(s * F["eye_x"], 1.531, 0.0505) for s in (-1, 1)}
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

    jaw = np.interp(y, [1.446, 1.475, 1.505, 1.565], [F["jaw"], F["jaw"], F["cheek"], 1.0])
    w = curve(FACE_W) * jaw
    front, back = curve(FACE_F), curve(FACE_B)
    cz, h = (front + back) / 2, (front - back) / 2
    n = 2.4
    rho = (np.abs(p[:, 0] / w) ** n + np.abs((p[:, 2] - cz) / h) ** n) ** (1 / n)
    d = (rho - 1) * np.minimum(w, h)
    bottom = FACE_Y[0] + F["chin_drop"]
    return smax(d, np.maximum(bottom - y, y - FACE_Y[-1]), 0.006)


def head_base(p):
    d = ellipsoid(p, V(0, 1.563, -0.012), V(0.083, 0.096, 0.096))
    d = smin(d, lower_face(p), 0.014)
    for s in (-1, 1):  # open the eyes, then wrap soft lids round the eyeballs
        d = smax(d, -np.maximum(eye_opening(p, s), EYE[s][2] - p[:, 2]), 0.004)
    for s in (-1, 1):
        shell = np.abs(length(p - EYE[s]) - (EYE_R + 0.0019)) - 0.0019
        lid = np.maximum(shell, EYE[s][2] - p[:, 2])
        lid = np.maximum(lid, -eye_opening(p, s))
        d = smin(d, lid, 0.0085)
    # nose
    d = smin(d, cone(p, V(0, 1.526, 0.069), V(0, F["tip_y"], 0.0875), F["bridge"], F["tip"]), 0.012)
    for s in (-1, 1):
        d = smin(d, sphere(p, V(s * F["tip"] * 0.97, F["tip_y"] - 0.003, 0.0815), F["nostril"]), 0.006)
        ear = ellipsoid(p, V(s * 0.084, 1.522, -0.014), V(0.009, 0.027, 0.018))
        ear = smax(ear, -ellipsoid(p, V(s * 0.093, 1.522, -0.010), V(0.007, 0.017, 0.010)), 0.004)
        d = smin(d, ear, 0.006)
    d = smin(d, cone(p, V(0, 1.488, -0.014), V(0, 1.372, -0.016), 0.037, 0.041), 0.022)
    d = smin(d, ellipsoid(p, V(0, 1.325, -0.016), V(0.125, 0.056, 0.064)), 0.035)
    return d


MOUTH_W = F["mouth_w"]


def mouth_line(x):
    """Where the lips meet: corners turned up."""
    t = x / MOUTH_W
    return F["mouth_y"] + F["smile"] * t * t + F["smirk"] * np.clip(t, 0, 1) ** 2


def head_sdf(p):
    return head_base(p)


# ------------------------------------------------------------------ torso
TY = [0.86, 0.90, 0.95, 1.02, 1.09, 1.14, 1.20, 1.25, 1.30, 1.345, 1.38, 1.40]
TW = [0.106, 0.127, 0.132, 0.121, 0.108, 0.111, 0.126, 0.138, 0.146, 0.146, 0.100, 0.052]
TH = [0.068, 0.090, 0.095, 0.085, 0.074, 0.076, 0.084, 0.090, 0.084, 0.072, 0.060, 0.045]
TZ = [-0.01, -0.018, -0.022, -0.012, -0.004, -0.003, 0.0, 0.004, -0.006, -0.014, -0.015, -0.015]


def torso_sdf(p):
    y = p[:, 1]
    w, h, z = np.interp(y, TY, TW), np.interp(y, TY, TH), np.interp(y, TY, TZ)
    d = (np.sqrt((p[:, 0] / w) ** 2 + ((p[:, 2] - z) / h) ** 2) - 1) * np.minimum(w, h)
    d = smax(d, np.maximum(TY[0] - y, y - TY[-1]), 0.02)
    for s in (-1, 1):
        d = smin(d, ellipsoid(p, V(s * 0.052, 1.232, 0.046), V(0.040, 0.036, 0.034)), 0.045)
    return d.astype(np.float32)


def top_sdf(p):
    d = torso_sdf(p) - 0.004
    y = p[:, 1]
    d = np.maximum(d, np.maximum(1.055 - y, y - 1.385))
    scoop = (np.sqrt((p[:, 0] / 0.060) ** 2 + ((y - 1.405) / 0.066) ** 2) - 1) * 0.05
    return np.maximum(d, -np.maximum(scoop, -(p[:, 2] + 0.01)))


def jacket_opening(y):
    return np.interp(y, [1.11, 1.20, 1.27, 1.33, 1.40], [0.040, 0.050, 0.058, 0.064, 0.052])


ARM = {s: (V(s * 0.158, 1.322, -0.018), V(s * 0.245, 1.100, -0.024), V(s * 0.322, 0.892, 0.004))
       for s in (-1, 1)}


def jacket_body(p):
    t = torso_sdf(p)
    y = p[:, 1]
    d = np.maximum(t - 0.017, -(t - 0.007))
    d = np.maximum(d, np.maximum(1.118 - y, y - 1.388))
    band = np.maximum(t - 0.022, -(t - 0.008))
    band = np.maximum(band, np.abs(y - 1.130) - 0.013) - 0.002
    d = smin(d, band, 0.004)
    front = np.maximum(np.abs(p[:, 0]) - jacket_opening(y), -p[:, 2])
    d = smax(d, -front, 0.005)
    neck = np.maximum(np.sqrt(p[:, 0] ** 2 + (p[:, 2] + 0.014) ** 2) - 0.056, 1.345 - y)
    return smax(d, -neck, 0.006).astype(np.float32)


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


def jacket_sdf_factory():
    def f(p):
        d = jacket_body(p)
        t = torso_sdf(p)
        for s in (-1, 1):
            S, E, W = ARM[s]
            M = E + (W - E) * 0.30
            sl = chain(p, [S, E, M], [0.047, 0.039, 0.037], 0.012)
            sl = smin(sl, sphere(p, S + V(-s * 0.008, 0.0, 0), 0.049), 0.03)
            sl = np.maximum(sl, (p - M) @ ((M - E) / length(M - E)))
            d = smin(d, sl, 0.020)
            axis = M - E
            d = smin(d, torus(p, M - axis * 0.06, axis, 0.035, 0.0095), 0.003)
            d = smin(d, torus(p, M - axis * 0.30, axis, 0.0355, 0.0068), 0.004)
            tri = triangle2d(p[:, 0] * s, p[:, 1], [(0.040, 1.392), (0.112, 1.352), (0.066, 1.296)])
            fl = np.maximum(np.maximum(t - 0.0245, -(t - 0.012)), np.maximum(tri - 0.003, -0.02 - p[:, 2]))
            d = smin(d, fl, 0.0015)
            # chest pocket flap
            pocket = np.maximum(t - 0.0215, rbox(p, V(s * 0.095, 1.250, 0.07), V(0.024, 0.006, 0.075), 0.004))
            d = smin(d, pocket, 0.002)
        return d
    return f


# ------------------------------------------------------------------ trousers & shoes
def trousers_sdf(p):
    y = p[:, 1]
    t = torso_sdf(p)
    pelvis = smax(np.maximum(t - 0.004, y - 1.092), 0.915 - y, 0.05)
    legs = None
    for s in (-1, 1):
        leg = chain(p, [V(s * 0.074, 0.935, -0.016), V(s * 0.090, 0.720, -0.012),
                        V(s * 0.096, 0.500, -0.010), V(s * 0.104, 0.100, -0.014)],
                    [0.082, 0.063, 0.053, 0.060])
        legs = leg if legs is None else np.minimum(legs, leg)
    d = smin(pelvis, legs, 0.055)
    band = np.maximum(t - 0.013, np.abs(y - 1.080) - 0.015) - 0.001
    d = smin(d, band, 0.002)
    fold = (np.exp(-((y - 0.505) / 0.045) ** 2) * np.sin(y * 150 + p[:, 0] * 55 + p[:, 2] * 40)
            + np.exp(-((y - 0.175) / 0.050) ** 2) * np.sin(y * 130 - p[:, 0] * 60 + p[:, 2] * 70))
    d = d + 0.0013 * fold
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


def shoe_sdf(s):
    def f(p):
        q = foot_local(p, s)
        up = ellipsoid(q, V(0, 0.048, 0.048), V(0.047, 0.040, 0.090))
        up = smin(up, ellipsoid(q, V(0, 0.068, -0.004), V(0.046, 0.050, 0.056)), 0.030)
        up = np.maximum(up, 0.030 - q[:, 1])
        fp = (np.sqrt((q[:, 0] / 0.049) ** 2 + ((q[:, 2] - 0.035) / 0.108) ** 2) - 1) * 0.049
        sole = smax(fp, np.abs(q[:, 1] - 0.022) - 0.018, 0.008) - 0.003
        d = smin(up, sole, 0.004)
        for i in range(4):
            z = 0.040 + i * 0.019
            y = 0.093 - i * 0.0085
            d = smin(d, chain(q, [V(-0.020, y - 0.008, z), V(0, y, z + 0.004), V(0.020, y - 0.008, z)],
                              [0.0038] * 3), 0.0025)
        ankle = cone(q, V(0, 0.155, -0.004), V(0, 0.070, -0.004), 0.030, 0.033)
        return (smin(d, ankle, 0.006) * 1.22).astype(np.float32)
    return f


# ------------------------------------------------------------------ arms & hands
def arm_sdf(s):
    S, E, W = ARM[s]
    d_ = W - E
    d_ = d_ / length(d_)
    lat = V(0, 0, 1) - d_ * d_[2]
    lat /= length(lat)
    curl = V(-s, 0, 0) - d_ * (-s * d_[0])
    curl = curl - lat * (curl @ lat)
    curl /= length(curl)
    fingers = []
    for off, ln, bend in ((0.0235, 0.060, 0.8), (0.0078, 0.067, 1.0), (-0.0078, 0.062, 1.2), (-0.0228, 0.049, 1.45)):
        knuckle = W + d_ * 0.064 + lat * off
        pts, q, ang = [knuckle], knuckle, 0.0
        for frac, bendstep in ((0.44, 0.14), (0.31, 0.24), (0.25, 0.22)):
            ang += bendstep * bend
            step_dir = d_ * np.cos(ang) + curl * np.sin(ang) + lat * off * 2.0
            q = q + step_dir / length(step_dir) * ln * frac
            pts.append(q)
        fingers.append((W + lat * off * 0.45, knuckle, pts))

    def f(p):
        d = chain(p, [E, E + (W - E) * 0.35, W], [0.031, 0.031, 0.0205], 0.01)
        palm = None
        for root, knuckle, _ in fingers:
            m = cone(p, root, knuckle, 0.0125, 0.0092)
            palm = m if palm is None else smin(palm, m, 0.012)
        d = smin(d, palm, 0.012)
        for _, _, pts in fingers:
            d = smin(d, chain(p, pts, [0.0085, 0.0077, 0.0070, 0.0060]), 0.0028)
        t0 = W + d_ * 0.018 + lat * 0.018
        v1 = d_ * 0.72 + lat * 0.66 + curl * 0.22
        t1 = t0 + v1 / length(v1) * 0.034
        v2 = d_ * 0.90 + lat * 0.22 + curl * 0.38
        t2 = t1 + v2 / length(v2) * 0.027
        d = smin(d, chain(p, [t0, t1, t2], [0.0128, 0.0090, 0.0068], 0.003), 0.008)
        return d.astype(np.float32)

    tips = [pts[-1] for _, _, pts in fingers]
    knuckles = [k for _, k, _ in fingers]
    return f, tips, knuckles, curl


# ------------------------------------------------------------------ hair
HC = V(0, 1.55, -0.02)


def hair_locks():
    L = []

    def add(pts, r, flat=2.4):
        L.append((spline(pts, 46), r, flat))

    # big swooping fringe, parted on her left, ends flicked out
    add([(0.032, 1.668, 0.030), (-0.004, 1.655, 0.088), (-0.046, 1.628, 0.094), (-0.080, 1.590, 0.077),
         (-0.098, 1.535, 0.052), (-0.096, 1.480, 0.044), (-0.110, 1.434, 0.050), (-0.140, 1.426, 0.058)], 0.031)
    add([(0.022, 1.677, 0.000), (-0.040, 1.679, 0.052), (-0.090, 1.634, 0.052), (-0.108, 1.560, 0.024),
         (-0.102, 1.486, 0.008), (-0.116, 1.432, 0.012), (-0.150, 1.428, 0.018)], 0.034)
    add([(0.030, 1.669, 0.030), (0.068, 1.663, 0.062), (0.096, 1.610, 0.052), (0.100, 1.535, 0.036),
         (0.100, 1.470, 0.034), (0.114, 1.432, 0.046), (0.142, 1.430, 0.052)], 0.029)
    add([(0.030, 1.677, 0.000), (0.082, 1.660, 0.012), (0.108, 1.580, -0.006), (0.104, 1.490, -0.014),
         (0.120, 1.430, -0.010), (0.152, 1.434, -0.006)], 0.033)
    for i, th in enumerate(np.radians(np.linspace(-102, 102, 6))):
        sx, cz = np.sin(th), -np.cos(th)
        ph = i * 1.7

        def ring(y, rx, rz):
            w = 0.004 * np.sin(y * 48 + ph)
            return (sx * (rx + w), y, HC[2] + cz * (rz + w))

        add([(0.022 + 0.01 * sx, 1.668, HC[2] + 0.028 * cz), ring(1.650, 0.064, 0.072),
             ring(1.585, 0.092, 0.106), ring(1.505, 0.098, 0.104), ring(1.440, 0.108, 0.104),
             ring(1.412, 0.094, 0.084)], 0.034, 2.6)
    return L


LOCKS = hair_locks()


def lock_sdf(p, pts, r0, flat):
    n = len(pts)
    t = np.linspace(0, 1, n)
    radii = r0 * np.clip(np.sin(np.pi * np.clip(t * 0.85 + 0.135, 0, 1)), 0.0, 1) ** 0.75 + 0.0006
    lo = pts.min(0) - r0 - 0.012
    hi = pts.max(0) + r0 + 0.012
    out = np.full(len(p), 0.05, np.float32)
    idx = np.nonzero(np.all((p > lo) & (p < hi), axis=1))[0]
    if not len(idx):
        return out
    q = p[idx]
    nrm = q - HC
    nrm /= np.maximum(length(nrm)[:, None], 1e-9)
    best = np.full(len(q), 0.05, np.float32)
    ang = np.zeros(len(q), np.float32)
    along = np.zeros(len(q), np.float32)
    for i in range(n - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        h = np.clip((q - a) @ ab / max(float(ab @ ab), 1e-12), 0, 1)
        o = q - a - h[:, None] * ab
        tang = ab / max(float(np.sqrt(ab @ ab)), 1e-9)
        side = np.cross(nrm, tang)
        th = np.arctan2((o * side).sum(1), (o * nrm).sum(1))
        rad = (o * nrm).sum(1)
        o = o + nrm * (rad * (flat - 1))[:, None]  # squash towards the skull: ribbon locks
        d = length(o) - (radii[i] + (radii[i + 1] - radii[i]) * h)
        m = d < best
        best[m] = d[m]
        ang[m] = th[m]
        along[m] = (i + h[m]) / (n - 1)
    best = best + 0.00030 * np.sin(ang * 3 + along * 4) * np.clip(np.sin(np.pi * along), 0, 1)
    out[idx] = best / (1 + (flat - 1) * 0.35)
    return out


def hair_sdf(p):
    base = ellipsoid(p, V(0, 1.574, -0.026), V(0.090, 0.095, 0.100))
    base = smin(base, ellipsoid(p, V(0, 1.466, -0.068), V(0.108, 0.108, 0.048)), 0.035)
    face = ellipsoid(p, V(0, 1.481, 0.090), V(0.081, 0.122, 0.084))
    d = smax(base, -face, 0.012)
    for pts, r, flat in LOCKS:
        d = smin(d, lock_sdf(p, pts, r, flat), 0.0045)
    return d.astype(np.float32)


# ------------------------------------------------------------------ build
def build():
    parts = []  # name, verts, faces, colour function

    def add(name, m, col, ao=1.0):
        parts.append((name, m[0], m[1], col, ao))

    print("sculpting", flush=True)

    # --- head
    hm = mesh(head_sdf, (-0.14, 1.29, -0.12), (0.14, 1.67, 0.115), 0.0011, 150000, "head", 0.0002, 80)
    hm = (taubin(*hm, 8), hm[1])
    freckles = []
    for _ in range(F["freckles"]):
        x = RNG.normal(0, 0.030)
        y = 1.503 + RNG.normal(0, 0.006)
        if abs(x) < 0.050:
            freckles.append(V(x, y, surface_z(head_sdf, x, y)))

    def col_head(v, n):
        c = paint(v, n, "d88f7e", "f2b996", "ffdab8", (0.014, 0.034, 0.018), 0.032, 0.007, 1)
        for s in (-1, 1):
            c = mix(c, rgb("ec6f73")[None], F["blush"] * blob(v, V(s * 0.050, 1.497, 0.068), V(0.018, 0.012, 0.022)))
            c = mix(c, rgb("e0736b")[None], 0.45 * blob(v, V(s * 0.090, 1.522, -0.008), V(0.012, 0.022, 0.016)))
            c = mix(c, rgb("a85a63")[None], 0.14 * blob(v, V(s * 0.038, 1.555, 0.078), V(0.023, 0.007, 0.014)))
            u, w = eye_frame(v, s)
            k = np.clip(1 - (u / EYE_W) ** 2, 0, 1)
            front = v[:, 2] > EYE[s][2] + 0.008
            off = w - EYE_TOP * k - 0.0004  # soft upper liner, fading towards the inner corner
            liner = np.exp(-(off / 0.0014) ** 2) * front * step(EYE_W * 1.02, EYE_W * 0.85, np.abs(u)) * step(-EYE_W * 0.75, -EYE_W * 0.25, u)
            c = mix(c, rgb("6a3634")[None], 0.65 * liner)
            c = mix(c, rgb("b86a66")[None], 0.35 * blob(v, V(s * 0.0046, 1.4978, 0.0845), V(0.0020, 0.0013, 0.004)))
        c = mix(c, rgb("e2776a")[None], 0.42 * blob(v, V(0, 1.505, 0.095), V(0.010, 0.009, 0.013)))
        c = mix(c, rgb("ffdcb8")[None], 0.40 * blob(v, V(0, 1.520, 0.082), V(0.0035, 0.011, 0.012)))
        for side in (-1, 1):
            corner = V(side * (MOUTH_W + 0.0016), mouth_line(MOUTH_W) + 0.0006, 0.072)
            c = mix(c, rgb("c4706a")[None], 0.5 * blob(v, corner, V(0.0022, 0.0022, 0.012)))
        for fk in freckles:
            c = mix(c, rgb("b56e56")[None], F["freckle_strength"] * blob(v, fk, 0.00135))
        return c

    add("head", hm, col_head, 0.34)

    # --- arms and hands
    for s, label in ((1, "left"), (-1, "right")):
        f, tips, knuckles, curl = arm_sdf(s)
        lo = (min(s * 0.20, s * 0.41), 0.73, -0.07)
        hi = (max(s * 0.20, s * 0.41), 1.13, 0.08)
        am = mesh(f, lo, hi, 0.0013, 20000, label + " arm", 0.0003, 70)

        def col_arm(v, n, tips=tips, knuckles=knuckles, curl=curl):
            c = paint(v, n, "c0776c", "ebae8d", "ffd3ae", (0.011, 0.030, 0.012), 0.055, 0.012, 2)
            for t in tips:
                c = mix(c, rgb("de7a70")[None], 0.55 * blob(v, t, 0.010))
                nail = blob(v, t - curl * 0.0052, 0.0052) * np.clip(-(n @ curl), 0, 1)
                c = mix(c, rgb("cf5d63")[None], step(0.18, 0.45, nail))
            for k in knuckles:
                c = mix(c, rgb("dd7d72")[None], 0.4 * blob(v, k - curl * 0.009, 0.008))
            return c

        add(label + " arm", am, col_arm, 0.8)

    # --- hair
    hr = mesh(hair_sdf, (-0.19, 1.31, -0.17), (0.19, 1.745, 0.135), 0.0022, 100000, "hair")
    hr = (taubin(*hr, 14), hr[1])

    def col_hair(v, n):
        c = paint(v, n, "4c2029", "93462f", "d9854a", (0.012, 0.085, 0.012), 0.09, 0.028, 5)
        band = np.exp(-((v[:, 1] - 1.636 - 0.006 * vnoise(v * V(80, 20, 80), 8)) / 0.010) ** 2)
        streak = step(-0.3, 0.45, vnoise(v * V(120, 14, 120), 9))
        fine = vnoise(v * V(420, 22, 420), 19)
        c = c * (1 + 0.06 * fine[:, None])
        c = mix(c, rgb("e39a52")[None], 0.72 * band * streak * np.clip(n @ LIGHT + 0.35, 0, 1))
        ends = step(1.45, 1.36, v[:, 1])
        return mix(c, rgb("a4592f")[None], 0.30 * ends)

    add("hair", hr, col_hair, 0.9)

    # --- coral star clip
    cx, cy = 0.066, 1.618
    at = V(cx, cy, surface_z(hair_sdf, cx, cy) + 0.0055)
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
        rad = 0.0175 * (1 - 0.50 * a5)
        return np.maximum((np.sqrt(u * u + w * w) - rad) * 0.7, np.abs(h) - 0.0028) - 0.0018

    cm = mesh(star_sdf, at - 0.026, at + 0.026, 0.0008, 3000, "clip", occlude=False)
    add("clip", cm, lambda v, n: paint(v, n, "b8354f", "ff6f7d", "ffc0b4", (0.005,) * 3, 0.10, 0.02, 19), 0.0)

    # --- soft, nearly even brows
    for s, lift in ((1, 0.0010), (-1, 0.0)):
        pts, rad = [], []
        for t in np.linspace(0, 1, 9):
            x = s * (0.0165 + 0.042 * t)
            y = F["brow_y"] + F["brow_arch"] * np.sin(np.pi * min(t * 0.78, 1)) - F["brow_drop"] * t ** 3 + lift * 0.75 * np.sin(np.pi * t * 0.9)
            r = F["brow_r"] * (1 - 0.68 * t ** 1.6)
            pts.append(V(x, y, surface_z(head_sdf, x, y) - r * 0.25))
            rad.append(r)
        xs = sorted((s * 0.008, s * 0.068))
        bm = mesh(lambda p: chain(p, pts, rad, 0.002), (xs[0], 1.548, 0.03), (xs[1], 1.606, 0.11),
                  0.0007, 2200, "brow", occlude=False)
        bm = (taubin(*bm, 10), bm[1])
        add("brow", bm, lambda v, n: paint(v, n, "6a3222", "94502f", "b56c40", (0.006, 0.008, 0.006), 0.08, 0.02, 6), 0.3)

    # --- upper lashes with a flick
    for s in (-1, 1):
        pts, rad = [], []
        R = EYE_R + 0.0046
        for u in np.linspace(-EYE_W * 0.68, EYE_W * 0.98, 11):
            w = EYE_TOP * (1 - (u / EYE_W) ** 2) + 0.0005
            dy = w + F["tilt"] * u
            z = EYE[s][2] + np.sqrt(max(R * R - u * u - dy * dy, 1e-8))
            pts.append(V(EYE[s][0] + s * u, EYE[s][1] + dy, z))
            rad.append(0.0004 + 0.0019 * F["lash"] * np.clip((u + EYE_W * 0.68) / (1.5 * EYE_W), 0, 1))
        last = pts[-1]
        pts.append(last + V(s * 0.0038, 0.0030, -0.0022) * F["flick"])
        rad.append(0.0003)
        lo = np.min(pts, 0) - 0.004
        hi = np.max(pts, 0) + 0.004
        lm = mesh(lambda p: chain(p, pts, rad), lo, hi, 0.00055, 2000, "lash", occlude=False)
        add("lash", lm, lambda v, n: np.tile(rgb("3b1c1c"), (len(v), 1)), 0.0)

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
        c = paint(v, n, "bd6b6e", "de8581", "f7ada3", (0.005, 0.0035, 0.005), 0.05, 0.012, 7)
        line = mouth_line(v[:, 0])
        c[v[:, 1] > line] *= V(0.94, 0.88, 0.89)
        c = mix(c, rgb("8a3842")[None], np.exp(-((v[:, 1] - line) / 0.0008) ** 2))
        return mix(c, rgb("ffd6c9")[None], 0.45 * blob(v, V(0.004, 1.4712, 0.088), V(0.006, 0.0018, 0.02)))

    add("lips", lm, col_lips, 0.2)

    # --- clothes
    jf = jacket_sdf_factory()
    jm = mesh(jf, (-0.33, 0.99, -0.14), (0.33, 1.43, 0.135), 0.0022, 70000, "jacket", 0.0014, 42)

    def col_jacket(v, n):
        c = paint(v, n, "2b3a66", "4f7ba3", "8fbccb", (0.013, 0.048, 0.016), 0.15, 0.030, 11)
        y, x = v[:, 1], np.abs(v[:, 0])
        o = jacket_opening(y)
        front = v[:, 2] > 0.02
        stitch = (np.abs(y - 1.292) < 0.0016) & (x < 0.155)
        stitch |= (np.abs(y - 1.143) < 0.0015) & (x < 0.150)
        stitch |= (np.abs(x - o - 0.016) < 0.0015) & front & (y < 1.29) & (y > 1.145)
        stitch |= (np.abs(y - 1.2385) < 0.0013) & (x > 0.072) & (x < 0.119) & front
        dash = np.sin((x + y) * 1400) > -0.35
        c[stitch & dash] = c[stitch & dash] * 0.55 + rgb("e2a85a") * 0.45
        wear = np.clip(vnoise(v * 38, 12), 0, 1) * 0.22
        return mix(c, rgb("a9cbd4")[None], wear * np.clip(n @ LIGHT, 0, 1))

    add("jacket", jm, col_jacket)

    # buttons
    for y in (1.160, 1.205, 1.250):
        x = float(jacket_opening(np.array([y]))[0]) + 0.008
        z = surface_z(jf, x, y)
        c0 = V(x, y, z)
        bm = mesh(lambda p: sphere(p, c0, 0.0058), c0 - 0.009, c0 + 0.009, 0.0009, 500, "button", occlude=False)
        add("button", bm, lambda v, n: paint(v, n, "6e3f22", "cf9a45", "ffe09a", (0.004,) * 3, 0.1, 0.02, 13), 0.2)

    tm = mesh(top_sdf, (-0.17, 1.04, -0.11), (0.17, 1.40, 0.125), 0.0022, 16000, "top", 0.0008, 50)

    def col_top(v, n):
        c = paint(v, n, "a5562a", "e6a231", "ffd363", (0.012, 0.044, 0.016), 0.12, 0.022, 14)
        rib = (v[:, 1] > 1.33) & (np.sin(v[:, 0] * 1500) > 0.3)
        c[rib] *= 0.91
        return c

    add("top", tm, col_top)

    tr = mesh(trousers_sdf, (-0.20, 0.10, -0.15), (0.20, 1.11, 0.12), 0.0028, 40000, "trousers", 0.0012, 30)

    def col_trousers(v, n):
        c = paint(v, n, "3d4338", "737b45", "a9ab66", (0.017, 0.085, 0.022), 0.12, 0.022, 15)
        y, x = v[:, 1], np.abs(v[:, 0])
        cx = np.interp(y, [0.10, 0.50, 0.72, 0.92], [0.104, 0.096, 0.090, 0.078])
        crease = np.exp(-((x - cx) / 0.0028) ** 2) * ((v[:, 2] > 0.02) & (y < 0.90))
        c = mix(c, rgb("b9b873")[None], 0.55 * crease)
        stitch = ((np.abs(y - 1.064) < 0.0015) | (np.abs(y - 0.135) < 0.0016)) & (np.sin((x + v[:, 2]) * 1400) > -0.3)
        c[stitch] = c[stitch] * 0.6 + rgb("d3b46a") * 0.4
        fly = (np.abs(v[:, 0] - 0.012) < 0.0015) & (v[:, 2] > 0.03) & (y > 0.945) & (y < 1.065)
        c[fly] *= 0.6
        return c

    add("trousers", tr, col_trousers)

    zb = surface_z(trousers_sdf, 0.0, 1.080)
    c0 = V(0, 1.080, zb + 0.001)
    bm = mesh(lambda p: sphere(p, c0, 0.0068), c0 - 0.011, c0 + 0.011, 0.0009, 600, "waist button", occlude=False)
    add("waist button", bm, lambda v, n: paint(v, n, "6e3f22", "cf9a45", "ffe09a", (0.004,) * 3, 0.1, 0.02, 13), 0.2)

    for s, label in ((1, "left"), (-1, "right")):
        xs = sorted((s * 0.025, s * 0.23))
        sm = mesh(shoe_sdf(s), (xs[0], -0.004, -0.14), (xs[1], 0.20, 0.22), 0.0018, 15000, label + " shoe", 0.0004, 60)

        def col_shoe(v, n, s=s):
            q = foot_local(v, s)
            c = paint(v, n, "8f89a6", "ebe6da", "fffdf2", (0.010, 0.014, 0.030), 0.16, 0.018, 16)
            sole = q[:, 1] < 0.038
            c[sole] = mix(c[sole], rgb("cdb998")[None], np.full(sole.sum(), 0.55))
            stripe = (np.abs(q[:, 1] - 0.0395) < 0.0028)
            c[stripe] = rgb("d8892f")
            heel = (q[:, 2] < -0.035) & (q[:, 1] > 0.055) & (q[:, 1] < 0.105)
            c[heel] = c[heel] * V(0.90, 0.64, 0.22)
            for i in range(4):
                z, y = 0.040 + i * 0.019, 0.093 - i * 0.0085
                lace = chain(q, [V(-0.020, y - 0.008, z), V(0, y, z + 0.004), V(0.020, y - 0.008, z)], [0.0038] * 3)
                c[lace < 0.0016] = rgb("d8892f")
            skin = q[:, 1] > 0.108
            c[skin] = paint(v[skin], n[skin], "b96c66", "e8a888", "ffcfa8", seed=2)
            return c

        add(label + " shoe", sm, col_shoe, 0.8)

    # --- necklace and earrings
    chain_pts = []
    for t in np.linspace(-1, 1, 15):
        x = t * 0.047
        y = 1.318 + 0.072 * abs(t) ** 1.7
        z = surface_z(lambda q: np.minimum(head_sdf(q), top_sdf(q)), x, y)
        chain_pts.append(V(x, y, z + 0.0012))
    pend = chain_pts[7] + V(0, -0.010, 0.001)

    def neck_sdf(p):
        d = chain(p, chain_pts, [0.0016] * len(chain_pts))
        return np.minimum(d, cone(p, pend, pend + V(0, 0.010, 0), 0.0062, 0.0012))

    nm = mesh(neck_sdf, (-0.06, 1.29, -0.02), (0.06, 1.40, 0.13), 0.0008, 6000, "necklace", occlude=False)
    add("necklace", nm, lambda v, n: paint(v, n, "7a4a1e", "e2ad4a", "fff0b0", (0.003,) * 3, 0.25, 0.03, 17), 0.2)

    for s in (-1, 1):
        c0 = V(s * 0.093, 1.488, -0.006)
        em = mesh(lambda p: torus(p, c0, V(1, 0, 0.25 * s), 0.011, 0.0022), c0 - 0.017, c0 + 0.017,
                  0.0008, 900, "earring", occlude=False)
        add("earring", em, lambda v, n: paint(v, n, "7a4a1e", "e2ad4a", "fff0b0", (0.003,) * 3, 0.25, 0.03, 17), 0.0)

    # --- eyes: lat-long sphere facing forward so the iris edge stays crisp
    def eyeball(s):
        rings = np.concatenate([np.linspace(0, 0.66, 40), np.linspace(0.69, np.pi * 0.62, 16)])
        seg = 72
        ph = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        gaze = V(-s * 0.045, 0.02, 1.0)
        gaze /= length(gaze)
        side = np.cross(V(0, 1, 0), gaze)
        side /= length(side)
        up_ = np.cross(gaze, side)
        v = [EYE[s] + gaze * EYE_R]
        th_of = [0.0]
        for th in rings[1:]:
            for a in ph:
                v.append(EYE[s] + EYE_R * (gaze * np.cos(th) + (side * np.cos(a) + up_ * np.sin(a)) * np.sin(th)))
                th_of.append(th)
        fc = [(0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)]
        for r in range(len(rings) - 2):
            a0, a1 = 1 + r * seg, 1 + (r + 1) * seg
            for i in range(seg):
                j = (i + 1) % seg
                fc += [(a0 + i, a1 + i, a1 + j), (a0 + i, a1 + j, a0 + j)]
        v = np.array(v, np.float32)
        fc = np.array(fc, np.int64)
        th_of = np.array(th_of, np.float32)

        def col(v_, n, th=th_of / F["iris"]):
            d = v_ - EYE[s]
            ix, iy = d @ side / EYE_R, d @ up_ / EYE_R
            c = np.tile(rgb("f3e9e3"), (len(v_), 1))
            c = mix(c, rgb("c9a7a8")[None], step(0.62, 1.15, th))
            a = np.arctan2(iy, ix)
            fibres = vnoise(np.stack([np.cos(a) * 14, np.sin(a) * 14, th * 8], 1).astype(np.float32), 20)
            iris = mix(rgb("3c2216")[None], rgb("8d5524")[None], step(0.22, 0.46, th))
            iris = mix(iris, rgb("d99a45")[None], step(0.004, -0.085, iy) * step(0.20, 0.36, th))
            iris = iris * (1 + 0.22 * fibres[:, None])
            iris = mix(iris, rgb("23100e")[None], step(0.47, 0.555, th))
            iris = mix(iris, rgb("120808")[None], step(0.320, 0.285, th))
            m = th < 0.575
            c[m] = iris[m]
            lidshade = step(0.02, 0.45, iy)
            return c * (1 - 0.34 * lidshade[:, None])

        add("eye", (v, fc), col, 0.0)
        for off, r in ((V(-0.0058, 0.0056, 0), 0.0038), (V(0.0052, -0.0052, 0), 0.0017)):
            ix, iy = off[0] / EYE_R, off[1] / EYE_R
            hp = EYE[s] + EYE_R * 1.012 * (gaze * np.sqrt(1 - ix * ix - iy * iy) + side * ix + up_ * iy)
            gm = mesh(lambda p: sphere(p, hp, r), hp - r * 1.8, hp + r * 1.8, r / 5, 200, "glint", occlude=False)
            add("glint", gm, lambda v, n: np.ones((len(v), 3), np.float32), 0.0)

    for s in (-1, 1):
        eyeball(s)

    print("painting", flush=True)
    out = []
    for name, v, f, col, ao in parts:
        n = normals(v, f)
        c = col(v, n)
        if ao:
            c = shade_ao(c, v, n, ao)
        if name in ("head", "hair", "brow", "lash", "lips", "teeth", "clip", "eye", "glint", "earring"):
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
        prim = {"attributes": {
            "POSITION": acc(v.astype("<f4"), 5126, "VEC3", min=v.min(0).tolist(), max=v.max(0).tolist()),
            "NORMAL": acc(n.astype("<f4"), 5126, "VEC3"),
            "COLOR_0": acc(col, 5123, "VEC4", normalized=True)},
            "indices": acc(f.reshape(-1).astype("<u4"), 5125, "SCALAR", 34963), "material": 0}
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
