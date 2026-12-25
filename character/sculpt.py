"""Sculpt an original semi-real, painterly stylized woman as signed-distance fields,
mesh it, hand-paint it into vertex colours and export a GLB.

    pip install numpy scikit-image scipy fast-simplification
    python sculpt.py            # writes character.glb next to this file

Units are metres. +y up, +z is the way she faces, +x is her left.
"""
import json
import struct
from pathlib import Path

import numpy as np
import fast_simplification
from scipy.ndimage import map_coordinates
from skimage import measure

OUT = Path(__file__).with_name("character.glb")
HEAD_SCALE = 1.13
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
EYE_R = 0.0197
EYE = {s: V(s * 0.0335, 1.534, 0.0595) for s in (-1, 1)}
EYE_W, EYE_TOP, EYE_BOT = 0.0190, 0.0108, 0.0080


def eye_frame(p, s):
    u = (p[:, 0] - EYE[s][0]) * s
    v = p[:, 1] - EYE[s][1] - 0.11 * u
    return u, v


def eye_opening(p, s):
    u, v = eye_frame(p, s)
    k = 1 - (u / EYE_W) ** 2
    return np.maximum(np.maximum(v - EYE_TOP * k, -EYE_BOT * k - v), np.abs(u) - EYE_W)


def head_sdf(p):
    d = ellipsoid(p, V(0, 1.563, -0.012), V(0.083, 0.096, 0.096))
    d = smin(d, ellipsoid(p, V(0, 1.522, 0.010), V(0.071, 0.080, 0.071)), 0.028)
    for s in (-1, 1):
        d = smin(d, cone(p, V(s * 0.050, 1.492, 0.000), V(s * 0.012, 1.453, 0.052), 0.021, 0.014), 0.026)
        d = smin(d, ellipsoid(p, V(s * 0.040, 1.505, 0.050), V(0.029, 0.025, 0.028)), 0.024)
    d = smin(d, ellipsoid(p, V(0, 1.453, 0.056), V(0.019, 0.015, 0.016)), 0.016)
    d = smin(d, ellipsoid(p, V(0, 1.473, 0.063), V(0.027, 0.018, 0.019)), 0.014)
    for s in (-1, 1):  # sockets, then lids wrapped round the eyeballs
        d = smax(d, -ellipsoid(p, V(s * 0.033, 1.537, 0.094), V(0.028, 0.021, 0.024)), 0.012)
    for s in (-1, 1):
        shell = np.abs(length(p - EYE[s]) - (EYE_R + 0.0021)) - 0.0021
        lid = np.maximum(shell, EYE[s][2] - p[:, 2])
        lid = np.maximum(lid, -eye_opening(p, s))
        d = smin(d, lid, 0.0055)
        d = np.maximum(d, -np.maximum(eye_opening(p, s), EYE[s][2] - p[:, 2])) if False else d
    # nose
    d = smin(d, cone(p, V(0, 1.540, 0.074), V(0, 1.501, 0.0945), 0.0052, 0.0080), 0.010)
    for s in (-1, 1):
        d = smin(d, sphere(p, V(s * 0.0088, 1.4965, 0.0838), 0.0062), 0.006)
        ear = ellipsoid(p, V(s * 0.084, 1.522, -0.014), V(0.009, 0.027, 0.018))
        ear = smax(ear, -ellipsoid(p, V(s * 0.093, 1.522, -0.010), V(0.007, 0.017, 0.010)), 0.004)
        d = smin(d, ear, 0.006)
    d = smin(d, cone(p, V(0, 1.488, -0.014), V(0, 1.372, -0.016), 0.037, 0.041), 0.022)
    d = smin(d, ellipsoid(p, V(0, 1.325, -0.016), V(0.125, 0.056, 0.064)), 0.035)
    return d


# ------------------------------------------------------------------ torso
TY = [0.86, 0.90, 0.95, 1.02, 1.09, 1.14, 1.20, 1.25, 1.30, 1.345, 1.38, 1.40]
TW = [0.112, 0.146, 0.154, 0.134, 0.108, 0.111, 0.126, 0.138, 0.146, 0.146, 0.100, 0.052]
TH = [0.070, 0.098, 0.105, 0.090, 0.074, 0.076, 0.084, 0.090, 0.084, 0.072, 0.060, 0.045]
TZ = [-0.01, -0.018, -0.022, -0.012, -0.004, -0.003, 0.0, 0.004, -0.006, -0.014, -0.015, -0.015]


def torso_sdf(p):
    y = p[:, 1]
    w, h, z = np.interp(y, TY, TW), np.interp(y, TY, TH), np.interp(y, TY, TZ)
    d = (np.sqrt((p[:, 0] / w) ** 2 + ((p[:, 2] - z) / h) ** 2) - 1) * np.minimum(w, h)
    d = smax(d, np.maximum(TY[0] - y, y - TY[-1]), 0.02)
    for s in (-1, 1):
        d = smin(d, ellipsoid(p, V(s * 0.052, 1.232, 0.046), V(0.048, 0.044, 0.042)), 0.045)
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
                    [0.090, 0.069, 0.058, 0.064])
        legs = leg if legs is None else np.minimum(legs, leg)
    d = smin(pelvis, legs, 0.055)
    band = np.maximum(t - 0.013, np.abs(y - 1.080) - 0.015) - 0.001
    d = smin(d, band, 0.002)
    fold = (np.exp(-((y - 0.505) / 0.045) ** 2) * np.sin(y * 150 + p[:, 0] * 55 + p[:, 2] * 40)
            + np.exp(-((y - 0.175) / 0.050) ** 2) * np.sin(y * 130 - p[:, 0] * 60 + p[:, 2] * 70))
    d = d + 0.0013 * fold
    return np.maximum(d, 0.132 - y).astype(np.float32)


def foot_local(p, s):
    a = s * 0.13  # toes turned out a little
    q = (p - V(s * 0.106, 0, -0.012)) / 1.09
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
        return (smin(d, ankle, 0.006) * 1.09).astype(np.float32)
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

    def add(pts, r, flat=2.7):
        c = spline(pts, 46)
        r = r * 1.24
        L.append((c, r, flat))
        if r > 0.018:  # thinner strands riding on top give the sculpted, layered read
            out = c - HC
            out /= np.maximum(length(out)[:, None], 1e-9)
            tang = np.gradient(c, axis=0)
            sid = np.cross(out, tang)
            sid /= np.maximum(length(sid)[:, None], 1e-9)
            t = np.linspace(0, 1, len(c))[:, None]
            for k, shift in enumerate((0.62, -0.55)):
                wob = shift + 0.28 * np.sin(t * 9 + k * 2 + len(L))
                L.append(((c + sid * r * wob + out * r * 0.30).astype(np.float32), r * 0.34, 1.6))

    # side-swept fringe, parted on her left
    add([(0.030, 1.668, 0.030), (-0.006, 1.641, 0.088), (-0.046, 1.603, 0.093), (-0.077, 1.566, 0.075),
         (-0.092, 1.522, 0.050), (-0.089, 1.468, 0.042), (-0.112, 1.415, 0.048), (-0.092, 1.368, 0.064)], 0.0215)
    add([(0.024, 1.674, 0.006), (-0.040, 1.674, 0.058), (-0.086, 1.628, 0.056), (-0.103, 1.556, 0.028),
         (-0.093, 1.482, 0.014), (-0.122, 1.420, 0.022), (-0.108, 1.362, 0.034)], 0.0235)
    add([(0.032, 1.662, 0.052), (0.008, 1.646, 0.088), (-0.024, 1.628, 0.095), (-0.050, 1.601, 0.092),
         (-0.070, 1.566, 0.079)], 0.0115)
    add([(0.030, 1.668, 0.030), (0.066, 1.660, 0.064), (0.091, 1.606, 0.054), (0.092, 1.530, 0.040),
         (0.110, 1.465, 0.032), (0.095, 1.408, 0.056), (0.114, 1.356, 0.056)], 0.0215)
    add([(0.034, 1.668, 0.050), (0.060, 1.645, 0.080), (0.078, 1.603, 0.072), (0.086, 1.560, 0.058),
         (0.095, 1.515, 0.052)], 0.0105)
    # sides and back
    for i, th in enumerate(np.radians(np.linspace(-108, 108, 15))):
        sx, cz = np.sin(th), -np.cos(th)
        ph = i * 2.4
        wav = lambda y: 0.010 * np.sin(y * 62 + ph)
        side = lambda y: 0.011 * np.cos(y * 62 + ph)

        def ring(y, rx, rz):
            return (sx * (rx + wav(y)) - cz * side(y), y, HC[2] + cz * (rz + wav(y)) + sx * side(y))

        tip = 1.352 + 0.022 * np.sin(i * 1.9)
        add([(0.022 + 0.01 * sx, 1.668, HC[2] + 0.028 * cz), ring(1.648, 0.066, 0.070),
             ring(1.575, 0.096, 0.104), ring(1.495, 0.095, 0.100), ring(1.430, 0.122, 0.106),
             ring(tip + 0.022, 0.128, 0.104), ring(tip, 0.108, 0.086)], 0.0225 + 0.003 * np.sin(i * 3.1))
    # a few flyaway curls so it feels sculpted, not helmeted
    add([(-0.085, 1.500, 0.035), (-0.130, 1.455, 0.030), (-0.138, 1.412, 0.040), (-0.122, 1.400, 0.052)], 0.0085)
    add([(0.100, 1.470, 0.000), (0.138, 1.432, 0.005), (0.142, 1.388, 0.015), (0.126, 1.376, 0.028)], 0.0095)
    add([(0.028, 1.670, 0.000), (-0.012, 1.690, 0.022), (-0.060, 1.676, 0.030), (-0.088, 1.645, 0.026)], 0.0105)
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
    best = best + 0.00085 * np.sin(ang * 7 + along * 9) * np.clip(np.sin(np.pi * along), 0, 1)
    out[idx] = best / (1 + (flat - 1) * 0.35)
    return out


def hair_sdf(p):
    base = ellipsoid(p, V(0, 1.574, -0.026), V(0.090, 0.095, 0.100))
    base = smin(base, ellipsoid(p, V(0, 1.466, -0.068), V(0.108, 0.108, 0.048)), 0.035)
    face = ellipsoid(p, V(0, 1.492, 0.090), V(0.078, 0.122, 0.084))
    d = smax(base, -face, 0.012)
    for pts, r, flat in LOCKS:
        d = smin(d, lock_sdf(p, pts, r, flat), 0.0095 if r > 0.012 else 0.004)
    return d.astype(np.float32)


# ------------------------------------------------------------------ build
def build():
    parts = []  # name, verts, faces, colour function

    def add(name, m, col, ao=1.0):
        parts.append((name, m[0], m[1], col, ao))

    print("sculpting", flush=True)

    # --- head
    hm = mesh(head_sdf, (-0.14, 1.29, -0.12), (0.14, 1.67, 0.115), 0.0015, 90000, "head", 0.00035, 70)
    freckles = []
    for _ in range(44):
        x = RNG.normal(0, 0.030)
        y = 1.508 + RNG.normal(0, 0.0065)
        if abs(x) < 0.050:
            freckles.append(V(x, y, surface_z(head_sdf, x, y)))

    def col_head(v, n):
        c = paint(v, n, "c0776c", "eeb391", "ffd6b2", (0.014, 0.034, 0.018), 0.09, 0.016, 1)
        for s in (-1, 1):
            c = mix(c, rgb("e0736b")[None], 0.55 * blob(v, V(s * 0.046, 1.506, 0.068), V(0.019, 0.013, 0.022)))
            c = mix(c, rgb("e0736b")[None], 0.45 * blob(v, V(s * 0.090, 1.522, -0.008), V(0.012, 0.022, 0.016)))
            c = mix(c, rgb("a85a63")[None], 0.35 * blob(v, V(s * 0.033, 1.549, 0.078), V(0.019, 0.007, 0.014)))
            u, w = eye_frame(v, s)
            k = np.clip(1 - (u / EYE_W) ** 2, 0, 1)
            front = v[:, 2] > EYE[s][2] + 0.006
            liner = front & (np.abs(u) < EYE_W * 1.08) & (w > EYE_TOP * k - 0.0012) & (w < EYE_TOP * k + 0.0022)
            c[liner] = rgb("4a2428")
            low = front & (np.abs(u) < EYE_W) & (w < -EYE_BOT * k + 0.0006) & (w > -EYE_BOT * k - 0.0014)
            c[low] = c[low] * 0.4 + rgb("9c5254") * 0.6
            c = mix(c, rgb("9a4b4c")[None], 0.8 * blob(v, V(s * 0.0062, 1.4905, 0.0875), V(0.0028, 0.0017, 0.004)))
        c = mix(c, rgb("e2776a")[None], 0.42 * blob(v, V(0, 1.499, 0.100), V(0.012, 0.010, 0.014)))
        c = mix(c, rgb("ffdcb8")[None], 0.40 * blob(v, V(0, 1.523, 0.088), V(0.004, 0.014, 0.012)))
        for fk in freckles:
            c = mix(c, rgb("b56e56")[None], 0.40 * blob(v, fk, 0.00135))
        return c

    add("head", hm, col_head, 0.75)

    # --- arms and hands
    for s, label in ((1, "left"), (-1, "right")):
        f, tips, knuckles, curl = arm_sdf(s)
        lo = (min(s * 0.20, s * 0.41), 0.73, -0.07)
        hi = (max(s * 0.20, s * 0.41), 1.13, 0.08)
        am = mesh(f, lo, hi, 0.0013, 20000, label + " arm", 0.0003, 70)

        def col_arm(v, n, tips=tips, knuckles=knuckles, curl=curl):
            c = paint(v, n, "c0776c", "ebae8d", "ffd3ae", (0.011, 0.030, 0.012), 0.09, 0.018, 2)
            for t in tips:
                c = mix(c, rgb("de7a70")[None], 0.55 * blob(v, t, 0.010))
                nail = blob(v, t - curl * 0.0052, 0.0052) * np.clip(-(n @ curl), 0, 1)
                c = mix(c, rgb("cf5d63")[None], step(0.18, 0.45, nail))
            for k in knuckles:
                c = mix(c, rgb("dd7d72")[None], 0.4 * blob(v, k - curl * 0.009, 0.008))
            return c

        add(label + " arm", am, col_arm, 0.8)

    # --- hair
    hr = mesh(hair_sdf, (-0.19, 1.31, -0.17), (0.19, 1.71, 0.135), 0.0022, 100000, "hair", 0.00025, 60)

    def col_hair(v, n):
        c = paint(v, n, "42202a", "84432d", "c8773e", (0.006, 0.060, 0.006), 0.22, 0.055, 5)
        band = np.exp(-((v[:, 1] - 1.632 - 0.010 * vnoise(v * V(110, 30, 110), 8)) / 0.011) ** 2)
        streak = step(-0.1, 0.55, vnoise(v * V(230, 24, 230), 9))
        fine = vnoise(v * V(420, 22, 420), 19)
        c = c * (1 + 0.17 * fine[:, None])
        c = mix(c, rgb("e39a52")[None], 0.60 * band * streak * np.clip(n @ LIGHT + 0.35, 0, 1))
        ends = step(1.45, 1.36, v[:, 1])
        return mix(c, rgb("a4592f")[None], 0.30 * ends)

    add("hair", hr, col_hair, 0.9)

    # --- brows, one lifted for a bit of mischief
    for s, lift in ((1, 0.0038), (-1, 0.0)):
        pts, rad = [], []
        for t in np.linspace(0, 1, 9):
            x = s * (0.0125 + 0.040 * t)
            y = 1.5665 + 0.0068 * np.sin(np.pi * min(t * 0.78, 1)) - 0.0042 * t ** 3 + lift * 0.75 * np.sin(np.pi * t * 0.9)
            r = 0.0027 * (1 - 0.72 * t ** 1.6)
            pts.append(V(x, y, surface_z(head_sdf, x, y) - r * 0.25))
            rad.append(r)
        xs = sorted((s * 0.006, s * 0.062))
        bm = mesh(lambda p: chain(p, pts, rad, 0.002), (xs[0], 1.545, 0.04), (xs[1], 1.595, 0.11),
                  0.0007, 2200, "brow", occlude=False)
        add("brow", bm, lambda v, n: paint(v, n, "3c1a18", "743d2b", "a35c38", (0.002, 0.004, 0.002), 0.3, 0.08, 6), 0.3)

    # --- upper lashes with a flick
    for s in (-1, 1):
        pts, rad = [], []
        R = EYE_R + 0.0046
        for u in np.linspace(-EYE_W * 0.86, EYE_W * 0.98, 11):
            w = EYE_TOP * (1 - (u / EYE_W) ** 2) + 0.0005
            dy = w + 0.11 * u
            z = EYE[s][2] + np.sqrt(max(R * R - u * u - dy * dy, 1e-8))
            pts.append(V(EYE[s][0] + s * u, EYE[s][1] + dy, z))
            rad.append(0.0007 + 0.0011 * np.clip((u + EYE_W) / (2 * EYE_W), 0, 1))
        last = pts[-1]
        pts.append(last + V(s * 0.0048, 0.0036, -0.0022))
        rad.append(0.0003)
        lo = np.min(pts, 0) - 0.004
        hi = np.max(pts, 0) + 0.004
        lm = mesh(lambda p: chain(p, pts, rad), lo, hi, 0.00055, 2000, "lash", occlude=False)
        add("lash", lm, lambda v, n: np.tile(rgb("2b1216"), (len(v), 1)), 0.0)

    # --- lips with a small lopsided smile
    def mouth_line(x):
        t = x / 0.0235
        return 1.4705 + 0.0086 * t * t + 0.0018 * np.clip(t, 0, 1) ** 2

    def lip_curve(kind):
        pts, rad = [], []
        for x in np.linspace(-0.0248, 0.0248, 19):
            t = x / 0.0252
            k = max(1 - t * t, 0)
            if kind == "up":
                r = 0.0007 + 0.0029 * k ** 0.8
                y = mouth_line(x) + r * 0.78 + 0.0012 * np.exp(-((abs(x) - 0.0062) / 0.004) ** 2) - 0.0008 * np.exp(-(x / 0.003) ** 2)
                z = surface_z(head_sdf, x, y) - r * 0.30
            else:
                r = 0.0007 + 0.0040 * k
                y = mouth_line(x) - r * 0.90
                z = surface_z(head_sdf, x, y) - r * 0.42
            pts.append(V(x, y, z))
            rad.append(r)
        return pts, rad

    up, lowr = lip_curve("up"), lip_curve("low")

    def lips_sdf(p):
        return smin(chain(p, *up, 0.0015), chain(p, *lowr, 0.0015), 0.0016)

    lm = mesh(lips_sdf, (-0.032, 1.452, 0.045), (0.032, 1.494, 0.105), 0.0007, 6000, "lips", occlude=False)

    def col_lips(v, n):
        c = paint(v, n, "8c3442", "c45a5e", "ee8d86", (0.005, 0.0035, 0.005), 0.18, 0.04, 7)
        upper = v[:, 1] > mouth_line(v[:, 0])
        c[upper] *= V(0.88, 0.80, 0.82)
        line = np.exp(-((v[:, 1] - mouth_line(v[:, 0])) / 0.0009) ** 2)
        c = mix(c, rgb("5a1c28")[None], line)
        return mix(c, rgb("ffc2b4")[None], 0.55 * blob(v, V(0.004, 1.4655, 0.090), V(0.006, 0.0022, 0.02)))

    add("lips", lm, col_lips, 0.25)

    # --- clothes
    jf = jacket_sdf_factory()
    jm = mesh(jf, (-0.33, 0.99, -0.14), (0.33, 1.43, 0.135), 0.0022, 70000, "jacket", 0.0014, 42)

    def col_jacket(v, n):
        c = paint(v, n, "2b3a66", "4f7ba3", "8fbccb", (0.013, 0.048, 0.016), 0.22, 0.040, 11)
        y, x = v[:, 1], np.abs(v[:, 0])
        o = jacket_opening(y)
        front = v[:, 2] > 0.02
        stitch = (np.abs(y - 1.292) < 0.0016) & (x < 0.155)
        stitch |= (np.abs(y - 1.143) < 0.0015) & (x < 0.150)
        stitch |= (np.abs(x - o - 0.016) < 0.0015) & front & (y < 1.29) & (y > 1.145)
        stitch |= (np.abs(y - 1.2385) < 0.0013) & (x > 0.072) & (x < 0.119) & front
        dash = np.sin((x + y) * 1400) > -0.35
        c[stitch & dash] = rgb("e2a85a")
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
        c = paint(v, n, "a5562a", "e6a231", "ffd363", (0.012, 0.044, 0.016), 0.18, 0.030, 14)
        rib = (v[:, 1] > 1.33) & (np.sin(v[:, 0] * 1500) > 0.3)
        c[rib] *= 0.91
        return c

    add("top", tm, col_top)

    tr = mesh(trousers_sdf, (-0.20, 0.10, -0.15), (0.20, 1.11, 0.12), 0.0028, 40000, "trousers", 0.0012, 30)

    def col_trousers(v, n):
        c = paint(v, n, "3d4338", "737b45", "a9ab66", (0.017, 0.085, 0.022), 0.18, 0.028, 15)
        y, x = v[:, 1], np.abs(v[:, 0])
        cx = np.interp(y, [0.10, 0.50, 0.72, 0.92], [0.104, 0.096, 0.090, 0.078])
        crease = np.exp(-((x - cx) / 0.0028) ** 2) * ((v[:, 2] > 0.02) & (y < 0.90))
        c = mix(c, rgb("b9b873")[None], 0.55 * crease)
        stitch = ((np.abs(y - 1.064) < 0.0015) | (np.abs(y - 0.135) < 0.0016)) & (np.sin((x + v[:, 2]) * 1400) > -0.3)
        c[stitch] = rgb("d3b46a")
        fly = (np.abs(v[:, 0] - 0.012) < 0.0015) & (v[:, 2] > 0.03) & (y > 0.945) & (y < 1.065)
        c[fly] *= 0.6
        return c

    add("trousers", tr, col_trousers)

    zb = surface_z(trousers_sdf, 0.0, 1.080)
    c0 = V(0, 1.080, zb + 0.001)
    bm = mesh(lambda p: sphere(p, c0, 0.0068), c0 - 0.011, c0 + 0.011, 0.0009, 600, "waist button", occlude=False)
    add("waist button", bm, lambda v, n: paint(v, n, "6e3f22", "cf9a45", "ffe09a", (0.004,) * 3, 0.1, 0.02, 13), 0.2)

    for s, label in ((1, "left"), (-1, "right")):
        xs = sorted((s * 0.03, s * 0.20))
        sm = mesh(shoe_sdf(s), (xs[0], -0.004, -0.12), (xs[1], 0.18, 0.19), 0.0018, 15000, label + " shoe", 0.0004, 60)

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
        gaze = V(-s * 0.035, -0.01, 1.0)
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

        def col(v_, n, th=th_of):
            d = v_ - EYE[s]
            ix, iy = d @ side / EYE_R, d @ up_ / EYE_R
            c = np.tile(rgb("f6eee6"), (len(v_), 1))
            c = mix(c, rgb("c9a7a8")[None], step(0.62, 1.15, th))
            a = np.arctan2(iy, ix)
            fibres = vnoise(np.stack([np.cos(a) * 14, np.sin(a) * 14, th * 8], 1).astype(np.float32), 20)
            iris = mix(rgb("3c2216")[None], rgb("8d5524")[None], step(0.22, 0.46, th))
            iris = mix(iris, rgb("d99a45")[None], step(0.004, -0.085, iy) * step(0.20, 0.36, th))
            iris = iris * (1 + 0.22 * fibres[:, None])
            iris = mix(iris, rgb("23100e")[None], step(0.47, 0.555, th))
            iris = mix(iris, rgb("120808")[None], step(0.265, 0.235, th))
            m = th < 0.575
            c[m] = iris[m]
            lidshade = step(0.02, 0.45, iy)
            return c * (1 - 0.34 * lidshade[:, None])

        add("eye", (v, fc), col, 0.0)
        for off, r in ((V(-0.0038, 0.0035, 0), 0.0022), (V(0.0031, -0.0033, 0), 0.0010)):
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
        if name in ("head", "hair", "brow", "lash", "lips", "eye", "glint", "earring"):
            pivot = V(0, 1.425, -0.014)
            w = step(1.385, 1.455, v[:, 1])[:, None] if name == "head" else 1.0
            v = (v + (v - pivot) * (HEAD_SCALE - 1) * w).astype(np.float32)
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
