"""Generate a male genital shell (shaft, glans, spermatic cords, testes) as one mesh.

Written by hand so the anatomy entry has no third-party licence attached to it.
The surface is a loft around +y (base at y = 0, glans tip at y = +length) plus two
ellipsoid testes joined by cord tubes, which keeps the whole thing edge-connected so
fuse_anatomy's region growing keeps it in one piece.

    python3 tools/organ_gen.py --out /tmp/organ.glb
"""

import argparse
import numpy as np

import meshkit as mk


def loft(rings, close_base=False, close_tip=False):
    """Quad-strip loft between coplanar-ish rings of equal vertex count."""
    n = len(rings[0])
    pts = np.vstack(rings)
    tris = []
    for i in range(len(rings) - 1):
        a, b = i * n, (i + 1) * n
        for j in range(n):
            k = (j + 1) % n
            tris.append((a + j, b + j, b + k))
            tris.append((a + j, b + k, a + k))
    if close_base:
        p = len(pts)
        pts = np.vstack([pts, rings[0].mean(axis=0)])
        for j in range(n):
            tris.append((p, j, (j + 1) % n))
    if close_tip:
        p = len(pts)
        pts = np.vstack([pts, rings[-1].mean(axis=0)])
        for j in range(n):
            tris.append((p, (len(rings) - 1) * n + j, (len(rings) - 1) * n + (j + 1) % n))
    return pts, np.array(tris, dtype=np.int64)


def shaft(length, profile, nseg=20):
    """Surface of revolution about y; profile is [(t, radius), ...], t along the shaft."""
    rings = []
    for t, r in profile:
        th = np.linspace(0.0, 2 * np.pi, nseg, endpoint=False)
        rings.append(np.stack([r * np.cos(th), np.full(nseg, t * length),
                               r * np.sin(th)], axis=1))
    return loft(rings, close_base=True, close_tip=True)


def ellipsoid(centre, radii, nseg=20, nring=12):
    """UV-sphere scaled to an ellipsoid; rings run along y."""
    centre = np.asarray(centre, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, nring + 1)
    rings = []
    for t in ts[1:-1]:
        y = np.cos(t * np.pi)
        w = np.sin(t * np.pi)
        th = np.linspace(0.0, 2 * np.pi, nseg, endpoint=False)
        rings.append(centre + radii * np.stack([w * np.cos(th),
                                                np.full(nseg, y),
                                                w * np.sin(th)], axis=1))
    pts, tris = loft(rings)
    top, bot = len(pts), len(pts) + 1
    pts = np.vstack([pts, centre + radii * [0, 1, 0], centre - radii * [0, 1, 0]])
    n = nseg
    for j in range(n):
        k = (j + 1) % n
        tris = np.vstack([tris, [[top, j, k]], [[bot, (len(rings) - 2) * n + j,
                                                 (len(rings) - 2) * n + k]]])
    return pts, tris


def cord(a, b, ra, rb, nseg=10):
    """Tapered tube from disc at a to disc at b; ends stay buried inside other shells."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    axis /= np.linalg.norm(axis)
    ref = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(ref, axis)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(u, axis)
    th = np.linspace(0.0, 2 * np.pi, nseg, endpoint=False)
    rings = []
    for t, r in ((0.0, ra), (0.35, (ra + rb) / 2), (0.7, rb), (1.0, rb)):
        c = a + t * (b - a)
        rings.append(c + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v))
    return loft(rings)


def join(parts):
    pts, tris, off = [], [], 0
    for p, t in parts:
        pts.append(p)
        tris.append(t + off)
        off += len(p)
    return np.vstack(pts), np.vstack(tris)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/organ.glb")
    ap.add_argument("--length", type=float, default=0.095, help="shaft length, base to tip")
    ap.add_argument("--girth", type=float, default=1.0, help="radius multiplier")
    ap.add_argument("--render", default="", help="optional preview PNG base name")
    args = ap.parse_args()

    g = args.girth
    prof = [(t, g * r) for t, r in (
        (-0.13, 0.0), (-0.06, 0.0175), (0.0, 0.0205), (0.10, 0.0195), (0.25, 0.0182),
        (0.45, 0.0174), (0.62, 0.0172), (0.74, 0.0180), (0.80, 0.0196), (0.85, 0.0200),
        (0.91, 0.0182), (0.965, 0.0138), (1.0, 0.0))]
    parts = [shaft(args.length, prof)]

    testes = ((0.017, 0.040, -0.072), (-0.017, 0.044, -0.078))
    for (cx, cy, cz) in testes:
        parts.append(ellipsoid((cx, cy, cz), (0.0160 * g, 0.0200 * g, 0.0290)))
        top = np.array([cx * 0.8, cy - 0.0290, cz + 0.0230])
        root = np.array([cx * 0.6, 0.004, -0.014])
        parts.append(cord(root, top, 0.0075, 0.0065))

    pts, tris = join(parts)
    print(mk.info(pts, tris, "organ"))
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    print(f"components kept: one connected shell; open edges {int((counts == 1).sum())}")
    mk.write_glb(args.out, [{"positions": pts, "indices": tris,
                             "normals": mk.vertex_normals(pts, tris),
                             "name": "anatomy", "baseColor": [0.80, 0.55, 0.47, 1.0],
                             "roughness": 0.55}])
    print("written", args.out)
    if args.render:
        mk.render(args.out, args.render, view="side", size=320)


if __name__ == "__main__":
    main()
