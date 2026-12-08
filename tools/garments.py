"""Fitted garment shells lofted from the body's exact horizontal cross-sections.

Each level of a band is the plane section of the body mesh at that height: the
largest closed loop (so A-pose arms and hair are ignored), resampled to NA radii
around its own centre, smoothed, then pushed outward by `ease` (+ `flare` toward
the hem). Consecutive rings are quad-stripped into one open tube drawn
double-sided, so fabric hugs the figure without a boolean and without touching
the body's UVs.

Band heights are fractions of body height; measure them with --probe:

    python3 tools/garments.py --body /tmp/woman-base-raw.glb --probe
    python3 tools/garments.py --body /tmp/woman-base-raw.glb --out /tmp/garments.glb \
        --garment top=0.600,0.700:ease=0.008:colour=0.10,0.10,0.13 \
        --garment skirt=0.460,0.600:ease=0.010:flare=0.022:colour=0.15,0.19,0.26 \
        --preview /tmp/garments-prev
"""

import argparse
import numpy as np

import meshkit as mk

NA = 56                                      # ring vertices / angular bins
KERNEL = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
EDGES = ((0, 1), (1, 2), (2, 0))


def crossing_segments(pts, tris, y):
    """Segment endpoints where the mesh crosses the plane y = const."""
    p = pts[tris]
    d = p[:, :, 1] - y
    side = d > 0
    hits = np.zeros(p.shape)
    count = np.zeros(p.shape[:2], dtype=np.int8)
    for a, b in EDGES:
        flip = np.flatnonzero(side[:, a] != side[:, b])
        if not len(flip):
            continue
        da, db = d[flip, a], d[flip, b]
        t = da / (da - db)
        q = p[flip, a] + (p[flip, b] - p[flip, a]) * t[:, None]
        hits[flip, a], hits[flip, b] = q, q
        count[flip, a] += 1
    keep = count.sum(axis=1) == 2                       # exactly two crossings = one segment
    if not keep.any():
        return np.zeros((0, 3)), np.zeros((0, 3))
    pairs = np.array([np.flatnonzero(row) for row in count[keep]], dtype=np.int64)
    both = hits[keep][np.arange(len(pairs))[:, None], pairs]
    return both[:, 0, :], both[:, 1, :]


def chain(P, Q):
    """Join crossing segments into loops; returns (points, is_closed) per loop."""
    def key(v):
        return (round(float(v[0]) * 1e5), round(float(v[2]) * 1e5))

    adj, used, loops = {}, np.zeros(len(P), dtype=bool), []
    for i in range(len(P)):
        adj.setdefault(key(P[i]), []).append((i, Q[i]))
        adj.setdefault(key(Q[i]), []).append((i, P[i]))
    for start in range(len(P)):
        if used[start]:
            continue
        used[start] = True
        loop = [P[start], Q[start]]
        tail, closed = key(Q[start]), False
        while True:
            pick = next(((i, other) for i, other in adj.get(tail, []) if not used[i]), None)
            if pick is None:
                break
            used[pick[0]] = True
            loop.append(pick[1])
            tail = key(pick[1])
            if tail == key(P[start]):
                closed = True
                break
        loops.append((np.asarray(loop, dtype=np.float64), closed))
    return loops


def contour(pts, tris, y):
    """Silhouette radius per angular bin at height y, from the largest section loop."""
    P, Q = crossing_segments(pts, tris, y)
    if not len(P):
        return None
    best, best_area = None, 0.0
    for loop, closed in chain(P, Q):
        if len(loop) < 8:
            continue
        x, z = loop[:, 0], loop[:, 2]
        area = 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))
        if area > best_area:
            best, best_area = (loop, closed), area
    if best is None:
        return None
    loop, closed = best
    centre = np.array([loop[:, 0].mean(), y, loop[:, 2].mean()])
    vx, vz = loop[:, 0] - centre[0], loop[:, 2] - centre[2]
    r, th = np.hypot(vx, vz), np.arctan2(vz, vx)
    order = np.argsort(th)
    th_s, r_s = th[order], r[order]
    ang = (np.arange(NA) + 0.5) * 2 * np.pi / NA - np.pi
    radii = np.interp(ang, np.concatenate([th_s - 2 * np.pi, th_s, th_s + 2 * np.pi]),
                      np.concatenate([r_s, r_s, r_s]))
    for _ in range(2):                                  # circular low-pass
        radii = sum(np.roll(radii, k) * w for k, w in zip(range(-2, 3), KERNEL)) / KERNEL.sum()
    return centre, radii, len(loop), closed, best_area


def loft(body_pts, body_tris, y0, y1, ease, flare, nb=24):
    """Open tube between two heights; `flare` widens the lower end."""
    rings = []
    for i in range(nb):
        t = i / (nb - 1)
        y = y1 + (y0 - y1) * t
        got = contour(body_pts, body_tris, y)
        if got is None:
            raise SystemExit(f"no body section at y={y:.3f} m; move the band")
        centre, radii, _, _, _ = got
        offset = ease + flare * t ** 1.3
        a = np.arange(NA) * 2 * np.pi / NA
        rings.append(np.column_stack([centre[0] + (radii + offset) * np.cos(a),
                                      np.full(NA, y),
                                      centre[2] + (radii + offset) * np.sin(a)]))
    pts = np.vstack(rings)
    tris = []
    for i in range(nb - 1):
        b, c = i * NA, (i + 1) * NA
        for j in range(NA):
            k = (j + 1) % NA
            tris.append((b + j, c + k, b + k))
            tris.append((b + j, c + j, c + k))
    return pts, np.asarray(tris, dtype=np.int64)


def parse_garment(spec):
    band, *opts = spec.split(":")
    name, ys = band.split("=")
    g = {"name": name, "ease": 0.008, "flare": 0.0, "colour": [0.25, 0.25, 0.28, 1.0],
         "roughness": 0.72}
    for opt in opts:
        key, val = opt.split("=")
        if key == "colour":
            g["colour"] = [float(v) for v in val.split(",")] + [1.0]
        elif key in ("ease", "flare", "roughness"):
            g[key] = float(val)
        else:
            raise SystemExit(f"unknown garment option {key!r}")
    f0, f1 = [float(v) for v in ys.split(",")]
    return g, f0, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--garment", action="append", default=[],
                    help="NAME=Y0,Y1:ease=..:flare=..:colour=r,g,b:roughness=.. "
                         "(heights as fractions of body height)")
    ap.add_argument("--probe", action="store_true", help="print section sizes per height and exit")
    ap.add_argument("--preview", default="", help="write body+garments GLB and render it")
    args = ap.parse_args()

    pts, body_tris = mk.load(args.body)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    h = hi[1] - lo[1]
    if args.probe:
        for frac in np.arange(0.30, 0.92, 0.02):
            got = contour(pts, body_tris, lo[1] + frac * h)
            if got is None:
                print(f"{frac:.3f}: no section")
                continue
            centre, radii, n, closed, area = got
            print(f"{frac:.3f} y={centre[1]:.3f} m  loop {n} pts closed={closed} "
                  f"area {area:.4f} m2  x {-radii.max():+.3f} r_max {radii.max():.3f} "
                  f"r_min {radii.min():.3f}  front {radii[NA // 4]:.3f} back {radii[3 * NA // 4]:.3f}")
        return

    prims = []
    for spec in args.garment:
        g, f0, f1 = parse_garment(spec)
        p, t = loft(pts, body_tris, lo[1] + f0 * h, lo[1] + f1 * h, g["ease"], g["flare"])
        print(f"{g['name']}: {len(p)} verts {len(t)} tris, y {p[:, 1].min():.3f}..{p[:, 1].max():.3f} m, "
              f"x span {p[:, 0].max() - p[:, 0].min():.3f} m, "
              f"z span {p[:, 2].max() - p[:, 2].min():.3f} m")
        prims.append({"positions": p, "indices": t, "normals": mk.vertex_normals(p, t),
                      "name": g["name"], "baseColor": g["colour"],
                      "roughness": g["roughness"], "doubleSided": True})
    if not prims:
        raise SystemExit("no --garment given (or use --probe)")
    if args.out:
        mk.write_glb(args.out, prims)
        print("written", args.out)
    if args.preview:
        body = {"positions": pts, "indices": body_tris, "name": "body",
                "baseColor": [0.76, 0.57, 0.46, 1.0], "roughness": 0.6}
        prev = "/tmp/garments-preview.glb"
        mk.write_glb(prev, [body] + prims)
        for view in ("front", "side"):
            mk.render(prev, f"{args.preview}-{view}", view=view, size=560)
        print("previews from", prev)


if __name__ == "__main__":
    main()
