"""Female external genitalia as a sculpted height-field patch on the body's pubic
region: mons, labia majora, labia minora, clitoral hood, vestibule, fourchette.

Hand-written like organ_gen.py, so the anatomy entry carries no third-party
licence. It is a closed solid (front surface + buried back plate + rim), which
reads as relief on the skin without a boolean fuse - fusing would drop
TEXCOORD_0 and with it the MakeHuman skin map.

The front surface is  z = body_surface(y) + h(x, y)  over an almond-shaped
domain, so the patch hugs the belly curve and its rim fades to zero slope where
it meets the skin. Proportions follow the scanned reference in /tmp/insp/vulva.png
(56 mm wide, 84 mm tall, widest just below mid-height).

    python3 tools/vulva_gen.py --body /tmp/woman-base-raw.glb --out /tmp/vulva.glb \
        --preview /tmp/vulva-prev
"""

import argparse
import numpy as np

import meshkit as mk

# half-extents of the almond domain
A, B = 0.0285, 0.0420
# gaussian features on the height field: (x, y, sx, sy, amplitude); y is up the body
RIDGES = [
    (0.0145, -0.004, 0.0092, 0.0250, 0.0105),   # labium majus
    (-0.0145, -0.004, 0.0092, 0.0250, 0.0105),
    (0.0062, 0.000, 0.0046, 0.0195, 0.0070),    # labium minus
    (-0.0062, 0.000, 0.0046, 0.0195, 0.0070),
    (0.000, 0.0255, 0.0075, 0.0080, 0.0080),    # clitoral hood / glans
    (0.000, -0.0375, 0.0100, 0.0075, 0.0050),   # posterior fourchette
]
CLEFT = (0.0046, 0.0060)   # (lateral sigma, how much lower the cleft sits)


def height(x, y):
    """Height field over the almond domain (metres, 0 at the rim)."""
    r2 = (x / A) ** 2 + (y / B) ** 2
    h = np.zeros_like(x)
    for cx, cy, sx, sy, amp in RIDGES:
        h += amp * np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    # the vestibule sits between the inner lips: deeper, and closed over near the top
    cleft = CLEFT[1] * np.exp(-((x / CLEFT[0]) ** 2)) * np.clip((0.020 - y) / 0.030, 0.0, 1.0)
    h -= cleft
    h *= np.clip(1.0 - r2, 0.0, 1.0) ** 2.0          # fade to a tangent rim
    return h


def surface_z(pts, y_lo, y_hi, half_x=0.03):
    """Front-most midline z of the body sampled along the pubic band."""
    ys = np.arange(y_lo, y_hi, 0.004)
    zs = []
    for y in ys:
        for w in (half_x, 2 * half_x):
            m = (np.abs(pts[:, 0]) < w) & (np.abs(pts[:, 1] - y) < 0.012)
            if m.sum() >= 4:
                zs.append(pts[m][:, 2].max())
                break
        else:
            zs.append(np.nan)
    zs = np.asarray(zs)
    good = ~np.isnan(zs)
    if good.sum() < 3:
        raise SystemExit("no midline surface in the pubic band; widen --band")
    return ys, np.interp(ys, ys[good], zs[good])


def shell(x_lim, y_lim, scale, sink, proud=0.0, nx=56, ny=56):
    """Closed patch solid: a rect grid clipped to the almond domain, extruded back.

    Front surface at z = height(x, y), a back plate `sink` behind it, and a rim quad
    on every cell edge that has no kept neighbour - which is what makes the solid
    watertight by construction rather than by luck.
    """
    xs = np.linspace(-x_lim, x_lim, nx + 1) * scale
    ys = np.linspace(-y_lim, y_lim, ny + 1) * scale
    inside = np.zeros((nx + 1, ny + 1), dtype=bool)
    for i in range(nx + 1):
        for j in range(ny + 1):
            inside[i, j] = (xs[i] / (A * scale)) ** 2 + (ys[j] / (B * scale)) ** 2 <= 1.0
    kept = np.zeros((nx, ny), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            kept[i, j] = inside[i, j] and inside[i + 1, j] and inside[i, j + 1] and inside[i + 1, j + 1]
    node, pts = -np.ones((nx + 1, ny + 1), dtype=np.int64), []
    for i in range(nx + 1):
        for j in range(ny + 1):
            if not inside[i, j]:
                continue
            node[i, j] = len(pts) // 2      # front/back twin pair
            h = height(np.array([xs[i]]), np.array([ys[j]]))[0] * scale + proud
            pts.append([xs[i], ys[j], h])
            pts.append([xs[i], ys[j], -sink * scale])
    pts = np.asarray(pts, dtype=np.float64)

    def rim(tris, p, q, outward):
        v, down = pts[q] - pts[p], np.array([0.0, 0.0, -1.0])
        if np.dot(np.cross(v, down), outward) < 0:
            p, q = q, p
        tris += [(p, q, q + 1), (p, q + 1, p + 1)]

    tris = []
    sides = ((-1, 0, (0.0, -1.0, 0.0)), (1, 0, (0.0, 1.0, 0.0)),
             (0, -1, (-1.0, 0.0, 0.0)), (0, 1, (1.0, 0.0, 0.0)))
    for i in range(nx):
        for j in range(ny):
            if not kept[i, j]:
                continue
            a, b = node[i, j] * 2, node[i + 1, j] * 2
            c, d = node[i, j + 1] * 2, node[i + 1, j + 1] * 2
            tris += [(a, b, d), (a, d, c)]                            # front, +z
            tris += [(a + 1, d + 1, b + 1), (a + 1, c + 1, d + 1)]    # back, -z
            corners = {(-1, 0): (node[i, j], node[i + 1, j]),
                       (1, 0): (node[i, j + 1], node[i + 1, j + 1]),
                       (0, -1): (node[i, j], node[i, j + 1]),
                       (0, 1): (node[i + 1, j], node[i + 1, j + 1])}
            for dj, di, outward in sides:
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny and kept[ni, nj]:
                    continue
                p, q = (2 * k for k in corners[(dj, di)])
                rim(tris, p, q, outward)
    return pts, np.asarray(tris, dtype=np.int64)


def place(pts, pts_local, crotch_y, ys, zs, lift):
    """Put the local patch onto the body: y up the figure, z off the skin curve."""
    out = pts_local.copy()
    y = out[:, 1] + crotch_y
    base = np.interp(y, ys, zs) + lift
    out[:, 0] += 0.0
    out[:, 1] = y
    out[:, 2] = base + out[:, 2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, help="body mesh used for placement")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crotch-fraction", type=float, default=0.486,
                    help="vulva centre height as a fraction of body height")
    ap.add_argument("--band", default="-0.080,+0.120", help="surface probe band (m)")
    ap.add_argument("--scale", type=float, default=1.0, help="anatomy size multiplier")
    ap.add_argument("--lift", type=float, default=-0.003,
                    help="metres the patch baseline sits under the probed skin surface")
    ap.add_argument("--sink", type=float, default=0.016, help="back-plate depth inside the body")
    ap.add_argument("--preview", default="", help="write body+anatomy GLB and render crops")
    args = ap.parse_args()

    pts, body_tris = mk.load(args.body)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    height_m = hi[1] - lo[1]
    crotch_y = lo[1] + args.crotch_fraction * height_m
    y_lo, y_hi = [crotch_y + float(v) for v in args.band.split(",")]
    ys, zs = surface_z(pts, y_lo, y_hi)
    print(f"body {height_m:.3f} m tall; vulva centre y {crotch_y:.3f} m; "
          f"skin surface there z {np.interp(crotch_y, ys, zs):.3f} m")

    prims = []
    for name, (xl, yl), proud, colour in (
            ("vulva", (A * 1.02, B * 1.02), 0.0, [0.66, 0.44, 0.39, 1.0]),
            ("vestibule", (0.0072, 0.0290), 0.0012, [0.45, 0.25, 0.24, 1.0])):
        p, t = shell(xl, yl, args.scale, args.sink, proud)
        p = place(pts, p, crotch_y, ys, zs, args.lift)
        e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        print(f"{name}: {len(p)} verts {len(t)} tris; y {p[:, 1].min():.3f}..{p[:, 1].max():.3f} "
              f"m, z {p[:, 2].min():.3f}..{p[:, 2].max():.3f} m, "
              f"open edges {int((counts == 1).sum())}, over-shared {int((counts > 2).sum())}")
        prims.append({"positions": p, "indices": t, "normals": mk.vertex_normals(p, t),
                      "name": name, "baseColor": colour, "roughness": 0.5,
                      "doubleSided": False})
    mk.write_glb(args.out, prims)
    print("written", args.out)

    if args.preview:
        body = {"positions": pts, "indices": body_tris, "name": "body",
                "baseColor": [0.76, 0.57, 0.46, 1.0], "roughness": 0.6}
        prev = "/tmp/vulva-preview.glb"
        mk.write_glb(prev, [body] + prims)
        z0 = float(np.interp(crotch_y, ys, zs))
        for view, size, span in (("front", 640, 0.34), ("side", 640, 0.34), ("front", 640, 0.13)):
            mk.render(prev, f"{args.preview}-{view}-{span}", view=view, size=size,
                      centre=(0.0, crotch_y + 0.005, z0 + 0.01), span=span)
        print("previews written from", prev)


if __name__ == "__main__":
    main()
