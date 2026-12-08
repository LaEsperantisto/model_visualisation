"""Give a body mesh the external anatomy of an anatomical part scan.

The part scan (a medical pelvis model with penis/scrotum, or a vulva model) supplies
shape only: its block of surrounding tissue is cropped away, leaving the protruding
surface, which is then

  1. re-anchored along the protrusion axis so its base ring lands on the body surface,
  2. grown into the body: the body's groin surface is pulled inward onto the part sheet
     wherever the part sticks out, blended by distance,
  3. welded to the body: the part sheet is pulled onto the body surface along the
     intersection band, so the anatomy leaves the body tangentially instead of meeting
     it at a lip,
  4. relaxed with a combined Laplacian over both sheets' graphs plus cross edges, which
     smooths the seam without shrinking the scanned shape.

The two sheets stay ~2 mm apart so nothing z-fights, and the anatomy reads as one
continuous surface in the viewer. Output is a GLB with body and anatomy as primitives.

  python3 tools/fuse_anatomy.py --body models/man-base.glb --part pelvis.stl \
      --out models/man-anatomical.glb --preview-dir /tmp/fuse
"""
import argparse
import pathlib
import time

import numpy as np

import meshkit as mk

T0 = time.perf_counter()


def tick(label):
    print(f"  .. {label} @ {time.perf_counter() - T0:6.1f}s", flush=True)


# ------------------------------------------------------------------ spatial index

class TriGrid:
    def __init__(self, pts, cell):
        self.cell = float(cell)
        self.buckets = {}
        pts = np.asarray(pts)
        if pts.ndim == 3:
            pts = pts.mean(axis=1)
        key = np.floor(pts / self.cell).astype(np.int64)
        for i, k in enumerate(key):
            self.buckets.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(i)
        self.memo = {}

    def cells(self, key, rings):
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        out = []
        for dx in range(-rings, rings + 1):
            for dy in range(-rings, rings + 1):
                for dz in range(-rings, rings + 1):
                    out.extend(self.buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ()))
        arr = np.asarray(out, dtype=np.int64)
        self.memo[key] = arr
        return arr

    def near(self, p, rings=2):
        c = np.floor(np.asarray(p) / self.cell).astype(np.int64)
        return self.cells((int(c[0]), int(c[1]), int(c[2])), rings)


class VertGrid(TriGrid):
    """Same cell lookup, for points."""


# ------------------------------------------------------------------ closest point

def closest_on(p, a, b, c):
    """Ericson's closest point on each triangle, vectorised over M triangles."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    q = a.copy()
    done = (d1 <= 0) & (d2 <= 0)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    m = ~done & (d3 >= 0) & (d4 <= d3)
    q[m] = b[m]
    done |= m
    vc = d1 * d4 - d3 * d2
    m = ~done & (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = np.clip(d1 / np.where((d1 - d3) == 0, 1e-12, d1 - d3), 0, 1)
    q[m] = a[m] + t[m, None] * ab[m]
    done |= m
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    m = ~done & (d6 >= 0) & (d5 <= d6)
    q[m] = c[m]
    done |= m
    vb = d5 * d2 - d1 * d6
    m = ~done & (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    w = np.clip(d2 / np.where((d2 - d6) == 0, 1e-12, d2 - d6), 0, 1)
    q[m] = a[m] + w[m, None] * ac[m]
    done |= m
    va = d3 * d6 - d5 * d4
    m = ~done & (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    den = np.where(((d4 - d3) + (d5 - d6)) == 0, 1e-12, (d4 - d3) + (d5 - d6))
    w = np.clip((d4 - d3) / den, 0, 1)
    q[m] = b[m] + w[m, None] * (c[m] - b[m])
    m = ~done
    den = np.where((va + vb + vc) == 0, 1e-12, va + vb + vc)
    tv, tw = vb / den, vc / den
    q[m] = a[m] + tv[m, None] * ab[m] + tw[m, None] * ac[m]
    return q


def face_normals(pts, tris):
    tri = np.asarray(pts)[np.asarray(tris)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def orient_outward(pts, tris):
    """Make winding consistent over shared edges, then point it away from the bbox centre.

    Scanned meshes (STL) often carry per-facet winding; neighbours then have opposite
    normals, which breaks every normal-based test downstream.
    """
    n = len(tris)
    first = {}
    adj = [[] for _ in range(n)]
    for t, tri in enumerate(tris):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for x, y in ((a, b), (b, c), (c, a)):
            k = (x, y) if x < y else (y, x)
            s = 1 if x < y else -1
            other = first.get(k)
            if other is None:
                first[k] = (t, s)
            else:
                u, su = other
                same = s == su          # neighbours must cross a shared edge oppositely
                adj[t].append((u, same))
                adj[u].append((t, same))
    flip = np.full(n, -1, dtype=np.int8)
    for start in range(n):
        if flip[start] != -1:
            continue
        flip[start] = 0
        stack = [start]
        while stack:
            t = stack.pop()
            for u, same in adj[t]:
                if flip[u] == -1:
                    flip[u] = flip[t] ^ int(same)
                    stack.append(u)
    tris = np.array(tris, copy=True)
    m = flip.astype(bool)
    tris[m] = tris[m][:, ::-1]
    return orient_global(pts, tris)


def orient_global(pts, tris):
    """Flip the whole shell if its winding points inward."""
    tri = pts[tris]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    faces_out = ((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
                 * (tri.mean(axis=1) - centre)).sum(1) > 0
    return tris[:, ::-1] if faces_out.mean() < 0.5 else tris


def nearest_surface(verts, tri_pts, grid, fnorm, rings=2):
    """For each vertex: nearest surface point, that face's outward normal, distance.

    Queries sharing a grid cell share their candidate triangle set, which is tested
    for all of them in one vectorised pass.
    """
    verts = np.asarray(verts, dtype=np.float64)
    q = np.zeros_like(verts)
    n = np.zeros_like(verts)
    d = np.full(len(verts), np.inf)
    keys = np.floor(verts / grid.cell).astype(np.int64)
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(i)
    for key, idx in groups.items():
        cand = grid.cells(key, rings)
        if not len(cand):
            q[idx] = verts[idx]
            continue
        T = tri_pts[cand]
        P = verts[idx][:, None, :]
        cp = closest_on(P,
                        np.broadcast_to(T[None, :, 0], (len(idx), len(cand), 3)).copy(),
                        np.broadcast_to(T[None, :, 1], (len(idx), len(cand), 3)).copy(),
                        np.broadcast_to(T[None, :, 2], (len(idx), len(cand), 3)).copy())
        dd = np.linalg.norm(cp - P, axis=2)
        j = np.argmin(dd, axis=1)
        rows = np.arange(len(idx))
        q[idx] = cp[rows, j]
        d[idx] = dd[rows, j]
        n[idx] = fnorm[cand][j]
    return q, n, d


def signed(verts, q, n, d):
    """Signed distance to a surface: negative inside."""
    return np.where(((verts - q) * n).sum(1) < 0, -d, d)


def edges_of(tris):
    t = np.asarray(tris)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0).T


# ------------------------------------------------------------------ landmarks

def body_frame(pts, front=0, transverse=2):
    """Pubis point of an upright body mesh: the front of the pelvis, mid-height."""
    y = pts[:, 1]
    lo, hi = y.min(), y.max()
    H = hi - lo
    mid = 0.5 * (lo + hi)
    pelvis = (np.abs(pts[:, transverse]) < 0.06 * H) & (y < mid + 0.07 * H) & (y > mid - 0.10 * H)
    idx = int(np.argmax(np.where(pelvis, pts[:, front], -1e9)))
    return {"pubis": pts[idx].copy(), "height": H, "front": front, "transverse": transverse,
            "mid": mid}


def part_frame(pts):
    """Block axis, protrusion direction, droop direction, base point and shaft length."""
    ext = pts.max(axis=0) - pts.min(axis=0)
    axis = int(np.argmax(ext))
    other = [a for a in range(3) if a != axis]
    c = pts.mean(axis=0)
    rad = np.linalg.norm(pts[:, other] - c[other], axis=1)
    outer = pts[rad > np.percentile(rad, 90)]
    off = outer.mean(axis=0)[other] - c[other]
    dirp = np.zeros(3)
    dirp[other] = off / max(np.linalg.norm(off), 1e-9)
    root = c + dirp * float(np.median(rad[rad < np.percentile(rad, 60)]))
    depth = (pts - root) @ dirp
    L = float(depth.max())
    mid = pts[(depth > 0.35 * L) & (depth < 0.65 * L)]
    tip = pts[depth > 0.85 * L]
    droop = float(np.median(tip[:, axis]) - np.median(mid[:, axis])) if len(mid) and len(tip) else 0.0
    downv = np.zeros(3)
    downv[axis] = 1.0 if droop < 0 else -1.0
    return {"axis": axis, "dir": dirp, "down": downv, "root": root, "length": L,
            "droop": droop, "n_mid": len(mid), "n_tip": len(tip)}

def organ_frame(pts, shaft):
    """Frame for a standalone organ scan, whose long axis is the shaft itself.

    `shaft` is an axis letter, optionally suffixed '-' to put the tip on the other end.
    The droop direction comes from whatever mass hangs off the shaft (the scrotum).
    """
    a = "xyz".index(shaft[0].lower())
    d = np.zeros(3)
    d[a] = -1.0 if shaft.endswith("-") else 1.0
    tl = (pts - pts.mean(axis=0)) @ d
    L = float(tl.max() - tl.min())
    cap = tl > tl.max() - 0.012
    root = pts[cap].mean(axis=0) if cap.any() else pts.mean(axis=0)
    below = pts[tl < tl.max() - 0.85 * L]
    dn = np.zeros(3)
    if len(below) > 20:
        off = below.mean(axis=0) - root
        dn = off - (off @ d) * d
    if np.linalg.norm(dn) < 1e-6:
        others = [ax for ax in range(3) if ax != a]
        dn[others[int(np.argmax(np.ptp(pts[:, others], axis=0)))]] = -1.0
    dn /= np.linalg.norm(dn)
    return {"axis": a, "dir": d, "down": dn, "root": root, "span": L,
            "length": float(((pts - root) @ d).max()), "n_mid": int(cap.sum()),
            "organ": True}



def align(part_pts, pf, bf, target_length, tilt, scale=None):
    """Rotate the part's shaft onto the body's down-front direction, scale, move to the pubis."""
    front = np.zeros(3)
    front[bf["front"]] = 1.0
    down = np.array([0.0, -1.0, 0.0])
    e1 = pf["dir"] / np.linalg.norm(pf["dir"])
    e3 = pf["down"] - np.dot(pf["down"], e1) * e1
    e3 /= max(np.linalg.norm(e3), 1e-9)
    src = np.stack([e1, np.cross(e3, e1), e3])
    c, s = np.cos(tilt), np.sin(tilt)
    f1 = c * front + s * down
    f3 = down - np.dot(down, f1) * f1
    f3 /= max(np.linalg.norm(f3), 1e-9)
    tgt = np.stack([f1, np.cross(f3, f1), f3])
    R = tgt.T @ np.linalg.inv(src.T)
    scale = target_length / max(pf["length"], 1e-9) if scale is None else scale
    off = target_length if pf.get("organ") else 0.0
    return (part_pts - pf["root"]) @ R.T * scale + bf["pubis"] + off * f1, scale, f1


# ------------------------------------------------------------------ region growing

def largest_component(tris):
    """Mask of the biggest edge-connected group of triangles.

    Scanned surfaces have noisy facet normals, so the crop keeps whatever hangs off the
    body as one piece instead of growing across a dihedral limit.
    """
    first = {}
    pairs = []
    for t, tri in enumerate(tris):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for x, y in ((a, b), (b, c), (c, a)):
            k = (x, y) if x < y else (y, x)
            other = first.get(k)
            if other is None:
                first[k] = t
            else:
                pairs.append((other, t))
    par = np.arange(len(tris))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    roots = np.array([find(i) for i in range(len(tris))])
    return roots == int(np.argmax(np.bincount(roots)))


def inside_solid(pts, tri_pts, cell):
    """Ray-parity test along +x against a closed shell: odd crossings mean inside.

    Shell triangles are bucketed by their y/z footprint, so a query only tests the
    triangles that can cast a crossing onto its ray.
    """
    p = np.asarray(pts, dtype=np.float64)
    t = np.asarray(tri_pts, dtype=np.float64)
    yz = t[:, :, (1, 2)]
    lo = np.floor(yz.min(axis=1) / cell).astype(np.int64)
    hi = np.ceil(yz.max(axis=1) / cell).astype(np.int64)
    buckets = {}
    for j in range(len(t)):
        for cy in range(int(lo[j, 0]), int(hi[j, 0]) + 1):
            for cz in range(int(lo[j, 1]), int(hi[j, 1]) + 1):
                buckets.setdefault((cy, cz), []).append(j)

    keys = np.floor(p[:, (1, 2)] / cell).astype(np.int64)
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault((int(k[0]), int(k[1])), []).append(i)

    inside = np.zeros(len(p), dtype=bool)
    for (cy, cz), idx in groups.items():
        cand = buckets.get((cy, cz))
        if not cand:
            continue
        T = np.asarray(cand, dtype=np.int64)
        qy, qz, qx = p[idx, 1][:, None], p[idx, 2][:, None], p[idx, 0][:, None]
        hits = np.zeros((len(idx), len(T)), dtype=bool)
        for u, v in ((0, 1), (1, 2), (2, 0)):
            za, zb = t[T, u, 2][None, :], t[T, v, 2][None, :]
            dz = zb - za
            span = np.abs(dz) > 1e-15
            tpar = (qz - za) / np.where(span, dz, 1.0)
            y = t[T, u, 1][None, :] + tpar * (t[T, v, 1][None, :] - t[T, u, 1][None, :])
            x = t[T, u, 0][None, :] + tpar * (t[T, v, 0][None, :] - t[T, u, 0][None, :])
            hits |= span & ((za > qz) != (zb > qz)) & (y > qy) & (x > qx)
        inside[idx] = hits.sum(axis=1) % 2 == 1
    return inside


# ------------------------------------------------------------------ fusion

def fuse(bp, bt, pp, pt, bf, pf, args):
    bp, bt = mk.subdivide(bp, bt, args.subdiv)
    bp = mk.smooth(bp, bt, args.presmooth, 0.30)
    bf = body_frame(bp)
    tick("body refined")

    scale_in = args.part_scale if pf.get("organ") else None
    pp, scale, shaft = align(pp, pf, bf, args.length, args.tilt, scale_in)
    bt = orient_outward(bp, bt)
    pt = orient_outward(pp, pt)
    # ---- open the body where the part scan is buried inside it: one skin, no trapped sheet
    bc = bp[bt].mean(axis=1)
    lo, hi = pp.min(axis=0), pp.max(axis=0)
    near = np.where(np.linalg.norm(np.clip(bc, lo, hi) - bc, axis=1) < args.carve)[0]
    hole = inside_solid(bc[near], pp[pt], 0.010)
    keep = np.ones(len(bt), dtype=bool)
    keep[near[hole]] = False
    print(f"body skin carved: {int(hole.sum())} of {len(near)} body triangles "
          f"inside the part shell")
    fn_b0 = face_normals(bp, bt)
    body_grid0 = TriGrid(bp[bt], args.cell)     # intact skin: what the part pokes through
    bt_full = bt
    bt = bt[keep]
    fn_b = face_normals(bp, bt)
    body_grid = TriGrid(bp[bt], args.cell)
    tick("aligned, body carved")

    # ---- crop to the protruding anatomy: in the shaft's cone, outside the body, smooth
    cents = pp[pt].mean(axis=1)
    rel = cents - bf["pubis"]
    t_ax = rel @ shaft
    r_perp = np.linalg.norm(rel - t_ax[:, None] * shaft, axis=1)
    t_lo = -0.10 if pf.get("organ") else -0.03
    cand = np.where((t_ax > t_lo) & (t_ax < args.length + 0.06) & (r_perp < args.max_r))[0]
    tick("cone selected")
    q, n, d = nearest_surface(cents[cand], bp[bt_full], body_grid0, fn_b0)
    sd = signed(cents[cand], q, n, d)
    if args.debug_sd:
        for lbl, lo, hi in (("tip", args.length - 0.02, 9.9), ("shaft", 0.0, args.length - 0.02),
                            ("hang", -9.9, 0.0)):
            m = (t_ax[cand] > lo) & (t_ax[cand] < hi)
            if m.any():
                v = sd[m]
                print(f"  sd {lbl:5s} n={int(m.sum()):5d} median={np.median(v) * 1e3:+7.1f} mm "
                      f"max={v.max() * 1e3:+7.1f} mm outside={int((v > args.keep_out).sum())}")
    ok = cand[sd > args.keep_out]
    if not len(ok):
        raise SystemExit("nothing of the part sticks out of the body: adjust --length/--tilt/--reach")
    tick("signed")
    kept = ok if pf.get("organ") else ok[largest_component(pt[ok])]
    pt2 = pt[kept]
    print(f"anatomy sheet: {len(kept)} of {len(pt)} triangles "
          f"({len(ok)} inside the shaft cone, outside the body)")
    fn_p = face_normals(pp, pt2)
    part_grid = TriGrid(pp[pt2], args.part_cell)

    # ---- re-anchor: slide the sheet along the shaft until its base ring reaches the body
    base = kept[np.argsort(t_ax[kept])[:max(20, len(kept) // 8)]]
    ring = sd[np.isin(cand, base)]
    ring = ring[np.isfinite(ring)]
    if not len(ring) and not pf.get("organ"):
        raise SystemExit("cropped sheet never reaches the body: raise --length or --reach")
    base_sd = 0.0 if pf.get("organ") else float(np.median(ring))
    pp = pp - (base_sd + args.sink) * shaft
    print(f"base ring at {base_sd * 1e3:+.1f} mm -> slid {(base_sd + args.sink) * 1e3:+.1f} mm "
          f"(rim {args.sink * 1e3:.0f} mm under the skin)")
    part_grid = TriGrid(pp[pt2], args.part_cell)
    tick("sheet cropped")

    # ---- pass 1: body surface onto the part sheet (offset inward so sheets never coincide)
    sel = np.where(np.linalg.norm(bp - bf["pubis"], axis=1) < args.reach)[0]
    q, n, d = nearest_surface(bp[sel], pp[pt2], part_grid, fn_p)
    sd = signed(bp[sel], q, n, d)
    w = np.where(sd < 0, np.clip(-sd / args.band, 0.0, 1.0), 0.0)
    bp[sel] = bp[sel] + w[:, None] * (q - n * args.skin - bp[sel])
    print(f"body vertices moved: {int((w > 0.02).sum())} of {len(sel)}")
    tick("pass 1 done")

    # ---- pass 2: weld the anatomy sheet onto the body surface along the intersection band
    pv = np.unique(pt2)
    q, n, d = nearest_surface(pp[pv], bp[bt], body_grid, fn_b)
    sd = signed(pp[pv], q, n, d)
    weld = np.clip(1.0 - np.abs(sd) / args.weld, 0.0, 1.0)
    weld[sd < -args.weld] = 0.0
    pp[pv] = pp[pv] + weld[:, None] * (q + n * args.skin - pp[pv])
    print(f"anatomy vertices welded: {int((weld > 0.05).sum())} of {len(pv)}")
    tick("pass 2 done")

    # ---- pass 3: relax the seam; graph edges of both sheets plus cross edges across it
    body_vg = VertGrid(bp, 0.02)
    cross = []
    for i in pv[weld > 0.05]:
        cand_v = body_vg.near(pp[i], 1)
        if len(cand_v):
            cross.append((int(i) + len(bp), int(cand_v[np.argmin(np.linalg.norm(bp[cand_v] - pp[i], axis=1))])))
    E = np.concatenate([edges_of(bt), edges_of(pt2) + len(bp),
                        np.asarray(cross, dtype=np.int64).T], axis=1) if cross else \
        np.concatenate([edges_of(bt), edges_of(pt2) + len(bp)], axis=1)
    pts_all = np.vstack([bp, pp])
    move = np.zeros(len(pts_all), dtype=bool)
    move[sel[w > 0.02]] = True
    move[len(bp) + pv[weld > 0.05]] = True
    for _ in range(args.smooth):
        acc = np.zeros_like(pts_all)
        cnt = np.zeros(len(pts_all))
        np.add.at(acc, E[1], pts_all[E[0]])
        np.add.at(acc, E[0], pts_all[E[1]])
        np.add.at(cnt, E[1], 1.0)
        np.add.at(cnt, E[0], 1.0)
        upd = move & (cnt > 0)
        pts_all[upd] = pts_all[upd] + 0.45 * (acc[upd] / cnt[upd, None] - pts_all[upd])
    bp, pp = pts_all[:len(bp)], pts_all[len(bp):]
    tick("pass 3 done")
    use = np.unique(pt2)
    remap = np.full(len(pp), -1)
    remap[use] = np.arange(len(use))
    return bp, bt, pp[use], remap[pt2], scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview-dir", default="/tmp/fuse")
    ap.add_argument("--subdiv", type=int, default=2)
    ap.add_argument("--presmooth", type=int, default=2)
    ap.add_argument("--length", type=float, default=0.095, help="protruding shaft length (m)")
    ap.add_argument("--tilt", type=float, default=0.70, help="radians of droop (0 = straight out)")
    ap.add_argument("--band", type=float, default=0.030, help="body->part blend distance")
    ap.add_argument("--weld", type=float, default=0.007, help="how close to the body a sheet vertex snaps onto it")
    ap.add_argument("--reach", type=float, default=0.20, help="groin region radius")
    ap.add_argument("--carve", type=float, default=0.12, help="body region opened where the part sits")
    ap.add_argument("--max-r", type=float, default=0.070, help="shaft cone radius")
    ap.add_argument("--keep-out", type=float, default=0.006, help="min part protrusion to keep")
    ap.add_argument("--sink", type=float, default=0.008,
                    help="how deep the anatomy's rim is pushed under the body skin")
    ap.add_argument("--debug-sd", action="store_true", help="print signed-distance buckets per region")
    ap.add_argument("--skin", type=float, default=0.002, help="sheet separation")
    ap.add_argument("--smooth", type=int, default=8)
    ap.add_argument("--cell", type=float, default=0.025, help="body spatial index cell")
    ap.add_argument("--part-cell", type=float, default=0.006, help="part spatial index cell")
    ap.add_argument("--part-weld", type=float, default=0.0015,
                    help="weld/decimate the part to this grid size (0 keeps it as loaded)")
    ap.add_argument("--part-up", default="y", help="part file's up axis: y or z")
    ap.add_argument("--part-shaft", default="",
                    help="standalone organ: axis letter toward the tip, suffix - to flip")
    ap.add_argument("--part-scale", type=float, default=1.0, help="organ size multiplier")
    ap.add_argument("--part-subdiv", type=int, default=2, help="midpoint subdivisions of the part")
    ap.add_argument("--part-smooth", type=int, default=4, help="Laplacian smoothing passes on the part")
    ap.add_argument("--part-unit", type=float, default=0.001, help="part file units to metres")
    ap.add_argument("--colour", default="0.82,0.60,0.50")
    ap.add_argument("--part-colour", default=None,
                    help="anatomy base colour r,g,b (default: 0.62,0.40,0.38, a muted rose)")
    ap.add_argument("--views", default="groin,full",
                    help="preview renders: comma list of groin, full, none")
    args = ap.parse_args()

    body = mk.glb_primitives(args.body)[0]
    bp, bt = body["positions"].copy(), body["indices"].copy()
    pp, pt = mk.load(args.part)
    pp = pp * args.part_unit
    if args.part_up == "z":
        pp = pp[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    if args.part_weld > 0:
        before = len(pt)
        pp, pt = mk.weld(pp, pt, args.part_weld)
        print(f"part decimated: {before} -> {len(pt)} triangles, {len(pp)} vertices")
    if args.part_subdiv:
        pp, pt = mk.subdivide(pp, pt, args.part_subdiv)
    if args.part_smooth:
        ext0 = float(np.ptp(pp, axis=0).max())
        pp = mk.smooth(pp, pt, args.part_smooth, 0.30)
        pp = (pp - pp.mean(axis=0)) * (ext0 / max(float(np.ptp(pp, axis=0).max()), 1e-9)) + pp.mean(axis=0)
    print(f"part refined: {len(pt)} triangles, {len(pp)} vertices")
    tick("files loaded")

    bf = body_frame(bp)
    pf = organ_frame(pp, args.part_shaft) if args.part_shaft else part_frame(pp)
    for name, frame in (("body", bf), ("part", pf)):
        print(name, {k: (round(float(v), 4) if np.isscalar(v) else np.round(np.asarray(v), 3).tolist())
                     for k, v in frame.items()})

    bp, bt, pp, pt, scale = fuse(bp, bt, pp, pt, bf, pf, args)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    col = [float(x) for x in args.colour.split(",")] + [1.0]
    pcol = [float(x) for x in (args.part_colour or "0.62,0.40,0.38").split(",")] + [1.0]
    mk.write_glb(out, [
        {"positions": bp, "indices": bt, "normals": mk.vertex_normals(bp, bt),
         "name": "body", "baseColor": col, "roughness": 0.62},
        {"positions": pp, "indices": pt, "normals": mk.vertex_normals(pp, pt),
         "name": "anatomy", "baseColor": pcol, "roughness": 0.66},
    ])
    print("written", out, len(bp), "verts body,", len(pp), "verts anatomy")

    prev = pathlib.Path(args.preview_dir)
    prev.mkdir(parents=True, exist_ok=True)
    allp, allt = np.vstack([bp, pp]), np.vstack([bt, pt + len(bp)])
    centre = bf["pubis"] + np.array([0.0, -0.04, 0.0])
    near = np.linalg.norm(allp[allt].mean(axis=1) - centre, axis=1) < 0.16
    for view in ("front", "side"):
        if "groin" in args.views:
            mk.render_arrays(prev / f"{view}-groin.png", allp, allt[near], view=view,
                             size=440, centre=centre, span=0.24)
            tick(f"preview {view}-groin")
        if "full" in args.views:
            mk.render_arrays(prev / f"{view}.png", allp, allt, view=view, size=460)
            tick(f"preview {view}")


if __name__ == "__main__":
    main()
