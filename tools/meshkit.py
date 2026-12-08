"""Mesh I/O and preview rasterizer with no dependencies beyond numpy.

Used by the model-preparation tools (anatomy fusion, garment fitting). The website
itself does not use this; it only consumes the GLB/STL files these tools emit.

CLI:
  python3 tools/meshkit.py info <file>            triangles, bbox, area, manifoldness
  python3 tools/meshkit.py render <file> <out.png> [--view front|side|top]
                                                  [--up y|z] [--crop x0,x1,y0,y1]
"""
import json
import pathlib
import struct
import sys
import zlib

import numpy as np


# ---------------------------------------------------------------- loading

def read_stl(path):
    raw = pathlib.Path(path).read_bytes()
    n = len(raw)
    if n > 84 and (n - 84) % 50 == 0 and struct.unpack_from("<I", raw, 80)[0] * 50 + 84 == n:
        count = struct.unpack_from("<I", raw, 80)[0]
        dt = np.dtype({"names": ("n", "v0", "v1", "v2", "attr"),
                       "formats": [("<f4", (3,)), ("<f4", (3,)), ("<f4", (3,)), ("<f4", (3,)), "<u2"],
                       "offsets": (0, 12, 24, 36, 48), "itemsize": 50})
        rec = np.frombuffer(raw, dtype=dt, count=count, offset=84)
        pts = np.stack([rec["v0"], rec["v1"], rec["v2"]], axis=1).reshape(-1, 3)
    else:
        verts, faces, cur = [], [], []
        for line in raw.decode("utf-8", "replace").splitlines():
            p = line.split()
            if not p:
                continue
            if p[0] == "facet":
                cur = []
            elif p[0] == "vertex" and len(p) >= 4:
                cur.append((float(p[1]), float(p[2]), float(p[3])))
            elif p[0] == "endfacet":
                if len(cur) >= 3:
                    base = len(verts)
                    verts.extend(cur)
                    faces.extend((base, base + i, base + i + 1) for i in range(1, len(cur) - 1))
                cur = []
        return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    return np.asarray(pts, dtype=np.float64), np.arange(len(pts), dtype=np.int64).reshape(-1, 3)


def read_obj(path):
    pts, faces = [], []
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            pts.append((float(p[1]), float(p[2]), float(p[3])))
        elif p[0] == "f":
            idx = [int(tok.split("/")[0]) - 1 for tok in p[1:]]
            for i in range(1, len(idx) - 1):
                faces.append((idx[0], idx[i], idx[i + 1]))
    return np.asarray(pts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def read_glb(path):
    """Return (gltf_json, bin_bytes)."""
    raw = pathlib.Path(path).read_bytes()
    assert raw[:4] == b"glTF" and raw[4:8] == b"\x02\x00\x00\x00", "not a glTF 2 binary"
    off, json_chunk, bin_chunk = 12, b"", b""
    while off + 8 <= len(raw):
        length, kind = struct.unpack_from("<II", raw, off)
        body = raw[off + 8: off + 8 + length]
        if kind == 0x4E4F534A:
            json_chunk = body
        elif kind == 0x004E4942:
            bin_chunk = body
        off += 8 + length
    return json.loads(json_chunk), bin_chunk


def glb_primitives(path):
    """Yield one dict per triangle primitive: positions, indices, material, name."""
    gltf, binch = read_glb(path)
    acc_cache = {}

    def accessor(i):
        if i in acc_cache:
            return acc_cache[i]
        a = gltf["accessors"][i]
        bv = gltf["bufferViews"][a["bufferView"]]
        comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dtype = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}[a["componentType"]]
        arr = np.frombuffer(binch, dtype=dtype, count=comp * a["count"],
                            offset=bv.get("byteOffset", 0) + a.get("byteOffset", 0))
        arr = arr.reshape(a["count"], comp) if comp > 1 else arr
        acc_cache[i] = arr
        return arr

    out = []
    for mi, mesh in enumerate(gltf.get("meshes", [])):
        for prim in mesh["primitives"]:
            pos = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            idx = accessor(prim.get("indices")).ravel().astype(np.int64) if "indices" in prim \
                else np.arange(len(pos), dtype=np.int64)
            idx = idx.reshape(-1, 3)
            entry = {
                "mesh": mi,
                "name": mesh.get("name", f"mesh{mi}"),
                "positions": pos,
                "indices": idx,
                "material": gltf["materials"][prim["material"]] if "material" in prim else None,
            }
            for key, glname in (("NORMAL", "normals"), ("TEXCOORD_0", "uv"), ("COLOR_0", "color")):
                if key in prim["attributes"]:
                    entry[glname] = accessor(prim["attributes"][key])
            out.append(entry)
    return out


def glb_images(path, outdir="textures", prefix=""):
    """Write embedded images out; return list of filenames."""
    gltf, binch = read_glb(path)
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    names = []
    for i, img in enumerate(gltf.get("images", [])):
        if "bufferView" not in img:
            continue
        bv = gltf["bufferViews"][img["bufferView"]]
        blob = binch[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        name = f"{prefix}{i}.{ {'image/jpeg': 'jpg', 'image/png': 'png'}.get(img.get('mimeType', ''), 'bin')}"
        (outdir / name).write_bytes(blob)
        names.append(name)
    return names



def read_obj_prims(path):
    """Read a v/vt/f OBJ into one triangle primitive (quads and n-gons are fanned).

    Unlike read_obj this keeps TEXCOORD_0, which texture-bearing parts (hair cards,
    garments with prints) need. OBJ faces index (vertex, uv) pairs independently, so
    the flat vertex list is rebuilt per face corner instead of welding.
    """
    vs, ts, faces = [], [], []
    for line in pathlib.Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            vs.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            ts.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            faces.append([tuple(int(x) for x in c.split("//")[0].split("/")[:2])
                          for c in line.split()[1:]])
    if not faces:
        raise SystemExit(f"{path}: no faces found")
    v, t = np.asarray(vs, dtype=np.float64), np.asarray(ts, dtype=np.float64)
    pos, uv, idx, key_of = [], [], [], {}
    has_uv = bool(ts)
    for face in faces:
        corners = []
        for vi, ti in face:
            vi -= 1
            ti -= 1
            key = (vi, ti)
            if key not in key_of:
                key_of[key] = len(pos)
                pos.append(v[vi])
                if has_uv:
                    uv.append(t[ti] if ti >= 0 else [0.0, 0.0])
            corners.append(key_of[key])
        for a, b, c in zip(corners[1:-1], corners[2:], [corners[0]] * (len(corners) - 2)):
            idx.append([a, b, c])
    out = {"positions": np.asarray(pos), "indices": np.asarray(idx, dtype=np.int64).ravel(),
           "name": pathlib.Path(path).stem}
    if has_uv:
        out["uv"] = np.asarray(uv, dtype=np.float32)
    return out

# ---------------------------------------------------------------- writing

COMP_GLB = {"POSITION": (5126, "VEC3"), "NORMAL": (5126, "VEC3"),
            "TEXCOORD_0": (5126, "VEC2"), "COLOR_0": (5126, "VEC3")}


def write_glb(path, prims, images=()):
    """prims: [{positions, indices, normals?, uv?, name?, baseColor?, metallic?, roughness?,
                texture?: (uvIndex, imageIndex)}]
    images: iterable of raw image bytes (jpeg/png), referenced by index.
    """
    buffers, json_obj = [], {"asset": {"version": "2.0", "generator": "meshkit"},
                             "nodes": [], "scenes": [{"nodes": []}], "scene": 0,
                             "meshes": [], "materials": [], "accessors": [],
                             "bufferViews": [], "images": [], "textures": []}
    offset = 0

    def push(blob, target):
        nonlocal offset
        pad = (-len(blob)) % 4
        blob = bytes(blob) + b"\x00" * pad
        buffers.append(blob)
        json_obj["bufferViews"].append({"buffer": 0, "byteOffset": offset,
                                        "byteLength": len(blob), **({"target": target} if target else {})})
        offset += len(blob)
        return len(json_obj["bufferViews"]) - 1

    for blob in images:
        json_obj["images"].append({"bufferView": push(blob, None),
                                   "mimeType": "image/jpeg" if blob[:2] == b"\xff\xd8" else "image/png"})

    for prim in prims:
        attrs, acc = {}, []
        for key in ("POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0"):
            src = {"POSITION": "positions", "NORMAL": "normals",
                   "TEXCOORD_0": "uv", "COLOR_0": "color"}[key]
            arr = prim.get(src)
            if arr is None:
                continue
            comp = COMP_GLB[key][1][-1]
            arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32).reshape(-1, int(comp)))
            bv = push(arr.tobytes(), 34962 if key == "POSITION" else None)
            json_obj["accessors"].append({"bufferView": bv, "componentType": 5126,
                                          "count": len(arr), "type": COMP_GLB[key][1],
                                          **({"min": arr.min(axis=0).tolist(),
                                             "max": arr.max(axis=0).tolist()} if key == "POSITION" else {})})
            attrs[key] = len(json_obj["accessors"]) - 1
        idx = np.asarray(prim["indices"], dtype=np.uint32).ravel()
        bv = push(idx.tobytes(), 34963)
        json_obj["accessors"].append({"bufferView": bv, "componentType": 5125,
                                      "count": len(idx), "type": "SCALAR"})
        mat = {"pbrMetallicRoughness": {"baseColorFactor": prim.get("baseColor", [0.8, 0.8, 0.8, 1.0]),
                                        "metallicFactor": prim.get("metallic", 0.0),
                                        "roughnessFactor": prim.get("roughness", 0.7)}}
        tex = prim.get("texture")
        if tex:
            json_obj["textures"].append({"source": tex[1]})
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {
                "index": len(json_obj["textures"]) - 1, "texCoord": tex[0]}
        alpha = prim.get("alphaTexture")
        if alpha:
            json_obj["textures"].append({"source": alpha[1]})
            mat["alphaTexture"] = {"index": len(json_obj["textures"]) - 1, "texCoord": alpha[0]}
            mat["alphaMode"] = prim.get("alphaMode", "BLEND")
            if prim.get("alphaCutoff") is not None:
                mat["alphaCutoff"] = float(prim["alphaCutoff"])
        if prim.get("doubleSided"):
            mat["doubleSided"] = True
        json_obj["materials"].append(mat)
        json_obj["meshes"].append({"name": prim.get("name", "mesh"),
                                   "primitives": [{"attributes": attrs, "indices": len(json_obj["accessors"]) - 1,
                                                  "material": len(json_obj["materials"]) - 1}]})
        node = len(json_obj["nodes"])
        json_obj["nodes"].append({"mesh": len(json_obj["meshes"]) - 1, "name": prim.get("name", "mesh")})
        json_obj["scenes"][0]["nodes"].append(node)

    binblob = b"".join(buffers)
    json_obj["buffers"] = [{"byteLength": len(binblob)}]
    jenc = json.dumps(json_obj, separators=(",", ":")).encode()
    jenc += b" " * ((-len(jenc)) % 4)
    chunks = struct.pack("<II", len(jenc), 0x4E4F534A) + jenc
    chunks += struct.pack("<II", len(binblob), 0x004E4942) + binblob
    head = struct.pack("<4sII", b"glTF", 2, len(chunks) + 12)
    pathlib.Path(path).write_bytes(head + chunks)
    return len(json_obj["meshes"])


def write_stl(path, pts, tris):
    tri = np.asarray(pts, dtype=np.float32)[np.asarray(tris, dtype=np.int64)]
    with open(path, "wb") as fh:
        fh.write(b"meshkit".ljust(80, b"\x00"))
        fh.write(struct.pack("<I", len(tri)))
        for t in tri:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n /= max(np.linalg.norm(n), 1e-12)
            fh.write(struct.pack("<12fH", *n, *t.ravel(), 0))


# ---------------------------------------------------------------- geometry

def normals(pts, tris):
    tri = pts[tris]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


def subdivide(pts, tris, times=1):
    """Uniform 1->4 midpoint subdivision (topology-safe, no T-junctions)."""
    pts = np.asarray(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    for _ in range(times):
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        key = np.sort(np.concatenate([np.c_[i0, i1], np.c_[i1, i2], np.c_[i2, i0]]), axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        mid = len(pts) + inv
        pts = np.vstack([pts, (pts[uniq[:, 0]] + pts[uniq[:, 1]]) / 2])
        m = len(tris)
        j0, j1, j2 = mid[:m], mid[m:2 * m], mid[2 * m:]
        tris = np.vstack([np.c_[i0, j0, j2], np.c_[j0, i1, j1], np.c_[j2, j1, i2], np.c_[j0, j1, j2]])
    return pts, tris

def smooth(pts, tris, times=1, lam=0.33):
    """Laplacian smoothing: pull each vertex toward the average of its ring."""
    pts = np.array(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    cnt = np.zeros(len(pts))
    np.add.at(cnt, e[:, 1], 1.0)
    np.add.at(cnt, e[:, 0], 1.0)
    for _ in range(times):
        acc = np.zeros_like(pts)
        np.add.at(acc, e[:, 1], pts[e[:, 0]])
        np.add.at(acc, e[:, 0], pts[e[:, 1]])
        pts = pts + lam * (acc / np.maximum(cnt, 1)[:, None] - pts)
    return pts



def edge_manifold(tris):
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.sort(e, axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return float((counts == 2).mean())


def info(pts, tris, label=""):
    area = 0.5 * np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]],
                                         pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1).sum()
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return (f"{label} verts={len(pts)} tris={len(tris)} "
            f"bbox=[{lo[0]:.3f} {lo[1]:.3f} {lo[2]:.3f}]..[{hi[0]:.3f} {hi[1]:.3f} {hi[2]:.3f}] "
            f"size={hi[0]-lo[0]:.3f}x{hi[1]-lo[1]:.3f}x{hi[2]-lo[2]:.3f} "
            f"area={area:.4f} manifold2={edge_manifold(tris):.2f}")


# ---------------------------------------------------------------- rasterizer

def _png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, data):
        c = kind + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    pathlib.Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                                   + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render_arrays(out, pts, tris, view="front", size=700, centre=None, span=None,
                  up="y", bg=(24, 26, 30), colour=(0.93, 0.72, 0.62)):
    """Orthographic shaded view of in-memory arrays. view: front, side or top."""

    pts = np.asarray(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    if up == "z":
        pts = pts[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    axes = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}[view]
    depth = {"front": 2, "side": 0, "top": 1}[view]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c = (lo + hi) / 2 if centre is None else np.asarray(centre, dtype=np.float64)
    if span is None:
        span = max(hi[axes[0]] - lo[axes[0]], hi[axes[1]] - lo[axes[1]])
    scale = size * 0.92 / span
    u = (pts[:, axes[0]] - c[axes[0]]) * scale + size / 2
    v = size / 2 - (pts[:, axes[1]] - c[axes[1]]) * scale
    z = pts[:, depth]
    pts2 = np.c_[u, v]
    W = H = size
    img = np.zeros((H, W, 3), dtype=np.float64) + np.asarray(bg, dtype=np.float64)
    zb = np.full((H, W), -np.inf)

    tri = pts[tris]
    zc = z[tris].mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.4, 0.55, 0.75])
    if view == "side":
        light = np.array([-0.75, 0.5, 0.45])
    if view == "top":
        light = np.array([0, 0.9, 0.4])
    light = light / np.linalg.norm(light)
    shade = np.clip(np.abs(nrm @ light), 0, 1) * 0.85 + 0.15
    order = np.argsort(zc)

    for ti in order:
        p0, p1, p2 = pts2[tris[ti]]
        x_min, x_max = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0), min(int(np.ceil(max(p0[0], p1[0], p2[0]))), W - 1)
        y_min, y_max = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0), min(int(np.ceil(max(p0[1], p1[1], p2[1]))), H - 1)
        if x_max < x_min or y_max < y_min:
            continue
        xs = np.arange(x_min, x_max + 1)
        ys = np.arange(y_min, y_max + 1)
        gx, gy = np.meshgrid(xs, ys)
        px, py = gx + 0.5, gy + 0.5
        e0, e1, e2 = p1 - p0, p2 - p0, p0 - p0
        d = (p2[1] - p1[1]) * (p0[0] - p2[0]) + (p1[0] - p2[0]) * (p0[1] - p2[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((p2[1] - p1[1]) * (px - p1[0]) + (p1[0] - p2[0]) * (py - p1[1])) / d
        w1 = ((p0[1] - p2[1]) * (px - p2[0]) + (p2[0] - p0[0]) * (py - p2[1])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        zz = (w0 * z[tris[ti, 0]] + w1 * z[tris[ti, 1]] + w2 * z[tris[ti, 2]])[inside]
        flat_y, flat_x = ys[:, None] * np.ones_like(gx), gx
        sel_y, sel_x = flat_y[inside], flat_x[inside]
        prev = zb[sel_y, sel_x]
        keep = zz > prev
        if not keep.any():
            continue
        sel_y, sel_x, zz = sel_y[keep], sel_x[keep], zz[keep]
        img[sel_y, sel_x] = 255.0 * shade[ti] * np.asarray(colour)
        zb[sel_y, sel_x] = zz
    _png(out, np.clip(img, 0, 255).astype(np.uint8))
    return len(pts), len(tris)


def load(path):
    p = str(path).lower()
    if p.endswith(".stl"):
        return read_stl(path)
    if p.endswith(".obj"):
        return read_obj(path)
    if p.endswith(".glb"):
        pts = np.vstack([q["positions"] for q in glb_primitives(path)])
        off, tris = 0, []
        for q in glb_primitives(path):
            tris.append(q["indices"] + off)
            off += len(q["positions"])
        return pts, np.vstack(tris)
    raise SystemExit("unsupported file")


def render(path, out, view="front", up="y", size=700, centre=None, span=None):
    pts, tris = load(path)
    return render_arrays(out, pts, tris, view=view, size=size, centre=centre, span=span, up=up)


def vertex_normals(pts, tris):
    pts = np.asarray(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    tri = pts[tris]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    acc = np.zeros_like(pts)
    for k in range(3):
        acc[tris[:, k]] += n
    return (acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)).astype(np.float32)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    if args[0] == "info":
        p = args[1]
        if p.lower().endswith(".glb"):
            for prim in glb_primitives(p):
                print(info(prim["positions"], prim["indices"], prim["name"]),
                      "material:", (prim["material"] or {}).get("pbrMetallicRoughness", {}))
        else:
            pts, tris = read_stl(p) if p.lower().endswith(".stl") else read_obj(p)
            print(info(pts, tris, p))
    elif args[0] == "render":
        view = args[args.index("--view") + 1] if "--view" in args else "front"
        up = args[args.index("--up") + 1] if "--up" in args else "y"
        span = float(args[args.index("--span") + 1]) if "--span" in args else None
        centre = ([float(x) for x in args[args.index("--centre") + 1].split(",")]
                  if "--centre" in args else None)
        pts, tris = load(args[1])
        print(info(pts, tris, args[1]))
        render(args[1], args[2], view=view, up=up, centre=centre, span=span)
    else:
        raise SystemExit(__doc__)


def weld(pts, tris, eps, min_area_ratio=0.0):
    """Snap vertices to a grid of `eps`, merge duplicates, drop degenerate faces.

    Turns a per-facet scan (unshared vertices) into a connected mesh, and decimates
    it to roughly the grid density at the same time.
    """
    pts = np.asarray(pts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    key = np.floor(pts / eps).astype(np.int64)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    k = key[order]
    new = np.empty(len(pts), dtype=np.int64)
    reps = order[np.r_[np.ones(1, dtype=bool), (k[1:] != k[:-1]).any(axis=1)]]
    remap = np.cumsum(np.r_[True, (k[1:] != k[:-1]).any(axis=1)]) - 1
    new[order] = remap
    uniq = np.zeros((len(reps), 3), dtype=np.float64)
    acc = np.zeros((len(reps), 3), dtype=np.float64)
    cnt = np.zeros(len(reps), dtype=np.int64)
    np.add.at(acc, remap, pts)
    np.add.at(cnt, remap, 1)
    uniq = acc / cnt[:, None]
    f = new[tris]
    live = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    if min_area_ratio > 0:
        tri = uniq[f[live]]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        live[live] = area > min_area_ratio * eps * eps
    return uniq, f[live]
