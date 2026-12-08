#!/usr/bin/env python3
"""Attach a UV texture to a GLB, merging the selected meshes into one primitive.

Used to give the MakeHuman-derived base meshes their CC0 skin colour map:

    python3 tools/texturise_glb.py --glb /tmp/female-base.glb \
        --map /tmp/mh/young_lightskinned_female_diffuse.png \
        --mesh base --out models/woman-base.glb
"""
import argparse
import pathlib

import numpy as np

import meshkit as mk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--map", required=True, help="base-colour texture (png/jpeg)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh", action="append",
                    help="mesh name(s) to keep (default: every mesh except one named high-poly)")
    ap.add_argument("--roughness", type=float, default=0.55)
    ap.add_argument("--no-merge", action="store_true", help="keep one primitive per source primitive")
    ap.add_argument("--part", help="extra OBJ part (hair, clothing) added as its own primitive")
    ap.add_argument("--part-map", help="base-colour texture for --part; its alpha channel drives alphaTexture")
    ap.add_argument("--part-scale", type=float, default=1.0, help="OBJ units to metres")
    ap.add_argument("--part-yaw", type=float, default=0.0, help="part rotation about Y in degrees")
    ap.add_argument("--part-drop", type=float, default=-0.01,
                    help="metres to sink the part below the body top (the part is top-aligned)")
    ap.add_argument("--part-roughness", type=float, default=0.4)
    ap.add_argument("--part-alpha", choices=("mask", "blend"), default="mask",
                    help="part transparency: hard cut-out (mask) or soft blending")
    ap.add_argument("--part-cutoff", type=float, default=0.4, help="alphaCutoff for mask mode")
    args = ap.parse_args()

    prims = mk.glb_primitives(args.glb)
    keep = [p for p in prims if (p["name"] in args.mesh if args.mesh else p["name"] != "high-poly")]
    if not keep:
        raise SystemExit(f"no primitives left; mesh names present: {sorted({p['name'] for p in prims})}")
    missing = [p["name"] for p in keep if p.get("uv") is None]
    if missing:
        raise SystemExit(f"these meshes have no TEXCOORD_0, cannot texture: {missing}")
    print(f"{len(keep)} of {len(prims)} primitives kept "
          f"({sum(len(p['indices']) // 3 for p in keep)} triangles)")

    blob = pathlib.Path(args.map).read_bytes()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.no_merge:
        written = [{"positions": p["positions"], "indices": p["indices"], "uv": p["uv"],
                    "normals": p.get("normals"), "name": p["name"], "texture": (0, 0),
                    "baseColor": [1, 1, 1, 1], "roughness": args.roughness} for p in keep]
    else:
        pos, idx, uv, nrm, n = [], [], [], [], 0
        for p in keep:
            pos.append(p["positions"])
            idx.append(p["indices"] + n)
            uv.append(p["uv"])
            n = len(p["positions"]) + n
            if p.get("normals") is not None:
                nrm.append(p["normals"])
        merged = {"positions": np.vstack(pos), "indices": np.vstack(idx).ravel(), "uv": np.vstack(uv),
                  "name": out.stem, "texture": (0, 0), "baseColor": [1, 1, 1, 1],
                  "roughness": args.roughness,
                  "doubleSided": bool((keep[0].get("material") or {}).get("doubleSided"))}
        merged["normals"] = np.vstack(nrm) if len(nrm) == len(keep) else mk.vertex_normals(
            merged["positions"], merged["indices"])
        written = [merged]

    if args.part and not args.part_map:
        raise SystemExit("--part needs --part-map")
    images, prims_out = [blob], written
    if args.part:
        part = mk.read_obj_prims(args.part)
        pos = part["positions"]
        if args.part_yaw:
            a = np.radians(args.part_yaw)
            cos, sin = np.cos(a), np.sin(a)
            pos = np.column_stack([pos[:, 0] * cos + pos[:, 2] * sin, pos[:, 1],
                                   -pos[:, 0] * sin + pos[:, 2] * cos])
        pos = pos * args.part_scale
        body = written[0]["positions"]
        bmin, bmax = body.min(axis=0), body.max(axis=0)
        pmin, pmax = pos.min(axis=0), pos.max(axis=0)
        shift = (bmin + bmax) / 2 - (pmin + pmax) / 2
        shift[1] = bmax[1] - pmax[1] + args.part_drop
        pos = pos + shift
        images.append(pathlib.Path(args.part_map).read_bytes())
        prims_out = written + [
            {"positions": pos, "indices": part["indices"], "uv": part.get("uv"),
             "name": part["name"], "texture": (0, len(images) - 1),
             "alphaTexture": (0, len(images) - 1), "alphaMode": args.part_alpha.upper(),
             "alphaCutoff": args.part_cutoff if args.part_alpha == "mask" else None,
             "doubleSided": True, "baseColor": [1, 1, 1, 1], "roughness": args.part_roughness}]
        print(f"part {part['name']}: {len(pos)} verts {len(part['indices']) // 3} triangles, "
              f"top {bmax[1]:.3f} m, x/z centred on the body")

    mk.write_glb(out, prims_out, images=images)
    print("written", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
