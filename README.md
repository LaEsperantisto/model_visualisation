# model visualisation

Browser-based 3D figure viewer: pick a figure from the list, rotate by dragging, zoom with `+` / `-`.

## Run

```sh
python3 server.py                 # http://127.0.0.1:5178/ , also reachable on the LAN
python3 server.py --port 5178 --host 0.0.0.0
```

No build step, no dependencies beyond Python 3: `three.js` (r187) is vendored in `public/vendor/three/`, so
the page works with the network off. Other machines on the LAN open `http://<this-pi>:5178/`; if the port is
filtered, open it with `sudo ufw allow 5178/tcp`.

## GitHub Pages

`public/` is the site root — publish it with Pages (source: the default branch, `/public` folder, or the
included workflow). There is no server-side part: the viewer reads `public/catalog.json`, which freezes the
catalogue from `public/models/manifest.json`. Regenerate it after changing the manifest or model files:

```sh
python3 tools/make_catalog.py     # rewrites public/catalog.json
```

## Controls

| input | action |
| --- | --- |
| drag (left button / one finger) | rotate |
| `+` `-` `=` `_`, numpad `+` `-`, `[` `]`, `+`/`-` buttons | zoom in / out |
| wheel / pinch | zoom |
| right-drag / two-finger drag | pan |
| arrow keys | orbit |
| `0` | fit to view |
| `R` `W` `G` | auto-rotate, wireframe, grid |
| Front / Side / Back / Top | preset views |
| PNG | save the current frame |

Camera distance is clamped to 0.08–12× the model height, so zoom cannot fall inside the mesh or fly away.
`#model=<id>` in the URL deep-links a figure.

## Model list

`public/models/manifest.json` is the catalogue: ordered, with name, licence, credit and an optional
`material` block. `public/catalog.json` is what the viewer actually loads; regenerate it with
`python3 tools/make_catalog.py` after editing the manifest or adding/removing model files.

Supported: `.glb` `.gltf` (Draco + Meshopt decoders vendored) `.obj` `.fbx` `.ply` `.stl`.

Manifest entry fields:

```jsonc
{
  "id": "man-base",                 // stable key, used in #model=
  "file": "models/man-base.glb",    // path under public/
  "name": "Adult man — base mesh",
  "kind": "base mesh",              // shown as a badge
  "anatomy": "nude mannequin",      // shown as a badge (nudity/anatomy is flagged in amber)
  "license": "CC0 1.0",
  "licenseUrl": "https://creativecommons.org/publicdomain/zero/1.0/",
  "credit": "author + source URL",
  "description": "shown under the model name",
  "views": ["front", "side"],       // initial view
  "zUp": true,                      // force Z-up; otherwise guessed from the bounding box
  "material": {                     // replaces the asset material; omit to keep the asset's own PBR maps
    "color": "#c89b7c", "roughness": 0.62, "metalness": 0,
    "map": "models/textures/diffuse.png", "normalMap": "models/textures/normal.png",
    "aoMap": "models/textures/ao.png", "roughnessMap": "models/textures/rough.png"
  }
}
```

Geometry-only formats (`.stl`, `.ply`, `.obj` without an MTL) get a clay/skin material automatically, so a
dropped scan is still shaded instead of flat white.

## Shipped figures

| id | what | licence | triangles |
| --- | --- | --- | --- |
| `woman-clothed` | realistic textured adult woman, sports top + leggings | CC0 (Grab3D) | 152 851 |
| `man-clothed` | realistic textured adult man, t-shirt + shorts | CC0 (Grab3D) | 131 173 |
| `man-base` | rigged male base mesh, skin-tone material | CC0 (orange-juice-games) | 1 804 |
| `woman-base` | A-pose female base mesh, MakeHuman skin + hair maps | CC0 (Innerscene/MakeHuman) | 39 800 |
| `woman-base-dark` | same mesh, dark-skin MakeHuman map | CC0 (Innerscene/MakeHuman) | 39 800 |
| `man-anatomical` | male base mesh with modelled genital anatomy | CC0 (own file) | — |
| `woman-body` | rigged textured female character, full skeleton | unknown (operator file) | 15 060 |

Third-party assets are CC0/CC-BY-SA only: the repo is public, so non-commercial-licensed scans (the former
CC BY-NC Venus Medici) were removed rather than redistributed. `woman-body` is an operator-supplied file
whose licence is not yet declared — set it in `public/models/manifest.json`.

### What is deliberately *not* here: photorealistic explicit anatomy

You asked for a male figure with genitals. Nothing in the free, redistributable asset pool reaches that
combination (photoreal + skin texture + explicit anatomy): the two CC0 photoreal figures have clothing
baked into the single mesh and no nude body underneath, and the CC0 male base mesh is a smooth mannequin
pelvis — verified by rasterising the mesh, not assumed. Explicit anatomy exists only as (a) paid/licensed
scans (Daz + anatomy add-ons, Renderpeople, 3DScanStore, Reallusion) or (b) CC sculpt/scan archives whose
quality is sculptural rather than photoreal. The deviantART "base male nude" packs on archive.org turned
out to be ripped Mortal Kombat meshes — not usable.

Fill the gap with your own file and it appears in the list with the right badges:

```sh
# MakeHuman (desktop, AGPL): Community → Base Meshes, then Macro → Anatomy → Genitals,
# export as glTF 2.0 (.glb) with the skin texture
cp ~/Downloads/male_anatomical.glb public/models/
$EDITOR public/models/manifest.json   # add name / licence / anatomy: "nude, genital anatomy modelled"
python3 tools/make_catalog.py         # refresh public/catalog.json
```

## Layout

```
server.py                    static dev server (serves public/)
public/index.html            UI shell, import map for the vendored three.js
public/app.js                scene, loaders, orbit/zoom/preset-view controls
public/catalog.json          frozen catalogue the viewer loads (generated)
public/models/manifest.json  catalogue source + licences
public/models/*              figures
public/vendor/three/         three.js r187 build + loaders (GLTF/Draco/Meshopt/OBJ/FBX/PLY/STL)
tools/make_catalog.py        manifest.json -> catalog.json
tools/*.py                   mesh tooling (fusion, garments, texturing)
```
