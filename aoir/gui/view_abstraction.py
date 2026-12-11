"""
view_abstraction.py — Model Abstraction Viewer (vedo)
Reads  : <case>/data/ao_ir_abstracted/abstraction_report.json
         <case>/data/ao_ir/raw_extracted.json  (for surface geometry)

Shows  : 3D interactive view
  Lines  = beam, column, member, brace, cable (1D elements)
  Meshes = plate, slab, wall, glass_panel     (2D elements)

Colors by abstraction tag:
  green  → fea_model
  orange → load_geometry
  red    → excluded

Keyboard shortcuts:
  b → toggle beams/columns/members (lines)
  p → toggle plates/shells (meshes)
  r → toggle excluded (red) elements
  a → show all
  q → quit
"""

import json
import os
import sys
from vedo import Line, Mesh, Plotter, Text2D

# ─────────────────────────────────────────────────────────────────────────────
from aoir import paths

REPORT     = os.path.join(paths.ABSTRACT_DIR, "abstraction_report.json")
RAW_FILE   = paths.RAW_EXTRACTED

TAG_COLOR = {
    "fea_model":     "green",
    "load_geometry": "orange",
    "excluded":      "red",
}
TAG_ALPHA = {
    "fea_model":     1.0,
    "load_geometry": 0.5,
    "excluded":      0.2,
}

SURFACE_ROLES = {"plate", "slab", "wall", "glass_panel", "curtain_wall"}


# ─────────────────────────────────────────────────────────────────────────────
def load_raw_map(raw_file):
    """Returns {element_id: {vertices, faces}} for surface elements."""
    if not os.path.exists(raw_file):
        return {}
    with open(raw_file) as f:
        raw = json.load(f)
    result = {}
    for e in raw:
        verts = e.get("vertices")
        faces = e.get("faces")
        if verts and faces:
            result[e["id"]] = {"vertices": verts, "faces": faces}
    return result


def build_actors(report, raw_map):
    """
    Returns dict of actor groups:
      "lines_fea", "lines_load", "lines_excl"
      "meshes_fea", "meshes_load", "meshes_excl"
    """
    groups = {
        "lines_fea":   [],
        "lines_load":  [],
        "lines_excl":  [],
        "meshes_fea":  [],
        "meshes_load": [],
        "meshes_excl": [],
    }

    for elem in report.get("elements", []):
        tag      = elem.get("tag", "excluded")
        role     = elem.get("role", "")
        gtype    = elem.get("geometry_type", "linear")
        eid      = elem.get("element_id")
        color    = TAG_COLOR.get(tag, "gray")
        alpha    = TAG_ALPHA.get(tag, 0.2)

        tag_key  = {"fea_model": "fea", "load_geometry": "load",
                    "excluded":  "excl"}.get(tag, "excl")

        # ── surface elements ──────────────────────────────────────────────────
        if role in SURFACE_ROLES or gtype == "surface":
            raw = raw_map.get(eid)
            if raw:
                try:
                    mesh = Mesh([raw["vertices"], raw["faces"]])
                    mesh.color(color).alpha(alpha)
                    mesh.lw(0.3)
                    groups[f"meshes_{tag_key}"].append(mesh)
                    continue
                except Exception:
                    pass  # fall through to line approximation

            # fallback: draw as line if no face data
            start = elem.get("start")
            end   = elem.get("end")
            if start and end:
                ln = Line(start, end).color(color).alpha(alpha).lw(1)
                groups[f"lines_{tag_key}"].append(ln)
            continue

        # ── linear elements ───────────────────────────────────────────────────
        start = elem.get("start")
        end   = elem.get("end")
        if not start or not end:
            continue

        lw = 2.0 if role in ("beam", "column") else 1.2
        ln = Line(start, end).color(color).alpha(alpha).lw(lw)
        groups[f"lines_{tag_key}"].append(ln)

    return groups


# ─────────────────────────────────────────────────────────────────────────────
def plot(report_path, raw_file):
    if not os.path.exists(report_path):
        print(f"[ERROR] Report not found: {report_path}")
        print("Run Model Abstraction first.")
        sys.exit(1)

    with open(report_path) as f:
        report = json.load(f)

    raw_map = load_raw_map(raw_file)
    scale   = report.get("scale", "unknown")
    summary = report.get("summary", {})

    print(f"Building view — scale: {scale.upper()}")
    print(f"  Surface elements with geometry: {len(raw_map)}")

    groups  = build_actors(report, raw_map)

    # flat actor lists — no Assembly (avoids visibility toggle bug)
    actors = {k: v for k, v in groups.items() if v}

    if not actors:
        print("[ERROR] No elements to display.")
        sys.exit(1)

    # info text
    info = (
        f"Scale: {scale.upper()}\n"
        f"fea_model:     {summary.get('fea_model', 0)}\n"
        f"load_geometry: {summary.get('load_geometry', 0)}\n"
        f"excluded:      {summary.get('excluded', 0)}\n"
        f"\nKeys:\n"
        f"  b → toggle lines\n"
        f"  p → toggle meshes\n"
        f"  r → toggle excluded\n"
        f"  a → show all"
    )
    txt = Text2D(info, pos="top-left", font="Courier", s=0.75,
                 c="white", bg="k", alpha=0.6)

    plt = Plotter(title="Model Abstraction View", bg="black", size=(1280, 860))

    # keyboard toggles
    line_keys  = ["lines_fea",   "lines_load",  "lines_excl"]
    mesh_keys  = ["meshes_fea",  "meshes_load", "meshes_excl"]
    excl_keys  = ["lines_excl",  "meshes_excl"]

    # store original alphas for restore
    orig_alpha = {}
    for k, lst in actors.items():
        for a in lst:
            orig_alpha[id(a)] = a.alpha()

    # track visibility state per group
    group_visible = {k: True for k in actors}

    def toggle_group(keys):
        for k in keys:
            if k not in actors: continue
            if group_visible[k]:
                for a in actors[k]:
                    a.alpha(0)
                group_visible[k] = False
            else:
                for a in actors[k]:
                    a.alpha(orig_alpha.get(id(a), 0.5))
                group_visible[k] = True
        plt.render()

    def show_all():
        for k, lst in actors.items():
            for a in lst:
                a.alpha(orig_alpha.get(id(a), 0.5))
            group_visible[k] = True
        plt.render()

    plt.add_callback("key press", lambda evt:
        toggle_group(line_keys) if evt.keypress == "b" else
        toggle_group(mesh_keys) if evt.keypress == "p" else
        toggle_group(excl_keys) if evt.keypress == "r" else
        show_all()              if evt.keypress == "a" else None
    )

    all_actors = [a for lst in actors.values() for a in lst]
    plt.show(*all_actors, txt, axes=1, viewup="z")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    plot(REPORT, RAW_FILE)
