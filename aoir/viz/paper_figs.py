"""
paper_figs.py — publication figures straight from the pipeline outputs.

    python -m aoir --case <name> figs [what ...]

    (below, "python paper_figs.py X" = "python -m aoir --case <name> figs X")
    python paper_figs.py              all figures (or several: python paper_figs.py ideal stages)
    python paper_figs.py stages       Fig. stages   IFC → abstraction → control → FE
    python paper_figs.py ideal        Fig. ideal    supports, springs, hinges, diaphragms
    python paper_figs.py extruded     Fig. extruded rendered sections (needs pyvista)
    python paper_figs.py modes        Fig. modes    paired mode shapes (iso + plan)
    python paper_figs.py freq         Fig. freq     FE vs OMA + modal_table.csv/.tex
    python paper_figs.py mac          Fig. MAC      single model (→ fig_mac_single)
    python paper_figs.py eil          Fig. EIL      abstraction → control + EIL: members changed by
                                      automatic control, EIL bulk split tools and EIL
                                      viewer edits; overview + zoom boxes before|after
                                      (+ fig_eil_counts.csv). Boxes: figures "eil_zoom"
                                      [[xmin, xmax, ymin, ymax], ...] or automatic
    python paper_figs.py workflow     Fig. workflow pipeline schematic with the EIL, the viewers that
                                      write it and its replay in control (counts from
                                      data/logs/eil_stats.json, see eil-stats)

  Updated model (after PSO, CFG["updating_dir"]):
    python paper_figs.py runs         list every fea_updated.json under data/updating
                                      with its first modes → find which run is "final"
    python paper_figs.py mac2         fig_mac.pdf: (a) baseline | (b) updated, shared bar,
                                      + modal_table.csv / modal_table_updated.csv
                                      + objective.csv (J, Eq. 5) for both models
    python paper_figs.py updated modes freq mac   same figures from fea_updated.json → *_updated
    python paper_figs.py upd_freq     Fig. updating Δf and MAC, baseline → updated, per target
    python paper_figs.py upd_springs  Fig. springs  identified support stiffness per group (plan)

Reads only what the pipeline writes (geometry/topology JSON per stage and
<case>/data/fea/fea_basic.json); modes are computed with the pipeline's own
aoir/fea/ops_builder.py, so the figures are the model in the paper.
Output: <case>/data/figures/<name>.pdf (vector) + .png (600 dpi).
CFG below holds the style defaults; every key can be overridden per case in
case.json -> "figures" (OMA targets and labels, pairing, plan rotation, ...).
Paths in CFG are relative to the case folder.
"""

import csv
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from matplotlib.lines import Line2D

from aoir import paths

ROOT = paths.CASE_DIR          # CFG paths are relative to the case folder
DATA = paths.DATA_DIR

# ═════════════════════════════════════════════════════════════════════════════
CFG = {
    "out_dir": "data/figures",
    "formats": ["pdf", "png"],
    "dpi": 600,
    "width_mm": {"single": 90, "double": 190},     # journal column widths
    "font": ["Times New Roman", "Times", "DejaVu Serif"],
    "font_size": 8,
    "view": {"elev": 28, "azim": -58},              # same camera in every 3D panel
    "zoom3d": 1.2,
    "hinges_skip_rigid": True,     # no release markers on members inside a rigid diaphragm
    "plan_rotation_deg": 0.0,                       # rotate plan views (e.g. 26.1 → OMA frame)

    # stages panel: (folder under data/, caption); missing stages are skipped
    "stages": [("ao_ir", "IFC extraction"),
               ("ao_ir_abstracted", "Abstraction"),
               ("ao_ir_refined", "Control")],

    # modes
    "n_modes": 12,
    "modes": None,                 # e.g. [1, 4, 6, 7]; None → auto (global modes)
    "global_mpr_min": 15.0,        # auto: a mode is global if max(MPR X,Y,RZ) ≥ this [%]
    "n_show": 4,
    "mode_scale_frac": 0.10,       # max displacement = this × plan size
    "oma": [],                     # identified targets [Hz] — set per case in case.json
    "oma_labels": None,            # e.g. ["E1", "E2", ...]: relabel OMA modes (ascending f)
    # FE ↔ OMA pairing:
    #   "mac"  → by MAC against the measured shapes in oma_shapes (recommended)
    #   dict   → manual {fe_mode: oma_freq}
    #   None   → global modes (MPR ≥ global_mpr_min) paired in frequency order
    "pairs": None,
    "oma_shapes": "updating/oma_shapes.json",  # from FDD (tools/make_oma_shapes.py)
    "sensor_tol_xy": 0.6,                  # m — model nodes on the sensor's vertical line
    "mac_min": 0.5,                        # below this an OMA mode is reported as unmatched
    "mac_show_min": 0.3,                   # print the MAC value in a cell from this value
    "mac_rows": 8,                         # fig_mac (mac2): FE modes shown 1..mac_rows
    "updating_dir": "data/updating/run1",  # PSO output: fea_updated.json, pso_log.json, pso_config.json

    # objective J (Eq. 5): computed by aoir/updating/objective.py itself, with the
    # "objective" block and pso.n_modes of <updating_dir>/pso_config.json

    # extruded render (pyvista)
    "extruded_window": [2400, 1600],
}
CFG.update({k: v for k, v in (paths.case_config().get("figures") or {}).items()
            if not k.startswith("_")})
CFG["stages"] = [tuple(s) for s in CFG["stages"]]

# colour by member type — Okabe-Ito subset, validated (CVD ΔE ≥ 11, light surface)
TYPE_COLOR = {"column": "#0072B2", "beam": "#D55E00", "brace": "#009E73",
              "other": "#7a7a7a"}
TYPE_LW = {"column": 0.9, "beam": 0.6, "brace": 0.6, "other": 0.4}   # secondary encoding
INK, INK2, GHOST = "#111111", "#555555", "#c8c8c8"
MODE_RAMP = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]          # one hue, light → dark


# ─────────────────────────────────────────────────────────────────────────────
# style + io
# ─────────────────────────────────────────────────────────────────────────────
def _style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": CFG["font"],
        "font.size": CFG["font_size"], "axes.titlesize": CFG["font_size"],
        "legend.fontsize": CFG["font_size"] - 1, "axes.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    })


def _mm(w):
    return CFG["width_mm"][w] / 25.4


def _save(fig, name):
    if UPDATED and name in ("fig_modes", "fig_freq", "fig_mac_single"):
        name += "_updated"
    od = os.path.join(ROOT, CFG["out_dir"])
    os.makedirs(od, exist_ok=True)
    for ext in CFG["formats"]:
        fig.savefig(os.path.join(od, f"{name}.{ext}"), dpi=CFG["dpi"])
    plt.close(fig)
    print(f"  figures/{name}.{{{','.join(CFG['formats'])}}}")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _kind(itype=None, role=None, a=None, b=None):
    t = (itype or "") + " " + (role or "")
    if "column" in t:
        return "column"
    if any(k in t for k in ("brace", "strut", "tie", "cable")):
        return "brace"
    if "beam" in t:
        return "beam"
    if a is not None:                       # fall back on orientation
        d = np.subtract(b, a)
        L = np.linalg.norm(d) or 1.0
        c = abs(d[2]) / L
        return "column" if c > 0.9 else "beam" if c < 0.2 else "brace"
    return "other"


# ─────────────────────────────────────────────────────────────────────────────
# stage loaders → [(p_i, p_j, kind)], nodes (array or None)
# ─────────────────────────────────────────────────────────────────────────────
def load_stage(folder):
    if folder == "fea":
        M = load_fea()
        if M is None:
            return None
        nm = {n["node_id"]: n["coord"] for n in M["nodes"]}
        segs = [(nm[e["node_i"]], nm[e["node_j"]], _kind(e.get("itype")))
                for e in M["elements"]]
        return segs, np.array(list(nm.values())), M
    d = os.path.join(DATA, folder)
    gp, tp = os.path.join(d, "geometry.json"), os.path.join(d, "topology.json")
    if not os.path.exists(gp):
        return None
    G = _load(gp)
    gmap = {g["element_id"]: g for g in G}
    if os.path.exists(tp) and folder != "ao_ir":
        T = _load(tp)
        nm = {n["node_id"]: n["coord"] for n in T["nodes"]}
        segs = []
        for e in T["elements"]:
            if e["node_i"] not in nm or e["node_j"] not in nm:
                continue
            g = gmap.get(e["element_id"], {})
            a, b = nm[e["node_i"]], nm[e["node_j"]]
            segs.append((a, b, _kind(g.get("inferred_type"), g.get("role"), a, b)))
        return segs, np.array(list(nm.values())), None
    segs = []
    for g in G:
        geo = g.get("geometry") or {}
        a, b = geo.get("start"), geo.get("end")
        if a and b:
            segs.append((a, b, _kind(g.get("inferred_type"), g.get("role"), a, b)))
    return segs, None, None


UPDATED = False          # set by the "updated" argument → model = fea_updated.json


def _upd_path():
    return os.path.join(ROOT, CFG["updating_dir"], "fea_updated.json")


def load_fea(updated=None):
    upd = UPDATED if updated is None else updated
    p = _upd_path() if upd else paths.FEA_BASIC
    return _load(p) if os.path.exists(p) else None


# ─────────────────────────────────────────────────────────────────────────────
# drawing helpers
# ─────────────────────────────────────────────────────────────────────────────
def _rot(xy):
    a = math.radians(CFG["plan_rotation_deg"])
    c, s = math.cos(a), math.sin(a)
    xy = np.asarray(xy, float)
    return np.c_[c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]]


def _ax3d(fig, spec, pts):
    ax = fig.add_subplot(*spec, projection="3d")
    ax.view_init(**CFG["view"])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.02 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    rng = np.maximum(hi - lo, 1e-6)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(rng), zoom=CFG["zoom3d"])   # true proportions, no wasted cube
    ax.set_axis_off()
    ax.set_proj_type("ortho")
    return ax


def _lines3d(ax, segs, color=None, lw=None, z=1, **kw):
    if not segs:
        return
    by = {}
    for a, b, k in segs:
        by.setdefault(k, []).append([a, b])
    for k, L in by.items():
        ax.add_collection3d(Line3DCollection(
            L, colors=color or TYPE_COLOR[k], linewidths=lw or TYPE_LW[k],
            zorder=z, **kw))


def _lines2d(ax, segs, color=None, lw=None, **kw):
    by = {}
    for a, b, k in segs:
        by.setdefault(k, []).append(_rot([a[:2], b[:2]]))
    for k, L in by.items():
        ax.add_collection(LineCollection(L, colors=color or TYPE_COLOR[k],
                                         linewidths=lw or TYPE_LW[k], **kw))
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_axis_off()


def _type_legend(fig, kinds, extra=()):
    h = [Line2D([], [], color=TYPE_COLOR[k], lw=TYPE_LW[k] * 2, label=k.capitalize())
         for k in ("column", "beam", "brace", "other") if k in kinds]
    return list(h) + list(extra)


def _hull(xy):
    P = sorted(map(tuple, xy))
    if len(P) < 3:
        return np.array(P)
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0]-h[-2][0])*(p[1]-h[-2][1]) -
                                   (h[-1][1]-h[-2][1])*(p[0]-h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def _label(ax, text, three_d=True):
    # caption ABOVE the panel (never over the drawing)
    ax.set_title(text, loc="left", pad=1, color=INK, linespacing=1.15)


# ─────────────────────────────────────────────────────────────────────────────
# Fig. stages
# ─────────────────────────────────────────────────────────────────────────────
def fig_stages():
    rows = []
    for folder, cap in CFG["stages"]:
        s = load_stage(folder)
        if s:
            rows.append((cap, *s))
    if not rows:
        print("  stages: no stage data found")
        return
    n = len(rows)
    fig = plt.figure(figsize=(_mm("double"), _mm("double") / n * 0.85))
    allp = np.array([p for r in rows for a, b, _ in r[1] for p in (a, b)])
    kinds = set()
    for i, (cap, segs, nodes, M) in enumerate(rows):
        ax = _ax3d(fig, (1, n, i + 1), allp)
        _lines3d(ax, segs)
        kinds |= {k for *_, k in segs}
        if nodes is not None and M is None:
            ax.scatter(*nodes.T, s=0.6, c=INK, depthshade=False, linewidths=0)
        sub = f"{len(segs)} members" + (f", {len(nodes)} nodes" if nodes is not None else "")
        _label(ax, f"({chr(97+i)}) {cap}\n{sub}")
        if M is not None:
            _draw_supports3d(ax, M, small=True)
    fig.legend(handles=_type_legend(fig, kinds), loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(wspace=0, left=0, right=1, top=0.86, bottom=0.08)
    _save(fig, "fig_stages")


# ─────────────────────────────────────────────────────────────────────────────
# Fig. idealisation
# ─────────────────────────────────────────────────────────────────────────────
_SUP = {"fixed": ("s", INK), "pinned": ("^", INK), "vertical_only": ("o", "none"),
        "roller": ("o", "none")}


def _supports(M):
    nm = {n["node_id"]: n["coord"] for n in M["nodes"]}
    out = []
    for s in M["supports"]:
        c = nm.get(s["node_id"])
        if c is None:
            continue
        t = "spring" if s.get("k_trans") or s.get("k_rot") else s.get("type", "fixed")
        out.append((c, t, s))
    return out


def _draw_supports3d(ax, M, small=False):
    sz = 6 if small else 14
    for t in ("fixed", "pinned", "vertical_only", "roller", "spring"):
        P = np.array([c for c, tt, _ in _supports(M) if tt == t])
        if not len(P):
            continue
        if t == "spring":
            ax.scatter(*P.T, s=sz, marker="D", facecolors="white", edgecolors=INK,
                       linewidths=0.5, depthshade=False, zorder=5)
        else:
            m, fc = _SUP.get(t, ("s", INK))
            ax.scatter(*P.T, s=sz, marker=m, facecolors=fc, edgecolors=INK,
                       linewidths=0.5, depthshade=False, zorder=5)


def _hinges(M, frac=0.07):
    nm = {n["node_id"]: n["coord"] for n in M["nodes"]}
    rigid = set()
    if CFG["hinges_skip_rigid"]:
        for d in M.get("diaphragms", []):
            if d.get("mode", "rigid") == "rigid":
                rigid.update(d.get("slaves", []))
                if d.get("frame_master") is not None:
                    rigid.add(d["frame_master"])
    H = []
    for e in M["elements"]:
        if e["node_i"] in rigid and e["node_j"] in rigid:
            continue
        r = e.get("releases") or {}
        a, b = np.array(nm[e["node_i"]]), np.array(nm[e["node_j"]])
        for end, p, q in (("i", a, b), ("j", b, a)):
            v = r.get(end) or [0] * 6
            if v[4] or v[5]:
                H.append(p + frac * (q - p))
    return np.array(H)


def fig_ideal():
    M = load_fea()
    if M is None:
        print("  ideal: fea_basic.json not found")
        return
    nm = {n["node_id"]: n["coord"] for n in M["nodes"]}
    segs = [(nm[e["node_i"]], nm[e["node_j"]], _kind(e.get("itype"))) for e in M["elements"]]
    pts = np.array([p for a, b, _ in segs for p in (a, b)])
    fig = plt.figure(figsize=(_mm("double"), _mm("double") * 0.48))
    ax = _ax3d(fig, (1, 2, 1), pts)
    _lines3d(ax, segs)
    H = _hinges(M)
    if len(H):
        ax.scatter(*H.T, s=2.5, facecolors="white", edgecolors=INK, linewidths=0.3,
                   depthshade=False)
    _draw_supports3d(ax, M)
    rigid = [d for d in M["diaphragms"] if d.get("mode", "rigid") == "rigid"]
    for d in rigid:
        ids = [x for x in d["slaves"] if x in nm]
        if len(ids) < 3:
            continue
        P = np.array([nm[x] for x in ids])
        h = _hull(P[:, :2])
        z = np.median(P[:, 2])
        ax.add_collection3d(Poly3DCollection([[(x, y, z) for x, y in h]],
                                             facecolors="#0072B2", alpha=0.10,
                                             edgecolors="none"))
    _label(ax, "(a) FE idealisation")

    ax2 = fig.add_subplot(1, 2, 2)
    _lines2d(ax2, segs)
    for d in rigid:
        ids = [x for x in d["slaves"] if x in nm]
        if len(ids) >= 3:
            h = _rot(_hull(np.array([nm[x][:2] for x in ids])))
            ax2.fill(*h.T, color="#0072B2", alpha=0.08, lw=0)
    if len(H):
        h2 = _rot(H[:, :2])
        ax2.scatter(*h2.T, s=2.5, facecolors="white", edgecolors=INK, linewidths=0.3,
                    zorder=4)
    for t in ("fixed", "pinned", "vertical_only", "roller", "spring"):
        P = [c for c, tt, _ in _supports(M) if tt == t]
        if not P:
            continue
        P = _rot(np.array(P)[:, :2])
        m, fc = ("D", "white") if t == "spring" else _SUP.get(t, ("s", INK))
        ax2.scatter(*P.T, s=10, marker=m, facecolors=fc, edgecolors=INK,
                    linewidths=0.5, zorder=5)
    _label(ax2, "(b) Plan", three_d=False)

    sup = _supports(M)
    k = sorted({s.get("k_trans") for _, t, s in sup if t == "spring" and s.get("k_trans")})
    extra = ([Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=3,
                     label="Moment release (RY, RZ)")] if len(H) else [])

    def _sci(x):
        m, e = f"{x:.1e}".split("e")
        e = int(e)
        return f"$10^{{{e}}}$" if m == "1.0" else f"${m}\\times10^{{{e}}}$"
    names = {"fixed": "Fixed", "pinned": "Pinned", "vertical_only": "Vertical only",
             "roller": "Roller",
             "spring": "Elastic (k = " + ", ".join(_sci(x) for x in k) + " N/m)"}
    for t in ("fixed", "pinned", "vertical_only", "spring"):
        if any(tt == t for _, tt, _ in sup):
            m, fc = ("D", "white") if t == "spring" else _SUP.get(t, ("s", INK))
            extra.append(Line2D([], [], ls="", marker=m, mfc=fc if fc != "none" else "white",
                                mec=INK, ms=4, label=names[t] + " support"))
    if rigid:
        extra.append(matplotlib.patches.Patch(color="#0072B2", alpha=0.15,
                                              label="Rigid diaphragm"))
    fig.legend(handles=_type_legend(fig, {k for *_, k in segs}, extra), loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(wspace=0.02, left=0, right=1, top=0.94, bottom=0.12)
    _save(fig, "fig_idealisation")


# ─────────────────────────────────────────────────────────────────────────────
# Fig. extruded (pyvista)
# ─────────────────────────────────────────────────────────────────────────────
def _profile(name, d, w):
    n = (name or "").upper()
    if n.startswith(("RO", "TRON", "CHS", "TUBO", "PIPE")):
        t = np.linspace(0, 2 * np.pi, 17)[:-1]
        return np.c_[d / 2 * np.cos(t), d / 2 * np.sin(t)]
    if n.startswith(("HE", "IPE", "UB", "UC", "W")):
        tf, tw = max(0.07 * d, 0.006), max(0.045 * d, 0.004)
        y, z = d / 2, w / 2
        return np.array([[-y, -z], [-y, z], [-y + tf, z], [-y + tf, tw / 2],
                         [y - tf, tw / 2], [y - tf, z], [y, z], [y, -z],
                         [y - tf, -z], [y - tf, -tw / 2], [-y + tf, -tw / 2],
                         [-y + tf, -z]])
    if n.startswith("L"):
        t = max(0.1 * d, 0.006)
        return np.array([[0, 0], [d, 0], [d, t], [t, t], [t, w], [0, w]]) - [d / 3, w / 3]
    return np.array([[-d / 2, -w / 2], [d / 2, -w / 2], [d / 2, w / 2], [-d / 2, w / 2]])


def _local_axes(a, b, angle):
    x = np.subtract(b, a, dtype=float)
    x /= np.linalg.norm(x) or 1.0
    dz = abs(x[2]); dx = abs(x[0]); dy = abs(x[1])
    v = np.array([1.0, 0, 0]) if (dz > dx and dz > dy) else np.array([0, 0, 1.0])
    if angle:
        th = math.radians(angle)
        v = (v * math.cos(th) + np.cross(x, v) * math.sin(th)
             + x * np.dot(x, v) * (1 - math.cos(th)))
    z = v - np.dot(v, x) * x
    z /= np.linalg.norm(z) or 1.0
    y = np.cross(z, x)
    return x, y, z


def fig_extruded():
    try:
        import pyvista as pv
    except ImportError:
        print("  extruded: pyvista not installed (pip install pyvista) — skipped")
        return
    M = load_fea()
    if M is None:
        print("  extruded: fea_basic.json not found")
        return
    nm = {n["node_id"]: np.array(n["coord"], float) for n in M["nodes"]}
    pts, faces, kind = [], [], []
    KID = {"column": 0, "beam": 1, "brace": 2, "other": 3}
    for e in M["elements"]:
        a, b = nm[e["node_i"]], nm[e["node_j"]]
        d = float(e.get("t3") or 0) or 0.10
        w = float(e.get("t2") or 0) or d
        if d > 3.0:                     # section depth given in mm
            d, w = d / 1000.0, w / 1000.0
        i33, i22 = float(e.get("I33") or 0), float(e.get("I22") or 0)
        if i33 and i22 and (i33 > i22) != (d > w):
            d, w = w, d
        prof = _profile(e.get("section"), d, w)[:, ::-1]
        _, y, z = _local_axes(a, b, float(e.get("angle", 0) or 0))
        k = len(prof)
        base = len(pts)
        for p in (a, b):
            for py, pz in prof:
                pts.append(p + py * y + pz * z)
        kk = KID[_kind(e.get("itype"))]
        for i in range(k):
            j = (i + 1) % k
            faces.append([4, base + i, base + j, base + k + j, base + k + i])
            kind.append(kk)
        faces.append([k] + [base + i for i in range(k)]); kind.append(kk)
        faces.append([k] + [base + k + i for i in range(k)]); kind.append(kk)
    mesh = pv.PolyData(np.array(pts), np.hstack(faces))
    mesh.cell_data["kind"] = np.array(kind)
    W, Hh = CFG["extruded_window"]
    pl = pv.Plotter(off_screen=True, window_size=[W, Hh])
    pl.set_background("white")
    for name, kid in KID.items():
        sub = mesh.extract_cells(np.where(mesh.cell_data["kind"] == kid)[0])
        if sub.n_cells:
            pl.add_mesh(sub, color=TYPE_COLOR[name], smooth_shading=False,
                        specular=0.2, ambient=0.25)
    el, az = math.radians(CFG["view"]["elev"]), math.radians(CFG["view"]["azim"])
    c = mesh.center
    r = mesh.length
    pl.camera.focal_point = c
    pl.camera.position = (c[0] + r * math.cos(el) * math.cos(az),
                          c[1] + r * math.cos(el) * math.sin(az),
                          c[2] + r * math.sin(el))
    pl.camera.up = (0, 0, 1)
    pl.enable_parallel_projection()
    pl.reset_camera(); pl.camera.zoom(1.15)
    pl.enable_anti_aliasing("ssaa")
    od = os.path.join(ROOT, CFG["out_dir"]); os.makedirs(od, exist_ok=True)
    img = pl.screenshot(None, return_img=True)
    pl.close()
    nz = np.where((img[..., :3] < 250).any(-1))          # crop white margins
    if len(nz[0]):
        m = 20
        img = img[max(nz[0].min() - m, 0):nz[0].max() + m,
                  max(nz[1].min() - m, 0):nz[1].max() + m]
    plt.imsave(os.path.join(od, "fig_extruded.png"), img, dpi=CFG["dpi"])
    print("  figures/fig_extruded.png")


# ─────────────────────────────────────────────────────────────────────────────
# modal analysis with the pipeline's own builder
# ─────────────────────────────────────────────────────────────────────────────
def run_modal(M):
    from aoir.fea import ops_builder as ob
    import openseespy.opensees as ops
    r = ob.build(M)
    n = CFG["n_modes"]
    f, _ = ob.eigen(n)
    try:
        mp = ops.modalProperties("-return")
        mpr = np.c_[mp["partiMassRatiosMX"], mp["partiMassRatiosMY"],
                    mp["partiMassRatiosRMZ"]][:n]
    except Exception:
        mpr = np.full((n, 3), np.nan)
    U = {}
    for nid in r["node_map"]:
        U[nid] = np.array([ops.nodeEigenvector(nid, k + 1)[:3] for k in range(n)])
    return np.array(f), mpr, U, r


def _modal(cache):
    if "modal" not in cache:
        cache["modal"] = run_modal(load_fea())
    return cache["modal"]


def _oma_shapes():
    """oma_shapes.json with mode ids relabelled by CFG["oma_labels"] (ascending f)."""
    p = os.path.join(ROOT, CFG["oma_shapes"])
    if not os.path.exists(p):
        return None
    J = _load(p)
    lab = CFG.get("oma_labels")
    if lab:
        order = sorted(range(len(J["modes"])), key=lambda j: J["modes"][j]["f_target"])
        for r_, j in enumerate(order):
            if r_ < len(lab):
                J["modes"][j]["id"] = lab[r_]
    return J


def _olab(j):
    lab = CFG.get("oma_labels") or []
    return lab[j] if j < len(lab) else f"O{j+1}"


def fe_at_sensors(U, r, J):
    """FE mode shapes sampled like the sensors: (n_modes, n_channels)."""
    nm = r["node_map"]
    ids = list(nm)
    C = np.array([nm[i] for i in ids])
    out = []
    for ch in J["channels"]:
        p, d = np.array(ch["point"], float), np.array(ch["dir"], float)
        dxy = np.hypot(C[:, 0] - p[0], C[:, 1] - p[1])
        line = [ids[i] for i in np.where(dxy < CFG["sensor_tol_xy"])[0]]
        if not line:
            j = int(np.argmin(np.linalg.norm(C - p, axis=1)))
            print(f"  WARNING: no model node within {CFG['sensor_tol_xy']} m (plan) of "
                  f"{ch['name']} — nearest node {ids[j]} used")
            u = U[ids[j]]
        else:
            best = {}
            for i in line:
                key = round(nm[i][2], 2)
                dxy = math.hypot(nm[i][0] - p[0], nm[i][1] - p[1])
                if key not in best or dxy < best[key][0]:
                    best[key] = (dxy, i)
            line = [best[k][1] for k in sorted(best)]
            z = [nm[i][2] for i in line]
            k = int(np.searchsorted(z, p[2]))
            if k <= 0 or k >= len(z):
                u = U[line[0 if k <= 0 else -1]]
            else:
                a, b = line[k - 1], line[k]
                w = (p[2] - z[k - 1]) / ((z[k] - z[k - 1]) or 1.0)
                u = (1 - w) * U[a] + w * U[b]
        out.append(u @ d)
    return np.array(out).T


def mac_matrix(A, B):
    """MAC between rows of A (n×c) and rows of B (m×c) → n×m."""
    num = np.abs(A @ B.T) ** 2
    return num / np.outer((A * A).sum(1), (B * B).sum(1))


def _mac(cache):
    if "mac" not in cache:
        J = _oma_shapes()
        if J is None:
            cache["mac"] = None
        else:
            f, mpr, U, r = _modal(cache)
            Phi = fe_at_sensors(U, r, J)
            Om = np.array([m["shape"] for m in J["modes"]])
            cache["mac"] = (mac_matrix(Phi, Om), J)
    return cache["mac"]


def _pairs(cache):
    """{fe_index: {"id", "f", "mac"}}"""
    f, mpr, U, r = _modal(cache)
    P = CFG["pairs"]
    mm = _mac(cache)
    if P == "mac" and mm is not None:
        Mx, J = mm
        out, used_fe, used_o = {}, set(), set()
        for i, j in sorted(np.ndindex(*Mx.shape), key=lambda ij: -Mx[ij]):
            if i in used_fe or j in used_o:
                continue
            m = J["modes"][j]
            used_o.add(j)
            if Mx[i, j] < CFG["mac_min"]:
                continue                      # no FE mode resembles it → unmatched
            out[i] = {"id": m["id"], "f": m["f_target"], "mac": float(Mx[i, j])}
            used_fe.add(i)
            if len(used_o) == Mx.shape[1]:
                break
        return out
    if P == "mac":
        print("  NOTE: oma_shapes not found — pairing by frequency order")
        P = None
    if isinstance(P, dict):
        out = {m - 1: {"id": _olab(j), "f": t, "mac": None}
               for j, (m, t) in enumerate(sorted(P.items(), key=lambda x: x[1]))}
    else:
        g = [i for i in range(len(f)) if np.nanmax(mpr[i]) >= CFG["global_mpr_min"]]
        out = {i: {"id": _olab(j), "f": t, "mac": None}
               for j, (i, t) in enumerate(zip(g, CFG["oma"]))}
    if mm is not None:
        for i, p in out.items():
            j = [m["id"] for m in mm[1]["modes"]].index(p["id"]) if p["id"] in \
                [m["id"] for m in mm[1]["modes"]] else None
            if j is not None:
                p["mac"] = float(mm[0][i, j])
    return out


def _select(cache):
    if CFG["modes"]:
        return [m - 1 for m in CFG["modes"]]
    pr = _pairs(cache)
    return sorted(pr, key=lambda i: pr[i]["f"])[:CFG["n_show"]]


def _mode_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("mode", MODE_RAMP)


def fig_modes(cache):
    M = load_fea()
    if M is None:
        print("  modes: fea_basic.json not found")
        return
    f, mpr, U, r = _modal(cache)
    sel = _select(cache)
    pairs = _pairs(cache)
    nm = r["node_map"]
    els = [(e["node_i"], e["node_j"]) for e in r["elements"]]
    P0 = np.array([nm[i] for e in els for i in e])
    L = np.ptp(P0[:, :2], 0).max()
    cmap = _mode_cmap()
    m = len(sel)
    fig = plt.figure(figsize=(_mm("double"), _mm("double") / m * 1.9))
    for col, k in enumerate(sel):
        u = {nid: U[nid][k] for nid in nm}
        umax = max(np.linalg.norm(u[i]) for e in els for i in e) or 1.0
        s = CFG["mode_scale_frac"] * L / umax
        und = [(nm[i], nm[j], "other") for i, j in els]
        dfm = [[np.add(nm[i], s * u[i]), np.add(nm[j], s * u[j])] for i, j in els]
        mag = np.array([(np.linalg.norm(u[i]) + np.linalg.norm(u[j])) / 2 / umax
                        for i, j in els])
        ax = _ax3d(fig, (2, m, col + 1), P0)
        _lines3d(ax, und, color=GHOST, lw=0.3)
        ax.add_collection3d(Line3DCollection(dfm, colors=cmap(mag), linewidths=0.6))
        dom = ["X", "Y", "RZ"][int(np.nanargmax(mpr[k]))]
        t = f"Mode {k+1}   {f[k]:.3f} Hz"
        if k in pairs:
            p = pairs[k]
            t += f"\n{p['id']} {p['f']:.3f} Hz ({100*(f[k]-p['f'])/p['f']:+.1f}%)"
            if p["mac"] is not None:
                t += f"   MAC {p['mac']:.2f}"
        t += f"\nMPR {dom} {np.nanmax(mpr[k]):.0f}%"
        _label(ax, f"({chr(97+col)}) " + t)
        ax2 = fig.add_subplot(2, m, m + col + 1)
        _lines2d(ax2, und, color=GHOST, lw=0.3)
        d2 = [_rot([a[:2], b[:2]]) for a, b in dfm]
        ax2.add_collection(LineCollection(d2, colors=cmap(mag), linewidths=0.6))
        ax2.autoscale()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cax = fig.add_axes([0.35, 0.02, 0.3, 0.012])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Normalised modal displacement", color=INK2)
    cb.outline.set_linewidth(0.4)
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0, right=1, top=0.88, bottom=0.08)
    _save(fig, "fig_modes")


# ─────────────────────────────────────────────────────────────────────────────
# modal tables + objective
# ─────────────────────────────────────────────────────────────────────────────
def _table_rows(cache):
    f, mpr, U, r = _modal(cache)
    pairs = _pairs(cache)
    rows = []
    mm = _mac(cache)
    if mm is not None:                        # OMA modes with no FE counterpart
        got = {p["id"] for p in pairs.values()}
        for m in mm[1]["modes"]:
            if m["id"] not in got:
                j = [x["id"] for x in mm[1]["modes"]].index(m["id"])
                rows.append({"oma": m["id"], "f_oma": m["f_target"], "fe_mode": "-",
                             "f_fe": float("nan"), "err_pct": float("nan"),
                             "mac": float(mm[0][:, j].max()), "mpr_x": float("nan"),
                             "mpr_y": float("nan"), "mpr_rz": float("nan")})
    for k, p in sorted(pairs.items(), key=lambda x: x[1]["f"]):
        t = p["f"]
        rows.append({"oma": p["id"], "f_oma": t, "fe_mode": k + 1, "f_fe": f[k],
                     "err_pct": 100 * (f[k] - t) / t,
                     "mac": p["mac"] if p["mac"] is not None else float("nan"),
                     "mpr_x": mpr[k, 0], "mpr_y": mpr[k, 1], "mpr_rz": mpr[k, 2]})
    rows.sort(key=lambda x: x["f_oma"])
    return rows


def _write_tables(rows, sfx):
    od = os.path.join(ROOT, CFG["out_dir"]); os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, f"modal_table{sfx}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:
            w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                        for k, v in x.items()})
    with open(os.path.join(od, f"modal_table{sfx}.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
                 "OMA & $f_\\mathrm{OMA}$ [Hz] & FE mode & $f_\\mathrm{FE}$ [Hz] & "
                 "$\\Delta f$ [\\%] & MAC & MPR$_X$ [\\%] & MPR$_Y$ [\\%] & "
                 "MPR$_{RZ}$ [\\%] \\\\\n\\midrule\n")
        for x in rows:
            if x["fe_mode"] == "-":
                fh.write(f"{x['oma']} & {x['f_oma']:.3f} & \\multicolumn{{7}}{{l}}"
                         f"{{no FE match (max MAC {x['mac']:.2f})}} \\\\\n")
                continue
            fh.write(f"{x['oma']} & {x['f_oma']:.3f} & {x['fe_mode']} & {x['f_fe']:.3f} & "
                     f"{x['err_pct']:+.1f} & {x['mac']:.2f} & {x['mpr_x']:.1f} & "
                     f"{x['mpr_y']:.1f} & {x['mpr_rz']:.1f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"  figures/modal_table{sfx}.csv, modal_table{sfx}.tex")


def _pso_objective_module():
    from aoir.updating import objective
    return objective


class _Res:
    def __init__(self, freqs, shapes):
        self.ok, self.freqs, self.shapes = True, np.asarray(freqs), np.asarray(shapes)


def objective(cache):
    """J (Eq. 5) evaluated by aoir/updating/objective.py with the run's own
    pso_config.json (weights q, eps_f, eps_mac, lambdas, pairing, n_modes).
    Returns (out_dict, [per-target rows])."""
    ob = _pso_objective_module()
    pc = _load(os.path.join(ROOT, CFG["updating_dir"], "pso_config.json"))
    oc = pc["objective"]
    nmod = int(pc.get("pso", {}).get("n_modes", CFG["n_modes"]))
    f, mpr, U, r = _modal(cache)
    J = _oma_shapes()
    Phi = fe_at_sensors(U, r, J)[:nmod]
    om = J["modes"]
    rows_o = [int(np.argmin([abs(x["f_target"] - m["f_meas"]) for x in om]))
              for m in oc["modes"]]
    meas = np.array([om[k]["shape"] for k in rows_o])
    out = ob.evaluate(_Res(f[:nmod], Phi), oc, meas_shapes=meas)
    q = np.array([m.get("q", 1.0) for m in oc["modes"]], float)
    q = q / q.sum() if q.sum() > 0 else q
    eps_f, eps_m = float(oc.get("eps_f", 0.02)), float(oc.get("eps_mac", 0.05))
    terms = []
    for j, m in enumerate(oc["modes"]):
        p, fm, mv = out["pairs"][j], out["f_model"][j], out["mac"][j]
        tf = tm = float("nan")
        if p is not None:
            rr = (fm - m["f_meas"]) / (eps_f * m["f_meas"])
            tf, tm = q[j] * rr * rr, q[j] * (1.0 - mv) / eps_m
        terms.append({"target": om[rows_o[j]]["id"], "q": q[j],
                      "fe_mode": "-" if p is None else p + 1,
                      "f_fe": float("nan") if fm is None else fm,
                      "df_pct": float("nan") if fm is None
                      else 100 * (fm - m["f_meas"]) / m["f_meas"],
                      "mac": mv, "J_f_term": tf, "J_mac_term": tm})
    return out, terms


# ─────────────────────────────────────────────────────────────────────────────
# Fig. freq
# ─────────────────────────────────────────────────────────────────────────────
def fig_freq(cache):
    M = load_fea()
    if M is None:
        print("  freq: model json not found")
        return
    rows = _table_rows(cache)
    _write_tables(rows, "_updated" if UPDATED else "")

    lo = min(np.nanmin([x["f_oma"], x["f_fe"]]) for x in rows)
    hi = max(np.nanmax([x["f_oma"], x["f_fe"]]) for x in rows)
    fig, ax = plt.subplots(figsize=(_mm("single"), 0.32 * len(rows) + 0.5))
    for i, x in enumerate(rows):
        y = len(rows) - 1 - i
        if x["fe_mode"] == "-":
            ax.scatter(x["f_oma"], y, s=22, facecolors="white", edgecolors=INK, lw=0.8, zorder=3)
            ax.text(x["f_oma"] + 0.03 * (hi - lo + 1), y, "no FE match", va="center", color=INK2,
                    style="italic")
            continue
        ax.plot([x["f_oma"], x["f_fe"]], [y, y], color=GHOST, lw=1.5, zorder=1,
                solid_capstyle="round")
        ax.scatter(x["f_oma"], y, s=22, facecolors="white", edgecolors=INK, lw=0.8, zorder=3)
        ax.scatter(x["f_fe"], y, s=22, color="#0072B2", edgecolors="white", lw=0.8, zorder=4)
        ax.text(max(x["f_oma"], x["f_fe"]) + 0.03 * (hi - lo + 1), y, f"{x['err_pct']:+.1f}%",
                va="center", color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([x["oma"] if x["fe_mode"] == "-" else
                        f"{x['oma']} / mode {x['fe_mode']}"
                        + ("" if np.isnan(x["mac"]) else f"  (MAC {x['mac']:.2f})")
                        for x in rows][::-1])
    ax.set_xlabel("Frequency [Hz]")
    ax.set_xlim(lo - 0.05 * (hi - lo) - 0.1, hi + 0.18 * (hi - lo) + 0.35)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4.5, label="OMA"),
        Line2D([], [], ls="", marker="o", mfc="#0072B2", mec="white", ms=5,
               label="FE updated" if UPDATED else "FE baseline")],
        loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1, 1.0))
    _save(fig, "fig_freq")


# ─────────────────────────────────────────────────────────────────────────────
# Fig. MAC — single model (legacy, → fig_mac_single)
# ─────────────────────────────────────────────────────────────────────────────
def _mac_panel(ax, Mx, J, f, pairs, nrows, cmap):
    n = min(nrows, Mx.shape[0])
    m = Mx.shape[1]
    A = Mx[:n]
    im = ax.imshow(A, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(n):
        for j in range(m):
            if A[i, j] >= CFG["mac_show_min"]:
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center",
                        color="white" if A[i, j] > 0.6 else INK,
                        fontsize=CFG["font_size"] - 1)
    ids = [x["id"] for x in J["modes"]]
    for i, p in pairs.items():
        if i >= n:
            print(f"  WARNING: {p['id']} paired to FE mode {i+1} (> {n}, not shown)")
            continue
        j = ids.index(p["id"])
        ax.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                                  ec=INK, lw=0.9, clip_on=False))
    ax.set_xticks(range(m))
    ax.set_xticklabels([f"{x['id']}\n{x['f_target']:.3f}" for x in J["modes"]])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{i+1}  {f[i]:.3f}" for i in range(n)])
    ax.xaxis.set_ticks_position("top"); ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def fig_mac(cache):
    if load_fea() is None:
        print("  mac: model json not found")
        return
    mm = _mac(cache)
    if mm is None:
        print(f"  mac: {CFG['oma_shapes']} not found — skipped")
        return
    Mx, J = mm
    f = _modal(cache)[0]
    pairs = _pairs(cache)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("mac", ["#ffffff"] + MODE_RAMP)
    n = Mx.shape[0]
    fig, ax = plt.subplots(figsize=(_mm("single"), 0.17 * n + 0.7))
    im = _mac_panel(ax, Mx, J, f, pairs, n, cmap)
    ax.set_xlabel("OMA mode, frequency [Hz]")
    ax.set_ylabel("FE mode, frequency [Hz]")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("MAC", color=INK2); cb.outline.set_linewidth(0.4)
    _save(fig, "fig_mac_single")
    _write_mac_csv(Mx, J, f, "_updated" if UPDATED else "")


def _write_mac_csv(Mx, J, f, sfx):
    od = os.path.join(ROOT, CFG["out_dir"]); os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, f"mac_matrix{sfx}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fe_mode", "f_fe"] + [x["id"] for x in J["modes"]])
        for i in range(Mx.shape[0]):
            w.writerow([i + 1, round(float(f[i]), 4)] + [round(float(v), 3) for v in Mx[i]])
    print(f"  figures/mac_matrix{sfx}.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Fig. MAC — baseline | updated (fig_mac.pdf) + tables + J
# ─────────────────────────────────────────────────────────────────────────────
def fig_mac_both():
    up = _upd_path()
    if not os.path.exists(up):
        print(f"  mac2: {up} not found — set CFG['updating_dir'] (python paper_figs.py runs)")
        return
    if _oma_shapes() is None:
        print(f"  mac2: {CFG['oma_shapes']} not found — skipped")
        return
    print(f"  baseline: data/fea/fea_basic.json")
    print(f"  updated : {os.path.relpath(up, ROOT)}  "
          f"(modified {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(up)))})")
    caches = {"Baseline": {"modal": run_modal(load_fea(False))},
              "Updated": {"modal": run_modal(load_fea(True))}}

    nr = CFG["mac_rows"]
    cmap = plt.get_cmap("Blues")
    fig, axs = plt.subplots(1, 2, figsize=(_mm("double"), 0.19 * nr + 0.95))
    od = os.path.join(ROOT, CFG["out_dir"]); os.makedirs(od, exist_ok=True)
    obj_rows = []
    for col, (name, c) in enumerate(caches.items()):
        Mx, J = _mac(c)
        f = _modal(c)[0]
        pairs = _pairs(c)
        ax = axs[col]
        im = _mac_panel(ax, Mx, J, f, pairs, nr, cmap)
        ax.set_title(f"({chr(97+col)}) {name}", loc="left", color=INK, pad=4)
        ax.set_xlabel("OMA mode, frequency [Hz]")
        if col == 0:
            ax.set_ylabel("FE mode, frequency [Hz]")
        sfx = "" if name == "Baseline" else "_updated"
        _write_mac_csv(Mx, J, f, sfx)
        _write_tables(_table_rows(c), sfx)
        # console check
        print(f"  [{name}] pairs:")
        for k, p in sorted(pairs.items(), key=lambda x: x[1]["f"]):
            print(f"    {p['id']} {p['f']:.3f} ↔ FE{k+1} {f[k]:.3f} Hz "
                  f"({100*(f[k]-p['f'])/p['f']:+.2f}%)  MAC {p['mac']:.2f}")
        out, terms = objective(c)
        print(f"  [{name}] J = {out['J']:.4f}  (J_f {out['J_freq']:.4f}, "
              f"J_MAC {out['J_mac']:.4f})")
        fig_p = {p["id"]: k for k, p in pairs.items()}
        for t in terms:
            if t["q"] > 0 and fig_p.get(t["target"]) != \
                    (None if t["fe_mode"] == "-" else t["fe_mode"] - 1):
                print(f"    NOTE: objective pairs {t['target']} → FE{t['fe_mode']}, "
                      f"figure → FE{fig_p.get(t['target'], -1) + 1}")
            obj_rows.append({"model": name.lower(), **t, "J_freq": out["J_freq"],
                             "J_mac": out["J_mac"], "J": out["J"]})
        if out["unpaired"]:
            print(f"    WARNING: unpaired targets with q > 0: {out['unpaired']}")
        if out["suspect"]:
            print(f"    WARNING: suspect pairs: {out['suspect']}")
    L, R, B, T = 0.09, 0.90, 0.03, 0.80
    fig.subplots_adjust(left=L, right=R, bottom=B, top=T, wspace=0.28)
    cax = fig.add_axes([R + 0.015, B, 0.012, T - B])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("MAC", color=INK2); cb.outline.set_linewidth(0.4)
    _save(fig, "fig_mac")

    with open(os.path.join(od, "objective.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(obj_rows[0]))
        w.writeheader()
        for x in obj_rows:
            w.writerow({k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
                        for k, v in x.items()})
    print(f"  figures/objective.csv   (aoir/updating/objective.py, "
          f"{CFG['updating_dir']}/pso_config.json)")


# ─────────────────────────────────────────────────────────────────────────────
# runs — which updating folder is the "final" one?
# ─────────────────────────────────────────────────────────────────────────────
def list_runs():
    base = os.path.join(DATA, "updating")
    found = []
    for dp, _, fn in os.walk(base):
        if "fea_updated.json" in fn:
            found.append(os.path.join(dp, "fea_updated.json"))
    if not found:
        print(f"  runs: no fea_updated.json under {base}")
        return
    found.sort(key=os.path.getmtime)
    for p in found:
        try:
            f = run_modal(_load(p))[0]
        except Exception as ex:
            print(f"  {os.path.relpath(p, ROOT)}: modal failed ({ex})")
            continue
        ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
        mark = " <- CFG" if os.path.normcase(os.path.abspath(p)) == \
            os.path.normcase(os.path.abspath(_upd_path())) else ""
        print(f"  {ts}  {os.path.relpath(os.path.dirname(p), ROOT)}{mark}")
        print("      " + " ".join(f"{x:.3f}" for x in f[:8]))


# ─────────────────────────────────────────────────────────────────────────────
# Updating figures (PSO output in CFG["updating_dir"])
# ─────────────────────────────────────────────────────────────────────────────
def _upd_files():
    d = os.path.join(ROOT, CFG["updating_dir"])
    need = ["fea_updated.json", "pso_log.json", "pso_config.json"]
    if not all(os.path.exists(os.path.join(d, n)) for n in need):
        print(f"  updating: {CFG['updating_dir']} lacks {need}")
        return None
    return {n.split(".")[0]: _load(os.path.join(d, n)) for n in need}


def fig_upd_freq():
    """Δf and MAC per OMA target, baseline → updated (both paired by MAC)."""
    F = _upd_files()
    if F is None or _oma_shapes() is None:
        return
    cb = {"modal": run_modal(load_fea(False))}
    cu = {"modal": run_modal(F["fea_updated"])}
    pb, pu = _pairs(cb), _pairs(cu)
    fb, fu = cb["modal"][0], cu["modal"][0]
    J = _oma_shapes()
    rows = []
    for m in J["modes"]:
        kb = next((k for k, p in pb.items() if p["id"] == m["id"]), None)
        ku = next((k for k, p in pu.items() if p["id"] == m["id"]), None)
        t = m["f_target"]
        rows.append({"id": m["id"], "f": t,
                     "db": None if kb is None else 100 * (fb[kb] - t) / t,
                     "du": None if ku is None else 100 * (fu[ku] - t) / t,
                     "mb": None if kb is None else pb[kb]["mac"],
                     "mu": None if ku is None else pu[ku]["mac"],
                     "kb": kb, "ku": ku})
    fig, ax = plt.subplots(figsize=(_mm("single"), 0.34 * len(rows) + 0.7))
    span = max(abs(x) for r_ in rows for x in (r_["db"], r_["du"]) if x is not None)
    span = max(span, 1.0) * 1.15
    ax.axvline(0, color=INK2, lw=0.5, zorder=1)
    for i, r_ in enumerate(rows):
        y = len(rows) - 1 - i
        if r_["db"] is None and r_["du"] is None:
            ax.text(0, y, "  not reproduced by the FE model", va="center",
                    color=INK2, style="italic")
            continue
        if r_["db"] is not None and r_["du"] is not None:
            ax.annotate("", xy=(r_["du"], y), xytext=(r_["db"], y),
                        arrowprops=dict(arrowstyle="-|>", color=GHOST, lw=1.0,
                                        shrinkA=3, shrinkB=3), zorder=2)
        if r_["db"] is not None:
            ax.scatter(r_["db"], y, s=22, facecolors="white", edgecolors=INK, lw=0.8, zorder=3)
        if r_["du"] is not None:
            ax.scatter(r_["du"], y, s=22, color="#0072B2", edgecolors="white", lw=0.8, zorder=4)
        mtxt = (f"MAC {r_['mb']:.2f} → {r_['mu']:.2f}"
                if r_["mb"] is not None and r_["mu"] is not None else "")
        ax.text(span * 1.04, y, mtxt, va="center", color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r_['id']}  {r_['f']:.3f} Hz" for r_ in rows][::-1])
    ax.set_xlim(-span, span)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(r"$\Delta f = (f_\mathrm{FE} - f_\mathrm{OMA})/f_\mathrm{OMA}$ [%]")
    ax.grid(axis="x", color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4.5, label="baseline"),
        Line2D([], [], ls="", marker="o", mfc="#0072B2", mec="white", ms=5, label="updated")],
        loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.0))
    _save(fig, "fig_upd_freq")
    od = os.path.join(ROOT, CFG["out_dir"])
    with open(os.path.join(od, "updating_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["oma", "f_oma", "fe_base", "f_base", "df_base_pct", "mac_base",
                    "fe_upd", "f_upd", "df_upd_pct", "mac_upd"])
        for r_ in rows:
            w.writerow([r_["id"], r_["f"],
                        "-" if r_["kb"] is None else r_["kb"] + 1,
                        "" if r_["kb"] is None else round(float(fb[r_["kb"]]), 4),
                        "" if r_["db"] is None else round(r_["db"], 2),
                        "" if r_["mb"] is None else round(r_["mb"], 3),
                        "-" if r_["ku"] is None else r_["ku"] + 1,
                        "" if r_["ku"] is None else round(float(fu[r_["ku"]]), 4),
                        "" if r_["du"] is None else round(r_["du"], 2),
                        "" if r_["mu"] is None else round(r_["mu"], 3)])
    print("  figures/updating_table.csv")


def fig_upd_springs():
    """Plan of the spring-supported ring: identified k per group, UX and UY."""
    F = _upd_files()
    if F is None:
        return
    from aoir.updating import param_space as ps
    M0 = load_fea(False)
    groups = F["pso_config"].get("support_groups") or []
    if not groups:
        print("  upd_springs: no support_groups in pso_config.json")
        return
    res = ps.resolve_groups(groups, M0)
    val = {}                                   # (group, dof) -> (k, status)
    for t in F["pso_log"]["theta"]:
        sel = t.get("select") or {}
        g, d = sel.get("group"), (sel.get("dofs") or [None])[0]
        if g and d:
            val[(g, d)] = (float(t["value"]), "fixed" if t.get("fixed") else "identified")
    nm = {n["node_id"]: n["coord"] for n in M0["nodes"]}
    z0 = float(groups[0].get("match", {}).get("z", 5.57))
    floor = [(nm[e["node_i"]], nm[e["node_j"]], "other") for e in M0["elements"]
             if abs(nm[e["node_i"]][2] - z0) < 0.5 and abs(nm[e["node_j"]][2] - z0) < 0.5]
    roof = [(nm[e["node_i"]], nm[e["node_j"]], "other") for e in M0["elements"]
            if nm[e["node_i"]][2] > z0 + 3 and nm[e["node_j"]][2] > z0 + 3]
    k_auth = {}
    for s_ in M0["supports"]:
        if s_.get("k_trans"):
            k_auth[s_["node_id"]] = float(s_["k_trans"])
    allv = [v[0] for v in val.values()] + list(k_auth.values())
    lo, hi = math.floor(math.log10(min(allv))), math.ceil(math.log10(max(allv)))
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list("k", MODE_RAMP)
    norm = LogNorm(10 ** lo, 10 ** hi)
    P = np.array([nm[n][:2] for ids in res.values() for n in ids])
    L = np.ptp(P, 0).max()
    a_len = 0.035 * L
    fig, axs = plt.subplots(1, 2, figsize=(_mm("double"), _mm("double") * 0.43))
    for ax, dof, ttl in ((axs[0], "UX", "(a) $k_x$"), (axs[1], "UY", "(b) $k_y$")):
        _lines2d(ax, roof, color="#eeeeee", lw=0.3)
        _lines2d(ax, floor, color=GHOST, lw=0.35)
        e = np.array([1.0, 0.0]) if dof == "UX" else np.array([0.0, 1.0])
        e2 = _rot([[0, 0], e])
        e2 = e2[1] - e2[0]
        for g in groups:
            ids = res.get(g["name"], [])
            if not ids:
                continue
            k, st = val.get((g["name"], dof), (None, "authored"))
            if k is None:
                k = float(np.median([k_auth.get(n, np.nan) for n in ids]))
            col = cmap(norm(k))
            xy = _rot([nm[n][:2] for n in ids])
            segs = [[p_ - 0.5 * a_len * e2, p_ + 0.5 * a_len * e2] for p_ in xy]
            ax.add_collection(LineCollection(segs, colors=[col], linewidths=1.6,
                                             linestyles="solid" if st != "authored" else (0, (1, 1))))
            ax.scatter(xy[:, 0], xy[:, 1], s=3, color=INK, lw=0, zorder=4)
            c = xy.mean(0)
            cen = _rot(P).mean(0)
            off = (c - cen); off = off / (np.linalg.norm(off) or 1) * 0.15 * L
            lab = f"{g['name']}\n{k:.1e}".replace("e+0", "e")
            if st == "fixed":
                lab += " (bound)"
            elif st == "authored":
                lab += " (not upd.)"
            ax.text(*(c + off), lab, ha="center", va="center", fontsize=CFG["font_size"] - 2,
                    color=INK if st != "authored" else INK2)
        ax.set_aspect("equal"); ax.autoscale(); ax.margins(0.2)
        ax.set_axis_off()
        ax.set_title(ttl, loc="left", color=INK)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cax = fig.add_axes([0.35, 0.04, 0.3, 0.025])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Support stiffness [N/m]", color=INK2)
    cbar.outline.set_linewidth(0.4)
    fig.subplots_adjust(wspace=0.02, left=0, right=1, top=0.93, bottom=0.12)
    _save(fig, "fig_upd_springs")


# ═════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
# Fig. EIL — what automatic control and the Engineer Interaction Layer changed
# ─────────────────────────────────────────────────────────────────────────────
# change categories: key → (colour, label). Okabe-Ito: blue / orange / reddish purple
EIL_CAT = {"control": ("#0072B2", "Automatic control"),
           "split":   ("#E69F00", "EIL, bulk split tools"),
           "viewer":  ("#CC79A7", "EIL, viewer edits")}
DASH = (0, (3, 2))
CFG.setdefault("eil_match_tol", 0.05)   # m — same member before/after control
CFG.setdefault("eil_zoom", None)        # [[xmin, xmax, ymin, ymax], ...] plan boxes; None → auto
CFG.setdefault("eil_zoom_n", 2)         # auto: number of zoom windows
CFG.setdefault("eil_zoom_frac", 0.25)   # auto: window side = this × plan size


def _match(A, B, tol):
    """for each segment of A: is there a segment of B with both ends within tol
    (max-norm, either orientation)?"""
    if not len(A):
        return []
    if not len(B):
        return [False] * len(A)
    from scipy.spatial import cKDTree
    PB = np.array([list(a) + list(b) for a, b, *_ in B], float)
    PB = np.vstack([PB, np.c_[PB[:, 3:], PB[:, :3]]])
    PA = np.array([list(a) + list(b) for a, b, *_ in A], float)
    d, _ = cKDTree(PB).query(PA, k=1, p=np.inf)
    return list(d <= tol)


def _eil_ops():
    """EIL records applied in the last control run (status ok in
    manual_edits_report.json), each tagged with its authoring tool."""
    from aoir.eil_stats import tool_of
    out = {"add": [], "remove": [], "supports": [], "move": [], "orient": [],
           "coord_tol": 0.1}
    if not os.path.exists(paths.EDITS_FILE):
        return out
    E = _load(paths.EDITS_FILE)
    out["coord_tol"] = E.get("coord_tol", 0.1)
    ok = None
    if os.path.exists(paths.EDITS_REPORT):
        ok = {(o.get("op"), o.get("index")) for o in _load(paths.EDITS_REPORT).get("ops", [])
              if o.get("status") == "ok"}
    keep = lambda op, i: ok is None or (op, i) in ok
    src = lambda note: ("split" if tool_of(note) in ("crossing split", "projection split")
                        else "viewer")
    for i, r in enumerate(E.get("add_elements", [])):
        if keep("add_elements", i):
            out["add"].append((r["i"]["coord"], r["j"]["coord"], src(r.get("note"))))
    for i, r in enumerate(E.get("remove_elements", [])):
        if keep("remove_elements", i) and "i" in r and "j" in r:
            out["remove"].append((r["i"]["coord"], r["j"]["coord"], src(r.get("note"))))
    for i, r in enumerate(E.get("add_supports", [])):
        if keep("add_supports", i):
            out["supports"].append(r["coord"])
    for i, r in enumerate(E.get("move_nodes", [])):
        if keep("move_nodes", i):
            out["move"].append(r["to"])
    for i, r in enumerate(E.get("set_orientation", [])):
        if keep("set_orientation", i):
            out["orient"].append(r)
    return out


def eil_changes():
    """before = abstraction, after = control (+ EIL). Every member that is not in
    both is tagged by source: 'control' (automatic control steps 1–9), 'split'
    (EIL bulk split tools) or 'viewer' (EIL single edits in the viewers)."""
    tol = CFG["eil_match_tol"]
    b, a = load_stage("ao_ir_abstracted"), load_stage("ao_ir_refined")
    if not b or not a:
        return None
    before, after = b[0], a[0]
    E = _eil_ops()
    ctol = max(tol, E["coord_tol"])

    def tag(segs, eil):
        """source of each segment: matching EIL record (split preferred) or control"""
        out = []
        sp = [r for r in eil if r[2] == "split"]
        vw = [r for r in eil if r[2] == "viewer"]
        ms, mv = _match(segs, sp, ctol), _match(segs, vw, ctol)
        for s, x, y in zip(segs, ms, mv):
            out.append("split" if x else "viewer" if y else "control")
        return out

    kept_a, kept_b = _match(after, before, tol), _match(before, after, tol)
    new = [s for s, k in zip(after, kept_a) if not k]
    gone = [s for s, k in zip(before, kept_b) if not k]
    C = {"before": before, "after": after,
         "kept": [s for s, k in zip(after, kept_a) if k],
         "before_kept": [s for s, k in zip(before, kept_b) if k],
         "added": {c: [] for c in EIL_CAT}, "removed": {c: [] for c in EIL_CAT},
         "removed_later": {c: [] for c in EIL_CAT},
         "supports": E["supports"], "moves": E["move"], "orient": len(E["orient"])}
    for s, t in zip(new, tag(new, E["add"])):
        C["added"][t].append(s)
    for s, t in zip(gone, tag(gone, E["remove"])):
        C["removed"][t].append(s)
    # EIL removals of members control had created (no abstraction twin): drawn
    # from the EIL coordinates so every applied removal is visible
    seen = _match(E["remove"], gone, ctol)
    for (p, q, t), h in zip(E["remove"], seen):
        if not h:
            C["removed_later"][t].append((p, q, _kind(None, None, p, q)))
    return C


def _change_points(C):
    P = [np.add(a, b) / 2 for k in ("added", "removed", "removed_later")
         for L in C[k].values() for a, b, _ in L]
    P += [np.asarray(p, float) for p in C["supports"] + C["moves"]]
    return np.array(P) if P else np.zeros((0, 3))


def _auto_zoom(C, n, frac):
    P = _change_points(C)
    allp = np.array([p for a, b, _ in C["after"] for p in (a, b)])
    lo, hi = allp[:, :2].min(0), allp[:, :2].max(0)
    w = frac * (hi - lo).max()
    boxes, used = [], np.zeros(len(P), bool)
    grid = np.linspace(0, 1, 41)
    for _ in range(n):
        best = None
        for fx in grid:
            for fy in grid:
                x0 = lo[0] + fx * max(hi[0] - lo[0] - w, 0)
                y0 = lo[1] + fy * max(hi[1] - lo[1] - w, 0)
                inside = ((P[:, 0] >= x0) & (P[:, 0] <= x0 + w) &
                          (P[:, 1] >= y0) & (P[:, 1] <= y0 + w) & ~used)
                c = int(inside.sum())
                if best is None or c > best[0]:
                    best = (c, [float(x0), float(x0 + w), float(y0), float(y0 + w)], inside)
        if not best or best[0] == 0:
            break
        boxes.append(best[1])
        used |= best[2]
    return boxes


def _clip(segs, box):
    """members with both ends inside the plan box (cut ones would fill the zoom)"""
    x0, x1, y0, y1 = box
    ins = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    return [(a, b, k) for a, b, k in segs if ins(a) and ins(b)]


def _pts_in(P, box):
    x0, x1, y0, y1 = box
    return [p for p in P if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]


def _wirebox(ax, lo, hi, lw=0.6):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for z in (z0, z1):
        ax.plot([p[0] for p in c], [p[1] for p in c], [z] * 5, color=INK, lw=lw, zorder=6)
    for x, y in c[:4]:
        ax.plot([x, x], [y, y], [z0, z1], color=INK, lw=lw, zorder=6)


def _setup3d(ax, pts, zoom=None):
    ax.view_init(**CFG["view"])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.03 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    rng = np.maximum(hi - lo, 1e-6)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(rng), zoom=zoom or CFG["zoom3d"])
    ax.set_autoscale_on(False)          # scatter() would otherwise re-fit the limits
    ax.set_axis_off()
    ax.set_proj_type("ortho")


def _draw_changes(ax, ghost, solid=None, dashed=None, sup=(), moves=()):
    _lines3d(ax, ghost, color=GHOST, lw=0.35, z=1)
    for groups, ls, lw in ((solid, "solid", 0.8), (dashed, DASH, 0.8)):
        for cat, segs in (groups or {}).items():
            if segs:
                ax.add_collection3d(Line3DCollection(
                    [[a, b] for a, b, _ in segs], colors=EIL_CAT[cat][0],
                    linewidths=lw, linestyles=ls, zorder=3))
    if len(sup):
        ax.scatter(*np.array(sup).T, s=7, marker="^", facecolors=EIL_CAT["viewer"][0],
                   edgecolors=INK, linewidths=0.25, depthshade=False, zorder=5)
    if len(moves):
        ax.scatter(*np.array(moves).T, s=9, marker="o", facecolors="none",
                   edgecolors=INK, linewidths=0.5, depthshade=False, zorder=5)


def fig_eil():
    """(a) whole model after control + EIL, changes coloured by source, zoom boxes;
    per zoom box: before control (abstraction) | after control + EIL.
    Also writes fig_eil_counts.csv."""
    C = eil_changes()
    if C is None:
        print("  eil: needs data/ao_ir_abstracted and data/ao_ir_refined (run the pipeline)")
        return
    boxes = CFG["eil_zoom"] or _auto_zoom(C, CFG["eil_zoom_n"], CFG["eil_zoom_frac"])
    allp = np.array([p for a, b, _ in C["before"] + C["after"] for p in (a, b)])
    nb = len(boxes)
    W = _mm("double")
    # (a) on the left over all rows; one row per zoom box on the right:
    # before control (abstraction) | after control + EIL
    fig = plt.figure(figsize=(W, W * (0.12 + 0.25 * max(nb, 2))))
    gs = fig.add_gridspec(nb, 3, width_ratios=[1.75, 1, 1], hspace=0.10, wspace=0.0,
                          left=0.0, right=1.0, top=0.95, bottom=0.15)

    ax = fig.add_subplot(gs[:, 0], projection="3d"); _setup3d(ax, allp, 1.05)
    ax.computed_zorder = False
    _draw_changes(ax, C["kept"], solid=C["added"], sup=C["supports"], moves=C["moves"])
    zoom_pts = []
    for i, bx in enumerate(boxes):
        segs = _clip(C["before"] + C["after"], bx)
        P = np.array([p for a, b, _ in segs for p in (a, b)] + _pts_in(C["supports"], bx))
        if not len(P):
            P = allp
        zoom_pts.append(P)
        lo, hi = P.min(0), P.max(0)
        _wirebox(ax, lo, hi, lw=0.8)
        ax.text(lo[0], hi[1], hi[2], f"({chr(98 + i)})", color=INK, ha="right", va="bottom",
                fontsize=CFG["font_size"] + 1, fontweight="bold", zorder=9,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    _label(ax, f"(a) After control + EIL: {len(C['after'])} members "
               f"(abstraction: {len(C['before'])})")

    for i, bx in enumerate(boxes):
        P = zoom_pts[i]
        lab = chr(98 + i)
        axb = fig.add_subplot(gs[i, 1], projection="3d"); _setup3d(axb, P, 1.05)
        _draw_changes(axb, _clip(C["before_kept"], bx),
                      dashed={c: _clip(C["removed"][c], bx) for c in EIL_CAT})
        _label(axb, f"({lab}) Before control (abstraction)")
        axa = fig.add_subplot(gs[i, 2], projection="3d"); _setup3d(axa, P, 1.05)
        _draw_changes(axa, _clip(C["kept"], bx),
                      solid={c: _clip(C["added"][c], bx) for c in EIL_CAT},
                      dashed={c: _clip(C["removed_later"][c], bx) for c in EIL_CAT},
                      sup=_pts_in(C["supports"], bx), moves=_pts_in(C["moves"], bx))
        _label(axa, f"({lab}) After control + EIL")

    h = [Line2D([], [], color=GHOST, lw=1, label="Unchanged")]
    for c, (col, lab) in EIL_CAT.items():
        h.append(Line2D([], [], color=col, lw=1.2, label=f"{lab}: added / changed"))
        h.append(Line2D([], [], color=col, lw=1.2, ls=DASH, label=f"{lab}: removed"))
    h += [Line2D([], [], marker="^", ls="", mfc=EIL_CAT["viewer"][0], mec=INK, mew=0.3,
                 ms=4, label="EIL support"),
          Line2D([], [], marker="o", ls="", mfc="none", mec=INK, mew=0.5, ms=3.5,
                 label="EIL moved node")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=CFG["font_size"],
               handlelength=2.2, columnspacing=1.5)
    _save(fig, "fig_eil")

    rows = [("members after abstraction", len(C["before"])),
            ("members after control + EIL", len(C["after"])),
            ("unchanged", len(C["kept"]))]
    for c in EIL_CAT:
        rows += [(f"added/changed by {c}", len(C["added"][c])),
                 (f"removed by {c} (abstraction members)", len(C["removed"][c])),
                 (f"removed by {c} (members created in control)", len(C["removed_later"][c]))]
    rows += [("EIL supports", len(C["supports"])), ("EIL moved nodes", len(C["moves"])),
             ("EIL orientation records", C["orient"])]
    rows += [(f"zoom ({chr(98 + i)}) xmin xmax ymin ymax", " ".join(f"{v:.2f}" for v in bx))
             for i, bx in enumerate(boxes)]
    od = os.path.join(ROOT, CFG["out_dir"])
    with open(os.path.join(od, "fig_eil_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "value"])
        w.writerows(rows)
    for r in rows:
        print(f"  {r[0]:<48} {r[1]}")


# ─────────────────────────────────────────────────────────────────────────────
# Fig. workflow — pipeline with the Engineer Interaction Layer drawn explicitly
# ─────────────────────────────────────────────────────────────────────────────
def fig_workflow():
    """Schematic of the pipeline (Fig. 2): automatic stages left to right, the
    Engineer Input Layer (EIL) below with the viewers that write it (dashed) and
    its replay inside control (solid). Counts come from data/logs/eil_stats.json
    (python -m aoir --case C eil-stats) when it exists."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    st = os.path.join(paths.LOG_DIR, "eil_stats.json")
    S = _load(st) if os.path.exists(st) else None
    W = CFG["width_mm"]["double"]
    H = 46.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    fs = CFG["font_size"]            # titles 8 pt at full page width
    fsd = CFG["font_size"] - 1       # details / labels 7 pt
    stages = [("IFC model", "as authored"),
              ("Extraction", "IFC entities"),
              ("AO-IR", "geometry,\ntopology"),
              ("Abstraction", "structural\nroles"),
              ("Control", "automatic +\nEIL replay"),
              ("Boundary\nconditions", "supports,\nmasses"),
              ("FE model", "modal,\nstatic"),
              ("PSO\nupdating", "frequency\n+ MAC"),
              ("Export", "SAP2000,\nMIDAS")]
    n = len(stages)
    gap, x0 = 2.6, 0.8
    w = (W - 2 * x0 - gap * (n - 1)) / n
    yb, hb = 22.0, 14.5
    X = [x0 + i * (w + gap) for i in range(n)]
    lh = 3.0                          # line height [mm] at 8 pt

    def box(x, y, ww, hh, title, sub, fc, ec=INK2, lw=0.6):
        ax.add_patch(FancyBboxPatch((x, y), ww, hh, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=lw))
        nt, ns = title.count("\n") + 1, sub.count("\n") + 1
        blk = nt * lh + 0.6 + ns * lh * 0.95          # title + details, centred in the box
        top = y + hh / 2 + blk / 2
        ax.text(x + ww / 2, top, title, ha="center", va="top", fontsize=fs,
                fontweight="bold", color=INK, linespacing=1.0)
        ax.text(x + ww / 2, top - nt * lh - 0.6, sub, ha="center", va="top", fontsize=fsd,
                color=INK2, linespacing=1.1)

    def arrow(p, q, ls="solid", col=INK2, rad=0.0, lw=0.6, ms=5):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                     color=col, linestyle=ls, shrinkA=0, shrinkB=0,
                                     joinstyle="miter", capstyle="butt",
                                     connectionstyle=f"arc3,rad={rad}"))

    ao = (X[2] - 1.0, yb - 1.4, X[6] + w - X[2] + 2.0, hb + 2.8)
    ax.add_patch(FancyBboxPatch(ao[:2], ao[2], ao[3], boxstyle="round,pad=0,rounding_size=1.5",
                                fc="#f2f2f2", ec="none", zorder=0))
    ax.text(ao[0] + 1.0, ao[1] + ao[3] + 0.6, "AO-IR files per stage (inspectable, re-runnable)",
            ha="left", va="bottom", fontsize=fsd, color=INK2, style="italic")
    for i, (t, sb) in enumerate(stages):
        box(X[i], yb, w, hb, t, sb, "white")
        if i:
            arrow((X[i - 1] + w, yb + hb / 2), (X[i], yb + hb / 2))

    # Engineer Input Layer
    xe = X[3] + w * 0.35
    we = X[7] + w * 0.65 - xe
    ye, he = 1.0, 11.0
    eil = "#D55E00"
    sub = "Corrections keyed to coordinates or IFC GlobalId, replayed at every run"
    if S:
        f, a_ = S["final_eil"], S["authoring"]
        sub += (f"\n{f['records']} records from {a_['actions']} viewer saves "
                f"({a_['bulk']} bulk saves)")
    ax.add_patch(FancyBboxPatch((xe, ye), we, he, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#fbe9e0", ec=eil, lw=0.8))
    ax.text(xe + we / 2, ye + he - 1.2, "Engineer Input Layer (EIL)", ha="center",
            va="top", fontsize=fs, fontweight="bold", color=INK)
    ax.text(xe + we / 2, ye + he - 1.2 - lh - 0.5, sub, ha="center", va="top", fontsize=fsd,
            color=INK2, linespacing=1.05)
    # viewers write the EIL (dashed); the EIL is replayed in control (solid)
    for i, lab in ((4, "control\nviewer"), (5, "BC\nviewer"), (6, "orientation\nviewer")):
        xm = X[i] + w * 0.62
        arrow((xm, yb), (xm, ye + he), ls=(0, (3.0, 2.0)), col=eil, lw=0.7)
        ax.text(xm + 0.8, (yb + ye + he) / 2, lab, ha="left", va="center",
                fontsize=fsd, color=eil, linespacing=1.0)
    xr = X[4] + w * 0.22
    arrow((xr, ye + he), (xr, yb), ls="solid", col=eil, lw=1.1, ms=6)
    ax.text(xr - 0.8, (yb + ye + he) / 2, "replay", ha="right", va="center",
            fontsize=fsd, color=eil)
    # updating loop
    arrow((X[7] + w / 2, yb + hb), (X[6] + w / 2, yb + hb), rad=0.35, col=INK2)
    ax.text((X[6] + X[7] + w) / 2, yb + hb + 4.6, "updated parameters", ha="center",
            va="bottom", fontsize=fsd, color=INK2)
    _save(fig, "fig_workflow")
    print("  workflow: fig_workflow" + (" (EIL counts from eil_stats.json)" if S else ""))


if __name__ == "__main__":
    _style()
    what = set(sys.argv[1:]) or {"all"}
    if "updated" in what:                          # modes/freq/mac from fea_updated.json
        UPDATED = True
        what.discard("updated")
        what = what or {"modes", "freq", "mac"}
    cache = {}
    jobs = {"stages": fig_stages, "ideal": fig_ideal, "extruded": fig_extruded,
            "modes": lambda: fig_modes(cache), "freq": lambda: fig_freq(cache),
            "mac": lambda: fig_mac(cache),
            "mac2": fig_mac_both, "runs": list_runs,
            "upd_freq": fig_upd_freq, "upd_springs": fig_upd_springs,
            "eil": fig_eil, "workflow": fig_workflow}
    for name, fn in jobs.items():
        if name == "runs" and "runs" not in what:
            continue                               # not part of "all"
        if "all" in what or name in what:
            print(f"[{name}]")
            fn()
