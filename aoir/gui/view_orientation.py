"""
view_orientation.py — Section-orientation editor (PyVista + pyvistaqt)

Reads : <case>/data/fea/fea_basic.json            (elements + A/I33/I22, the exact
                                                anisotropy the solver uses)
        <case>/data/ao_ir_refined/attributes.json (stable handles + current angle)
        data/sections/*.json                  (true profile outlines)
Writes: <case>/eil/manual_edits.json  ->  "set_orientation" entries
        (applied by control_helpers/ctrl_manual_edits.py, step 3d)

Why this viewer exists
----------------------
The line viewers cannot show section orientation. ops_builder builds each frame
element's local axes from a fixed geomTransf (TRANSF_VERTICAL / HORIZONTAL) and
ignores the per-element section.local_axis_angle. This tool renders the TRUE
extruded profile so a wrong orientation is visible, and lets you pick a column
and set an absolute rotation. The rotation is written to the EIL as a
set_orientation edit — resolved by uid -> global_id -> coord, re-applied every
run, manual always wins.

Workflow (a loop, like element add/remove):
  1. run pipeline -> FEA built with auto angles
  2. open this viewer, click a mis-aligned element, set its angle, Write EIL
  3. re-run Control -> it stamps section.local_axis_angle
     re-run FEA      -> solver uses the corrected angle (once ops_builder
                        consumes local_axis_angle)

Picking is screen-space nearest-segment on press (reliable for thin lines).
Selecting an element shows its current effective angle; changing it redraws the
extruded profile live so you see the rotation before writing.
"""

import os
import sys
import json
import math
import datetime
import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from qtpy import QtWidgets, QtCore

# ── paths ─────────────────────────────────────────────────────────────────────
from aoir import paths

FEA_FILE  = paths.FEA_BASIC
ATTR_FILE = os.path.join(paths.REFINED_DIR, "attributes.json")
SEC_DIR   = paths.SEC_LIB_DIR
EIL_DIR   = paths.EIL_DIR
EIL_FILE  = paths.EDITS_FILE

BG_COLOR   = "#3a3a3a"
SEL_COLOR  = "#ffffff"
PENDING_COLOR = "#89ff89"
STRONG_COLOR  = "#f38ba8"
ROLE_COLOR = {"beam": "#89b4fa", "column": "#a6e3a1", "truss": "#f9e2af"}
PICK_ELEM_PX  = 12
SEC_ALPHA     = 0.5
SEC_MIN_EXTENT = 0.01
MATCH_TOL      = 0.05


# ── json ───────────────────────────────────────────────────────────────────────
def _rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]

def _load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── section index / matching (self-contained — no vedo dependency) ─────────────
def load_section_index(sec_dir):
    files = {"steel_hea.json": "I", "steel_heb.json": "I", "steel_ipe.json": "I",
             "steel_upn.json": "C", "steel_angle.json": "L", "steel_hss.json": "O"}
    idx = []
    for fn, shape in files.items():
        p = os.path.join(sec_dir, fn)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            db = json.load(f)
        for name, e in db.items():
            if name.startswith("_") or not isinstance(e, dict):
                continue
            if "A" in e and "I33" in e and "I22" in e:
                idx.append((shape, name, e["A"], e["I33"], e["I22"], e))
    return idx


def match_profile(area, i33, i22, index):
    if not area or area <= 0 or not index:
        return None
    best, best_s = None, 1e9
    for shape, name, A, I33, I22, dims in index:
        s = abs(area - A) / A
        if I33 > 0:
            s += abs(i33 - I33) / I33
        if I22 > 0:
            s += abs(i22 - I22) / I22
        if s < best_s:
            best_s, best = s, (shape, name, dims)
    return best if best_s < MATCH_TOL else None


def _poly_I(d, bf, tf, tw):
    hz, hy, ht, hw = d / 2, bf / 2, tf, tw / 2
    return [(hy, hz), (hy, hz - ht), (hw, hz - ht), (hw, -(hz - ht)),
            (hy, -(hz - ht)), (hy, -hz), (-hy, -hz), (-hy, -(hz - ht)),
            (-hw, -(hz - ht)), (-hw, hz - ht), (-hy, hz - ht), (-hy, hz)]

def _poly_channel(d, bf, tf, tw):
    hz = d / 2; y0 = -bf / 2
    return [(y0, hz), (y0 + bf, hz), (y0 + bf, hz - tf), (y0 + tw, hz - tf),
            (y0 + tw, -(hz - tf)), (y0 + bf, -(hz - tf)), (y0 + bf, -hz), (y0, -hz)]

def _poly_angle(b, d, t):
    pts = [(0, 0), (b, 0), (b, t), (t, t), (t, d), (0, d)]
    cy, cz = b / 2.0, d / 2.0
    return [(y - cy, z - cz) for y, z in pts]

def _poly_box(a, b):
    return [(a / 2, b / 2), (a / 2, -b / 2), (-a / 2, -b / 2), (-a / 2, b / 2)]

def _poly_circle(D, n=24):
    r = D / 2
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n))
            for k in range(n)]

def equiv_box_poly(area, i22, i33):
    if not area or area <= 0:
        return _poly_box(SEC_MIN_EXTENT, SEC_MIN_EXTENT)
    dy = max(math.sqrt(max(12.0 * (i22 or 0.0) / area, 0.0)), SEC_MIN_EXTENT)
    dz = max(math.sqrt(max(12.0 * (i33 or 0.0) / area, 0.0)), SEC_MIN_EXTENT)
    return _poly_box(dy, dz)

def profile_poly(shape, dims, area, i22, i33):
    try:
        if shape == "I":
            return _poly_I(dims["d"], dims["bf"], dims["tf"], dims["tw"])
        if shape == "C":
            return _poly_channel(dims["d"], dims["bf"], dims["tf"], dims["tw"])
        if shape == "L":
            return _poly_angle(dims["b"], dims["d"], dims["t"])
        if shape == "O":
            return _poly_circle(dims["D"])
        if shape == "box":
            return _poly_box(dims["a"], dims["b"])
    except KeyError:
        pass
    return equiv_box_poly(area, i22, i33)


# ── geometry ─────────────────────────────────────────────────────────────────
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v
def _base_local_frame(axis):
    x = _unit(np.asarray(axis, float))
    dx, dy, dz = abs(x[0]), abs(x[1]), abs(x[2])
    vecxz = np.array([1.0, 0.0, 0.0]) if (dz > dx and dz > dy) \
        else np.array([0.0, 0.0, 1.0])
    y = _unit(np.cross(vecxz, x))
    if np.linalg.norm(y) < 1e-9:
        y = _unit(np.cross(np.array([0.0, 1.0, 0.0]), x))
    z = _unit(np.cross(x, y))
    return x, y, z

def _rot(y0, z0, angle_deg):
    th = math.radians(angle_deg)
    y = math.cos(th) * y0 + math.sin(th) * z0
    z = -math.sin(th) * y0 + math.cos(th) * z0
    return y, z

def _poly_half_extents(poly):
    ys = [p[0] for p in poly]; zs = [p[1] for p in poly]
    return (max(abs(min(ys)), abs(max(ys))), max(abs(min(zs)), abs(max(zs))))

def _prism_mesh(ni, nj, ydir, zdir, poly):
    ni = np.asarray(ni, float); nj = np.asarray(nj, float)
    verts = []
    for base in (ni, nj):
        for py, pz in poly:
            verts.append(base + py * ydir + pz * zdir)
    N = len(poly)
    faces = []
    faces.append([N] + list(range(N)))
    faces.append([N] + list(range(N, 2 * N)))
    for i in range(N):
        j = (i + 1) % N
        faces.append([4, i, j, N + j, N + i])
    faces = np.hstack(faces)
    return pv.PolyData(np.asarray(verts, float), faces)

def _pt_seg_dist2(px, py, a, b):
    ax, ay = a; bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


# ── EIL writer (set_orientation only; preserves other lists) ────────────────────
def _coord_key(c):
    return tuple(round(float(v), 3) for v in c)

def write_orientation_edits(pending, removals=()):
    """pending: list of dicts {uid, global_id, i, j, angle_deg, note}. Dedup by
    uid -> global_id -> coord-pair. Merges into manual_edits.json in place."""
    data = _load_json(EIL_FILE, {})
    if not isinstance(data, dict):
        data = {}
    data.setdefault("enabled", True)
    data.setdefault("coord_tol", 0.30)
    lst = data.setdefault("set_orientation", [])

    def _match(existing, new):
        if new.get("uid") and existing.get("uid") == new["uid"]:
            return True
        if new.get("global_id") and existing.get("global_id") == new["global_id"]:
            return True
        ei, ej = existing.get("i", {}).get("coord"), existing.get("j", {}).get("coord")
        ni, nj = new.get("i", {}).get("coord"), new.get("j", {}).get("coord")
        if ei and ej and ni and nj:
            a = {_coord_key(ei), _coord_key(ej)}
            b = {_coord_key(ni), _coord_key(nj)}
            return a == b
        return False

    for new in pending:
        lst[:] = [e for e in lst if not _match(e, new)]
        lst.append(new)
    for rem in removals:                         # P0: 'Reset to auto' really resets
        lst[:] = [e for e in lst if not _match(e, rem)]

    os.makedirs(EIL_DIR, exist_ok=True)
    with open(EIL_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    try:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(EIL_DIR, "manual_edits.log"), "a", encoding="utf-8") as lf:
            lf.write(f"[{stamp}] set_orientation x{len(pending)} "
                     f"(total {len(lst)})\n")
    except Exception as exc:
        print("[log] could not append:", exc)
    return len(pending)


# ── model ──────────────────────────────────────────────────────────────────────
def load_model():
    model = _load_json(FEA_FILE, None)
    if not model:
        print(f"[ERROR] not found: {FEA_FILE}  — run FEA Basic first.")
        sys.exit(1)
    attrs = _load_json(ATTR_FILE, {"elements": []})
    attr_by_id = {a.get("element_id"): a for a in attrs.get("elements", [])}
    disk = _load_json(EIL_FILE, {})
    disk_orient = disk.get("set_orientation", []) if isinstance(disk, dict) else []
    return model, attr_by_id, disk_orient


class OrientationViewer:
    def __init__(self):
        self.index = load_section_index(SEC_DIR)
        self.model, self.attr_by_id, self.disk_orient = load_model()
        self.nodes = {n["node_id"]: n["coord"] for n in self.model["nodes"]}
        self.rows = []            # per pickable frame element
        self.pending = {}         # eid -> angle_deg (unsaved override)
        self.sel = None           # primary (last-clicked) row index
        self.selset = set()       # all selected row indices (multi-select)
        self._press_xy = None
        self._build_rows()
        self._seed_from_disk()
        self._build_window()
        self._add_static()
        self._redraw_sections()
        self._install_observer()
        self._status(f"{len(self.rows)} frame elements  ·  click one to rotate")

    # -- build per-element rows ------------------------------------------------
    def _build_rows(self):
        # A global_id is a safe per-element handle ONLY if it is unique. Split
        # segments (e.g. STELLA columns) share the parent gid, so keying edits
        # on it collapses many elements into one. Count first; non-unique or
        # MANUAL_* gids fall back to coordinates (unique per element).
        from collections import Counter
        gid_count = Counter()
        for e in self.model["elements"]:
            a = self.attr_by_id.get(e.get("id"), {})
            g = a.get("global_id") or ""
            if g and not str(g).startswith("MANUAL_"):
                gid_count[g] += 1
        unique_gids = {g for g, c in gid_count.items() if c == 1}

        for e in self.model["elements"]:
            ni = self.nodes.get(e["node_i"]); nj = self.nodes.get(e["node_j"])
            if not ni or not nj:
                continue
            if e.get("element_type") == "truss":
                continue                              # circular; orientation N/A
            pi, pj = np.asarray(ni, float), np.asarray(nj, float)
            if np.linalg.norm(pj - pi) < 1e-9:
                continue
            eid = e.get("id")
            a = self.attr_by_id.get(eid, {})
            area = e.get("Area", 0.0) or 0.0
            i22 = e.get("I22", 0.0) or 0.0
            i33 = e.get("I33", 0.0) or 0.0
            m = match_profile(area, i33, i22, self.index)
            poly = profile_poly(m[0], m[2], area, i22, i33) if m else \
                equiv_box_poly(area, i22, i33)
            role = (a.get("role") or e.get("itype", "").replace("_candidate", "")
                    or "beam")
            base_ang = float((a.get("section") or {}).get("local_axis_angle", 0.0))
            self.rows.append({
                "eid": eid, "ni": pi, "nj": pj, "mid": (pi + pj) / 2.0,
                "poly": poly, "role": role, "profile": m[1] if m else "box",
                "base_angle": base_ang,
                "uid": a.get("manual_uid") or "",
                "gid": (a.get("global_id") or "")
                       if (a.get("global_id") in unique_gids) else "",
                "start_actor": None, "tick_actor": None,
            })

    def _seed_from_disk(self):
        """Pre-fill pending from set_orientation already on disk, so re-opening
        shows the current manual state (and re-writing keeps it)."""
        for spec in self.disk_orient:
            if "angle_deg" not in spec:
                continue
            r = self._resolve_disk(spec)
            if r is not None:
                self.pending[r] = float(spec["angle_deg"])

    def _resolve_disk(self, spec):
        for i, row in enumerate(self.rows):
            if spec.get("uid") and row["uid"] == spec["uid"]:
                return i
            if spec.get("global_id") and row["gid"] == spec["global_id"]:
                return i
        ci = spec.get("i", {}).get("coord"); cj = spec.get("j", {}).get("coord")
        if ci and cj:
            key = {_coord_key(ci), _coord_key(cj)}
            for i, row in enumerate(self.rows):
                if {_coord_key(row["ni"]), _coord_key(row["nj"])} == key:
                    return i
        return None

    def _eff_angle(self, i):
        return self.pending.get(i, self.rows[i]["base_angle"])

    # -- window ----------------------------------------------------------------
    def _build_window(self):
        self.plotter = BackgroundPlotter(title="Section Orientation (PyVista)",
                                         window_size=(1400, 880),
                                         menu_bar=False, toolbar=False)
        self.plotter.set_background(BG_COLOR)
        dock = QtWidgets.QDockWidget("Orientation", self.plotter.app_window)
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel); lay.setContentsMargins(8, 8, 8, 8)
        css = "color:#eee;font-family:Consolas;"

        hint = QtWidgets.QLabel("Click = select · Ctrl/Shift-click = add/remove · "
                                "Set/Rotate acts on all selected · Write EIL · "
                                "re-run Control+FEA")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#f9e2af;font-family:Consolas;font-size:11px;")
        lay.addWidget(hint)

        vrow = QtWidgets.QHBoxLayout()
        for txt, fn in [("Iso", "view_isometric"), ("Top", "view_xy"),
                        ("Front", "view_xz"), ("Side", "view_yz")]:
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda _, f=fn: getattr(self.plotter, f)())
            vrow.addWidget(b)
        lay.addLayout(vrow)

        self.lbl_sel = QtWidgets.QLabel("selected: none")
        self.lbl_sel.setWordWrap(True); self.lbl_sel.setStyleSheet(css)
        lay.addWidget(self.lbl_sel)

        arow = QtWidgets.QHBoxLayout()
        arow.addWidget(QtWidgets.QLabel("angle°"))
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(-180.0, 180.0); self.spin.setDecimals(2)
        self.spin.setSingleStep(15.0)
        arow.addWidget(self.spin)
        for lbl, val in [("0", 0.0), ("90", 90.0), ("-90", -90.0)]:
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(lambda _, v=val: self.spin.setValue(v))
            arow.addWidget(b)
        lay.addLayout(arow)

        srow = QtWidgets.QHBoxLayout()
        b_set = QtWidgets.QPushButton("Set = angle°")
        b_set.setToolTip("Set every selected element to the spin angle (absolute)")
        b_set.clicked.connect(self._set_selected); srow.addWidget(b_set)
        b_rot = QtWidgets.QPushButton("Rotate + angle°")
        b_rot.setToolTip("Add the spin angle to each selected element's current angle")
        b_rot.clicked.connect(self._rotate_selected); srow.addWidget(b_rot)
        lay.addLayout(srow)

        trow = QtWidgets.QHBoxLayout()
        b_role = QtWidgets.QPushButton("Select same role")
        b_role.setToolTip("Select all elements sharing the primary element's role")
        b_role.clicked.connect(self._select_same_role); trow.addWidget(b_role)
        b_csel = QtWidgets.QPushButton("Clear selection")
        b_csel.clicked.connect(self._clear_sel); trow.addWidget(b_csel)
        lay.addLayout(trow)

        b_clear = QtWidgets.QPushButton("Reset selected to auto")
        b_clear.clicked.connect(self._reset_selected); lay.addWidget(b_clear)

        lay.addWidget(self._sep())
        self.lbl_pending = QtWidgets.QLabel("pending: 0")
        self.lbl_pending.setStyleSheet("color:#f38ba8;font-family:Consolas;")
        lay.addWidget(self.lbl_pending)
        self.list_pending = QtWidgets.QListWidget()
        self.list_pending.setStyleSheet("background:#222;color:#eee;"
                                        "font-family:Consolas;font-size:11px;")
        lay.addWidget(self.list_pending, 1)

        b_write = QtWidgets.QPushButton("Write EIL")
        b_write.setStyleSheet("background:#a6e3a1;color:#1e1e2e;font-weight:bold;")
        b_write.clicked.connect(self._write); lay.addWidget(b_write)

        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#aaa;font-family:Consolas;font-size:10px;")
        lay.addWidget(self.lbl_status)

        dock.setWidget(panel); dock.setMinimumWidth(320)
        self.plotter.app_window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

    def _sep(self):
        ln = QtWidgets.QFrame(); ln.setFrameShape(QtWidgets.QFrame.HLine)
        ln.setStyleSheet("color:#555;"); return ln

    # -- static line mesh (for picking) ---------------------------------------
    def _add_static(self):
        pts, lines, self._seg = [], [], []
        for i, r in enumerate(self.rows):
            pts += [r["ni"].tolist(), r["nj"].tolist()]
            lines.append([2, 2 * i, 2 * i + 1])
            self._seg.append((r["ni"], r["nj"]))
        if pts:
            mesh = pv.PolyData(np.asarray(pts, float),
                               lines=np.asarray(lines, np.int64).ravel())
            self.plotter.add_mesh(mesh, color="#777777", line_width=1.5,
                                  pickable=False, reset_camera=False, name="lines")
        self.plotter.add_axes(); self.plotter.view_isometric()

    # -- section overlay (TWO combined meshes: all prisms, all ticks) ---------
    def _redraw_sections(self):
        role_rgb = {k: _rgb(v) for k, v in ROLE_COLOR.items()}
        pend_rgb = _rgb(PENDING_COLOR); sel_rgb = _rgb(SEL_COLOR)
        fallback = _rgb("#bbbbbb")

        pts = []
        faces = []
        cell_rgb = []
        off = 0
        tpts = []; tlines = []; toff = 0
        for i, r in enumerate(self.rows):
            ang = self._eff_angle(i)
            _, y0, z0 = _base_local_frame(r["nj"] - r["ni"])
            y, z = _rot(y0, z0, ang)
            poly = r["poly"]; N = len(poly)
            for base in (r["ni"], r["nj"]):
                for py, pz in poly:
                    pts.append(base + py * y + pz * z)
            faces.append([N] + [off + k for k in range(N)])
            faces.append([N] + [off + N + k for k in range(N)])
            for k in range(N):
                j = (k + 1) % N
                faces.append([4, off + k, off + j, off + N + j, off + N + k])
            if i in self.selset:
                rgb = sel_rgb
            elif i in self.pending:
                rgb = pend_rgb
            else:
                rgb = role_rgb.get(r["role"], fallback)
            cell_rgb.extend([rgb] * (N + 2))
            off += 2 * N

            hy, hz = _poly_half_extents(poly)
            sdir, half = (z, hz) if hz >= hy else (y, hy)
            tpts.append((r["mid"] - sdir * half).tolist())
            tpts.append((r["mid"] + sdir * half).tolist())
            tlines.append([2, toff, toff + 1]); toff += 2

        if pts:
            mesh = pv.PolyData(np.asarray(pts, float),
                               np.hstack([np.asarray(f) for f in faces]))
            mesh.cell_data["rgb"] = np.asarray(cell_rgb, np.uint8)
            self.plotter.add_mesh(mesh, scalars="rgb", rgb=True, opacity=SEC_ALPHA,
                                  reset_camera=False, name="sections",
                                  show_scalar_bar=False)
        if tpts:
            tmesh = pv.PolyData(np.asarray(tpts, float),
                                lines=np.asarray(tlines, np.int64).ravel())
            self.plotter.add_mesh(tmesh, color=STRONG_COLOR, line_width=3,
                                  reset_camera=False, name="ticks")
        self.plotter.render()

    # -- picking (screen-space, press) -----------------------------------------
    def _install_observer(self):
        try:
            iren = self.plotter.iren.interactor
            iren.AddObserver("LeftButtonPressEvent", self._on_press, 10.0)
        except Exception as exc:
            print("[warn] observer not installed:", exc)

    def _to_display(self, p):
        ren = self.plotter.renderer
        ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
        ren.WorldToDisplay()
        dx, dy, _ = ren.GetDisplayPoint()
        return dx, dy

    def _on_press(self, obj, evt):
        try:
            x, y = self.plotter.iren.interactor.GetEventPosition()
        except Exception:
            return
        best, bd = None, 1e18
        for i, (a, b) in enumerate(self._seg):
            da = self._to_display(a); db = self._to_display(b)
            d = _pt_seg_dist2(x, y, da, db)
            if d < bd:
                bd, best = d, i
        if best is not None and bd <= PICK_ELEM_PX ** 2:
            try:
                iren = self.plotter.iren.interactor
                add = bool(iren.GetControlKey() or iren.GetShiftKey())
            except Exception:
                add = False
            self._pick(best, add)

    def _pick(self, i, add):
        if add:
            if i in self.selset:                 # toggle out
                self.selset.discard(i)
                if self.sel == i:
                    self.sel = next(iter(self.selset), None)
            else:                                 # toggle in
                self.selset.add(i); self.sel = i
        else:                                     # plain click: replace
            self.selset = {i}; self.sel = i
        self._after_select()

    def _after_select(self):
        if self.sel is not None:
            self.spin.setValue(self._eff_angle(self.sel))
        self._update_sel_label()
        self._redraw_sections()

    def _update_sel_label(self):
        n = len(self.selset)
        if n == 0:
            self.lbl_sel.setText("selected: none"); return
        if n == 1:
            i = self.sel; r = self.rows[i]
            tag = r["uid"] or r["gid"] or "coord"
            self.lbl_sel.setText(f"selected: id={r['eid']}  {r['role']}  "
                                 f"{r['profile']}\nhandle={tag}  "
                                 f"auto={r['base_angle']:+.2f}°  "
                                 f"eff={self._eff_angle(i):+.2f}°")
            return
        roles = {}
        for i in self.selset:
            k = self.rows[i]["role"]; roles[k] = roles.get(k, 0) + 1
        rs = ", ".join(f"{k}×{v}" for k, v in sorted(roles.items()))
        self.lbl_sel.setText(f"selected: {n} elements  ({rs})\n"
                             f"Set = absolute · Rotate = add spin° to each")

    def _clear_sel(self):
        self.selset = set(); self.sel = None
        self._after_select(); self._status("selection cleared")

    def _select_same_role(self):
        if self.sel is None:
            self._status("click one element first"); return
        role = self.rows[self.sel]["role"]
        self.selset = {i for i, r in enumerate(self.rows) if r["role"] == role}
        self._after_select()
        self._status(f"selected all role={role}  ({len(self.selset)})")

    # -- actions ---------------------------------------------------------------
    def _set_selected(self):
        if not self.selset:
            self._status("select element(s) first"); return
        v = float(self.spin.value())
        for i in self.selset:
            self.pending[i] = v
        self._refresh_pending(); self._redraw_sections()
        self._status(f"set {len(self.selset)} element(s) → {v:+.2f}° (absolute)")

    def _rotate_selected(self):
        if not self.selset:
            self._status("select element(s) first"); return
        d = float(self.spin.value())
        for i in self.selset:
            a = self._eff_angle(i) + d
            self.pending[i] = (a + 180.0) % 360.0 - 180.0   # wrap to [-180,180]
        self._refresh_pending(); self._redraw_sections()
        if self.sel is not None:
            self.spin.setValue(self._eff_angle(self.sel))
        self._status(f"rotated {len(self.selset)} element(s) by {d:+.2f}°")

    def _reset_selected(self):
        if not self.selset:
            self._status("select element(s) first"); return
        self.cleared = getattr(self, "cleared", set()) | set(self.selset)
        for i in list(self.selset):
            self.pending.pop(i, None)
        self._refresh_pending(); self._after_select()
        self._status(f"reset {len(self.selset)} element(s) to auto")

    def _refresh_pending(self):
        self.list_pending.clear()
        for i in sorted(self.pending):
            r = self.rows[i]
            self.list_pending.addItem(
                f"id={r['eid']} {r['profile']:<8} {self.pending[i]:+.1f}°")
        self.lbl_pending.setText(f"pending: {len(self.pending)}")

    def _write(self):
        cleared = [i for i in getattr(self, "cleared", set()) if i not in self.pending]
        if not self.pending and not cleared:
            self._status("nothing pending"); return

        def _ref(r):
            e = {}
            if r["uid"]:
                e["uid"] = r["uid"]
            elif r["gid"]:
                e["global_id"] = r["gid"]
            # P0: coords always stored — fallback when a global_id changes
            e["i"] = {"coord": [round(float(v), 4) for v in r["ni"]]}
            e["j"] = {"coord": [round(float(v), 4) for v in r["nj"]]}
            e["role"] = r["role"]
            return e
        entries = []
        for i, ang in self.pending.items():
            r = self.rows[i]
            entry = {"angle_deg": float(ang),
                     "note": f"view_orientation id={r['eid']} {r['profile']}"}
            entry.update(_ref(r))
            entries.append(entry)
        n = write_orientation_edits(entries, [_ref(self.rows[i]) for i in cleared])
        self.cleared = set()
        self._status(f"wrote {n} set_orientation edit(s) → {EIL_FILE}. "
                     f"Re-run Control + FEA to apply.")

    def _status(self, msg):
        self.lbl_status.setText(msg)
        print("[view_orientation]", msg)


def plot():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    _v = OrientationViewer()
    _app.exec_()


if __name__ == "__main__":
    plot()
