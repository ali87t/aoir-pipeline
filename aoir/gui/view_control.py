"""
view_control.py — SAFE Control Output Viewer (PyVista + Qt) — slim edition

Reads:
    <case>/data/ao_ir_refined/{geometry,topology,attributes}.json
Writes:
    <case>/eil/manual_edits.json   (applied by control.py step 10)

One selection mode:
    * click a line            -> toggle that element
    * click a node            -> toggle that node
    * "Box select" button     -> one rubber-band element selection, then reverts
    * left-drag empty space   -> orbit   (scroll zoom, middle/right-drag pan)

Edits (queued, then Write EIL -> Run control):
    Remove         : delete selected elements   (by IFC global_id, drift-proof)
    Weld nodes     : merge selected nodes into one
    Add element    : 2 selected nodes -> new element (role/section)
    Crossing node  : 2 selected elements -> shared node + split both

Requirements (ifc env):
    pip install pyvista pyvistaqt PyQt5 qtpy
"""

import json
import os
import subprocess
import sys
import threading

import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from qtpy import QtWidgets, QtCore


# ── paths ─────────────────────────────────────────────────────────────────────
from aoir import paths
from aoir.gui.common import module_cmd

REF_DIR   = paths.REFINED_DIR
GEOM_FILE = os.path.join(REF_DIR, "geometry.json")
TOPO_FILE = os.path.join(REF_DIR, "topology.json")
ATTR_FILE = os.path.join(REF_DIR, "attributes.json")
EIL_DIR   = paths.EIL_DIR
EIL_FILE  = paths.EDITS_FILE

EDIT_DEFAULTS = {"role": "beam", "section": "UPN140", "release": "pinned"}

BG_COLOR   = "#3a3a3a"
SEL_COLOR  = "#ffffff"
ADD_COLOR  = "#89ff89"
NODE_COLOR = "#cccccc"
NODE_SEL   = "#89ff89"
CROSS_MAX_GAP = 0.30          # segments closer than this count as a crossing
PICK_NODE_PX  = 14            # click radius for nodes  (px)
PICK_ELEM_PX  = 12            # click radius for lines  (px)

ROLE_COLOR = {
    "beam": "#89b4fa", "column": "#a6e3a1", "member": "#fab387",
    "brace": "#f9e2af", "strut": "#f9e2af", "tie": "#f9e2af",
    "cable": "#cba6f7", "wall": "#89dceb", "slab": "#89dceb",
    "plate": "#f38ba8", "member_structural": "#fab387",
}
DEFAULT_COLOR = "#bbbbbb"
RELEASE_OPTIONS = ["pinned", "moment"]


# ── json / lookups ─────────────────────────────────────────────────────────────
def _load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data():
    geoms = _load_json(GEOM_FILE, [])
    topo  = _load_json(TOPO_FILE, {"nodes": [], "elements": []})
    attrs = _load_json(ATTR_FILE, {"elements": []})
    if not topo.get("nodes") or not topo.get("elements"):
        print(f"[ERROR] topology.json has no nodes/elements: {TOPO_FILE}")
        sys.exit(1)
    return geoms, topo, attrs


def build_lookup_maps(geoms, topo, attrs):
    node_map = {n.get("node_id"): n.get("coord") for n in topo.get("nodes", [])
                if n.get("node_id") is not None and n.get("coord")
                and len(n["coord"]) == 3}
    geom_by_id = {g.get("element_id"): g for g in geoms
                  if g.get("element_id") is not None}
    attr_by_id = {a.get("element_id"): a for a in attrs.get("elements", [])
                  if a.get("element_id") is not None}
    return node_map, geom_by_id, attr_by_id


def get_role(eid, gm, am):
    g, a = gm.get(eid, {}), am.get(eid, {})
    return (g.get("role") or a.get("role")
            or (a.get("abstraction") or {}).get("role") or "other")


def get_section(eid, gm, am):
    a, g = am.get(eid, {}), gm.get(eid, {})
    return ((a.get("section") or {}).get("reference")
            or (g.get("section") or {}).get("reference") or "")


def get_gid(eid, gm, am, unique_gids=None):
    """Return a stable handle ONLY when it's a real, unique IFC global_id.
    Manual (MANUAL_*) ids are session-regenerated, and split segments share the
    parent gid — both are unsafe for removal, so fall back to coords ("")."""
    g, a = gm.get(eid, {}), am.get(eid, {})
    gid = g.get("global_id") or a.get("global_id") or ""
    if not gid or str(gid).startswith("MANUAL_"):
        return ""
    if unique_gids is not None and gid not in unique_gids:
        return ""            # duplicated (e.g. split segments) -> not a safe handle
    return gid


def get_uid(eid, gm, am):
    """Stable uid stamped on manual elements by ctrl_manual_edits (survives runs)."""
    g, a = gm.get(eid, {}), am.get(eid, {})
    return g.get("manual_uid") or a.get("manual_uid") or ""


# ── edit file ──────────────────────────────────────────────────────────────────
def _edit_skeleton():
    return {
        "_comment": "Manual edits applied by control_helpers/ctrl_manual_edits.py "
                    "(step 10). Written by view_control.py.",
        "enabled": True,
        "coord_tol": 0.10,
        "view_edit_defaults": dict(EDIT_DEFAULTS),
        "add_nodes": [], "add_elements": [], "add_supports": [],
        "remove_elements": [], "remove_nodes": [], "merge_nodes": [],
    }


def load_edit_file():
    data = _edit_skeleton()
    if os.path.exists(EIL_FILE):
        try:
            with open(EIL_FILE, "r", encoding="utf-8") as f:
                disk = json.load(f)
            data.update(disk)
            for k in ("add_nodes", "add_elements", "add_supports",
                      "remove_elements", "remove_nodes", "merge_nodes"):
                data.setdefault(k, [])
        except Exception as exc:
            print(f"[EIL][WARN] {EIL_FILE}: {exc} — using skeleton")
    return data


def _pair_key(entry):
    ci = (entry.get("i") or {}).get("coord")
    cj = (entry.get("j") or {}).get("coord")
    if not ci or not cj:
        return None
    return frozenset([tuple(round(v, 3) for v in ci),
                      tuple(round(v, 3) for v in cj)])


def _drop_matching(lst, pk, gid):
    """Remove entries from lst that match this pair-key or global_id."""
    out = []
    for e in lst:
        if gid and e.get("global_id") == gid:
            continue
        if pk is not None and _pair_key(e) == pk:
            continue
        out.append(e)
    return out


def _same_pair(entry, ci, cj, tol=0.05):
    """True if entry's i/j coords match ci/cj (either orientation) within tol."""
    a = (entry.get("i") or {}).get("coord")
    b = (entry.get("j") or {}).get("coord")
    if not a or not b:
        return False
    def d(p, q):
        return max(abs(p[0]-q[0]), abs(p[1]-q[1]), abs(p[2]-q[2]))
    return ((d(a, ci) <= tol and d(b, cj) <= tol) or
            (d(a, cj) <= tol and d(b, ci) <= tol))


def write_edit_file(queue):
    """Merge queued edits into manual_edits.json. Adds and removes are INDEPENDENT
    lists — a remove targets an existing element, an add creates a new one, so they
    never cancel each other. Dedup only within each kind."""
    data = load_edit_file()
    data.setdefault("coord_tol", 0.10)          # P0: one tolerance, set in the panel
    n = {"rm_elem": 0, "add": 0, "add_node": 0, "merge": 0}
    for item in queue:
        kind, entry = item["kind"], item["entry"]
        if kind == "remove_elements":
            uid = entry.get("uid")
            if uid and any(a.get("uid") == uid for a in data["add_elements"]):
                # P0: delete the manual element's add instead of add+remove chains
                data["add_elements"] = [a for a in data["add_elements"] if a.get("uid") != uid]
                data["remove_elements"] = [r for r in data["remove_elements"] if r.get("uid") != uid]
                if "set_orientation" in data:
                    data["set_orientation"] = [s for s in data["set_orientation"] if s.get("uid") != uid]
                n["rm_elem"] += 1
                continue
            pk = _pair_key(entry); gid = entry.get("global_id")
            data["remove_elements"] = _drop_matching(data["remove_elements"], pk, gid)
            data["remove_elements"].append(entry); n["rm_elem"] += 1
        elif kind == "add_elements":
            pk = _pair_key(entry)
            data["add_elements"] = [a for a in data["add_elements"]
                                    if _pair_key(a) != pk]
            data["add_elements"].append(entry); n["add"] += 1
        elif kind == "remove_add":
            # delete a manual element by removing its ADD entry (and any stale
            # remove for the same pair). No remove_elements entry is written.
            ci = entry["i"]["coord"]; cj = entry["j"]["coord"]
            before = len(data["add_elements"])
            data["add_elements"]    = [a for a in data["add_elements"]
                                       if not _same_pair(a, ci, cj)]
            data["remove_elements"] = [r for r in data["remove_elements"]
                                       if not _same_pair(r, ci, cj)]
            n["rm_elem"] += (before - len(data["add_elements"]))
        elif kind == "add_nodes":
            ck = tuple(round(v, 3) for v in entry.get("coord", []))
            data["add_nodes"] = [a for a in data["add_nodes"]
                                 if tuple(round(v, 3) for v in a.get("coord", [])) != ck]
            data["add_nodes"].append(entry); n["add_node"] += 1
        elif kind == "merge_nodes":
            data["merge_nodes"].append(entry); n["merge"] += 1
    os.makedirs(EIL_DIR, exist_ok=True)
    with open(EIL_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # append-only history log (single live file stays authoritative for control)
    try:
        import datetime
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        details = []
        for item in queue:
            e = item["entry"]
            tag = (e.get("global_id") or e.get("note")
                   or (e.get("i", {}) or {}).get("coord") or "")
            details.append(f"{item['kind']}:{tag}")
        line = (f"[{stamp}] wrote  "
                f"rm_elem={n['rm_elem']} add={n['add']} add_node={n['add_node']} "
                f"weld={n['merge']}  | totals: "
                f"remove={len(data['remove_elements'])} add={len(data['add_elements'])} "
                f"merge={len(data['merge_nodes'])}\n"
                + "".join(f"        - {d}\n" for d in details))
        with open(os.path.join(EIL_DIR, "manual_edits.log"), "a", encoding="utf-8") as lf:
            lf.write(line)
    except Exception as exc:
        print("[log] could not append:", exc)
    return n


# ── mesh ───────────────────────────────────────────────────────────────────────
def build_line_mesh(topo, node_map, gm, am):
    # gids that appear on exactly one element are safe removal handles;
    # split segments duplicate the parent gid, so those are excluded.
    from collections import Counter
    gid_count = Counter()
    for e in topo.get("elements", []):
        eid = e.get("element_id")
        g, a = gm.get(eid, {}), am.get(eid, {})
        gid = g.get("global_id") or a.get("global_id") or ""
        if gid and not str(gid).startswith("MANUAL_"):
            gid_count[gid] += 1
    unique_gids = {g for g, c in gid_count.items() if c == 1}

    pts, lines = [], []
    eids, roles, secs, gids, starts, ends = [], [], [], [], [], []
    uids = []
    idx, skipped = 0, 0
    for e in topo.get("elements", []):
        eid, ni, nj = e.get("element_id"), e.get("node_i"), e.get("node_j")
        if ni not in node_map or nj not in node_map:
            skipped += 1; continue
        s, t = node_map[ni], node_map[nj]
        pts += [s, t]; lines.append([2, idx, idx + 1]); idx += 2
        eids.append(eid if eid is not None else -1)
        roles.append(get_role(eid, gm, am))
        secs.append(get_section(eid, gm, am))
        gids.append(get_gid(eid, gm, am, unique_gids))
        uids.append(get_uid(eid, gm, am))
        starts.append(s); ends.append(t)
    if not pts:
        return None, skipped
    mesh = pv.PolyData(np.asarray(pts, float),
                       lines=np.asarray(lines, np.int64).ravel())
    meta = {"eids": eids, "roles": roles, "secs": secs, "gids": gids,
            "uids": uids, "starts": starts, "ends": ends}
    return (mesh, meta), skipped


def rgb01(h):
    h = h.lstrip("#")
    return [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


def _dist(p, q):
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def _pt_seg_dist2(px, py, a, b):
    ax, ay = a; bx, by = b
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, (wx * vx + wy * vy) / L2))
    cx, cy = ax + t * vx, ay + t * vy
    return (px - cx) ** 2 + (py - cy) ** 2


def _empty_style():
    """A do-nothing interactor style so a box-drag doesn't orbit the camera."""
    try:
        import vtk
        return vtk.vtkInteractorStyleUser()
    except Exception:
        from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser
        return vtkInteractorStyleUser()


def _segment_closest(a, b, c, d):
    a, b, c, d = (list(map(float, p)) for p in (a, b, c, d))
    r = [b[i] - a[i] for i in range(3)]
    s = [d[i] - c[i] for i in range(3)]
    w = [a[i] - c[i] for i in range(3)]
    rr = sum(x*x for x in r); ss = sum(x*x for x in s)
    rs = sum(r[i]*s[i] for i in range(3))
    rw = sum(r[i]*w[i] for i in range(3)); sw = sum(s[i]*w[i] for i in range(3))
    if rr < 1e-12 or ss < 1e-12:
        return None
    denom = rr*ss - rs*rs
    if abs(denom) < 1e-12:
        t, u = 0.0, sw/ss
    else:
        t = (rs*sw - ss*rw)/denom
        u = (rr*sw - rs*rw)/denom
    t = max(0.0, min(1.0, t)); u = max(0.0, min(1.0, u))
    pa = [a[i] + t*r[i] for i in range(3)]
    pb = [c[i] + u*s[i] for i in range(3)]
    return t, u, pa, pb, _dist(pa, pb)


# ── viewer ──────────────────────────────────────────────────────────────────────
class _Sig(QtCore.QObject):
    done = QtCore.Signal(int, str)


class ControlViewer:
    def __init__(self):
        self._load_model()
        self.edit_queue = []
        self.queued_rows = set()       # elements hidden (queued remove)
        self.sel_rows = []             # selected element rows
        self.sel_nodes = []            # selected node ids
        self.add_actors = []
        self.node_hl = None
        self.actor = None
        self._press_xy = None
        self._press_pick = None
        self._box_armed = False
        self._temp_id = -1              # ids for viewer-only projected nodes
        self._sig = _Sig(); self._sig.done.connect(self._on_control_done)
        self._build_window()
        self._add_meshes()
        self._install_observer()
        self._refresh_queue_label()

    def _load_model(self):
        geoms, topo, attrs = load_data()
        self.node_map, gm, am = build_lookup_maps(geoms, topo, attrs)
        built, skipped = build_line_mesh(topo, self.node_map, gm, am)
        if built is None:
            print("[ERROR] no element lines built."); sys.exit(1)
        self.mesh, self.meta = built
        if skipped:
            print(f"[WARN] skipped {skipped} elements (missing node coords)")
        self.sections_by_role = {}
        for r, s in zip(self.meta["roles"], self.meta["secs"]):
            if s:
                self.sections_by_role.setdefault(r, set()).add(s)
        self.all_sections = sorted({s for s in self.meta["secs"] if s})
        self.node_ids = list(self.node_map.keys())
        self.node_pts = (np.asarray([self.node_map[n] for n in self.node_ids], float)
                         if self.node_ids else np.zeros((0, 3)))
        self.base_colors = np.array(
            [rgb01(ROLE_COLOR.get(r, DEFAULT_COLOR)) for r in self.meta["roles"]], float)

    # ── UI ──────────────────────────────────────────────────────────────────
    def _build_window(self):
        self.plotter = BackgroundPlotter(title="Control — SAFE (PyVista)",
                                         window_size=(1400, 880),
                                         menu_bar=False, toolbar=False)
        self.plotter.set_background(BG_COLOR)
        dock = QtWidgets.QDockWidget("Edit", self.plotter.app_window)
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel); lay.setContentsMargins(8, 8, 8, 8)
        css = "color:#eee;font-family:Consolas;"

        hint = QtWidgets.QLabel("Click line = element · click node = node · "
                                "drag = orbit")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#f9e2af;font-family:Consolas;font-size:11px;")
        lay.addWidget(hint)

        r0 = QtWidgets.QHBoxLayout()
        b_box = QtWidgets.QPushButton("Box select (elements)")
        b_box.clicked.connect(self._arm_box)
        b_clear = QtWidgets.QPushButton("Clear")
        b_clear.clicked.connect(self._clear_selection)
        r0.addWidget(b_box); r0.addWidget(b_clear); lay.addLayout(r0)

        vrow = QtWidgets.QHBoxLayout()
        for txt, fn in [("Iso", "view_isometric"), ("Top", "view_xy"),
                        ("Front", "view_xz"), ("Side", "view_yz")]:
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda _, f=fn: self._set_view(f))
            vrow.addWidget(b)
        lay.addLayout(vrow)

        lay.addWidget(self._sep())
        self.lbl_sel = QtWidgets.QLabel("Elements: 0   Nodes: 0")
        self.lbl_sel.setStyleSheet(css); lay.addWidget(self.lbl_sel)
        self.list_sel = QtWidgets.QListWidget()
        self.list_sel.setStyleSheet("background:#222;color:#eee;"
                                    "font-family:Consolas;font-size:11px;")
        self.list_sel.itemClicked.connect(self._deselect_item)
        lay.addWidget(self.list_sel, 1)

        r1 = QtWidgets.QHBoxLayout()
        b_rm = QtWidgets.QPushButton("Remove")
        b_rm.clicked.connect(self._remove_elements)
        b_weld = QtWidgets.QPushButton("Weld nodes")
        b_weld.clicked.connect(self._weld_nodes)
        r1.addWidget(b_rm); r1.addWidget(b_weld); lay.addLayout(r1)

        lay.addWidget(self._sep())
        lay.addWidget(QtWidgets.QLabel("Add element (role / section):"))
        arow = QtWidgets.QHBoxLayout()
        self.cmb_role = QtWidgets.QComboBox()
        self.cmb_role.addItems(sorted(self.sections_by_role) or ["beam", "column", "brace"])
        self.cmb_role.currentTextChanged.connect(self._role_changed)
        self.cmb_sec = QtWidgets.QComboBox(); self.cmb_sec.setEditable(True)
        self.cmb_rel = QtWidgets.QComboBox(); self.cmb_rel.addItems(RELEASE_OPTIONS)
        arow.addWidget(self.cmb_role); arow.addWidget(self.cmb_sec); arow.addWidget(self.cmb_rel)
        lay.addLayout(arow); self._role_changed(self.cmb_role.currentText())

        r2 = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("Add element (2 nodes)")
        b_add.clicked.connect(self._add_element)
        b_cross = QtWidgets.QPushButton("Crossing node (2 elems)")
        b_cross.clicked.connect(self._crossing_node)
        r2.addWidget(b_add); r2.addWidget(b_cross); lay.addLayout(r2)

        b_proj = QtWidgets.QPushButton("Project onto target  (1 node + 1 element)")
        b_proj.clicked.connect(self._project_node)
        lay.addWidget(b_proj)

        lay.addWidget(self._sep())
        self.lbl_queue = QtWidgets.QLabel("Queued: 0")
        self.lbl_queue.setStyleSheet("color:#f38ba8;font-family:Consolas;")
        lay.addWidget(self.lbl_queue)
        b_undo = QtWidgets.QPushButton("Undo last")
        b_undo.clicked.connect(self._undo); lay.addWidget(b_undo)
        b_write = QtWidgets.QPushButton("Write EIL")
        b_write.setStyleSheet("background:#a6e3a1;color:#1e1e2e;font-weight:bold;")
        b_write.clicked.connect(self._write); lay.addWidget(b_write)
        self.b_run = QtWidgets.QPushButton("Run control  (apply + reload)")
        self.b_run.setStyleSheet("background:#fab387;color:#1e1e2e;font-weight:bold;")
        self.b_run.clicked.connect(self._run_control); lay.addWidget(self.b_run)

        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#aaa;font-family:Consolas;font-size:10px;")
        lay.addWidget(self.lbl_status)

        dock.setWidget(panel); dock.setMinimumWidth(330)
        self.plotter.app_window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

    def _sep(self):
        ln = QtWidgets.QFrame(); ln.setFrameShape(QtWidgets.QFrame.HLine)
        ln.setStyleSheet("color:#555;"); return ln

    def _add_meshes(self):
        if len(self.node_pts):
            self.node_actor = self.plotter.add_mesh(
                pv.PolyData(self.node_pts), color=NODE_COLOR, point_size=7,
                render_points_as_spheres=True, pickable=False, name="nodes")
        self._redraw()
        self.plotter.add_axes(); self.plotter.view_isometric()

    # ── observer (screen-space picking) ───────────────────────────────────────
    def _install_observer(self):
        try:
            iren = self.plotter.iren.interactor
            iren.AddObserver("LeftButtonPressEvent", self._on_press, 10.0)
            iren.AddObserver("MouseMoveEvent", self._on_move, 10.0)
            iren.AddObserver("LeftButtonReleaseEvent", self._on_release, 10.0)
        except Exception as exc:
            print("[warn] click observer not installed:", exc)

    def _evt_xy(self):
        return self.plotter.iren.interactor.GetEventPosition()

    def _to_display(self, p):
        ren = self.plotter.renderer
        ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
        ren.WorldToDisplay()
        dx, dy, _ = ren.GetDisplayPoint()
        return dx, dy

    def _on_press(self, obj, evt):
        try:
            self._press_xy = self._evt_xy()
        except Exception:
            self._press_xy = None
            return
        if self._box_armed:
            self._press_pick = None
            return
        # pick immediately on press (release is unreliable across pyvista builds).
        # if the user then drags to orbit, _on_move reverts this pick.
        self._press_pick = self._pick(*self._press_xy)

    def _on_move(self, obj, evt):
        if self._press_xy is None or self._press_pick is None or self._box_armed:
            return
        try:
            x, y = self._evt_xy()
        except Exception:
            return
        px, py = self._press_xy
        if abs(x - px) > 5 or abs(y - py) > 5:
            self._toggle(self._press_pick)      # revert: it was a drag, not a click
            self._press_pick = None

    def _on_release(self, obj, evt):
        if self._box_armed and self._press_xy is not None:
            try:
                x, y = self._evt_xy()
            except Exception:
                x, y = self._press_xy
            self._do_box(self._press_xy[0], self._press_xy[1], x, y)
        self._press_xy = None
        self._press_pick = None

    def _toggle(self, ref):
        """Toggle a picked ref ('E',row) / ('N',nid) and redraw. Returns ref."""
        if ref is None:
            return None
        kind, key = ref
        if kind == "N":
            (self.sel_nodes.remove(key) if key in self.sel_nodes
             else self.sel_nodes.append(key))
            self._draw_node_hl()
            self._status(f"nodes: {len(self.sel_nodes)}")
        else:
            s = set(self.sel_rows)
            s.discard(key) if key in s else s.add(key)
            self.sel_rows = sorted(s)
            self._redraw()
            self._status(f"elements: {len(self.sel_rows)}")
        self._refresh_list()
        return ref

    def _pick(self, x, y):
        """Find nearest node (then element) under (x,y) and toggle it.
        Returns the toggled ref ('E',row)/('N',nid) or None."""
        nbest, nd = None, 1e18
        for i, p in enumerate(self.node_pts):
            dx, dy = self._to_display(p)
            d = (dx - x) ** 2 + (dy - y) ** 2
            if d < nd:
                nd, nbest = d, i
        if nbest is not None and nd <= PICK_NODE_PX ** 2:
            return self._toggle(("N", self.node_ids[nbest]))
        ebest, ed = None, 1e18
        for r in range(self.mesh.n_cells):
            if r in self.queued_rows:
                continue
            a = self._to_display(self.meta["starts"][r])
            b = self._to_display(self.meta["ends"][r])
            d = _pt_seg_dist2(x, y, a, b)
            if d < ed:
                ed, ebest = d, r
        if ebest is not None and ed <= PICK_ELEM_PX ** 2:
            return self._toggle(("E", ebest))
        self._status("nothing near click")
        return None

    # ── box select (screen-space rectangle; no pyvista picker) ─────────────────
    def _arm_box(self):
        if self._box_armed:
            return
        self._box_armed = True
        self._status("Box: drag a rectangle over elements")
        try:
            self._saved_style = self.plotter.iren.interactor.GetInteractorStyle()
            self.plotter.iren.interactor.SetInteractorStyle(_empty_style())
        except Exception as exc:
            print("[warn] box style swap:", exc)

    def _restore_box_style(self):
        try:
            if getattr(self, "_saved_style", None) is not None:
                self.plotter.iren.interactor.SetInteractorStyle(self._saved_style)
        except Exception:
            pass
        self._saved_style = None

    def _do_box(self, x0, y0, x1, y1):
        self._restore_box_style()
        self._box_armed = False
        xlo, xhi = sorted((x0, x1)); ylo, yhi = sorted((y0, y1))
        if (xhi - xlo) < 3 and (yhi - ylo) < 3:      # a click, not a drag
            self._pick(x1, y1); return
        sel = set(self.sel_rows)
        for r in range(self.mesh.n_cells):
            if r in self.queued_rows:
                continue
            ax, ay = self._to_display(self.meta["starts"][r])
            bx, by = self._to_display(self.meta["ends"][r])
            for px, py in ((ax, ay), (bx, by), ((ax+bx)/2, (ay+by)/2)):
                if xlo <= px <= xhi and ylo <= py <= yhi:
                    sel.add(r); break
        self.sel_rows = sorted(sel)
        self._redraw(); self._refresh_list()
        self._status(f"elements: {len(self.sel_rows)} (box)")

    def _set_view(self, fn):
        getattr(self.plotter, fn)(); self.plotter.render()

    def _role_changed(self, role):
        self.cmb_sec.clear()
        role_secs = sorted(self.sections_by_role.get(role, set()))
        others = [s for s in self.all_sections if s not in role_secs]
        # role's own sections first, then every other section in the model
        self.cmb_sec.addItems(role_secs + others)

    # ── selection list ────────────────────────────────────────────────────────
    def _refresh_list(self):
        self.list_sel.clear()
        self._list_ref = []
        for r in self.sel_rows:
            sec = self.meta["secs"][r] or "—"
            self.list_sel.addItem(f"E {self.meta['eids'][r]}  [{self.meta['roles'][r]}]  {sec}")
            self._list_ref.append(("E", r))
        for nid in self.sel_nodes:
            c = self.node_map[nid]
            self.list_sel.addItem(f"N {nid}  ({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})")
            self._list_ref.append(("N", nid))
        self.lbl_sel.setText(f"Elements: {len(self.sel_rows)}   Nodes: {len(self.sel_nodes)}")

    def _deselect_item(self, item):
        i = self.list_sel.row(item)
        if not (0 <= i < len(getattr(self, "_list_ref", []))):
            return
        kind, key = self._list_ref[i]
        if kind == "E":
            self.sel_rows = [r for r in self.sel_rows if r != key]
        else:
            self.sel_nodes = [n for n in self.sel_nodes if n != key]
        self._redraw(); self._draw_node_hl(); self._refresh_list()

    def _clear_selection(self):
        self.sel_rows = []; self.sel_nodes = []
        self._redraw(); self._draw_node_hl(); self._refresh_list()
        self._status("selection cleared")

    # ── draw ───────────────────────────────────────────────────────────────────
    def _redraw(self):
        rows = [r for r in range(self.mesh.n_cells) if r not in self.queued_rows]
        if self.actor is not None:
            try:
                self.plotter.remove_actor(self.actor)
            except Exception:
                pass
            self.actor = None
        if rows:
            sub = self.mesh.extract_cells(rows)
            sel = set(self.sel_rows)
            cols = np.array([rgb01(SEL_COLOR) if r in sel else self.base_colors[r]
                             for r in rows], float)
            sub.cell_data["rgb"] = cols
            self.actor = self.plotter.add_mesh(sub, scalars="rgb", rgb=True,
                                               line_width=2, pickable=False,
                                               name="model", reset_camera=False)
        self.plotter.render()

    def _draw_node_hl(self):
        if self.node_hl is not None:
            try:
                self.plotter.remove_actor(self.node_hl)
            except Exception:
                pass
            self.node_hl = None
        if self.sel_nodes:
            pts = np.asarray([self.node_map[n] for n in self.sel_nodes], float)
            self.node_hl = self.plotter.add_mesh(
                pv.PolyData(pts), color=NODE_SEL, point_size=16,
                render_points_as_spheres=True, pickable=False,
                name="node_hl", reset_camera=False)
        self.plotter.render()

    # ── ops ──────────────────────────────────────────────────────────────────
    def _remove_elements(self):
        if not self.sel_rows:
            self._status("no elements selected"); return
        c = 0
        for r in self.sel_rows:
            if r in self.queued_rows:
                continue
            eid = self.meta["eids"][r]
            gid = self.meta["gids"][r]
            uid = self.meta["uids"][r] if r < len(self.meta.get("uids", [])) else ""
            ci = [round(float(v), 4) for v in self.meta["starts"][r]]
            cj = [round(float(v), 4) for v in self.meta["ends"][r]]
            entry = {"role": self.meta["roles"][r],
                     "note": f"view remove (elem {eid})",
                     "i": {"coord": ci}, "j": {"coord": cj}}   # coord fallback always
            if uid:
                entry["uid"] = uid          # manual element: stable per-element id
            elif gid:
                entry["global_id"] = gid    # original IFC element
            self.edit_queue.append({"kind": "remove_elements", "entry": entry})
            self.queued_rows.add(r); c += 1
        self.sel_rows = []
        self._redraw(); self._refresh_list(); self._refresh_queue_label()
        self._status(f"queued {c} removal(s)")

    def _weld_nodes(self):
        if len(self.sel_nodes) < 2:
            self._status("select 2+ nodes to weld"); return
        coords = [[round(float(v), 4) for v in self.node_map[n]] for n in self.sel_nodes]
        self.edit_queue.append({"kind": "merge_nodes",
                                "entry": {"coords": coords, "note": "view weld"}})
        X = [round(sum(c[k] for c in coords) / len(coords), 4) for k in range(3)]
        self.add_actors.append(self.plotter.add_mesh(
            pv.PolyData(np.array([X], float)), color=ADD_COLOR, point_size=15,
            render_points_as_spheres=True, pickable=False, reset_camera=False))
        self.sel_nodes = []
        self._draw_node_hl(); self._refresh_list(); self._refresh_queue_label()
        self._status(f"queued weld of {len(coords)} nodes -> {X}")

    def _tag(self, c):
        """Deterministic coord-based tag so re-adds collapse on dedup."""
        return ("n_%.3f_%.3f_%.3f" % (c[0], c[1], c[2])).replace("-", "m").replace(".", "p")

    def _queue_add_element(self, ca, cb, role, sec, release, note, preview=True):
        """Queue an element as two tagged add_nodes + a tag-referenced add_element.
        Each add gets a stable uid so it can later be removed by uid without
        colliding with the add list."""
        import uuid
        ca = [round(float(v), 4) for v in ca]
        cb = [round(float(v), 4) for v in cb]
        ti, tj = self._tag(ca), self._tag(cb)
        uid = "u_" + uuid.uuid4().hex[:12]
        self.edit_queue.append({"kind": "add_nodes",
                                "entry": {"coord": ca, "tag": ti, "note": "elem end"}})
        self.edit_queue.append({"kind": "add_nodes",
                                "entry": {"coord": cb, "tag": tj, "note": "elem end"}})
        self.edit_queue.append({"kind": "add_elements",
            "entry": {"i": {"coord": ca, "tag": ti}, "j": {"coord": cb, "tag": tj},
                      "role": role, "section": sec, "release": release,
                      "uid": uid, "note": note}})
        if preview:
            self.add_actors.append(self.plotter.add_mesh(
                pv.Line(ca, cb), color=ADD_COLOR, line_width=4, pickable=False,
                reset_camera=False))

    def _add_element(self):
        if len(self.sel_nodes) != 2:
            self._status(f"select exactly 2 nodes (have {len(self.sel_nodes)})"); return
        a, b = self.sel_nodes
        self._queue_add_element(self.node_map[a], self.node_map[b],
                                self.cmb_role.currentText(),
                                self.cmb_sec.currentText().strip(),
                                self.cmb_rel.currentText(),
                                f"view add ({a}->{b})")
        self.sel_nodes = []
        self._draw_node_hl(); self._refresh_list(); self._refresh_queue_label()
        self._status(f"queued add {self.cmb_role.currentText()}/"
                     f"{self.cmb_sec.currentText().strip()}")

    def _add_temp_node(self, coord):
        """Add a viewer-only, selectable node (so a projected point can be picked
        before control runs). Returns its temp id. Cleared on reload."""
        tid = self._temp_id; self._temp_id -= 1
        self.node_ids.append(tid)
        self.node_map[tid] = [float(c) for c in coord]
        self.node_pts = (np.vstack([self.node_pts, [coord]]) if len(self.node_pts)
                         else np.array([coord], float))
        if getattr(self, "node_actor", None) is not None:
            try:
                self.plotter.remove_actor(self.node_actor)
            except Exception:
                pass
        self.node_actor = self.plotter.add_mesh(
            pv.PolyData(self.node_pts), color=NODE_COLOR, point_size=7,
            render_points_as_spheres=True, pickable=False, name="nodes",
            reset_camera=False)
        return tid

    def _project_node(self):
        if len(self.sel_nodes) != 1 or len(self.sel_rows) != 1:
            self._status("select exactly 1 node AND 1 target element"); return
        nid = self.sel_nodes[0]; r = self.sel_rows[0]
        q = self.node_map[nid]
        a = self.meta["starts"][r]; b = self.meta["ends"][r]
        v = [b[k] - a[k] for k in range(3)]
        L2 = sum(c * c for c in v)
        if L2 < 1e-9:
            self._status("degenerate target"); return
        t = sum((q[k] - a[k]) * v[k] for k in range(3)) / L2
        t = max(0.0, min(1.0, t))
        if t < 1e-3 or t > 1 - 1e-3:
            self._status("projection lands on a target endpoint — weld the node to it"); return
        P = [round(a[k] + t * v[k], 4) for k in range(3)]
        ro, sc, gid = self.meta["roles"][r], self.meta["secs"][r], self.meta["gids"][r]
        uid = self.meta["uids"][r] if r < len(self.meta.get("uids", [])) else ""
        rc = lambda p: [round(float(x), 4) for x in p]
        ca, cb = rc(a), rc(b)
        # split the target through P
        rem = {"role": ro, "note": "split by projection",
               "i": {"coord": ca}, "j": {"coord": cb}}      # coord fallback
        if uid:
            rem["uid"] = uid
        elif gid:
            rem["global_id"] = gid
        self.edit_queue.append({"kind": "remove_elements", "entry": rem})
        self.queued_rows.add(r)
        self._queue_add_element(ca, P, ro, sc, "moment", "target half")
        self._queue_add_element(P, cb, ro, sc, "moment", "target half")
        # make P selectable now + show guide to the loose node
        self._add_temp_node(P)
        self.add_actors.append(self.plotter.add_mesh(
            pv.PolyData(np.array([P], float)), color=ADD_COLOR, point_size=15,
            render_points_as_spheres=True, pickable=False, reset_camera=False))
        self.add_actors.append(self.plotter.add_mesh(
            pv.Line(rc(q), P), color="#89dceb", line_width=2, pickable=False,
            reset_camera=False))
        self.sel_nodes = []; self.sel_rows = []
        self._redraw(); self._draw_node_hl(); self._refresh_list(); self._refresh_queue_label()
        self._status(f"node P={P} on target (split). Now pick that node + the loose "
                     f"node → Add element (or Weld), then Run control.")

    def _crossing_node(self):
        if len(self.sel_rows) != 2:
            self._status("select exactly 2 crossing elements"); return
        r1, r2 = self.sel_rows
        a, b = self.meta["starts"][r1], self.meta["ends"][r1]
        c, d = self.meta["starts"][r2], self.meta["ends"][r2]
        res = _segment_closest(a, b, c, d)
        if res is None:
            self._status("parallel/degenerate — no crossing"); return
        t, u, pa, pb, gap = res
        if gap > CROSS_MAX_GAP:
            self._status(f"no crossing (gap {gap:.2f} m)"); return
        if not (1e-3 < t < 1-1e-3) or not (1e-3 < u < 1-1e-3):
            self._status("crossing at an endpoint — nothing to split"); return
        X = [round((pa[k]+pb[k])/2.0, 4) for k in range(3)]
        rc = lambda p: [round(float(v), 4) for v in p]
        ca, cb, cc, cd = rc(a), rc(b), rc(c), rc(d)
        s1, s2 = self.meta["secs"][r1], self.meta["secs"][r2]
        ro1, ro2 = self.meta["roles"][r1], self.meta["roles"][r2]
        for r, ro, ci, cj in ((r1, ro1, ca, cb), (r2, ro2, cc, cd)):
            gid = self.meta["gids"][r]
            uid = self.meta["uids"][r] if r < len(self.meta.get("uids", [])) else ""
            rem = {"role": ro, "note": "split at crossing",
                   "i": {"coord": ci}, "j": {"coord": cj}}   # coord fallback
            if uid:
                rem["uid"] = uid
            elif gid:
                rem["global_id"] = gid
            self.edit_queue.append({"kind": "remove_elements", "entry": rem})
            self.queued_rows.add(r)
        self._queue_add_element(ca, X, ro1, s1, "moment", "crossing half")
        self._queue_add_element(X, cb, ro1, s1, "moment", "crossing half")
        self._queue_add_element(cc, X, ro2, s2, "moment", "crossing half")
        self._queue_add_element(X, cd, ro2, s2, "moment", "crossing half")
        self.add_actors.append(self.plotter.add_mesh(
            pv.PolyData(np.array([X], float)), color=ADD_COLOR, point_size=14,
            render_points_as_spheres=True, pickable=False, reset_camera=False))
        self.sel_rows = []
        self._redraw(); self._refresh_list(); self._refresh_queue_label()
        self._status(f"queued crossing node {X} + 4 halves (gap {gap:.3f} m)")

    # ── queue / write / run ───────────────────────────────────────────────────
    def _undo(self):
        if not self.edit_queue:
            self._status("nothing to undo"); return
        item = self.edit_queue.pop()
        if item["kind"] == "add_elements" and self.add_actors:
            try:
                self.plotter.remove_actor(self.add_actors.pop())
            except Exception:
                pass
        self._redraw(); self._refresh_queue_label(); self._status("undone")

    def _refresh_queue_label(self):
        self.lbl_queue.setText(f"Queued: {len(self.edit_queue)}")

    def _write(self):
        if not self.edit_queue:
            self._status("queue empty"); return
        n = write_edit_file(self.edit_queue)
        self.edit_queue.clear(); self._refresh_queue_label()
        self._status(f"WROTE {os.path.basename(EIL_FILE)}: -{n['rm_elem']} elem, "
                     f"+{n['add']} add, +{n['add_node']} node, {n['merge']} weld. "
                     f"Run control to finalize.")

    def _run_control(self):
        if self.edit_queue:
            write_edit_file(self.edit_queue); self.edit_queue.clear()
            self._refresh_queue_label()
        self.b_run.setEnabled(False); self._status("running control …")

        def worker():
            try:
                cmd, kw = module_cmd("aoir.control.control")
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, **kw)
                last = ""
                for line in proc.stdout:
                    line = line.rstrip()
                    if line:
                        print("[control]", line); last = line
                rc = proc.wait()
            except Exception as exc:
                rc, last = -1, f"launch failed: {exc}"
            self._sig.done.emit(rc, last)
        threading.Thread(target=worker, daemon=True).start()

    def _on_control_done(self, rc, last):
        self.b_run.setEnabled(True)
        if rc == 0:
            self._reload()
            self._status(f"control OK — reloaded. ({last})")
        else:
            self._status(f"control FAILED (exit {rc}). See console. {last}")

    def _reload(self):
        self.sel_rows = []; self.sel_nodes = []; self.queued_rows = set()
        self._temp_id = -1
        for act in self.add_actors:
            try:
                self.plotter.remove_actor(act)
            except Exception:
                pass
        self.add_actors = []
        for a in ("actor", "node_actor", "node_hl"):
            act = getattr(self, a, None)
            if act is not None:
                try:
                    self.plotter.remove_actor(act)
                except Exception:
                    pass
        self._load_model(); self._add_meshes()
        cur = self.cmb_role.currentText()
        self.cmb_role.blockSignals(True); self.cmb_role.clear()
        self.cmb_role.addItems(sorted(self.sections_by_role) or ["beam", "column", "brace"])
        if cur and self.cmb_role.findText(cur) >= 0:
            self.cmb_role.setCurrentText(cur)
        self.cmb_role.blockSignals(False)
        self._role_changed(self.cmb_role.currentText())
        self._refresh_list()

    def _status(self, msg):
        self.lbl_status.setText(msg)


def plot():
    ControlViewer()
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.exec_()


if __name__ == "__main__":
    plot()
