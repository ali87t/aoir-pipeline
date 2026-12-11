"""
view_bc.py — Boundary-Condition Support Editor (PyVista + Qt)

Companion to view_control.py. Where view_control edits topology, this edits
SUPPORTS: pick base nodes the auto BC step missed (e.g. column bases that sit
higher than min-Z) and assign fixity.

Reads:
    <case>/data/ao_ir_refined/{geometry,topology,attributes}.json   (model + nodes)
    <case>/data/boundary_conditions/connections.json                (realized supports)
Writes:
    <case>/eil/manual_edits.json  ->  add_supports   (coord-keyed, drift-proof)

Apply chain (same single-source contract as every other manual edit):
    Write EIL  ->  control.py (ctrl_manual_edits §5 emits manual_supports.json)
               ->  boundary_conditions.py (merge_manual_supports -> connections.json)

Selection:
    * click a node          -> toggle it
    * drag empty space      -> orbit   (scroll zoom, middle/right-drag pan)

Support types mirror boundary_conditions.SUPPORT_DOFS. "custom" writes an
explicit 6-DOF mask (Ux Uy Uz Rx Ry Rz); the two backend passthrough edits let
that mask survive control + BC.

Requirements (ifc env):
    pip install pyvista pyvistaqt PyQt5 qtpy
"""

import datetime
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
BC_DIR    = paths.BC_DIR
CONN_FILE = os.path.join(BC_DIR, "connections.json")
EIL_DIR   = paths.EIL_DIR
EIL_FILE  = paths.EDITS_FILE

# must stay in sync with boundary_conditions.SUPPORT_DOFS
SUPPORT_DOFS = {
    "fixed":         [1, 1, 1, 1, 1, 1],
    "pinned":        [1, 1, 1, 0, 0, 0],
    "roller":        [0, 1, 1, 0, 0, 0],
    "vertical_only": [0, 0, 1, 0, 0, 0],
    "free":          [0, 0, 0, 0, 0, 0],
}
SUPPORT_TYPES = ["fixed", "pinned", "roller", "vertical_only", "free", "custom"]
DOF_LABELS    = ["Ux", "Uy", "Uz", "Rx", "Ry", "Rz"]

SUPPORT_COLORS = {
    "fixed":         "#a6e3a1",
    "pinned":        "#f9e2af",
    "roller":        "#fab387",
    "vertical_only": "#89dceb",
    "free":          "#f38ba8",
    "custom":        "#cba6f7",
}

BG_COLOR   = "#3a3a3a"
LINE_COLOR = "#45475a"
NODE_COLOR = "#cccccc"
NODE_SEL   = "#ffffff"
QUEUE_COL  = "#89ff89"
BASE_COL   = "#f9e2af"      # nodes near min-Z, drawn larger as a hint
PICK_NODE_PX = 14
Z_BASE_HINT  = 0.30        # nodes within this of min-Z get the "base" emphasis
COORD_RND    = 3           # dedup / match rounding


# ── json / model ────────────────────────────────────────────────────────────────
def _load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data():
    geoms = _load_json(GEOM_FILE, [])
    topo  = _load_json(TOPO_FILE, {"nodes": [], "elements": []})
    attrs = _load_json(ATTR_FILE, {"elements": []})
    if not topo.get("nodes"):
        print(f"[ERROR] topology.json has no nodes: {TOPO_FILE}")
        sys.exit(1)
    return geoms, topo, attrs


def build_node_map(topo):
    return {n.get("node_id"): n.get("coord") for n in topo.get("nodes", [])
            if n.get("node_id") is not None and n.get("coord")
            and len(n["coord"]) == 3}


def build_line_mesh(topo, node_map):
    pts, lines = [], []
    idx = 0
    for e in topo.get("elements", []):
        ni, nj = e.get("node_i"), e.get("node_j")
        if ni not in node_map or nj not in node_map:
            continue
        pts += [node_map[ni], node_map[nj]]
        lines.append([2, idx, idx + 1]); idx += 2
    if not pts:
        return None
    return pv.PolyData(np.asarray(pts, float),
                       lines=np.asarray(lines, np.int64).ravel())


def rgb01(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def _ckey(c):
    return tuple(round(float(v), COORD_RND) for v in c)


# ── EIL (add_supports) ──────────────────────────────────────────────────────────
def _skeleton():
    return {
        "_comment": "Manual edits. add_supports written by view_bc.py, applied by "
                    "control_helpers/ctrl_manual_edits.py (step 10).",
        "enabled": True, "coord_tol": 0.30,
        "add_nodes": [], "add_elements": [], "add_supports": [],
        "remove_elements": [], "remove_nodes": [], "merge_nodes": [],
    }


def load_edit_file():
    data = _skeleton()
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


def write_supports(queue):
    """Merge queued support edits into manual_edits.json add_supports.

    Each queue item: {"action": "assign"|"delete", "coord": [x,y,z],
                      "type": str, "dofs": [..]|None}
    Dedup / match is by rounded coord, so re-authoring a node overwrites it and a
    delete reverts it to auto-detection. All other EIL keys are preserved."""
    data = load_edit_file()
    data.setdefault("coord_tol", 0.30)          # P0: one tolerance, set in the panel
    supports = [s for s in data.get("add_supports", [])]
    n_assign = n_del = 0

    for item in queue:
        ck = _ckey(item["coord"])
        supports = [s for s in supports
                    if _ckey(s.get("coord", [1e9, 1e9, 1e9])) != ck]
        if item["action"] == "delete":
            n_del += 1
            continue
        entry = {"coord": [round(float(v), 4) for v in item["coord"]],
                 "type": item["type"], "note": "view_bc support"}
        if item["type"] == "custom" and item.get("dofs"):
            entry["dofs"] = [int(b) for b in item["dofs"]]
        supports.append(entry)
        n_assign += 1

    data["add_supports"] = supports
    os.makedirs(EIL_DIR, exist_ok=True)
    with open(EIL_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    try:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(EIL_DIR, "manual_edits.log"), "a", encoding="utf-8") as lf:
            lf.write(f"[{stamp}] view_bc  assign={n_assign} delete={n_del}  "
                     f"| total add_supports={len(supports)}\n")
    except Exception as exc:
        print("[log] could not append:", exc)
    return {"assign": n_assign, "delete": n_del, "total": len(supports)}


# ── viewer ──────────────────────────────────────────────────────────────────────
class _Sig(QtCore.QObject):
    done = QtCore.Signal(int, str)


class BCViewer:
    def __init__(self):
        self._load_model()
        self.queue = []            # pending support edits
        self.sel_nodes = []        # selected node ids
        self.node_hl = None
        self.sup_actors = []       # realized-support spheres (from connections.json)
        self.q_actors = []         # queued-edit markers
        self._press_xy = None
        self._sig = _Sig(); self._sig.done.connect(self._on_apply_done)
        self._build_window()
        self._add_meshes()
        self._draw_supports()
        self._install_observer()
        self._refresh_queue_label()

    def _load_model(self):
        geoms, topo, attrs = load_data()
        self.node_map = build_node_map(topo)
        self.mesh = build_line_mesh(topo, self.node_map)
        self.node_ids = list(self.node_map.keys())
        self.node_pts = (np.asarray([self.node_map[n] for n in self.node_ids], float)
                         if self.node_ids else np.zeros((0, 3)))
        self.min_z = float(self.node_pts[:, 2].min()) if len(self.node_pts) else 0.0
        # realized supports: {coord_key: {"type","dofs","source","coord"}}
        self.supports = {}
        conn = _load_json(CONN_FILE, {})
        for ns in conn.get("node_supports", []):
            c = ns.get("coord")
            if c:
                self.supports[_ckey(c)] = {
                    "type":   ns.get("type", "fixed"),
                    "dofs":   ns.get("dofs"),
                    "source": ns.get("source", "auto"),
                    "coord":  c,
                }

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_window(self):
        self.plotter = BackgroundPlotter(title="Boundary Conditions — Supports (PyVista)",
                                         window_size=(1400, 880),
                                         menu_bar=False, toolbar=False)
        self.plotter.set_background(BG_COLOR)
        dock = QtWidgets.QDockWidget("Supports", self.plotter.app_window)
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel); lay.setContentsMargins(8, 8, 8, 8)
        css = "color:#eee;font-family:Consolas;"

        hint = QtWidgets.QLabel("Click node = select · drag = orbit · "
                                "yellow = base-level node")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#f9e2af;font-family:Consolas;font-size:11px;")
        lay.addWidget(hint)

        vrow = QtWidgets.QHBoxLayout()
        for txt, fn in [("Iso", "view_isometric"), ("Top", "view_xy"),
                        ("Front", "view_xz"), ("Side", "view_yz")]:
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda _, f=fn: self._set_view(f))
            vrow.addWidget(b)
        lay.addLayout(vrow)

        r0 = QtWidgets.QHBoxLayout()
        self.chk_base = QtWidgets.QCheckBox("Base nodes only")
        self.chk_base.stateChanged.connect(lambda _: self._rebuild_nodes())
        b_clear = QtWidgets.QPushButton("Clear selection")
        b_clear.clicked.connect(self._clear_selection)
        r0.addWidget(self.chk_base); r0.addWidget(b_clear); lay.addLayout(r0)

        lay.addWidget(self._sep())
        self.lbl_sel = QtWidgets.QLabel("Selected nodes: 0")
        self.lbl_sel.setStyleSheet(css); lay.addWidget(self.lbl_sel)
        self.list_sel = QtWidgets.QListWidget()
        self.list_sel.setStyleSheet("background:#222;color:#eee;"
                                    "font-family:Consolas;font-size:11px;")
        self.list_sel.itemClicked.connect(self._deselect_item)
        lay.addWidget(self.list_sel, 1)

        lay.addWidget(self._sep())
        lay.addWidget(QtWidgets.QLabel("Support type (BC):"))
        self.cmb_type = QtWidgets.QComboBox()
        self.cmb_type.addItems(SUPPORT_TYPES)
        self.cmb_type.currentTextChanged.connect(self._type_changed)
        lay.addWidget(self.cmb_type)

        # custom DOF row (Ux Uy Uz Rx Ry Rz)
        self.dof_row = QtWidgets.QHBoxLayout()
        self.dof_boxes = []
        for lbl in DOF_LABELS:
            cb = QtWidgets.QCheckBox(lbl)
            cb.setStyleSheet("color:#cba6f7;font-family:Consolas;font-size:10px;")
            self.dof_boxes.append(cb)
            self.dof_row.addWidget(cb)
        lay.addLayout(self.dof_row)
        self._type_changed(self.cmb_type.currentText())

        r1 = QtWidgets.QHBoxLayout()
        b_assign = QtWidgets.QPushButton("Assign to selected")
        b_assign.setStyleSheet("background:#89b4fa;color:#1e1e2e;font-weight:bold;")
        b_assign.clicked.connect(self._assign)
        b_del = QtWidgets.QPushButton("Revert to auto")
        b_del.clicked.connect(self._delete)
        r1.addWidget(b_assign); r1.addWidget(b_del); lay.addLayout(r1)

        lay.addWidget(self._sep())
        self.lbl_queue = QtWidgets.QLabel("Queued: 0")
        self.lbl_queue.setStyleSheet("color:#f38ba8;font-family:Consolas;")
        lay.addWidget(self.lbl_queue)
        b_undo = QtWidgets.QPushButton("Undo last")
        b_undo.clicked.connect(self._undo); lay.addWidget(b_undo)
        b_write = QtWidgets.QPushButton("Write EIL")
        b_write.setStyleSheet("background:#a6e3a1;color:#1e1e2e;font-weight:bold;")
        b_write.clicked.connect(self._write); lay.addWidget(b_write)
        self.b_run = QtWidgets.QPushButton("Apply  (control + BC, reload)")
        self.b_run.setStyleSheet("background:#fab387;color:#1e1e2e;font-weight:bold;")
        self.b_run.clicked.connect(self._apply); lay.addWidget(self.b_run)

        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#aaa;font-family:Consolas;font-size:10px;")
        lay.addWidget(self.lbl_status)

        lay.addWidget(self._sep())
        self.lbl_legend = QtWidgets.QLabel("")
        self.lbl_legend.setTextFormat(QtCore.Qt.RichText)
        self.lbl_legend.setStyleSheet("font-family:Consolas;font-size:10px;")
        lay.addWidget(self.lbl_legend)

        lay.addWidget(QtWidgets.QLabel("Restrained nodes (current):"))
        self.list_sup = QtWidgets.QListWidget()
        self.list_sup.setStyleSheet("background:#222;color:#eee;"
                                    "font-family:Consolas;font-size:10px;")
        self.list_sup.itemClicked.connect(self._select_support_item)
        lay.addWidget(self.list_sup, 1)

        dock.setWidget(panel); dock.setMinimumWidth(340)
        self.plotter.app_window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

    def _sep(self):
        ln = QtWidgets.QFrame(); ln.setFrameShape(QtWidgets.QFrame.HLine)
        ln.setStyleSheet("color:#555;"); return ln

    def _type_changed(self, t):
        custom = (t == "custom")
        for cb in self.dof_boxes:
            cb.setEnabled(custom)
        if not custom:
            mask = SUPPORT_DOFS.get(t, [0, 0, 0, 0, 0, 0])
            for cb, b in zip(self.dof_boxes, mask):
                cb.setChecked(bool(b))

    # ── meshes / draw ───────────────────────────────────────────────────────────
    def _add_meshes(self):
        if self.mesh is not None:
            self.plotter.add_mesh(self.mesh, color=LINE_COLOR, line_width=2,
                                  pickable=False, name="model")
        self._rebuild_nodes()
        self.plotter.add_axes(); self.plotter.view_isometric()

    def _base_filter_ids(self):
        if not self.chk_base.isChecked():
            return self.node_ids
        return [nid for nid in self.node_ids
                if abs(self.node_map[nid][2] - self.min_z) <= Z_BASE_HINT]

    def _rebuild_nodes(self):
        self.vis_ids = self._base_filter_ids()
        self.vis_pts = (np.asarray([self.node_map[n] for n in self.vis_ids], float)
                        if self.vis_ids else np.zeros((0, 3)))
        for a in ("node_actor", "base_actor"):
            act = getattr(self, a, None)
            if act is not None:
                try:
                    self.plotter.remove_actor(act)
                except Exception:
                    pass
                setattr(self, a, None)
        if len(self.vis_pts):
            self.node_actor = self.plotter.add_mesh(
                pv.PolyData(self.vis_pts), color=NODE_COLOR, point_size=7,
                render_points_as_spheres=True, pickable=False, name="nodes",
                reset_camera=False)
        base_pts = np.asarray(
            [self.node_map[n] for n in self.vis_ids
             if abs(self.node_map[n][2] - self.min_z) <= Z_BASE_HINT], float)
        if len(base_pts):
            self.base_actor = self.plotter.add_mesh(
                pv.PolyData(base_pts), color=BASE_COL, point_size=12,
                render_points_as_spheres=True, pickable=False, name="base_nodes",
                reset_camera=False)
        self._draw_node_hl()
        self.plotter.render()

    def _sup_text(self, s):
        """Short label for a support: type, plus the DOF mask when custom."""
        if s["type"] == "custom" and s.get("dofs"):
            return "custom " + "".join(str(int(b)) for b in s["dofs"])
        return s["type"]

    def _draw_supports(self):
        for a in self.sup_actors:
            try:
                self.plotter.remove_actor(a)
            except Exception:
                pass
        self.sup_actors = []
        for a in ("sup_labels",):
            act = getattr(self, a, None)
            if act is not None:
                try:
                    self.plotter.remove_actor(act)
                except Exception:
                    pass
                setattr(self, a, None)

        pts, labels = [], []
        for ck, s in self.supports.items():
            col = SUPPORT_COLORS.get(s["type"], "#6c7086")
            sp = pv.PolyData(np.array([s["coord"]], float))
            self.sup_actors.append(self.plotter.add_mesh(
                sp, color=col, point_size=20, render_points_as_spheres=True,
                pickable=False, reset_camera=False))
            pts.append(s["coord"]); labels.append(self._sup_text(s))

        if pts:
            self.sup_labels = self.plotter.add_point_labels(
                np.asarray(pts, float), labels, font_size=12,
                text_color="#ffffff", shape=None, always_visible=True,
                pickable=False, reset_camera=False, name="sup_labels")
        self.plotter.render()
        self._update_legend()
        self._refresh_support_list()

    def _update_legend(self):
        counts = {}
        for s in self.supports.values():
            counts[s["type"]] = counts.get(s["type"], 0) + 1
        parts = []
        for t in SUPPORT_TYPES:
            if counts.get(t):
                col = SUPPORT_COLORS.get(t, "#6c7086")
                parts.append(f"<span style='color:{col}'>&#9679; {t}: {counts[t]}</span>")
        total = sum(counts.values())
        head = f"<b>Restrained: {total}</b>"
        self.lbl_legend.setText(head + ("<br>" + " &nbsp; ".join(parts) if parts else ""))

    def _nearest_nid(self, coord, tol=0.30):
        best, bd = None, 1e18
        for nid, c in self.node_map.items():
            d = (c[0]-coord[0])**2 + (c[1]-coord[1])**2 + (c[2]-coord[2])**2
            if d < bd:
                bd, best = d, nid
        return best if (best is not None and bd <= tol*tol) else None

    def _refresh_support_list(self):
        self.list_sup.clear(); self._sup_ref = []
        for ck, s in sorted(self.supports.items(),
                            key=lambda kv: (kv[1]["coord"][2], kv[1]["coord"][0])):
            c = s["coord"]
            nid = self._nearest_nid(c)
            src = s.get("source", "auto")
            tag = "M" if src == "manual_edit" else "A"
            nlbl = f"N{nid}" if nid is not None else "N?"
            self.list_sup.addItem(
                f"[{tag}] {nlbl:>6}  ({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})  "
                f"{self._sup_text(s)}")
            self._sup_ref.append(nid)

    def _select_support_item(self, item):
        """Click a restrained node in the list → select it in the scene."""
        i = self.list_sup.row(item)
        if 0 <= i < len(getattr(self, "_sup_ref", [])):
            nid = self._sup_ref[i]
            if nid is not None and nid not in self.sel_nodes:
                self.sel_nodes.append(nid)
                self._draw_node_hl(); self._refresh_list()

    def _draw_queue(self):
        for a in self.q_actors:
            try:
                self.plotter.remove_actor(a)
            except Exception:
                pass
        self.q_actors = []
        for item in self.queue:
            col = "#555555" if item["action"] == "delete" else QUEUE_COL
            sp = pv.PolyData(np.array([item["coord"]], float))
            self.q_actors.append(self.plotter.add_mesh(
                sp, color=col, point_size=17, render_points_as_spheres=True,
                pickable=False, reset_camera=False))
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

    # ── picking (screen-space, pick-on-press, drag reverts) ──────────────────────
    def _install_observer(self):
        try:
            iren = self.plotter.iren.interactor
            iren.AddObserver("LeftButtonPressEvent", self._on_press, 10.0)
            iren.AddObserver("MouseMoveEvent", self._on_move, 10.0)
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
        self._press_pick = self._pick(*self._press_xy)

    def _on_move(self, obj, evt):
        if self._press_xy is None or getattr(self, "_press_pick", None) is None:
            return
        try:
            x, y = self._evt_xy()
        except Exception:
            return
        px, py = self._press_xy
        if abs(x - px) > 5 or abs(y - py) > 5:
            self._toggle(self._press_pick)     # was a drag → revert the pick
            self._press_pick = None

    def _pick(self, x, y):
        best, bd = None, 1e18
        for nid in self.vis_ids:
            dx, dy = self._to_display(self.node_map[nid])
            d = (dx - x) ** 2 + (dy - y) ** 2
            if d < bd:
                bd, best = d, nid
        if best is not None and bd <= PICK_NODE_PX ** 2:
            return self._toggle(("N", best))
        self._status("no node near click")
        return None

    def _toggle(self, ref):
        if ref is None:
            return None
        _, nid = ref
        if nid in self.sel_nodes:
            self.sel_nodes.remove(nid)
        else:
            self.sel_nodes.append(nid)
        self._draw_node_hl(); self._refresh_list()
        return ref

    # ── selection list ───────────────────────────────────────────────────────────
    def _refresh_list(self):
        self.list_sel.clear(); self._list_ref = []
        for nid in self.sel_nodes:
            c = self.node_map[nid]
            cur = self.supports.get(_ckey(c))
            tag = f"  [{cur['type']}]" if cur else ""
            self.list_sel.addItem(f"N {nid}  ({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}){tag}")
            self._list_ref.append(nid)
        self.lbl_sel.setText(f"Selected nodes: {len(self.sel_nodes)}")

    def _deselect_item(self, item):
        i = self.list_sel.row(item)
        if 0 <= i < len(getattr(self, "_list_ref", [])):
            nid = self._list_ref[i]
            self.sel_nodes = [n for n in self.sel_nodes if n != nid]
            self._draw_node_hl(); self._refresh_list()

    def _clear_selection(self):
        self.sel_nodes = []
        self._draw_node_hl(); self._refresh_list()
        self._status("selection cleared")

    def _set_view(self, fn):
        getattr(self.plotter, fn)(); self.plotter.render()

    # ── ops ───────────────────────────────────────────────────────────────────────
    def _current_dofs(self):
        return [1 if cb.isChecked() else 0 for cb in self.dof_boxes]

    def _assign(self):
        if not self.sel_nodes:
            self._status("no nodes selected"); return
        t = self.cmb_type.currentText()
        dofs = self._current_dofs() if t == "custom" else None
        if t == "custom" and not any(dofs):
            self._status("custom fixity has no DOFs checked"); return
        for nid in self.sel_nodes:
            c = [round(float(v), 4) for v in self.node_map[nid]]
            self.queue.append({"action": "assign", "coord": c,
                               "type": t, "dofs": dofs})
        n = len(self.sel_nodes)
        self.sel_nodes = []
        self._draw_node_hl(); self._draw_queue(); self._refresh_list()
        self._refresh_queue_label()
        self._status(f"queued {n} support(s) as '{t}'")

    def _delete(self):
        if not self.sel_nodes:
            self._status("no nodes selected"); return
        for nid in self.sel_nodes:
            c = [round(float(v), 4) for v in self.node_map[nid]]
            self.queue.append({"action": "delete", "coord": c,
                               "type": None, "dofs": None})
        n = len(self.sel_nodes)
        self.sel_nodes = []
        self._draw_node_hl(); self._draw_queue(); self._refresh_list()
        self._refresh_queue_label()
        self._status(f"queued revert-to-auto for {n} node(s)")

    def _undo(self):
        if not self.queue:
            self._status("nothing to undo"); return
        self.queue.pop()
        self._draw_queue(); self._refresh_queue_label(); self._status("undone")

    def _refresh_queue_label(self):
        self.lbl_queue.setText(f"Queued: {len(self.queue)}")

    def _write(self):
        if not self.queue:
            self._status("queue empty"); return
        n = write_supports(self.queue)
        self.queue.clear(); self._draw_queue(); self._refresh_queue_label()
        self._status(f"WROTE add_supports: +{n['assign']} assign, {n['delete']} revert "
                     f"(total {n['total']}). Apply to finalize.")

    def _apply(self):
        if self.queue:
            write_supports(self.queue); self.queue.clear()
            self._draw_queue(); self._refresh_queue_label()
        self.b_run.setEnabled(False); self._status("running control → boundary conditions …")

        def worker():
            rc, last = 0, ""
            for name, mod in (("control", "aoir.control.control"),
                              ("boundary_conditions", "aoir.bc.boundary_conditions")):
                try:
                    cmd, kw = module_cmd(mod)
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, bufsize=1, **kw)
                    for line in proc.stdout:
                        line = line.rstrip()
                        if line:
                            print(f"[{name}]", line); last = line
                    rc = proc.wait()
                except Exception as exc:
                    rc, last = -1, f"{name} launch failed: {exc}"
                if rc != 0:
                    break
            self._sig.done.emit(rc, last)
        threading.Thread(target=worker, daemon=True).start()

    def _on_apply_done(self, rc, last):
        self.b_run.setEnabled(True)
        if rc == 0:
            self._reload()
            self._status(f"applied — reloaded. ({last})")
        else:
            self._status(f"apply FAILED (exit {rc}). See console. {last}")

    def _reload(self):
        self.sel_nodes = []
        self._load_model()
        # model line actor
        try:
            self.plotter.remove_actor("model")
        except Exception:
            pass
        if self.mesh is not None:
            self.plotter.add_mesh(self.mesh, color=LINE_COLOR, line_width=2,
                                  pickable=False, name="model", reset_camera=False)
        self._rebuild_nodes()
        self._draw_supports()
        self._draw_queue()
        self._refresh_list()

    def _status(self, msg):
        self.lbl_status.setText(msg)


def plot():
    BCViewer()
    app = QtWidgets.QApplication.instance()
    if app is not None:
        app.exec_()


if __name__ == "__main__":
    plot()
