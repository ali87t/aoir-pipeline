"""
view_modal.py — Mode Shape Viewer (PyVista, fast)

Reads : <case>/data/fea/mode_shapes.json
        <case>/data/fea/modal_results.txt
        <case>/data/fea/fea_basic.json  (node coords + elements)

Shows : undeformed structure (grey) + deformed mode shape (colored).
        <- / ->  prev / next mode     up / down  scale     q  quit

Speed: the whole structure is ONE PolyData line mesh. Switching modes only
updates point coordinates (mesh.points = ...) instead of rebuilding hundreds of
actors, so it stays fast on the full model.
"""

import json
import os
import re
import sys

import numpy as np
import pyvista as pv


from aoir import paths

FEA_FILE   = paths.FEA_BASIC
MODES_FILE = os.path.join(paths.FEA_DIR, "mode_shapes.json")
RESULTS    = os.path.join(paths.FEA_DIR, "modal_results.txt")

MODE_COLORS = ["#89b4fa", "#a6e3a1", "#f38ba8",
               "#f9e2af", "#fab387", "#cba6f7"]
SCALE_INIT  = 50.0
SCALE_STEP  = 2.0
BG          = "#1e1e2e"


def load_data():
    for f in (FEA_FILE, MODES_FILE):
        if not os.path.exists(f):
            print(f"[ERROR] Not found: {f}")
            sys.exit(1)
    with open(FEA_FILE, encoding="utf-8")   as f: fea   = json.load(f)
    with open(MODES_FILE, encoding="utf-8") as f: modes = json.load(f)

    freqs = {}
    if os.path.exists(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            for line in f:
                m = re.search(r"Mode\s+(\d+):\s+([\d.]+)\s+Hz", line)
                if m:
                    freqs[int(m.group(1))] = float(m.group(2))

    nodes    = {n["node_id"]: n["coord"] for n in fea["nodes"]}
    elements = fea["elements"]

    diaph = {"slave_to_master": {}, "master_coord": {}}
    for dp in fea.get("diaphragms", []):
        mid = dp["master"]
        diaph["master_coord"][mid] = nodes.get(mid)
        for s in dp["slaves"]:
            diaph["slave_to_master"][s] = mid
    return nodes, elements, modes, freqs, diaph


class ModalViewer:
    def __init__(self, nodes, elements, modes, freqs, diaph):
        self.nodes, self.elements = nodes, elements
        self.modes, self.freqs, self.diaph = modes, freqs, diaph
        self.mode_ids = sorted(int(k) for k in modes.keys())
        self.cur, self.scale = 0, SCALE_INIT

        # one line mesh, stable node order
        self.nid_order = list(nodes.keys())
        self.idx = {nid: i for i, nid in enumerate(self.nid_order)}
        self.base_pts = np.array([nodes[n] for n in self.nid_order], float)

        lines = []
        for e in elements:
            i, j = self.idx.get(e["node_i"]), self.idx.get(e["node_j"])
            if i is None or j is None:
                continue
            lines.append([2, i, j])
        self.cells = np.array(lines, np.int64).ravel()

        self.ref = pv.PolyData(self.base_pts.copy(), lines=self.cells)
        self.dfm = pv.PolyData(self.base_pts.copy(), lines=self.cells)

        self.p = pv.Plotter(title="Mode Shape Viewer")
        self.p.set_background(BG)
        self.p.add_mesh(self.ref, color="#45475a", line_width=1, opacity=0.35)
        self.dfm_actor = self.p.add_mesh(self.dfm, color=MODE_COLORS[0],
                                         line_width=3)
        self.txt = self.p.add_text("", position="upper_left",
                                   font_size=11, color="white")

        for key, fn in (("Right", self._next), ("Left", self._prev),
                        ("d", self._next), ("a", self._prev),
                        ("Up", self._up), ("Down", self._down),
                        ("w", self._up), ("s", self._down)):
            self.p.add_key_event(key, fn)

        self._update()
        self.p.show()

    def _displaced(self):
        mode_id = self.mode_ids[self.cur]
        shape = self.modes[str(mode_id)]
        s2m   = self.diaph["slave_to_master"]
        mco   = self.diaph["master_coord"]
        out   = self.base_pts.copy()

        def dofs_of(nid):
            return shape.get(str(nid)) or shape.get(nid)

        for nid in self.nid_order:
            d = dofs_of(nid)
            ux = uy = uz = 0.0
            if d:
                ux, uy, uz = d[0], d[1], d[2]
            mid = s2m.get(nid)
            if mid is not None and mco.get(mid):
                md = dofs_of(mid)
                if md:
                    mx, my, rz = md[0], md[1], md[5]
                    cxm, cym, _ = mco[mid]
                    ox, oy, _ = self.nodes[nid]
                    rux = mx - rz * (oy - cym)
                    ruy = my + rz * (ox - cxm)
                    if abs(rux) > abs(ux): ux = rux
                    if abs(ruy) > abs(uy): uy = ruy
            i = self.idx[nid]
            out[i, 0] = self.base_pts[i, 0] + ux * self.scale
            out[i, 1] = self.base_pts[i, 1] + uy * self.scale
            out[i, 2] = self.base_pts[i, 2] + uz * self.scale
        return out

    def _update(self):
        mode_id = self.mode_ids[self.cur]
        col = MODE_COLORS[self.cur % len(MODE_COLORS)]
        self.dfm.points = self._displaced()        # fast: no actor rebuild
        try:
            self.dfm_actor.prop.color = col
        except Exception:
            pass
        f = self.freqs.get(mode_id, 0.0)
        T = 1.0 / f if f > 0 else 0.0
        self.txt.SetText(0,
            f"Mode {mode_id}/{max(self.mode_ids)}   f={f:.4f} Hz   "
            f"T={T:.4f}s   scale={self.scale:.0f}x\n"
            f"left/right mode   up/down scale   q quit")
        self.p.render()

    def _next(self): self.cur = (self.cur + 1) % len(self.mode_ids); self._update()
    def _prev(self): self.cur = (self.cur - 1) % len(self.mode_ids); self._update()
    def _up(self):   self.scale *= SCALE_STEP; self._update()
    def _down(self): self.scale = max(1.0, self.scale / SCALE_STEP); self._update()


def plot():
    nodes, elements, modes, freqs, diaph = load_data()
    if not modes:
        print("[ERROR] No modes in mode_shapes.json"); sys.exit(1)
    print(f"Loaded {len(modes)} modes, {len(nodes)} nodes, {len(elements)} elements")
    for mid, f in sorted(freqs.items()):
        print(f"  Mode {mid}: {f:.4f} Hz  T={1/f if f>0 else 0:.4f}s")
    ModalViewer(nodes, elements, modes, freqs, diaph)


if __name__ == "__main__":
    plot()
