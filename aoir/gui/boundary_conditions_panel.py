"""
boundary_conditions_panel.py — Boundary Conditions Panel
Four tabs: Supports | Connections | Loads | Floor Mass

Reads  : <case>/data/boundary_conditions/connections.json
         <case>/config/loads.json
         <case>/data/ao_ir_refined/topology.json   (plan extents, for the mass preview)
Writes : connections.json, loads.json  (engineer adjustments)

FLOOR MASS TAB
--------------
One block per detected floor level. Levels are read-only — they come from the
topology via boundary_conditions.py and must not be invented here.

Per level the engineer edits the deck areal mass and a list of WALL LINES.
Wall lines are what give the model a real mass eccentricity: a line has a
position, so it shifts the floor mass centre away from the geometric centre.
The legacy scalar wall_kg has no position and always lands at the geometric
centre, contributing zero eccentricity — it is shown but flagged.

Axis convention (matches fea_basic._line_mass_distribution):
    axis="y"  → line runs along X at fixed y=value, span=[x0,x1]
    axis="x"  → line runs along Y at fixed x=value, span=[y0,y1]

Each line carries a `source`:
    ifc_wall     — derived from IfcWall geometry; refreshed on every BC re-run
    manual_edit  — authored here; never overwritten by detection
Editing an ifc_wall line promotes it to manual_edit, exactly as changing a
support type overrides an auto-detected support.
"""

import json
import math
import os
import tkinter as tk
from tkinter import ttk

# ─────────────────────────────────────────────────────────────────────────────
from aoir import paths
from aoir.gui.common import module_cmd

BC_DIR    = paths.BC_DIR
AOIR_DIR  = paths.REFINED_DIR
CONN_FILE = os.path.join(BC_DIR, "connections.json")
LOAD_FILE = paths.LOADS_FILE
TOPO_FILE = os.path.join(AOIR_DIR, "topology.json")

BG       = "#1e1e2e"
BG2      = "#313244"
BG3      = "#181825"
FG       = "#cdd6f4"
ACCENT   = "#89b4fa"
GREEN    = "#a6e3a1"
RED      = "#f38ba8"
YELLOW   = "#f9e2af"
ORANGE   = "#fab387"
MUTED    = "#6c7086"
ENTRY_BG = "#181825"

# Must stay in sync with boundary_conditions.SUPPORT_DOFS.
SUPPORT_TYPES  = ["fixed", "pinned", "roller", "vertical_only", "free"]
CONN_TYPES     = ["pinned", "moment", "truss", "free"]
SUPPORT_DOFS   = {
    "fixed":         [1,1,1,1,1,1],
    "pinned":        [1,1,1,0,0,0],
    "roller":        [0,1,1,0,0,0],
    "vertical_only": [0,0,1,0,0,0],
    "free":          [0,0,0,0,0,0],
}

AXES        = ["x", "y"]
LEVEL_TOL   = 0.45   # m — node-to-level assignment for the plan-extent preview


# ─────────────────────────────────────────────────────────────────────────────
class BCPanel(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Boundary Conditions")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(760, 600)
        self.geometry("980x720")

        self.conn = {}
        self.load = {}
        self.topo = None
        self._load_files()
        self._build_ui()

    # ── load files ────────────────────────────────────────────────────────────
    def _load_files(self):
        if os.path.exists(CONN_FILE):
            with open(CONN_FILE) as f: self.conn = json.load(f)
        else:
            self.conn = {"default_rules": {}, "node_supports": [],
                         "free_ends": [], "overrides": []}

        if os.path.exists(LOAD_FILE):
            with open(LOAD_FILE) as f: self.load = json.load(f)
        else:
            self.load = {}

        if os.path.exists(TOPO_FILE):
            try:
                with open(TOPO_FILE) as f: self.topo = json.load(f)
            except Exception:
                self.topo = None

    # ── plan extents per level (preview only) ────────────────────────────────
    def _level_bbox(self, z):
        """
        Plan bounding box of nodes at level z. Used only for the mass preview —
        fea_basic computes the authoritative value from the diaphragm slaves.
        Returns (xmin, xmax, ymin, ymax) or None.
        """
        if not self.topo:
            return None
        pts = [n["coord"] for n in self.topo.get("nodes", [])
               if abs(n["coord"][2] - z) <= LEVEL_TOL]
        if len(pts) < 3:
            return None
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return min(xs), max(xs), min(ys), max(ys)

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        tk.Label(self, text="Boundary Conditions",
                 bg=BG, fg=ACCENT, font=("Consolas", 12, "bold")).pack(pady=(12, 4))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",            background=BG,  borderwidth=0)
        style.configure("TNotebook.Tab",        background=BG2, foreground=FG,
                        padding=[12, 4], font=("Consolas", 9))
        style.map("TNotebook.Tab",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", BG)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=16, pady=4)

        self.tab_sup  = tk.Frame(nb, bg=BG)
        self.tab_conn = tk.Frame(nb, bg=BG)
        self.tab_load = tk.Frame(nb, bg=BG)
        self.tab_mass = tk.Frame(nb, bg=BG)

        nb.add(self.tab_sup,  text="  Supports  ")
        nb.add(self.tab_conn, text=" Connections ")
        nb.add(self.tab_load, text="   Loads   ")
        nb.add(self.tab_mass, text=" Floor Mass ")

        self._build_supports_tab()
        self._build_connections_tab()
        self._build_loads_tab()
        self._build_mass_tab()

        bot = tk.Frame(self, bg=BG2)
        bot.pack(fill="x", pady=0)
        tk.Button(bot, text="✔  Save & Close", bg=GREEN, fg=BG,
                  font=("Consolas", 10, "bold"), relief="flat", cursor="hand2",
                  command=self._save).pack(side="right", padx=14, pady=8)
        tk.Button(bot, text="✖  Cancel", bg=BG2, fg=MUTED,
                  font=("Consolas", 9), relief="flat", cursor="hand2",
                  command=self.destroy).pack(side="right", padx=(0, 4), pady=8)
        self.status = tk.Label(bot, text="", bg=BG2, fg=GREEN, font=("Consolas", 8))
        self.status.pack(side="left", padx=14)

    # ── scrollable container helper ──────────────────────────────────────────
    def _scroll_area(self, parent):
        outer = tk.Frame(parent, bg=BG)
        outer.pack(fill="both", expand=True, padx=12, pady=4)
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        vsb    = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=BG)
        win   = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfig(win, width=e.width))
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        return inner

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1: Supports
    # ─────────────────────────────────────────────────────────────────────────
    def _build_supports_tab(self):
        tab = self.tab_sup
        self.support_vars = {}   # node_id → StringVar (type)

        gf = tk.Frame(tab, bg=BG2)
        gf.pack(fill="x", padx=12, pady=8)
        tk.Label(gf, text="Default column base:", bg=BG2, fg=FG,
                 font=("Consolas", 9)).pack(side="left", padx=8, pady=6)
        self.col_base_var = tk.StringVar(
            value=self.conn.get("default_rules", {}).get("column_base", "fixed"))
        for t in SUPPORT_TYPES:
            tk.Radiobutton(gf, text=t, variable=self.col_base_var, value=t,
                           bg=BG2, fg=FG, selectcolor=BG,
                           activebackground=BG2, font=("Consolas", 9)
                           ).pack(side="left", padx=6)

        ttk.Separator(tab, orient="horizontal").pack(fill="x", padx=12, pady=4)

        vrow = tk.Frame(tab, bg=BG)
        vrow.pack(fill="x", padx=12, pady=(0, 4))
        tk.Button(vrow, text="👁  View Supports & Free Ends", bg=BG2, fg=ACCENT,
                  font=("Consolas", 9), relief="flat", cursor="hand2",
                  command=self._open_view).pack(side="left")

        tk.Label(tab, text="DETECTED SUPPORT NODES  (auto-detected — adjust if needed)",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=12)

        inner = self._scroll_area(tab)

        hrow = tk.Frame(inner, bg=BG2)
        hrow.pack(fill="x", pady=(0, 2))
        for txt, w in [("Node", 6), ("X(m)", 8), ("Y(m)", 8), ("Z(m)", 8),
                       ("Source", 14), ("Type", 32)]:
            tk.Label(hrow, text=txt, bg=BG2, fg=ACCENT,
                     font=("Consolas", 8, "bold"), width=w, anchor="w"
                     ).pack(side="left", padx=2, pady=3)

        node_supports = self.conn.get("node_supports", [])
        if not node_supports:
            tk.Label(inner, text="No support nodes detected. Run Boundary Conditions first.",
                     bg=BG, fg=RED, font=("Consolas", 9)).pack(pady=20)
            return

        for i, ns in enumerate(node_supports):
            nid   = ns["node_id"]
            coord = ns.get("coord", [0, 0, 0])
            src   = ns.get("source", "unknown")
            bg_r  = BG if i % 2 == 0 else BG3
            row   = tk.Frame(inner, bg=bg_r)
            row.pack(fill="x", pady=1)

            src_color = ACCENT if src == "column_base" else ORANGE
            for txt, w, col in [
                (str(nid),          6,  FG),
                (f"{coord[0]:.2f}", 8,  MUTED),
                (f"{coord[1]:.2f}", 8,  MUTED),
                (f"{coord[2]:.2f}", 8,  YELLOW),
                (src,               14, src_color),
            ]:
                tk.Label(row, text=txt, bg=bg_r, fg=col,
                         font=("Consolas", 9), width=w, anchor="w"
                         ).pack(side="left", padx=2, pady=3)

            var = tk.StringVar(value=ns.get("type", "fixed"))
            self.support_vars[nid] = var
            ttk.Combobox(row, textvariable=var, values=SUPPORT_TYPES,
                         state="readonly", width=13, font=("Consolas", 8)
                         ).pack(side="left", padx=4)

    def _open_view(self):
        import subprocess, threading
        cmd, kw = module_cmd("aoir.gui.view_bc")
        threading.Thread(target=lambda: subprocess.Popen(cmd, **kw), daemon=True).start()

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2: Connections
    # ─────────────────────────────────────────────────────────────────────────
    def _build_connections_tab(self):
        tab = self.tab_conn
        rules = self.conn.get("default_rules", {})
        
        tk.Label(tab, text="DIAPHRAGM", bg=BG, fg=MUTED,
                 font=("Consolas", 8)).pack(anchor="w", padx=12, pady=(10, 2))

        drow = tk.Frame(tab, bg=BG)
        drow.pack(fill="x", padx=12, pady=3)
        tk.Label(drow, text="Floor in-plane idealisation", bg=BG, fg=FG,
                 font=("Consolas", 9), width=26, anchor="w").pack(side="left")
        self.dia_mode = tk.StringVar(
            value=(self.conn.get("diaphragm") or {}).get("mode", "rigid"))
        for val, lbl in (("rigid", "rigid"), ("flexible", "flexible")):
            tk.Radiobutton(drow, text=lbl, variable=self.dia_mode, value=val,
                           bg=BG, fg=FG, selectcolor=BG2,
                           activebackground=BG, font=("Consolas", 9)
                           ).pack(side="left", padx=6)
        tk.Label(tab,
                 text="rigid — deck ties the floor in plan (upper bound).   "
                      "flexible — in-plane stiffness from the floor beams only.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)
                 ).pack(anchor="w", padx=12, pady=(0, 6))

        tk.Label(tab, text="GLOBAL RULES",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=12, pady=(10, 2))

        self.conn_vars = {}
        conn_params = [
            ("beam_to_column", "Beam → Column joint"),
            ("beam_to_beam",   "Beam → Beam joint"),
            ("brace_to_frame", "Brace → Frame joint"),
        ]

        for key, label in conn_params:
            row = tk.Frame(tab, bg=BG)
            row.pack(fill="x", padx=12, pady=3)
            tk.Label(row, text=label, bg=BG, fg=FG,
                     font=("Consolas", 9), width=26, anchor="w").pack(side="left")
            var = tk.StringVar(value=rules.get(key, "pinned"))
            self.conn_vars[key] = var
            for t in CONN_TYPES:
                tk.Radiobutton(row, text=t, variable=var, value=t,
                               bg=BG, fg=FG, selectcolor=BG2,
                               activebackground=BG, font=("Consolas", 9)
                               ).pack(side="left", padx=6)

        ttk.Separator(tab, orient="horizontal").pack(fill="x", padx=12, pady=10)

        tk.Label(tab, text="FREE END CANDIDATES  (beam endpoints with no column connection)",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=12)

        free_ends = self.conn.get("free_ends", [])
        self.free_end_vars = {}   # (element_id, end) → StringVar

        if not free_ends:
            tk.Label(tab, text="No free ends detected.", bg=BG, fg=MUTED,
                     font=("Consolas", 9)).pack(pady=10, padx=12)
            return

        inner = self._scroll_area(tab)

        hrow = tk.Frame(inner, bg=BG2)
        hrow.pack(fill="x", pady=(0, 2))
        for txt, w in [("Elem", 8), ("End", 5), ("Node", 6),
                       ("Z(m)", 8), ("Release", 24)]:
            tk.Label(hrow, text=txt, bg=BG2, fg=ACCENT,
                     font=("Consolas", 8, "bold"), width=w, anchor="w"
                     ).pack(side="left", padx=2, pady=3)

        for i, fe in enumerate(free_ends):
            eid   = fe["element_id"]
            end   = fe["end"]
            nid   = fe["node_id"]
            coord = fe.get("coord") or [0, 0, 0]
            bg_r  = BG if i % 2 == 0 else BG3
            row   = tk.Frame(inner, bg=bg_r)
            row.pack(fill="x", pady=1)

            for txt, w, col in [
                (str(eid),          8, FG),
                (end,               5, ACCENT),
                (str(nid),          6, FG),
                (f"{coord[2]:.2f}", 8, YELLOW),
            ]:
                tk.Label(row, text=txt, bg=bg_r, fg=col,
                         font=("Consolas", 9), width=w, anchor="w"
                         ).pack(side="left", padx=2, pady=3)

            # preserve a previously saved release instead of resetting to pinned
            var = tk.StringVar(value=fe.get("release", "pinned"))
            self.free_end_vars[(eid, end)] = var
            ttk.Combobox(row, textvariable=var,
                         values=["pinned", "moment", "free"],
                         state="readonly", width=10, font=("Consolas", 8)
                         ).pack(side="left", padx=4)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3: Loads
    # ─────────────────────────────────────────────────────────────────────────
    def _build_loads_tab(self):
        tab = self.tab_load
        self.load_vars = {}

        params = [
            ("─── WALL ───────────────────────────", None, None, None),
            ("wall_density",    "Equivalent density",  "wall",  "equivalent_density"),
            ("wall_thickness",  "Thickness",           "wall",  "thickness"),
            ("─── SLAB ───────────────────────────", None, None, None),
            ("slab_density",    "Equivalent density",  "slab",  "equivalent_density"),
            ("slab_thickness",  "Thickness",           "slab",  "thickness"),
            ("─── FLOOR LOADS ────────────────────", None, None, None),
            ("floor_sdl_kpa",   "SDL",                 None,    "floor_sdl_kpa"),
            ("live_kpa",        "Live load",           None,    "live_kpa"),
            ("live_psi2",       "ψ₂ (seismic combo)",  None,    "live_psi2"),
            ("g",               "Gravity",             None,    "g"),
        ]

        units = {
            "wall_density":   "kg/m³",
            "wall_thickness": "m",
            "slab_density":   "kg/m³",
            "slab_thickness": "m",
            "floor_sdl_kpa":  "kN/m²",
            "live_kpa":       "kN/m²",
            "live_psi2":      "—",
            "g":              "m/s²",
        }

        for i, (key, label, section, field) in enumerate(params):
            if label is None:
                tk.Label(tab, text=key, bg=BG, fg=MUTED,
                         font=("Consolas", 8)).pack(anchor="w", padx=12,
                                                    pady=(12 if i > 0 else 10, 2))
                continue

            row = tk.Frame(tab, bg=BG)
            row.pack(fill="x", padx=12, pady=2)

            tk.Label(row, text=label, bg=BG, fg=FG,
                     font=("Consolas", 9), width=24, anchor="w").pack(side="left")

            if section:
                val = (self.load.get(section) or {}).get(field, "")
            else:
                val = self.load.get(field, "")

            var = tk.StringVar(value=str(val))
            self.load_vars[key] = (var, section, field)

            tk.Entry(row, textvariable=var, bg=ENTRY_BG, fg=FG,
                     font=("Consolas", 9), width=10, relief="flat",
                     insertbackground=FG).pack(side="left", padx=4)
            tk.Label(row, text=units.get(key, ""), bg=BG, fg=MUTED,
                     font=("Consolas", 8)).pack(side="left")

            src = (self.load.get("_sources") or {}).get(key, "")
            if src:
                src_color = GREEN if src != "default" else MUTED
                tk.Label(row, text=f"  ({src})", bg=BG, fg=src_color,
                         font=("Consolas", 8)).pack(side="left")

        tk.Label(tab, text="Per-level deck and wall mass is on the Floor Mass tab.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)
                 ).pack(anchor="w", padx=12, pady=(16, 2))

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4: Floor Mass
    # ─────────────────────────────────────────────────────────────────────────
    def _build_mass_tab(self):
        tab = self.tab_mass
        self.mass_levels = []     # [{z, deck_var, wall_kg_var, lines:[...],
                                  #   points:[...], container, preview, entry}]

        hdr = tk.Frame(tab, bg=BG)
        hdr.pack(fill="x", padx=12, pady=(10, 2))
        tk.Label(hdr, text="PER-LEVEL MASS   (levels come from the topology — read-only)",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(side="left")
        tk.Button(hdr, text="↻  Recompute preview", bg=BG2, fg=ACCENT,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._refresh_all_previews).pack(side="right")

        tk.Label(tab,
                 text="Wall lines carry a position, so they move the mass centre "
                      "and create eccentricity. wall_kg does not.",
                 bg=BG, fg=MUTED, font=("Consolas", 8), justify="left"
                 ).pack(anchor="w", padx=12, pady=(0, 4))

        floor_mass = self.load.get("floor_mass") or []
        if not floor_mass:
            tk.Label(tab,
                     text="No floor levels. Run Boundary Conditions first.",
                     bg=BG, fg=RED, font=("Consolas", 9)).pack(pady=20)
            return

        inner = self._scroll_area(tab)

        for fm in floor_mass:
            self._build_level_block(inner, fm)

        self._refresh_all_previews()

    def _build_level_block(self, parent, fm):
        z = float(fm.get("z", 0.0))

        box = tk.Frame(parent, bg=BG3, highlightbackground=BG2,
                       highlightthickness=1)
        box.pack(fill="x", pady=6, padx=2)

        # ── header row: z, deck, legacy wall_kg ──────────────────────────────
        head = tk.Frame(box, bg=BG3)
        head.pack(fill="x", padx=8, pady=(6, 2))

        tk.Label(head, text=f"z = {z:.3f} m", bg=BG3, fg=ACCENT,
                 font=("Consolas", 10, "bold"), width=14, anchor="w"
                 ).pack(side="left")

        tk.Label(head, text="deck", bg=BG3, fg=FG,
                 font=("Consolas", 9)).pack(side="left", padx=(8, 2))
        deck_var = tk.StringVar(value=str(fm.get("deck_kg_m2", 0.0)))
        tk.Entry(head, textvariable=deck_var, bg=ENTRY_BG, fg=FG,
                 font=("Consolas", 9), width=8, relief="flat",
                 insertbackground=FG).pack(side="left")
        tk.Label(head, text="kg/m²", bg=BG3, fg=MUTED,
                 font=("Consolas", 8)).pack(side="left", padx=(2, 10))

        wall_kg_var = tk.StringVar(value=str(fm.get("wall_kg", 0.0) or 0.0))
        tk.Label(head, text="wall_kg", bg=BG3, fg=ORANGE,
                 font=("Consolas", 9)).pack(side="left", padx=(4, 2))
        tk.Entry(head, textvariable=wall_kg_var, bg=ENTRY_BG, fg=ORANGE,
                 font=("Consolas", 9), width=8, relief="flat",
                 insertbackground=FG).pack(side="left")
        tk.Label(head, text="kg (legacy — no eccentricity)", bg=BG3, fg=MUTED,
                 font=("Consolas", 8)).pack(side="left", padx=(2, 0))

        note = fm.get("note") or ""
        if note:
            tk.Label(box, text=note, bg=BG3, fg=MUTED, font=("Consolas", 8),
                     anchor="w", justify="left").pack(fill="x", padx=10)

        # ── wall lines ───────────────────────────────────────────────────────
        lab = tk.Frame(box, bg=BG3)
        lab.pack(fill="x", padx=8, pady=(6, 0))
        tk.Label(lab, text="WALL LINES", bg=BG3, fg=MUTED,
                 font=("Consolas", 8)).pack(side="left")

        lines_holder = tk.Frame(box, bg=BG3)
        lines_holder.pack(fill="x", padx=8, pady=2)

        hrow = tk.Frame(lines_holder, bg=BG2)
        hrow.pack(fill="x")
        for txt, w in [("axis", 6), ("offset", 9), ("span lo", 9),
                       ("span hi", 9), ("kg", 10), ("source", 12), ("", 4)]:
            tk.Label(hrow, text=txt, bg=BG2, fg=ACCENT,
                     font=("Consolas", 8, "bold"), width=w, anchor="w"
                     ).pack(side="left", padx=2, pady=2)

        entry = {
            "z":            z,
            "deck_var":     deck_var,
            "wall_kg_var":  wall_kg_var,
            "note":         note,
            "lines":        [],
            "points":       list(fm.get("point_masses") or []),
            "holder":       lines_holder,
            "raw":          fm,
        }

        for wl in (fm.get("wall_lines") or []):
            self._add_line_row(entry, wl)

        btns = tk.Frame(box, bg=BG3)
        btns.pack(fill="x", padx=8, pady=(2, 6))
        tk.Button(btns, text="+  Add wall line", bg=BG2, fg=GREEN,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=lambda e=entry: self._add_line_row(e, None)
                  ).pack(side="left")

        npm = len(entry["points"])
        if npm:
            tk.Label(btns, text=f"{npm} point mass(es) — edit in loads.json",
                     bg=BG3, fg=MUTED, font=("Consolas", 8)).pack(side="left", padx=12)

        prev = tk.Label(box, text="", bg=BG3, fg=YELLOW,
                        font=("Consolas", 8), anchor="w", justify="left")
        prev.pack(fill="x", padx=10, pady=(0, 8))
        entry["preview"] = prev

        self.mass_levels.append(entry)

    def _add_line_row(self, entry, wl):
        wl = wl or {"axis": "y", "value": 0.0, "span": [0.0, 0.0],
                    "kg": 0.0, "source": "manual_edit", "note": ""}
        holder = entry["holder"]
        row = tk.Frame(holder, bg=BG3)
        row.pack(fill="x", pady=1)

        span = wl.get("span") or [0.0, 0.0]
        rec = {
            "axis":   tk.StringVar(value=wl.get("axis", "y")),
            "value":  tk.StringVar(value=str(wl.get("value", 0.0))),
            "lo":     tk.StringVar(value=str(span[0])),
            "hi":     tk.StringVar(value=str(span[1])),
            "kg":     tk.StringVar(value=str(wl.get("kg", 0.0))),
            "source": wl.get("source", "manual_edit"),
            "note":   wl.get("note", ""),
            "row":    row,
            "alive":  True,
        }

        ttk.Combobox(row, textvariable=rec["axis"], values=AXES,
                     state="readonly", width=4, font=("Consolas", 8)
                     ).pack(side="left", padx=2)

        for key, w in [("value", 9), ("lo", 9), ("hi", 9), ("kg", 10)]:
            tk.Entry(row, textvariable=rec[key], bg=ENTRY_BG, fg=FG,
                     font=("Consolas", 8), width=w, relief="flat",
                     insertbackground=FG).pack(side="left", padx=2)

        src_color = GREEN if rec["source"] == "ifc_wall" else ORANGE
        tk.Label(row, text=rec["source"], bg=BG3, fg=src_color,
                 font=("Consolas", 8), width=12, anchor="w").pack(side="left", padx=2)

        tk.Button(row, text="✖", bg=BG3, fg=RED, font=("Consolas", 8),
                  relief="flat", cursor="hand2",
                  command=lambda r=rec: self._del_line_row(r)
                  ).pack(side="left", padx=2)

        entry["lines"].append(rec)
        return rec

    def _del_line_row(self, rec):
        rec["alive"] = False
        rec["row"].destroy()
        self._refresh_all_previews()

    # ── preview: M, CM, eccentricity, Izz ────────────────────────────────────
    def _refresh_all_previews(self):
        for entry in getattr(self, "mass_levels", []):
            self._refresh_preview(entry)

    def _refresh_preview(self, entry):
        """
        Mirror of fea_basic._build_floor_mass_distribution, restricted to the
        non-structural terms the panel owns. Beam self-weight is added later by
        fea_basic at the geometric centre, so the true eccentricity will be
        slightly smaller than shown here.
        """
        z = entry["z"]
        bbox = self._level_bbox(z)
        if bbox is None:
            entry["preview"].config(
                text="preview unavailable — topology.json not readable", fg=MUTED)
            return
        xmin, xmax, ymin, ymax = bbox
        area = (xmax - xmin) * (ymax - ymin)
        gx, gy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

        def f(var, default=0.0):
            try:    return float(var.get())
            except Exception: return default

        items = []                      # (kg, x, y)
        deck_kg = f(entry["deck_var"]) * area
        if deck_kg > 0:
            items.append((deck_kg, gx, gy))

        wall_kg = f(entry["wall_kg_var"])
        if wall_kg > 0:
            items.append((wall_kg, gx, gy))

        lines = []
        for rec in entry["lines"]:
            if not rec["alive"]:
                continue
            kg = f(rec["kg"])
            if kg <= 0:
                continue
            axis  = rec["axis"].get()
            value = f(rec["value"])
            lo, hi = f(rec["lo"]), f(rec["hi"])
            if hi == lo:
                lo, hi = ((xmin, xmax) if axis == "y" else (ymin, ymax))
            mid = 0.5 * (lo + hi)
            if axis == "y":             # runs along X at fixed y
                x_c, y_c = mid, value
            else:                       # runs along Y at fixed x
                x_c, y_c = value, mid
            items.append((kg, x_c, y_c))
            lines.append((kg, abs(hi - lo)))

        for pm in entry["points"]:
            kg = float(pm.get("kg", 0.0))
            c  = pm.get("coord") or [gx, gy]
            if kg > 0:
                items.append((kg, float(c[0]), float(c[1])))

        M = sum(m for m, _, _ in items)
        if M <= 0:
            entry["preview"].config(text="M = 0 — no mass on this level", fg=RED)
            return

        cx = sum(m * x for m, x, _ in items) / M
        cy = sum(m * y for m, _, y in items) / M

        Izz = sum(m * ((x - cx) ** 2 + (y - cy) ** 2) for m, x, y in items)
        if deck_kg > 0:
            a, b = xmax - xmin, ymax - ymin
            Izz += deck_kg * (a * a + b * b) / 12.0
        for kg, L in lines:
            Izz += kg * L * L / 12.0

        ex, ey = cx - gx, cy - gy
        ecc = math.hypot(ex, ey)
        col = GREEN if ecc > 1e-3 else MUTED
        entry["preview"].config(
            text=(f"M = {M:,.0f} kg   area = {area:.1f} m²   "
                  f"CM = ({cx:+.3f}, {cy:+.3f})   "
                  f"ecc = ({ex:+.3f}, {ey:+.3f}) m   "
                  f"Izz = {Izz:,.0f} kg·m²"),
            fg=col)

    # ─────────────────────────────────────────────────────────────────────────
    # Save
    # ─────────────────────────────────────────────────────────────────────────
    def _save(self):
        os.makedirs(BC_DIR, exist_ok=True)

        # ── connections.json ──────────────────────────────────────────────────
        rules = dict(self.conn.get("default_rules", {}))
        rules["column_base"] = self.col_base_var.get()
        for key, var in self.conn_vars.items():
            rules[key] = var.get()

        node_supports = self.conn.get("node_supports", [])
        for ns in node_supports:
            nid = ns["node_id"]
            if nid in self.support_vars:
                t = self.support_vars[nid].get()
                ns["type"] = t
                ns["dofs"] = SUPPORT_DOFS.get(t, [1, 1, 1, 1, 1, 1])

        free_ends = self.conn.get("free_ends", [])
        for fe in free_ends:
            key = (fe["element_id"], fe["end"])
            if key in self.free_end_vars:
                fe["release"] = self.free_end_vars[key].get()

        self.conn["default_rules"] = rules
        self.conn["node_supports"] = node_supports
        self.conn["free_ends"]     = free_ends
        self.conn["diaphragm"] = {"mode": self.dia_mode.get()}

        with open(CONN_FILE, "w") as f:
            json.dump(self.conn, f, indent=2)

        # ── loads.json — scalars ──────────────────────────────────────────────
        for key, (var, section, field) in self.load_vars.items():
            try:    val = float(var.get())
            except Exception: continue
            if section:
                if section not in self.load:
                    self.load[section] = {}
                self.load[section][field] = val
            else:
                self.load[field] = val

        # ── loads.json — floor mass ───────────────────────────────────────────
        for entry in getattr(self, "mass_levels", []):
            fm = entry["raw"]

            def f(var, default=0.0):
                try:    return float(var.get())
                except Exception: return default

            fm["deck_kg_m2"] = f(entry["deck_var"])

            wkg = f(entry["wall_kg_var"])
            if wkg > 0:
                fm["wall_kg"] = wkg
            else:
                fm.pop("wall_kg", None)

            out_lines = []
            for rec in entry["lines"]:
                if not rec["alive"]:
                    continue
                kg = f(rec["kg"])
                if kg <= 0:
                    continue
                axis = rec["axis"].get()
                new = {
                    "axis":  axis,
                    "value": round(f(rec["value"]), 4),
                    "span":  [round(f(rec["lo"]), 4), round(f(rec["hi"]), 4)],
                    "kg":    round(kg, 1),
                    "note":  rec.get("note", ""),
                }
                # an edited ifc_wall line becomes engineer-authored, so the next
                # BC run will not overwrite it
                changed = (
                    rec["source"] == "ifc_wall" and
                    self._line_changed(rec, fm.get("wall_lines") or [])
                )
                new["source"] = "manual_edit" if (
                    rec["source"] != "ifc_wall" or changed) else "ifc_wall"
                out_lines.append(new)

            fm["wall_lines"] = out_lines
            fm.setdefault("point_masses", entry["points"])

        with open(LOAD_FILE, "w") as f:
            json.dump(self.load, f, indent=2)

        self.status.config(text="✔ Saved")
        self.after(1000, self.destroy)

    @staticmethod
    def _line_changed(rec, original_lines):
        """True when an ifc_wall line no longer matches any stored ifc_wall line."""
        def f(var):
            try:    return float(var.get())
            except Exception: return 0.0
        cur = (rec["axis"].get(), round(f(rec["value"]), 4),
               round(f(rec["lo"]), 4), round(f(rec["hi"]), 4), round(f(rec["kg"]), 1))
        for wl in original_lines:
            if wl.get("source") != "ifc_wall":
                continue
            span = wl.get("span") or [0.0, 0.0]
            ref = (wl.get("axis", "y"), round(float(wl.get("value", 0.0)), 4),
                   round(float(span[0]), 4), round(float(span[1]), 4),
                   round(float(wl.get("kg", 0.0)), 1))
            if cur == ref:
                return False
        return True


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = BCPanel()
    app.mainloop()
