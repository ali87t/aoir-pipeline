"""
updating_launcher.py — GUI for PSO model updating.

    python -m aoir --case <name> gui-updating [path/to/pso_config.json]

Edits <case>/updating/pso_config.json and launches aoir.updating.pso_runner.
Paths in the config are relative to the case folder. Holds no modelling logic of
its own: discovery comes from param_space.discover(), validation from
param_space.validate(), and the run itself is a subprocess so a solver crash
can never take the window down.

Plots are written to disk by the runner and opened with the system viewer —
no matplotlib canvas embedded here.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from aoir import paths
from aoir.gui.common import module_cmd

DEFAULT_CONFIG = paths.PSO_CONFIG


def _abs(p):
    """config path (case-relative or absolute) -> absolute"""
    return paths.resolve(p) if p else p


def _rel(p):
    """absolute path inside the case folder -> case-relative (portable config)"""
    try:
        r = os.path.relpath(p, paths.CASE_DIR)
        return p if r.startswith("..") else r.replace(os.sep, "/")
    except ValueError:          # other drive on Windows
        return p


try:
    from aoir.updating import param_space as ps
except Exception as exc:  # keep the window usable enough to show the error
    ps = None
    _PS_ERR = exc

DOF_NAMES = ["UX", "UY", "UZ", "RX", "RY", "RZ"]
PARAM_COLS = ["name", "kind", "select", "min", "max", "scale", "init",
              "enabled", "info"]
PARAM_W = [150, 80, 190, 80, 80, 55, 70, 60, 150]


# ---------------------------------------------------------------------------
def open_path(path):
    if not os.path.exists(path):
        messagebox.showinfo("Not found", path)
        return
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as exc:
        messagebox.showerror("Cannot open", str(exc))


class Table(ttk.Frame):
    """Treeview with double-click cell editing."""

    def __init__(self, master, columns, widths=None, height=12,
                 toggle_cols=(), combo_cols=None, readonly_cols=()):
        super().__init__(master)
        self.columns = list(columns)
        self.toggle_cols = set(toggle_cols)
        self.combo_cols = combo_cols or {}
        self.readonly_cols = set(readonly_cols)
        self.tree = ttk.Treeview(self, columns=self.columns, show="headings",
                                 selectmode="browse", height=height)
        for i, c in enumerate(self.columns):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=(widths[i] if widths else 110),
                             anchor="w", stretch=False)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", self._edit)
        self.tree.tag_configure("on", background="#e8f5e9")
        self._editor = None

    def _edit(self, event):
        if self._editor:
            self._editor.destroy()
            self._editor = None
        row = self.tree.identify_row(event.y)
        col = self.tree.identify_column(event.x)
        if not row or not col:
            return
        idx = int(col[1:]) - 1
        name = self.columns[idx]
        if name in self.readonly_cols:
            return

        vals = list(self.tree.item(row, "values"))
        if name in self.toggle_cols:
            vals[idx] = "no" if vals[idx] == "yes" else "yes"
            self.tree.item(row, values=vals,
                           tags=("on",) if vals[idx] == "yes" else ())
            return

        box = self.tree.bbox(row, col)
        if not box:
            return
        x, y, w, h = box
        if name in self.combo_cols:
            ed = ttk.Combobox(self.tree, values=self.combo_cols[name],
                              state="readonly")
        else:
            ed = ttk.Entry(self.tree)
        ed.place(x=x, y=y, width=w, height=h)
        ed.insert(0, vals[idx])
        ed.focus_set()

        def commit(_=None):
            v = list(self.tree.item(row, "values"))
            v[idx] = ed.get()
            self.tree.item(row, values=v,
                           tags=self.tree.item(row, "tags"))
            ed.destroy()
            self._editor = None

        ed.bind("<Return>", commit)
        ed.bind("<FocusOut>", commit)
        ed.bind("<Escape>", lambda e: (ed.destroy(),
                                       setattr(self, "_editor", None)))
        self._editor = ed

    def rows(self):
        return [self.tree.item(i, "values") for i in self.tree.get_children()]

    def add(self, values, on=False):
        self.tree.insert("", "end", values=values, tags=("on",) if on else ())

    def remove_selected(self):
        for i in self.tree.selection():
            self.tree.delete(i)

    def clear(self):
        for i in self.tree.get_children():
            self.tree.delete(i)


# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"AO-IR — PSO Model Updating — {paths.CASE_NAME}")
        self.geometry("1180x760")
        self.config_path = (os.path.abspath(sys.argv[1])
                            if len(sys.argv) > 1 else DEFAULT_CONFIG)
        self.mode_shapes = {}
        self.support_groups = []
        self.fea = None
        self.proc = None
        self.q = queue.Queue()

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=6)
        ttk.Button(bar, text="Load config", command=self.pick_config).pack(side="left")
        ttk.Button(bar, text="Save config", command=self.save_config).pack(side="left", padx=4)
        self.cfg_lbl = ttk.Label(bar, text="", foreground="#555")
        self.cfg_lbl.pack(side="left", padx=10)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._tab_files(nb)
        self._tab_groups(nb)
        self._tab_params(nb)
        self._tab_targets(nb)
        self._tab_objective(nb)
        self._tab_pso(nb)
        self._tab_run(nb)
        self._tab_results(nb)

        if ps is None:
            messagebox.showerror("param_space import failed", str(_PS_ERR))

        self.load_config(silent=True)
        self.after(120, self._drain)

    # -- Files ---------------------------------------------------------------
    def _tab_files(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Files")

        ttk.Label(f, text="Run ID").grid(row=0, column=0, sticky="w", pady=5)
        self.model_id = tk.StringVar(value="run1")
        ttk.Entry(f, textvariable=self.model_id, width=12).grid(row=0, column=1, sticky="w", padx=6)

        self.io_vars = {}
        rows = [("fea_basic", "fea_basic.json  (input, never modified)", False),
                ("out_dir", "Output folder  (auto: data/updating/<run id>)", True),
                ("sensor_config", "sensor_config.json  (needed for mode shapes)", False)]
        for r, (key, label, isdir) in enumerate(rows, start=1):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=5)
            v = tk.StringVar()
            self.io_vars[key] = v
            ttk.Entry(f, textvariable=v, width=78).grid(row=r, column=1, padx=6)
            ttk.Button(f, text="...", width=3,
                       command=(lambda v=v: self._browse_dir(v)) if isdir
                       else (lambda v=v: self._browse(v))).grid(row=r, column=2)

        self.io_vars["fea_basic"].trace_add("write", self._sync_out)
        self.model_id.trace_add("write", self._sync_out)

        ttk.Separator(f).grid(row=5, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(f, text="release_i_factor  (blank = from fea_basic.json; "
                          "1.0 = releases ignored)").grid(row=6, column=0, sticky="w")
        self.rif = tk.StringVar(value="")
        ttk.Entry(f, textvariable=self.rif, width=12).grid(row=6, column=1, sticky="w", padx=6)

    def _browse(self, var):
        p = filedialog.askopenfilename(initialdir=paths.CASE_DIR,
                                       filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if p:
            var.set(_rel(p))

    def _browse_dir(self, var):
        p = filedialog.askdirectory(initialdir=paths.CASE_DIR)
        if p:
            var.set(_rel(p))

    def _sync_out(self, *_):
        if not self.io_vars["fea_basic"].get():
            return
        # every run of this case goes to <case>/data/updating/<run id>/
        self.io_vars["out_dir"].set(f"data/updating/{self.model_id.get() or 'run1'}")

    # -- Support groups ------------------------------------------------------
    # Named sets of supports for directional spring parameters. Defined by a
    # RULE (plan polygon, or explicit positions) + a type/z filter, never by
    # node id — ids change on every Control run; the rule is re-resolved
    # against fea_basic.json at every load and at the start of every run.
    GROUP_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
                    "#008080", "#9a6324", "#800000", "#808000", "#000075",
                    "#f032e6", "#469990"]

    def _tab_groups(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="Support groups")

        top = ttk.Frame(f)
        top.pack(fill="x", pady=(0, 6))
        ttk.Button(top, text="Load model", command=self._groups_load).pack(side="left")
        ttk.Label(top, text="  type").pack(side="left")
        self.g_type = tk.StringVar(value="vertical_only")
        self.g_type_cb = ttk.Combobox(top, textvariable=self.g_type, width=14,
                                      values=["vertical_only"], state="readonly")
        self.g_type_cb.pack(side="left", padx=4)
        ttk.Label(top, text="z").pack(side="left")
        self.g_z = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.g_z, width=8).pack(side="left", padx=4)
        ttk.Label(top, text="± z_tol").pack(side="left")
        self.g_ztol = tk.StringVar(value="0.15")
        ttk.Entry(top, textvariable=self.g_ztol, width=6).pack(side="left", padx=4)
        ttk.Button(top, text="Apply filter", command=self._groups_draw).pack(side="left", padx=6)
        self.g_lbl = ttk.Label(top, text="", foreground="#555")
        self.g_lbl.pack(side="left", padx=10)

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)
        self.g_cv = tk.Canvas(body, bg="white", highlightthickness=1,
                              highlightbackground="#ccc")
        self.g_cv.pack(side="left", fill="both", expand=True)
        self.g_cv.bind("<Configure>", lambda e: self._groups_draw())
        self.g_cv.bind("<Button-1>", self._g_click)
        self.g_cv.bind("<Button-3>", self._g_close)
        self.g_cv.bind("<Motion>", self._g_motion)
        self.bind("<Escape>", lambda e: self._g_cancel_poly())

        side = ttk.Frame(body, padding=(8, 0, 0, 0))
        side.pack(side="left", fill="y")
        self.tbl_g = Table(side, ["group", "n", "rule"], [110, 40, 90],
                           height=14, readonly_cols=("group", "n", "rule"))
        self.tbl_g.pack(fill="both", expand=True)

        r1 = ttk.Frame(side); r1.pack(fill="x", pady=(6, 2))
        ttk.Label(r1, text="name").pack(side="left")
        self.g_name = tk.StringVar(value="")
        ttk.Entry(r1, textvariable=self.g_name, width=12).pack(side="left", padx=4)
        ttk.Button(r1, text="Save selection", command=self._g_save).pack(side="left")
        r2 = ttk.Frame(side); r2.pack(fill="x", pady=2)
        ttk.Button(r2, text="Edit group", command=self._g_edit).pack(side="left")
        ttk.Button(r2, text="Delete", command=self._g_delete).pack(side="left", padx=4)
        ttk.Button(r2, text="Clear sel.", command=self._g_clear_sel).pack(side="left")
        r3 = ttk.Frame(side); r3.pack(fill="x", pady=(10, 2))
        self.g_dof = {d: tk.BooleanVar(value=(d in ("UX", "UY")))
                      for d in ("UX", "UY", "UZ")}
        for d, v in self.g_dof.items():
            ttk.Checkbutton(r3, text=d, variable=v).pack(side="left")
        ttk.Button(side, text="Add as parameters  →  Parameters tab",
                   command=self._g_to_params).pack(fill="x", pady=2)
        ttk.Label(side, foreground="#777", justify="left", wraplength=260,
                  text="Plan view, model frame.\n"
                       "click on a support: toggle it\n"
                       "click elsewhere: polygon vertex\n"
                       "right-click: close polygon → select inside\n"
                       "Esc: cancel polygon\n\n"
                       "Saved as polygon or positions (±0.3 m). Overlapping "
                       "groups: not active on one DOF together. Others keep "
                       "loads.json k.").pack(anchor="w", pady=(8, 0))

        self._g_sel = set()          # selected node ids
        self._g_poly = []            # polygon being drawn (model coords)
        self._g_pure_poly = None     # polygon if selection = exactly one polygon
        self._g_cand = []            # [(nid, x, y)] passing the filter
        self._g_xf = None

    # model data --------------------------------------------------------------
    def _groups_load(self):
        fea = self._load_fea()
        if fea is None:
            return
        types = sorted({s.get("type", "?") for s in fea.get("supports", [])})
        self.g_type_cb.config(values=types)
        if self.g_type.get() not in types and types:
            self.g_type.set(types[0])
        if not self.g_z.get().strip():
            self._g_auto_z()
        self._groups_refresh()
        self._groups_draw()

    def _g_auto_z(self):
        fea = self.fea or {}
        nmap = {int(n["node_id"]): n["coord"] for n in fea.get("nodes", [])}
        zs = [round(float(nmap[int(s["node_id"])][2]), 2)
              for s in fea.get("supports", [])
              if s.get("type") == self.g_type.get() and int(s["node_id"]) in nmap]
        if zs:
            self.g_z.set(f"{max(set(zs), key=zs.count):g}")

    def _g_match(self):
        m = {"type": self.g_type.get()}
        try:
            if self.g_z.get().strip():
                m["z"] = float(self.g_z.get())
                m["z_tol"] = float(self.g_ztol.get() or 0.15)
        except ValueError:
            pass
        return m

    # drawing -----------------------------------------------------------------
    def _groups_draw(self):
        cv = self.g_cv
        cv.delete("all")
        fea = self.fea
        if not fea or ps is None:
            cv.create_text(20, 20, anchor="nw", fill="#777",
                           text="Set fea_basic.json in Files, then 'Load model'.")
            return
        match = self._g_match()
        self._g_cand = ps.group_candidates(fea, match)
        nmap = {int(n["node_id"]): n["coord"] for n in fea.get("nodes", [])}
        z0 = match.get("z")
        ztol = max(float(match.get("z_tol", 0.15)), 0.5)
        lvl = [c for c in nmap.values()
               if z0 is None or abs(float(c[2]) - z0) <= ztol]
        pts = lvl or list(nmap.values())
        if not pts:
            return
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        W = max(cv.winfo_width(), 200); H = max(cv.winfo_height(), 200)
        m = 30
        sc = min((W - 2 * m) / max(x1 - x0, 1e-6), (H - 2 * m) / max(y1 - y0, 1e-6))
        ox = m + ((W - 2 * m) - sc * (x1 - x0)) / 2
        oy = m + ((H - 2 * m) - sc * (y1 - y0)) / 2
        self._g_xf = (x0, y1, sc, ox, oy)
        P = self._g_to_px

        # members at this level (context)
        for e in fea.get("elements", []):
            a, b = nmap.get(e.get("node_i")), nmap.get(e.get("node_j"))
            if not a or not b:
                continue
            if z0 is not None and (abs(a[2] - z0) > ztol or abs(b[2] - z0) > ztol):
                continue
            (ax, ay), (bx, by) = P(a[0], a[1]), P(b[0], b[1])
            cv.create_line(ax, ay, bx, by, fill="#d8d8d8")

        # other supports (not passing the filter)
        cset = {c[0] for c in self._g_cand}
        for s in fea.get("supports", []):
            nid = int(s["node_id"])
            c = nmap.get(nid)
            if c is None or nid in cset:
                continue
            if z0 is not None and abs(c[2] - z0) > ztol:
                continue
            px, py = P(c[0], c[1])
            cv.create_rectangle(px - 2, py - 2, px + 2, py + 2,
                                fill="#bbb", outline="")

        # group polygons + membership colours
        owner = {}
        res = ps.resolve_groups(self.support_groups, fea)
        for gi, g in enumerate(self.support_groups):
            col = self.GROUP_COLORS[gi % len(self.GROUP_COLORS)]
            if g.get("polygon"):
                cv.create_polygon(*[v for q in g["polygon"] for v in P(*q)],
                                  outline=col, fill="", dash=(3, 3))
            ids = res.get(g["name"], [])
            for nid in ids:
                owner.setdefault(nid, []).append(col)
            if ids:
                cx = sum(nmap[i][0] for i in ids) / len(ids)
                cy = sum(nmap[i][1] for i in ids) / len(ids)
                px, py = P(cx, cy)
                cv.create_text(px, py, text=g["name"], fill=col,
                               font=("TkDefaultFont", 9, "bold"))

        for nid, x, y in self._g_cand:
            px, py = P(x, y)
            cols = owner.get(nid)
            fill = cols[0] if cols else "#2b7bb9"
            r = 5
            if nid in self._g_sel:
                cv.create_oval(px - 9, py - 9, px + 9, py + 9,
                               outline="#ff8c00", width=3)
            cv.create_oval(px - r, py - r, px + r, py + r, fill=fill,
                           outline="black" if cols and len(cols) > 1 else "")

        if self._g_poly:
            pp = [v for q in self._g_poly for v in P(*q)]
            if len(self._g_poly) >= 2:
                cv.create_line(*pp, fill="#ff8c00", width=2)
            for q in self._g_poly:
                px, py = P(*q)
                cv.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#ff8c00")

        self.g_lbl.config(text=f"{len(self._g_cand)} candidate supports · "
                               f"{len(self._g_sel)} selected · "
                               f"{len(self.support_groups)} groups")

    def _g_to_px(self, x, y):
        x0, y1, sc, ox, oy = self._g_xf
        return ox + (x - x0) * sc, oy + (y1 - y) * sc

    def _g_to_model(self, px, py):
        x0, y1, sc, ox, oy = self._g_xf
        return x0 + (px - ox) / sc, y1 - (py - oy) / sc

    # interaction -------------------------------------------------------------
    def _g_hit(self, px, py, rad=8):
        best, bd = None, rad
        for nid, x, y in self._g_cand:
            qx, qy = self._g_to_px(x, y)
            d = ((qx - px) ** 2 + (qy - py) ** 2) ** 0.5
            if d <= bd:
                best, bd = nid, d
        return best

    def _g_click(self, ev):
        if not self._g_xf:
            return
        nid = self._g_hit(ev.x, ev.y)
        if nid is not None and not self._g_poly:
            self._g_sel ^= {nid}
            self._g_pure_poly = None
        else:
            self._g_poly.append(list(self._g_to_model(ev.x, ev.y)))
        self._groups_draw()

    def _g_close(self, ev=None):
        if len(self._g_poly) < 3:
            return
        poly = [[round(a, 3), round(b, 3)] for a, b in self._g_poly]
        inside = {nid for nid, x, y in self._g_cand if ps._in_poly(x, y, poly)}
        self._g_pure_poly = poly if not self._g_sel else None
        self._g_sel |= inside
        self._g_poly = []
        self._groups_draw()

    def _g_cancel_poly(self):
        if self._g_poly:
            self._g_poly = []
            self._groups_draw()

    def _g_clear_sel(self):
        self._g_sel = set()
        self._g_pure_poly = None
        self._g_poly = []
        self._groups_draw()

    def _g_motion(self, ev):
        if not self._g_xf:
            return
        nid = self._g_hit(ev.x, ev.y)
        x, y = self._g_to_model(ev.x, ev.y)
        txt = f"x={x:.2f}  y={y:.2f}"
        if nid is not None:
            gs = [g["name"] for g in self.support_groups
                  if nid in ps.resolve_group(g, self.fea)]
            txt += f"   node {nid}" + (f"  [{', '.join(gs)}]" if gs else "")
        self.status_bar_text(txt)

    def status_bar_text(self, txt):
        base = (f"{len(self._g_cand)} candidates · {len(self._g_sel)} selected"
                f" · {len(self.support_groups)} groups")
        self.g_lbl.config(text=base + "   |   " + txt)

    # group CRUD ----------------------------------------------------------------
    def _g_save(self):
        name = self.g_name.get().strip()
        if not name:
            messagebox.showerror("Group", "Enter a group name.")
            return
        if not self._g_sel:
            messagebox.showerror("Group", "Selection is empty.")
            return
        g = {"name": name, "match": self._g_match()}
        if self._g_pure_poly:
            g["polygon"] = self._g_pure_poly
        else:
            pos = {nid: (x, y) for nid, x, y in self._g_cand}
            g["points"] = [[round(pos[n][0], 3), round(pos[n][1], 3)]
                           for n in sorted(self._g_sel) if n in pos]
            g["tol"] = 0.30
        g["n"] = len(ps.resolve_group(g, self.fea))
        old = [i for i, q in enumerate(self.support_groups) if q["name"] == name]
        if old:
            if not messagebox.askyesno("Group", f"Replace group '{name}'?"):
                return
            self.support_groups[old[0]] = g
        else:
            self.support_groups.append(g)
        self._g_clear_sel()
        self._groups_refresh()

    def _g_selected_name(self):
        sel = self.tbl_g.tree.selection()
        if not sel:
            return None
        return self.tbl_g.tree.item(sel[0], "values")[0]

    def _g_edit(self):
        name = self._g_selected_name()
        g = next((q for q in self.support_groups if q["name"] == name), None)
        if g is None or self.fea is None:
            return
        self._g_sel = set(ps.resolve_group(g, self.fea))
        self._g_pure_poly = g.get("polygon")
        self.g_name.set(name)
        self._groups_draw()

    def _g_delete(self):
        name = self._g_selected_name()
        if not name:
            return
        used = [r[0] for r in self.tbl_p.rows()
                if f'"group": "{name}"' in str(r[2])]
        msg = f"Delete group '{name}'?"
        if used:
            msg += f"\n\nAlso used by parameters: {', '.join(used)} (they will be removed)."
        if not messagebox.askyesno("Group", msg):
            return
        self.support_groups = [q for q in self.support_groups if q["name"] != name]
        for i in list(self.tbl_p.tree.get_children()):
            if f'"group": "{name}"' in str(self.tbl_p.tree.item(i, "values")[2]):
                self.tbl_p.tree.delete(i)
        self._groups_refresh()
        self._groups_draw()

    def _groups_refresh(self):
        if not hasattr(self, "tbl_g"):
            return
        self.tbl_g.clear()
        res = (ps.resolve_groups(self.support_groups, self.fea)
               if (self.fea and ps) else {})
        for g in self.support_groups:
            n = len(res[g["name"]]) if g["name"] in res else g.get("n", "?")
            warn = (" !" if (g["name"] in res and g.get("n") is not None
                             and int(g["n"]) != n) else "")
            self.tbl_g.add((g["name"], f"{n}{warn}",
                            "polygon" if g.get("polygon") else
                            f"{len(g.get('points', []))} pts"))

    def _g_to_params(self):
        if self.fea is None and self._load_fea() is None:
            return
        name = self._g_selected_name()
        groups = ([q for q in self.support_groups if q["name"] == name]
                  if name else self.support_groups)
        dofs = [d for d, v in self.g_dof.items() if v.get()]
        if not groups or not dofs:
            messagebox.showinfo("Groups", "No group / DOF selected.")
            return
        have = {r[0] for r in self.tbl_p.rows()}
        n = 0
        hdr = f"── {ps.GROUP_LABEL} ──"
        if hdr not in have:
            self.tbl_p.add((hdr, "", "", "", "", "", "", "", ""))
        for p in ps.group_params(self.fea, groups, dofs):
            if p["name"] in have:
                continue
            self.tbl_p.add((p["name"], p["kind"], json.dumps(p["select"]),
                            f"{p['min']:g}", f"{p['max']:g}", p["scale"],
                            "", "no", p.get("_info", "")), on=False)
            n += 1
        self.p_lbl.config(text=f"+{n} group parameters")

    def _bound(self, params):
        """Params with group selectors bound to the current model (for checks)."""
        if not self.support_groups or ps is None:
            return params
        if self.fea is None:
            p = _abs(self.io_vars["fea_basic"].get())
            if p and os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        self.fea = json.load(f)
                except Exception:
                    return params
            else:
                return params
        return ps.bind_groups(params, self.support_groups, self.fea)


    # -- Parameters ----------------------------------------------------------
    def _tab_params(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="Parameters")

        b = ttk.Frame(f)
        b.pack(fill="x", pady=(0, 6))
        ttk.Button(b, text="Discover from fea_basic",
                   command=self.discover).pack(side="left")
        ttk.Button(b, text="Add", command=self._add_param).pack(side="left", padx=4)
        ttk.Button(b, text="Remove", command=lambda: self.tbl_p.remove_selected()).pack(side="left")
        ttk.Button(b, text="Enable all", command=lambda: self._set_all("yes")).pack(side="left", padx=(12, 2))
        ttk.Button(b, text="Disable all", command=lambda: self._set_all("no")).pack(side="left")
        ttk.Button(b, text="Check", command=self.check_params).pack(side="left", padx=12)
        self.p_lbl = ttk.Label(b, text="", foreground="#777")
        self.p_lbl.pack(side="left", padx=8)

        self.tbl_p = Table(f, PARAM_COLS, PARAM_W, height=16,
                           toggle_cols=("enabled",),
                           combo_cols={"scale": ["lin", "log"],
                                       "kind": list(ps.KINDS) if ps else []},
                           readonly_cols=("info",))
        self.tbl_p.pack(fill="both", expand=True)

        ttk.Label(f, foreground="#777", justify="left",
                  text="double-click a cell to edit · 'enabled' toggles · "
                       "select is JSON, e.g. {\"material\": \"S235\"} or "
                       "{\"node_id\": \"*\"} · bounds are real values "
                       "(log scale is applied internally)"
                  ).pack(anchor="w", pady=(6, 0))

    def _set_all(self, v):
        for i in self.tbl_p.tree.get_children():
            vals = list(self.tbl_p.tree.item(i, "values"))
            if not str(vals[1]).strip() or str(vals[0]).startswith("──"):
                continue  # header row
            vals[PARAM_COLS.index("enabled")] = v
            self.tbl_p.tree.item(i, values=vals, tags=("on",) if v == "yes" else ())

    def _add_param(self):
        self.tbl_p.add(("new_param", "E_scale", '{"material": "*"}',
                        "0.7", "1.3", "lin", "", "no", ""))

    def _load_fea(self):
        p = _abs(self.io_vars["fea_basic"].get())
        if not p or not os.path.isfile(p):
            messagebox.showerror("fea_basic.json", "Set a valid path in the Files tab.")
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                self.fea = json.load(f)
            return self.fea
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return None

    def discover(self):
        fea = self._load_fea()
        if fea is None or ps is None:
            return
        keep = {r[0]: r for r in self.tbl_p.rows() if r[7] == "yes"}
        cand = ps.discover(fea, self.support_groups)
        # order by physical group so related parameters sit together
        grp = getattr(ps, "KIND_GROUP", {})
        _lab = lambda p: p.get("_group") or grp.get(p["kind"], "zzz")
        cand.sort(key=lambda p: (_lab(p), p["name"]))
        self.tbl_p.clear()
        last_group = None
        for p in cand:
            g = p.get("_group") or grp.get(p["kind"], "Other")
            if g != last_group:
                # non-selectable header row
                self.tbl_p.add((f"── {g} ──", "", "", "", "", "", "", "", ""),
                               on=False)
                last_group = g
            prev = keep.pop(p["name"], None)
            if prev:
                self.tbl_p.add(prev, on=True)
            else:
                self.tbl_p.add((p["name"], p["kind"], json.dumps(p["select"]),
                                f"{p['min']:g}", f"{p['max']:g}", p["scale"],
                                "", "no", p.get("_info", "")), on=False)
        for r in keep.values():          # hand-written params survive rediscovery
            self.tbl_p.add(r, on=True)
        self.p_lbl.config(text=f"{len(cand)} candidates")

    def _collect_params(self):
        out = []
        for r in self.tbl_p.rows():
            name = r[0].strip()
            kind = r[1].strip()
            if not kind or name.startswith("──"):
                continue  # group-header row, not a parameter
            out.append({
                "name": name,
                "kind": kind,
                "select": json.loads(r[2]),
                "min": float(r[3]), "max": float(r[4]),
                "scale": r[5].strip(),
                "init": float(r[6]) if str(r[6]).strip() else None,
                "enabled": r[7] == "yes",
            })
        return out

    def check_params(self):
        if ps is None:
            return
        try:
            params = self._collect_params()
        except Exception as exc:
            messagebox.showerror("Bad cell", str(exc))
            return
        errs = ps.validate(self._bound(params), self.fea)
        n = sum(1 for p in params if p["enabled"])
        if errs:
            messagebox.showwarning("Validation", "\n".join(errs))
        else:
            messagebox.showinfo("Validation", f"OK — {n} parameters enabled.")

    # -- Targets -------------------------------------------------------------
    def _tab_targets(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="Targets")
        ttk.Label(f, text="Measured modes").pack(anchor="w")
        self.tbl_m = Table(f, ["mode", "f_meas [Hz]", "q"], [70, 130, 90], height=8)
        self.tbl_m.pack(fill="both", expand=True)
        b = ttk.Frame(f)
        b.pack(fill="x", pady=6)
        ttk.Button(b, text="Add", command=self._add_mode).pack(side="left")
        ttk.Button(b, text="Remove", command=lambda: self.tbl_m.remove_selected()).pack(side="left", padx=4)
        ttk.Button(b, text="Show normalized q", command=self._show_q).pack(side="left", padx=12)
        self.q_lbl = ttk.Label(b, text="", foreground="#777")
        self.q_lbl.pack(side="left", padx=6)
        ttk.Label(f, foreground="#777",
                  text="q is a per-mode confidence weight; it is normalised to "
                       "sum to 1 on save. Set q = 0 for a measured mode the "
                       "model cannot reproduce."
                  ).pack(anchor="w")

        ttk.Separator(f).pack(fill="x", pady=8)
        ms = ttk.Frame(f)
        ms.pack(fill="x")
        ttk.Label(ms, text="Mode shapes:").pack(side="left")
        ttk.Button(ms, text="Import CSV", command=self._import_shapes).pack(side="left", padx=6)
        ttk.Button(ms, text="Clear", command=self._clear_shapes).pack(side="left")
        self.shape_lbl = ttk.Label(ms, text="none loaded", foreground="#777")
        self.shape_lbl.pack(side="left", padx=8)
        ttk.Label(f, foreground="#777",
                  text="CSV columns: mode,node,UX,UY,UZ[,RX,RY,RZ] — header optional. "
                       "Only DOFs listed in sensor_config are compared; MAC is "
                       "scale- and sign-invariant, so no normalisation is needed."
                  ).pack(anchor="w", pady=(6, 0))

    def _add_mode(self):
        self.tbl_m.add((str(len(self.tbl_m.rows()) + 1), "0.0", "1.0"))

    def _show_q(self):
        try:
            qs = [float(r[2]) for r in self.tbl_m.rows()]
        except ValueError:
            self.q_lbl.config(text="non-numeric q")
            return
        s = sum(qs)
        self.q_lbl.config(text="normalised: " +
                          (", ".join(f"{x/s:.3f}" for x in qs) if s > 0 else "q sums to 0"))

    def _clear_shapes(self):
        self.mode_shapes = {}
        self.shape_lbl.config(text="none loaded")

    def _import_shapes(self):
        p = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not p:
            return
        try:
            with open(p) as fh:
                lines = [l.strip() for l in fh if l.strip()]
            start = 0 if lines[0].split(",")[0].strip().lstrip("-").isdigit() else 1
            shapes = {}
            for line in lines[start:]:
                parts = [x.strip() for x in line.split(",")]
                mode, node = parts[0], parts[1]
                vec = [float(x) for x in parts[2:]]
                vec += [0.0] * (6 - len(vec))
                shapes.setdefault(mode, {})[node] = vec[:6]
            self.mode_shapes = shapes
            n = sum(len(v) for v in shapes.values())
            self.shape_lbl.config(text=f"{len(shapes)} modes, {n} node entries")
        except Exception as exc:
            messagebox.showerror("Import failed", str(exc))

    # -- Objective -----------------------------------------------------------
    def _tab_objective(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Objective")
        self.obj = {}
        rows = [("lambda_f", "λ_f   frequency block weight", "1.0"),
                ("lambda_m", "λ_m   mode shape block weight", "1.0"),
                ("eps_f", "ε_f    frequency tolerance (0.02 = 2%)", "0.02"),
                ("eps_mac", "ε_MAC  MAC deficiency tolerance", "0.05")]
        for r, (k, lab, dv) in enumerate(rows):
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w", pady=4)
            v = tk.StringVar(value=dv)
            self.obj[k] = v
            ttk.Entry(f, textvariable=v, width=12).grid(row=r, column=1, sticky="w", padx=8)

        ttk.Label(f, text="OMA shapes json  (blank = node CSV + sensor_config)"
                  ).grid(row=4, column=0, sticky="w", pady=4)
        self.oma_path = tk.StringVar(value="")
        ttk.Entry(f, textvariable=self.oma_path, width=40).grid(row=4, column=1, sticky="w", padx=8)
        ttk.Button(f, text="...", width=3,
                   command=lambda: self._browse(self.oma_path)).grid(row=4, column=2, sticky="w")
        ttk.Label(f, text="MAC_min pairing threshold  ·  pair window (±, rel.)"
                  ).grid(row=5, column=0, sticky="w", pady=4)
        _w = ttk.Frame(f); _w.grid(row=5, column=1, sticky="w", padx=8)
        self.mac_min = tk.StringVar(value="0.5")
        self.pair_win = tk.StringVar(value="0.25")
        ttk.Entry(_w, textvariable=self.mac_min, width=6).pack(side="left")
        ttk.Entry(_w, textvariable=self.pair_win, width=6).pack(side="left", padx=6)

        self.use_shapes = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Use mode shapes", variable=self.use_shapes,
                        command=self._note).grid(row=6, column=0, sticky="w", pady=(14, 2))
        ttk.Label(f, text="Mode pairing").grid(row=7, column=0, sticky="w", pady=4)
        self.pairing = tk.StringVar(value="mac")
        ttk.Combobox(f, textvariable=self.pairing,
             values=["mac", "mac_baseline", "freq", "index"],
                     state="readonly", width=10).grid(row=7, column=1, sticky="w", padx=8)
        ttk.Label(f, foreground="#777",
                  text="mac = pair by shape correlation (recommended: modes "
                       "reorder during a run, and index pairing hides that)"
                  ).grid(row=8, column=0, columnspan=2, sticky="w")

        self.note = ttk.Label(f, foreground="#444", font=("TkDefaultFont", 9))
        self.note.grid(row=10, column=0, columnspan=3, sticky="w", pady=14)
        self._note()

    def _note(self):
        t = "J = λ_f Σ qᵢ ((f_i^mod − f_i^meas) / (ε_f · f_i^meas))²"
        if self.use_shapes.get():
            t += "  +  λ_m Σ qᵢ (1 − MACᵢ) / ε_MAC"
        self.note.config(text=t)

    # -- PSO -----------------------------------------------------------------
    def _tab_pso(self, nb):
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="PSO")
        self.pso = {}
        rows = [("n_particles", "Particles", "20"),
                ("n_iterations", "Iterations", "50"),
                ("w", "Inertia w", "0.72"),
                ("c1", "Cognitive c1", "1.49"),
                ("c2", "Social c2", "1.49"),
                ("seed", "Random seed", "42"),
                ("tol", "Stop when J <", "1e-8"),
                ("stall_iters", "Stop after N stalled iters (0 = off)", "0"),
                ("n_modes", "Modes to compute", "6")]
        for r, (k, lab, dv) in enumerate(rows):
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w", pady=4)
            v = tk.StringVar(value=dv)
            self.pso[k] = v
            ttk.Entry(f, textvariable=v, width=12).grid(row=r, column=1, sticky="w", padx=8)
        ttk.Label(f, foreground="#777",
                  text="Modes to compute must be ≥ the number of measured "
                       "modes. Above ~6 the ARPACK solver falls back to a "
                       "much slower dense one."
                  ).grid(row=20, column=0, columnspan=2, sticky="w", pady=10)

    # -- Run -----------------------------------------------------------------
    def _tab_run(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="Run")
        b = ttk.Frame(f)
        b.pack(fill="x")
        self.btn_run = ttk.Button(b, text="Run updating", command=self.run)
        self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(b, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        self.status = ttk.Label(b, text="idle", foreground="#555")
        self.status.pack(side="left", padx=12)
        self.log = tk.Text(f, height=30, bg="#111", fg="#ddd", wrap="none",
                           insertbackground="#ddd", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, pady=6)

    # -- Results -------------------------------------------------------------
    def _tab_results(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="Results")
        b = ttk.Frame(f)
        b.pack(fill="x", pady=(0, 6))
        ttk.Button(b, text="Refresh", command=self.load_results).pack(side="left")
        ttk.Button(b, text="Open folder",
                   command=lambda: open_path(_abs(self.io_vars["out_dir"].get()))).pack(side="left", padx=4)
        ttk.Button(b, text="Open plots", command=self.open_plots).pack(side="left", padx=4)
        self.res_lbl = ttk.Label(b, text="", foreground="#777")
        self.res_lbl.pack(side="left", padx=10)

        ttk.Label(f, text="Frequencies").pack(anchor="w")
        self.tbl_rf = Table(f, ["mode", "measured", "baseline", "updated",
                                "err %", "MAC", "FE"],
                            [60, 100, 100, 100, 80, 80, 50], height=6)
        self.tbl_rf.pack(fill="x")

        ttk.Label(f, text="Parameters").pack(anchor="w", pady=(10, 0))
        self.tbl_rp = Table(f, ["name", "kind", "select", "value", "fixed"],
                            [170, 90, 210, 140, 60], height=8)
        self.tbl_rp.pack(fill="both", expand=True)

    def open_plots(self):
        """Open every PNG in out_dir/plots — new plot types appear here with no
        GUI change."""
        d = os.path.join(_abs(self.io_vars["out_dir"].get()), "plots")
        if not os.path.isdir(d):
            self.res_lbl.config(text="no plots folder yet")
            return
        pngs = sorted(fn for fn in os.listdir(d) if fn.lower().endswith(".png"))
        if not pngs:
            self.res_lbl.config(text="no plots yet")
            return
        for fn in pngs:
            open_path(os.path.join(d, fn))
        self.res_lbl.config(text=f"opened {len(pngs)} plot(s)")

    def load_results(self):
        p = os.path.join(_abs(self.io_vars["out_dir"].get()), "pso_log.json")
        if not os.path.isfile(p):
            self.res_lbl.config(text="no pso_log.json yet")
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                log = json.load(f)
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return

        self.tbl_rf.clear()
        modes = log["objective"]["modes"]
        for j, m in enumerate(modes):
            fb = log["baseline"]["paired"][j]
            fu = log["updated"]["paired"][j]
            err = (f"{(fu - m['f_meas']) / m['f_meas'] * 100:+.3f}"
                   if fu else "—")
            mc = log["updated"]["mac"][j]
            pr = (log["updated"].get("pairs") or [None] * len(modes))[j]
            self.tbl_rf.add((m["id"], f"{m['f_meas']:.4f}",
                             f"{fb:.4f}" if fb else "—",
                             f"{fu:.4f}" if fu else "—",
                             err,
                             "—" if mc != mc else f"{mc:.4f}",
                             "—" if pr is None else str(pr + 1)))

        self.tbl_rp.clear()
        for r in log["theta"]:
            self.tbl_rp.add((r["name"], r["kind"], json.dumps(r["select"]),
                             f"{r['value']:.6g}", "yes" if r["fixed"] else "no"))

        self.res_lbl.config(
            text=f"{log['timestamp']}  ·  J {log['baseline']['J']:.3e} → "
                 f"{log['updated']['J']:.3e}  ·  {log['n_evaluations']} evals "
                 f"in {log['elapsed_s']}s")

    # -- config --------------------------------------------------------------
    def pick_config(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if p:
            self.config_path = p
            self.load_config()

    def load_config(self, silent=False):
        if not os.path.exists(self.config_path):
            self.cfg_lbl.config(text=f"{self.config_path}  (new)")
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                c = json.load(f)
        except Exception as exc:
            if not silent:
                messagebox.showerror("Load failed", str(exc))
            return

        self.model_id.set(c.get("model_id", "00"))
        for k, v in self.io_vars.items():
            v.set(c.get("io", {}).get(k, ""))
        _r = c.get("model", {}).get("release_i_factor", None)
        self.rif.set("" if _r is None else str(_r))

        self.tbl_p.clear()
        for p in c.get("parameters", []):
            en = bool(p.get("enabled"))
            self.tbl_p.add((p["name"], p["kind"], json.dumps(p["select"]),
                            f"{p['min']:g}", f"{p['max']:g}", p["scale"],
                            "" if p.get("init") is None else f"{p['init']:g}",
                            "yes" if en else "no", p.get("_info", "")), on=en)

        o = c.get("objective", {})
        for k, v in self.obj.items():
            if k in o:
                v.set(str(o[k]))
        self.use_shapes.set(o.get("use_mode_shapes", False))
        self.oma_path.set(o.get("oma_shapes", "") or "")
        self.mac_min.set(str(o.get("mac_min", 0.5)))
        self.pair_win.set("" if o.get("pair_window") is None else str(o["pair_window"]))
        self.pairing.set(o.get("pairing", "mac"))
        self.tbl_m.clear()
        for m in o.get("modes", []):
            self.tbl_m.add((m["id"], m["f_meas"], m.get("q", 1.0)))

        for k, v in self.pso.items():
            if k in c.get("pso", {}):
                v.set(str(c["pso"][k]))

        self.support_groups = c.get("support_groups", []) or []
        self._groups_refresh()
        self.mode_shapes = c.get("mode_shapes", {})
        if self.mode_shapes:
            n = sum(len(v) for v in self.mode_shapes.values())
            self.shape_lbl.config(text=f"{len(self.mode_shapes)} modes, {n} node entries")

        self._note()
        self.cfg_lbl.config(text=self.config_path)
        self.load_results()

    def _disk_cfg(self) -> dict:
        """The config currently on disk, or {} if none. Used so collect() can
        preserve keys the GUI has no widget for (e.g. pair_map, suspect_dev)
        instead of silently dropping them on every save/run."""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def collect(self):
        params = self._collect_params()

        modes, qs = [], []
        for r in self.tbl_m.rows():
            modes.append({"id": int(r[0]), "f_meas": float(r[1]), "q": float(r[2])})
            qs.append(float(r[2]))
        s = sum(qs)
        if s > 0:
            for m, q in zip(modes, qs):
                m["q"] = q / s

        # Start from whatever is on disk and overwrite only the fields the GUI
        # owns. Any extra keys (pair_map, unpaired_penalty, suspect_dev, or
        # anything added later) survive untouched — the GUI stops being able to
        # silently delete configuration it doesn't understand.
        cfg = self._disk_cfg()

        cfg["model_id"] = self.model_id.get()
        cfg["io"] = {k: v.get() for k, v in self.io_vars.items()}
        cfg.setdefault("model", {})
        cfg["model"]["release_i_factor"] = (float(self.rif.get().strip())
                                            if self.rif.get().strip() else None)
        cfg["parameters"] = params

        obj = cfg.setdefault("objective", {})
        obj["lambda_f"] = float(self.obj["lambda_f"].get())
        obj["lambda_m"] = float(self.obj["lambda_m"].get())
        obj["eps_f"] = float(self.obj["eps_f"].get())
        obj["eps_mac"] = float(self.obj["eps_mac"].get())
        obj["use_mode_shapes"] = self.use_shapes.get()
        obj["pairing"] = self.pairing.get()
        if self.oma_path.get().strip():
            obj["oma_shapes"] = self.oma_path.get().strip()
            obj["mac_min"] = float(self.mac_min.get() or 0.0)
            obj["pair_window"] = (float(self.pair_win.get())
                                  if self.pair_win.get().strip() else None)
        else:
            for k in ("oma_shapes", "mac_min", "pair_window"):
                obj.pop(k, None)
        obj["modes"] = modes
        # pair_map, unpaired_penalty, suspect_dev, etc. left as-is if present.

        pso = cfg.setdefault("pso", {})
        pso["n_particles"] = int(float(self.pso["n_particles"].get()))
        pso["n_iterations"] = int(float(self.pso["n_iterations"].get()))
        pso["w"] = float(self.pso["w"].get())
        pso["c1"] = float(self.pso["c1"].get())
        pso["c2"] = float(self.pso["c2"].get())
        pso["seed"] = int(float(self.pso["seed"].get()))
        pso["tol"] = float(self.pso["tol"].get())
        pso["stall_iters"] = int(float(self.pso["stall_iters"].get()))
        pso["n_modes"] = int(float(self.pso["n_modes"].get()))

        cfg["mode_shapes"] = self.mode_shapes
        cfg["support_groups"] = self.support_groups
        return cfg

    def validate(self, cfg):
        errs = []
        if not cfg["io"]["fea_basic"]:
            errs.append("fea_basic.json not set")
        elif not os.path.isfile(_abs(cfg["io"]["fea_basic"])):
            errs.append("fea_basic.json does not exist")
        if not cfg["io"]["out_dir"]:
            errs.append("output folder not set")
        if ps is not None:
            errs += ps.validate(self._bound(cfg["parameters"]), self.fea)
        if not any(p["enabled"] for p in cfg["parameters"]):
            errs.append("no parameters enabled")
        if not cfg["objective"]["modes"]:
            errs.append("no measured modes")
        if len(cfg["objective"]["modes"]) > cfg["pso"]["n_modes"]:
            errs.append("more measured modes than computed modes")
        if cfg["objective"].get("oma_shapes") and not cfg["objective"]["use_mode_shapes"]:
            errs.append("OMA shapes set but 'Use mode shapes' is off — tick it "
                        "(otherwise pairing falls back to frequency)")
        if cfg["objective"]["use_mode_shapes"] and cfg["objective"].get("oma_shapes"):
            if cfg["objective"].get("pairing") != "mac":
                errs.append("OMA shapes: set Mode pairing to 'mac'")
        elif cfg["objective"]["use_mode_shapes"]:
            if not cfg["mode_shapes"]:
                errs.append("mode shapes enabled but none imported")
            if not cfg["io"]["sensor_config"]:
                errs.append("mode shapes enabled but sensor_config not set")
        return errs

    def save_config(self):
        try:
            cfg = self.collect()
        except Exception as exc:
            messagebox.showerror("Bad value", str(exc))
            return None
        errs = self.validate(cfg)
        if errs and not messagebox.askyesno(
                "Validation", "\n".join(errs) + "\n\nSave anyway?"):
            return None
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        self.cfg_lbl.config(text=self.config_path + "   [saved]")
        return cfg

    # -- run -----------------------------------------------------------------
    def run(self):
        if self.proc:
            return
        try:
            cfg = self.collect()
        except Exception as exc:
            messagebox.showerror("Bad value", str(exc))
            return
        errs = self.validate(cfg)
        if errs:
            messagebox.showerror("Fix before running", "\n".join(errs))
            return
        os.makedirs(_abs(cfg["io"]["out_dir"]), exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        self.log.delete("1.0", "end")
        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.status.config(text="running", foreground="#0a0")

        cmd, kw = module_cmd("aoir.updating.pso_runner", "--config", self.config_path)
        kw["env"]["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, **kw)
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.proc.wait()
        self.q.put(f"\n[exit code {self.proc.returncode}]\n")
        self.q.put(None)

    def _drain(self):
        while True:
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                rc = self.proc.returncode if self.proc else -1
                self.proc = None
                self.btn_run.config(state="normal")
                self.btn_stop.config(state="disabled")
                self.status.config(text="done" if rc == 0 else f"failed ({rc})",
                                   foreground="#555" if rc == 0 else "#a00")
                if rc == 0:
                    self.load_results()
            else:
                self.log.insert("end", item)
                self.log.see("end")
        self.after(120, self._drain)

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.status.config(text="stopped", foreground="#a00")


if __name__ == "__main__":
    App().mainloop()
