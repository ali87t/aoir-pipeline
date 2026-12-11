"""
home.py — AO-IR Home: every case, where its pipeline stands, what to do next,
and one-click access to every tool.

    run.bat            (Windows: activates the conda env and opens this window)
    python -m aoir     (same, from a terminal)

Everything is launched through the CLI (python -m aoir --case <case> ...), so
the Home window holds no pipeline logic: it reads status from aoir.status and
starts processes.
"""

import os
import subprocess
import sys
import threading
import queue
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

from aoir import status as st

REPO = Path(__file__).resolve().parent.parent.parent
CASES = REPO / "cases"
STAGES = ["extract", "gta", "abstract", "control", "bc", "fea", "modal", "static"]
STAGE_LABEL = {"extract": "IFC extraction", "gta": "Geometry · topology · attributes",
               "abstract": "Abstraction", "control": "Control + manual edits",
               "bc": "Boundary conditions", "fea": "FEA model (fea_basic)",
               "modal": "Modal analysis", "static": "Static check"}
VIEWS = ["control", "bc", "orientation", "fea", "modal", "abstraction"]
PANELS = ["model", "control", "bc"]

BG, PANEL, BTN, FG, MUTED = "#1e1e2e", "#181825", "#313244", "#cdd6f4", "#7f849c"
ACCENT, GREEN, YELLOW, RED = "#89b4fa", "#a6e3a1", "#f9e2af", "#f38ba8"
ICON = {"done": ("●", GREEN), "stale": ("●", YELLOW), "missing": ("○", MUTED)}
FONT, MONO = ("Segoe UI", 10), ("Consolas", 9)


def _env():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _open_folder(p):
    if sys.platform.startswith("win"):
        os.startfile(p)  # noqa: S606
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", p])


class Home(tk.Tk):
    def __init__(self, select=None):
        super().__init__()
        self.title("AO-IR — Home")
        self.configure(bg=BG)
        self.geometry("1180x780")
        self.minsize(980, 640)
        self.case = {"name": os.path.basename(os.path.normpath(select))} if select else None
        self.q = queue.Queue()
        self.busy = False
        self._style()
        self._build()
        self.refresh()
        self.after(100, self._drain)

    # ── layout ──────────────────────────────────────────────────────────────
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TCombobox", fieldbackground=BTN, background=BTN, foreground=FG,
                    arrowcolor=FG)
        s.map("TCombobox", fieldbackground=[("readonly", BTN)], foreground=[("readonly", FG)])

    def _btn(self, parent, text, cmd, color=BTN, fg=FG, **kw):
        return tk.Button(parent, text=text, command=cmd, bg=color, fg=fg, relief="flat",
                         activebackground=ACCENT, activeforeground=BG, cursor="hand2",
                         font=FONT, padx=10, pady=4, **kw)

    def _build(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(top, text="AO-IR pipeline", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 15, "bold")).pack(side="left")
        tk.Label(top, text=f"   {REPO}", bg=BG, fg=MUTED, font=MONO).pack(side="left")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16)

        # cases column
        left = tk.Frame(body, bg=PANEL, width=250)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)
        tk.Label(left, text="CASES", bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")
                 ).pack(anchor="w", padx=12, pady=(10, 4))
        self.lst = tk.Listbox(left, bg=PANEL, fg=FG, selectbackground=BTN, selectforeground=ACCENT,
                              highlightthickness=0, borderwidth=0, font=("Segoe UI", 11),
                              activestyle="none")
        self.lst.pack(fill="both", expand=True, padx=8)
        self.lst.bind("<<ListboxSelect>>", lambda e: self._select())
        self._btn(left, "+  New case from IFC…", self.new_case, color=ACCENT, fg=BG
                  ).pack(fill="x", padx=8, pady=(8, 4))
        self._btn(left, "⟳  Refresh", self.refresh).pack(fill="x", padx=8, pady=4)
        self._btn(left, "✓  Regression tests", self.tests).pack(fill="x", padx=8, pady=(4, 10))

        # case panel
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        self.h_title = tk.Label(right, text="", bg=BG, fg=FG, font=("Segoe UI", 14, "bold"),
                                anchor="w")
        self.h_title.pack(fill="x")
        self.h_desc = tk.Label(right, text="", bg=BG, fg=MUTED, font=FONT, anchor="w",
                               justify="left", wraplength=820)
        self.h_desc.pack(fill="x")
        self.h_ifc = tk.Label(right, text="", bg=BG, fg=MUTED, font=MONO, anchor="w")
        self.h_ifc.pack(fill="x", pady=(2, 8))

        mid = tk.Frame(right, bg=BG)
        mid.pack(fill="x")
        stg = tk.Frame(mid, bg=PANEL)
        stg.pack(side="left", fill="both", expand=True, padx=(0, 10))
        tk.Label(stg, text="PIPELINE", bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")
                 ).grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(8, 2))
        self.stage_rows = {}
        for i, s in enumerate(STAGES, start=1):
            ic = tk.Label(stg, text="○", bg=PANEL, fg=MUTED, font=("Segoe UI", 12))
            ic.grid(row=i, column=0, padx=(10, 4), sticky="w")
            tk.Label(stg, text=STAGE_LABEL[s], bg=PANEL, fg=FG, font=FONT, anchor="w"
                     ).grid(row=i, column=1, sticky="w")
            dt = tk.Label(stg, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w",
                          wraplength=330, justify="left")
            dt.grid(row=i, column=2, sticky="w", padx=(10, 10))
            self.stage_rows[s] = (ic, dt)
        leg = tk.Frame(stg, bg=PANEL)
        leg.grid(row=len(STAGES) + 1, column=0, columnspan=3, sticky="w", padx=10, pady=(4, 8))
        for state, txt in (("done", "up to date"), ("stale", "out of date — re-run"),
                           ("missing", "not run")):
            sym, col = ICON[state]
            tk.Label(leg, text=sym, bg=PANEL, fg=col, font=("Segoe UI", 9)).pack(side="left")
            tk.Label(leg, text=txt + "    ", bg=PANEL, fg=MUTED, font=("Segoe UI", 8)
                     ).pack(side="left")
        stg.grid_columnconfigure(2, weight=1)

        info = tk.Frame(mid, bg=PANEL, width=360)
        info.pack(side="left", fill="both")
        info.pack_propagate(False)
        tk.Label(info, text="RESULTS", bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")
                 ).pack(anchor="w", padx=10, pady=(8, 2))
        self.info = tk.Label(info, text="", bg=PANEL, fg=FG, font=MONO, justify="left",
                             anchor="nw", wraplength=340)
        self.info.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        nxt = tk.Frame(right, bg=PANEL)
        nxt.pack(fill="x", pady=(10, 0))
        tk.Label(nxt, text="NEXT", bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")
                 ).pack(anchor="w", padx=10, pady=(8, 0))
        self.next = tk.Label(nxt, text="", bg=PANEL, fg=YELLOW, font=FONT, justify="left",
                             anchor="w", wraplength=880)
        self.next.pack(fill="x", padx=10, pady=(2, 8))

        act = tk.Frame(right, bg=BG)
        act.pack(fill="x", pady=(10, 4))
        r1 = tk.Frame(act, bg=BG)
        r1.pack(fill="x", pady=2)
        self._btn(r1, "▶  Run all", lambda: self.run_cli("run"), color=GREEN, fg=BG
                  ).pack(side="left")
        tk.Label(r1, text="   from", bg=BG, fg=MUTED, font=FONT).pack(side="left")
        self.from_var = tk.StringVar(value="control")
        ttk.Combobox(r1, textvariable=self.from_var, values=STAGES, width=9, state="readonly"
                     ).pack(side="left", padx=4)
        self._btn(r1, "▶  Run from here", lambda: self.run_cli("run", "--from", self.from_var.get())
                  ).pack(side="left", padx=(0, 16))
        self._btn(r1, "Pipeline window", lambda: self.spawn("gui")).pack(side="left", padx=2)
        self._btn(r1, "Open case folder", lambda: self.case and _open_folder(self.case["dir"])
                  ).pack(side="left", padx=2)

        r2 = tk.Frame(act, bg=BG)
        r2.pack(fill="x", pady=2)
        tk.Label(r2, text="View", bg=BG, fg=MUTED, font=FONT).pack(side="left")
        self.view_var = tk.StringVar(value="control")
        ttk.Combobox(r2, textvariable=self.view_var, values=VIEWS, width=11, state="readonly"
                     ).pack(side="left", padx=4)
        self._btn(r2, "Open 3D view", lambda: self.spawn("view", self.view_var.get())
                  ).pack(side="left", padx=(0, 16))
        tk.Label(r2, text="Settings", bg=BG, fg=MUTED, font=FONT).pack(side="left")
        self.panel_var = tk.StringVar(value="bc")
        ttk.Combobox(r2, textvariable=self.panel_var, values=PANELS, width=8, state="readonly"
                     ).pack(side="left", padx=4)
        self._btn(r2, "Open panel", lambda: self.spawn("panel", self.panel_var.get())
                  ).pack(side="left")

        r3 = tk.Frame(act, bg=BG)
        r3.pack(fill="x", pady=2)
        self._btn(r3, "Model updating (PSO)…", lambda: self.spawn("gui-updating")
                  ).pack(side="left", padx=(0, 2))
        self._btn(r3, "Export SAP2000 + MIDAS", lambda: self.run_cli("export")).pack(side="left", padx=2)
        self._btn(r3, "Figures", lambda: self.run_cli("figs")).pack(side="left", padx=2)
        self._btn(r3, "Open figures", lambda: self._open_sub("data", "figures")).pack(side="left", padx=2)

        self.status = tk.Label(right, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.status.pack(fill="x", pady=(6, 0))
        self.log = scrolledtext.ScrolledText(right, height=10, bg="#11111b", fg=GREEN, font=MONO,
                                             relief="flat", state="disabled", wrap="none")
        self.log.pack(fill="both", expand=True, pady=(2, 12))

    # ── data ────────────────────────────────────────────────────────────────
    def refresh(self):
        sel = self.case["name"] if self.case else None
        self.cases = [st.summary(d) for d in st.list_case_dirs(str(CASES))]
        self.lst.delete(0, "end")
        for i, c in enumerate(self.cases):
            states = [s for _, s, _ in c["stages"]]
            mark = ("✗" if not c["ifc_ok"] else "●" if all(s == "done" for s in states)
                    else "◐" if "stale" in states or "done" in states else "○")
            self.lst.insert("end", f"  {mark}  {c['name']}")
            col = (RED if not c["ifc_ok"] else GREEN if mark == "●"
                   else YELLOW if mark == "◐" else MUTED)
            self.lst.itemconfig(i, fg=col)
        names = [c["name"] for c in self.cases]
        idx = names.index(sel) if sel in names else (0 if names else None)
        if idx is not None:
            self.lst.selection_clear(0, "end")
            self.lst.selection_set(idx)
            self._show(self.cases[idx])

    def _select(self):
        i = self.lst.curselection()
        if i:
            self._show(self.cases[i[0]])

    def _show(self, c):
        self.case = c
        self.h_title.config(text=f"{c['title']}   ·   cases/{c['name']}")
        self.h_desc.config(text=c["description"] or "")
        rel = os.path.relpath(c["ifc"], c["dir"])
        self.h_ifc.config(text=f"IFC  {rel}  ({c['ifc_mb']} MB)" if c["ifc_ok"]
                          else f"IFC  {rel}  — MISSING", fg=MUTED if c["ifc_ok"] else RED)
        for name, state, detail in c["stages"]:
            ic, dt = self.stage_rows[name]
            sym, col = ICON[state]
            ic.config(text=sym, fg=col)
            dt.config(text=detail, fg=YELLOW if state == "stale" else MUTED)
        L = []
        if c.get("model"):
            m = c["model"]
            L += [f"{m['nodes']} nodes · {m['elements']} elements",
                  f"{m['supports']} supports · {m['diaphragms']} diaphragms · {m['mass_t']} t"]
        if c.get("freqs"):
            L.append("f  " + "  ".join(f"{x:.3f}" for x in c["freqs"][:4]) + " Hz")
        if c["eil"]:
            L.append(f"manual edits  {sum(c['eil'].values())} "
                     f"({len(c['eil'])} kinds, eil/manual_edits.json)")
        if c["pso_runs"]:
            L.append("")
            L.append("PSO runs (data/updating/)")
            for r in c["pso_runs"][:4]:
                L.append(f"  {r['run']:7s} J {r['J0']:.3g} → {r['J']:.3g}")
            if len(c["pso_runs"]) > 4:
                L.append(f"  … {len(c['pso_runs']) - 4} more")
        L.append("")
        L.append(f"exports {len(c['exports'])} · figures {c['figures']}")
        self.info.config(text="\n".join(L) if L else "no results yet")
        self.next.config(text="\n".join("→ " + n for n in c["next"]))
        first = next((n for n, s, _ in c["stages"] if s != "done"), None)
        if first:
            self.from_var.set(first)

    # ── actions ─────────────────────────────────────────────────────────────
    def _cmd(self, *args):
        return [sys.executable, "-m", "aoir", "--case", self.case["dir"], *args]

    def spawn(self, *args):
        """open a window (pipeline, PSO, viewer, panel) — independent process"""
        if not self.case:
            return
        subprocess.Popen(self._cmd(*args), cwd=str(REPO), env=_env())
        self.status.config(text=f"opened: {' '.join(args)}  ({self.case['name']})")

    def run_cli(self, *args, cmd=None):
        """run a command, stream its output into the log, refresh at the end"""
        if self.busy:
            messagebox.showinfo("Busy", "Another command is still running.")
            return
        if cmd is None and not self.case:
            return
        cmd = cmd or self._cmd(*args)
        self.busy = True
        self._log_clear()
        label = " ".join(args) or " ".join(cmd[3:])
        self.status.config(text=f"running: {label} …", fg=YELLOW)

        def work():
            try:
                p = subprocess.Popen(cmd, cwd=str(REPO), env=_env(), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace")
                for line in p.stdout:
                    self.q.put(line)
                rc = p.wait()
            except Exception as exc:          # noqa: BLE001
                self.q.put(f"[error] {exc}\n")
                rc = -1
            self.q.put(("done", label, rc))
        threading.Thread(target=work, daemon=True).start()

    def tests(self):
        self.run_cli(cmd=[sys.executable, str(REPO / "tests" / "regression.py")])

    def new_case(self):
        ifc = filedialog.askopenfilename(title="IFC model for the new case",
                                         filetypes=[("IFC", "*.ifc"), ("All", "*.*")])
        if not ifc:
            return
        name = simpledialog.askstring("New case", "Case name (folder under cases/):",
                                      initialvalue=Path(ifc).stem.lower().replace(" ", "_"),
                                      parent=self)
        if not name:
            return
        if (CASES / name).exists():
            messagebox.showerror("New case", f"cases/{name} already exists.")
            return
        r = subprocess.run([sys.executable, "-m", "aoir", "new", name, "--ifc", ifc],
                           cwd=str(REPO), env=_env(), capture_output=True, text=True)
        self._log_clear()
        self._log_write(r.stdout + r.stderr)
        self.case = {"name": name}
        self.refresh()
        if r.returncode == 0 and messagebox.askyesno("New case", f"cases/{name} created.\n\n"
                                                     "Run the pipeline now?"):
            self.run_cli("run")

    def _open_sub(self, *sub):
        if self.case:
            p = os.path.join(self.case["dir"], *sub)
            if os.path.isdir(p):
                _open_folder(p)
            else:
                messagebox.showinfo("Not yet", f"{os.path.join(*sub)} does not exist yet.")

    # ── log ─────────────────────────────────────────────────────────────────
    def _log_clear(self):
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")

    def _log_write(self, text):
        self.log.config(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.config(state="disabled")

    def _drain(self):
        try:
            while True:
                item = self.q.get_nowait()
                if isinstance(item, tuple):
                    _, label, rc = item
                    self.busy = False
                    self.status.config(text=f"{label}: {'done' if rc == 0 else f'FAILED (exit {rc})'}",
                                       fg=GREEN if rc == 0 else RED)
                    self.refresh()
                else:
                    self._log_write(item)
        except queue.Empty:
            pass
        self.after(100, self._drain)


def main(select=None):
    CASES.mkdir(exist_ok=True)
    Home(select).mainloop()


if __name__ == "__main__":
    main()
