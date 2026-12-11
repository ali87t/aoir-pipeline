"""
launcher.py — AO-IR pipeline launcher (Tk) for one case.

    python -m aoir --case <name> gui

  * every stage runs as `python -m <module>` with the case environment
    (PYTHONDONTWRITEBYTECODE=1 → no stale __pycache__ trap)
  * the session log is also written to <case>/data/logs/session_<stamp>.log
  * "Run Full Pipeline" stops at the first failing stage
  * Clean Data clears only regenerable stage data (see clean_stage_data)
"""

import os
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from aoir import paths
from aoir.gui.common import module_cmd

ROOT = Path(paths.CASE_DIR)
LOG_DIR = Path(paths.LOG_DIR)
PYTHON = sys.executable

# (name, [stage modules], view_module, config_module, view_module2)
PIPELINE = [
    ("IFC Extractor",       ["aoir.extraction.ifc_extractor"], None, None, None),
    ("GTA",                 ["aoir.model.build_geometry", "aoir.model.build_topology",
                             "aoir.model.build_attributes"], None, None, None),
    ("Model Abstraction",   ["aoir.abstraction.model_abstraction"],
     "aoir.gui.view_abstraction", "aoir.gui.model_config_panel", None),
    ("Control",             ["aoir.control.control"],
     "aoir.gui.view_control", "aoir.gui.control_config_panel", None),
    ("Boundary Conditions", ["aoir.bc.boundary_conditions"],
     "aoir.gui.view_bc", "aoir.gui.boundary_conditions_panel", None),
    ("FEA Basic",           ["aoir.fea.fea_basic"],
     "aoir.gui.view_fea", None, "aoir.gui.view_orientation"),
    ("Modal Basic",         ["aoir.fea.modal_basic"], "aoir.gui.view_modal", None, None),
    ("Static Check",        ["aoir.fea.static_basic"], None, None, None),
]

# regenerable stage outputs — cleared by "Clean Data" (PSO runs, figures and
# every authored file in config/, eil/, updating/ are kept)
CLEAN_DIRS = [paths.AO_IR_DIR, paths.ABSTRACT_DIR, paths.REFINED_DIR,
              paths.BC_DIR, paths.FEA_DIR]

BG, BTN_BG, BTN_FG, ACCENT = "#1e1e2e", "#313244", "#cdd6f4", "#89b4fa"
GREEN, LOG_BG, LOG_FG, MUTED, YELLOW = "#a6e3a1", "#11111b", "#a6e3a1", "#6c7086", "#f9e2af"
ICONS = {"idle": "⬜", "running": "🔄", "done": "✅", "error": "❌", "stale": "⚠️"}
STAGE_OF_ROW = ["extract", "gta", "abstract", "control", "bc", "fea", "modal", "static"]


def clean_stage_data(log=print):
    for d in CLEAN_DIRS:
        if os.path.isdir(d):
            shutil.rmtree(d)
            log(f"  cleared {os.path.relpath(d, paths.CASE_DIR)}\n")


class PipelineLauncher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"AO-IR Pipeline — {paths.CASE_NAME}")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(420, 580)
        self._running = False
        self._log_lock = threading.Lock()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = LOG_DIR / time.strftime("session_%Y%m%d_%H%M%S.log")
        self._build_ui()
        self._log(f"[LOG] {self.log_path.relative_to(ROOT)}   python: {PYTHON}\n")
        self._load_status()

    def _load_status(self):
        """initial icons from what is on disk (✅ up to date, ⚠️ out of date, ⬜ not run)"""
        from aoir import status as st
        state = {n: (s, d) for n, s, d in st.stages(paths.CASE_DIR)}
        for i, name in enumerate(STAGE_OF_ROW):
            s, d = state[name]
            self._set_status(i, {"done": "done", "stale": "stale"}.get(s, "idle"))
            if s == "stale":
                self._log(f"[STATUS] {PIPELINE[i][0]}: out of date ({d})\n")

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        tk.Label(self, text=f"AO-IR Pipeline — case: {paths.CASE_NAME}", bg=BG, fg=ACCENT,
                 font=("Consolas", 13, "bold")).pack(pady=(14, 6))

        ifc_frame = tk.Frame(self, bg=BG)
        ifc_frame.pack(fill="x", padx=16, pady=(0, 6))
        _ifc = (f"IFC: {os.path.basename(paths.IFC_FILE)}" if os.path.exists(paths.IFC_FILE)
                else "No IFC file selected")
        self.ifc_label = tk.Label(ifc_frame, text=_ifc,
                                  bg=BG, fg=MUTED, font=("Consolas", 9), anchor="w")
        self.ifc_label.pack(side="left", fill="x", expand=True)
        tk.Button(ifc_frame, text="  Open IFC  ", bg=ACCENT, fg=BG,
                  font=("Consolas", 9, "bold"), relief="flat", cursor="hand2",
                  command=self._open_ifc).pack(side="right")

        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=16, pady=6)

        scale_frame = tk.Frame(self, bg=BG)
        scale_frame.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(scale_frame, text="Analysis Scale:", bg=BG, fg=BTN_FG,
                 font=("Consolas", 9)).pack(side="left")
        self.scale_var = tk.StringVar(value=paths.case_config().get("scale", "global"))
        for val, label in [("global", "Global"), ("detailed", "Detailed")]:
            tk.Radiobutton(scale_frame, text=label, variable=self.scale_var,
                           value=val, bg=BG, fg=BTN_FG, selectcolor=BTN_BG,
                           activebackground=BG, activeforeground=ACCENT,
                           font=("Consolas", 9)).pack(side="left", padx=(10, 0))

        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=16, pady=6)

        self.status_labels = []
        btn_frame = tk.Frame(self, bg=BG)
        btn_frame.pack(fill="x", padx=16)
        for i, (name, mods, view_script, config_script, view_script2) in enumerate(PIPELINE):
            row = tk.Frame(btn_frame, bg=BG)
            row.pack(fill="x", pady=2)
            sl = tk.Label(row, text=ICONS["idle"], bg=BG, font=("Consolas", 11), width=2)
            sl.pack(side="left")
            self.status_labels.append(sl)
            tk.Button(row, text=name, bg=BTN_BG, fg=BTN_FG, font=("Consolas", 10),
                      relief="flat", anchor="w", cursor="hand2", width=24,
                      command=lambda m=mods, idx=i: self._run_one(m, idx)
                      ).pack(side="left", padx=(4, 0), fill="x", expand=True)
            for sc, sym, col in ((view_script, "👁", ACCENT), (view_script2, "⟳", GREEN),
                                 (config_script, "⚙", YELLOW)):
                if sc:
                    tk.Button(row, text=sym, bg=BTN_BG, fg=col, font=("Consolas", 10),
                              relief="flat", cursor="hand2",
                              command=lambda vs=sc: self._run_viewer(vs)
                              ).pack(side="left", padx=(2, 0))

        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=16, pady=8)

        ctrl_frame = tk.Frame(self, bg=BG)
        ctrl_frame.pack(fill="x", padx=16, pady=(0, 8))
        self.run_all_btn = tk.Button(ctrl_frame, text="▶  Run Full Pipeline", bg=GREEN, fg=BG,
                                     font=("Consolas", 11, "bold"), relief="flat",
                                     cursor="hand2", command=self._run_all)
        self.run_all_btn.pack(side="left", fill="x", expand=True)
        tk.Button(ctrl_frame, text="↺ Reset", bg=BTN_BG, fg=MUTED, font=("Consolas", 9),
                  relief="flat", cursor="hand2", command=self._reset
                  ).pack(side="right", padx=(6, 0))
        tk.Button(ctrl_frame, text="🗑 Clean Data", bg="#f38ba8", fg=BG,
                  font=("Consolas", 9, "bold"), relief="flat", cursor="hand2",
                  command=self._clean_data).pack(side="right", padx=(6, 0))

        tk.Label(self, text="LOG", bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=16)
        self.log = scrolledtext.ScrolledText(self, height=12, bg=LOG_BG, fg=LOG_FG,
                                             font=("Consolas", 8), relief="flat",
                                             state="disabled", wrap="word")
        self.log.pack(fill="both", padx=16, pady=(0, 4), expand=True)
        tk.Button(self, text="Clear Log", bg=BG, fg=MUTED, font=("Consolas", 8),
                  relief="flat", cursor="hand2", command=self._clear_log
                  ).pack(anchor="e", padx=16, pady=(0, 10))

    # ── IFC ───────────────────────────────────────────────────────────────────
    def _open_ifc(self):
        path = filedialog.askopenfilename(title="Select IFC file",
                                          filetypes=[("IFC files", "*.ifc"), ("All files", "*.*")])
        if not path:
            return
        dest = Path(paths.IFC_FILE)
        if dest.exists() and not messagebox.askyesno(
                "Replace IFC", f"Replace the case IFC ({dest.name}) with {Path(path).name}?"):
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        self.ifc_label.config(text=f"✔  {Path(path).name}  →  {dest.name}", fg=GREEN)
        self._log(f"[IFC] Copied: {Path(path).name} → {dest}\n")

    # ── Logging (screen + file) ───────────────────────────────────────────────
    def _log(self, text):
        with self._log_lock:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(text)
            except OSError:
                pass
        self.log.config(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.config(state="disabled")

    def _clear_log(self):
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")

    # ── Status ────────────────────────────────────────────────────────────────
    def _set_status(self, idx, state):
        self.status_labels[idx].config(text=ICONS.get(state, ICONS["idle"]))

    def _reset(self):
        self._load_status()
        self._log("[RESET] statuses re-read from disk.\n")

    # ── Clean data ────────────────────────────────────────────────────────────
    def _clean_data(self):
        if not messagebox.askyesno(
                "Clean Data",
                "Clear regenerable stage data (ao_ir, abstracted, refined,\n"
                "boundary_conditions, fea)?\n\n"
                "Kept: IFC, config/, eil/ (manual edits), updating/,\n"
                "PSO runs and figures."):
            return
        self._reset()
        self._log("\n[CLEAN] Clearing pipeline data...\n")
        try:
            clean_stage_data(self._log)
            self._log("[CLEAN] Done.\n")
        except Exception as e:
            self._log(f"[CLEAN ERROR] {e}\n")

    # ── Viewers / panels ──────────────────────────────────────────────────────
    def _run_viewer(self, module):
        self._log(f"\n[VIEW] {module}\n")
        try:
            cmd, kw = module_cmd(module)
            subprocess.Popen(cmd, **kw)
        except Exception as e:
            self._log(f"[VIEW ERROR] {e}\n")

    # ── Run single ────────────────────────────────────────────────────────────
    def _run_one(self, modules, idx, callback=None):
        def task():
            ok = False
            self._set_status(idx, "running")
            name = PIPELINE[idx][0]
            self._log(f"\n[START] {name}   {time.strftime('%H:%M:%S')}\n")
            try:
                rc = 0
                for mod in modules:
                    args = [self.scale_var.get()] if mod.endswith("model_abstraction") else []
                    cmd, kw = module_cmd(mod, *args)
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True,
                                            encoding="utf-8", errors="replace", **kw)
                    for line in proc.stdout:
                        self._log(line)
                    rc = proc.wait()
                    if rc:
                        break
                ok = rc == 0
                if ok:
                    self._set_status(idx, "done")
                    self._log(f"[DONE] {name}\n")
                else:
                    self._set_status(idx, "error")
                    self._log(f"[ERROR] {name} exited with code {rc}\n")
            except Exception as e:
                self._set_status(idx, "error")
                self._log(f"[EXCEPTION] {e}\n")
            finally:
                if callback:
                    callback(ok)
        threading.Thread(target=task, daemon=True).start()

    # ── Run all (stops at first failure) ──────────────────────────────────────
    def _run_all(self):
        if self._running:
            return
        self._running = True
        self.run_all_btn.config(state="disabled", text="⏳ Running...")

        def finish(msg):
            self._log(msg)
            self._running = False
            self.run_all_btn.config(state="normal", text="▶  Run Full Pipeline")

        def run_sequential(idx=0, ok=True):
            if not ok:
                finish(f"\n[PIPELINE STOPPED] {PIPELINE[idx - 1][0]} failed ❌\n")
                return
            if idx >= len(PIPELINE):
                finish("\n[PIPELINE COMPLETE] ✅\n")
                return
            mods = PIPELINE[idx][1]
            self._run_one(mods, idx, callback=lambda ok_, i=idx: run_sequential(i + 1, ok_))

        run_sequential()


if __name__ == "__main__":
    PipelineLauncher().mainloop()
