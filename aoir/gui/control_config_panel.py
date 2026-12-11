"""
control_config_panel.py — Control Configuration Panel

Reads/writes: <case>/config/control_config.json   (the file control.py reads)
Also edits  : <case>/eil/manual_edits.json -> "coord_tol" only
              (the ONE matching tolerance for every manual edit; viewers no
              longer overwrite it)

Notes
  * every control step is listed, incl. column split, joint repair, manual edits
  * unknown keys already in the file are preserved on save
"""

import json
import os
import tkinter as tk
from tkinter import ttk

from aoir import paths

CONFIG_FILE = paths.CONTROL_CONFIG
EDITS_FILE  = paths.EDITS_FILE

BG, BG2, FG, ACCENT = "#1e1e2e", "#313244", "#cdd6f4", "#89b4fa"
GREEN, MUTED, ENTRY_BG, YELLOW = "#a6e3a1", "#6c7086", "#181825", "#f9e2af"

# must mirror control.DEFAULT_CONFIG
DEFAULTS = {
    "tol": 0.05, "tol_eps": 0.0001, "snap_max": 2.0, "snap_col_tol": 0.3, "z_tol": 0.5,
    "steps": {
        "duplicates": True, "verticality": True, "node_merge": True,
        "column_split": True, "beam_connectivity": True, "brace_connectivity": True,
        "wall_slab_strip": True, "column_enforce": True,
        "joint_repair": True, "manual_edits": True,
    },
    "joint_repair": {
        "safe_joint_merge_enabled": True, "safe_joint_merge_tol": 0.35,
        "brace_cross_max_gap": 0.75, "brace_cross_max_move": 0.60,
    },
}

STEP_LABELS = [
    ("duplicates",         "1  Duplicate removal"),
    ("verticality",        "2  Column verticality"),
    ("node_merge",         "3  Node merge"),
    ("column_split",       "3b Column split at floor levels"),
    ("beam_connectivity",  "4  Beam connectivity snap"),
    ("brace_connectivity", "5  Brace connectivity snap"),
    ("wall_slab_strip",    "5b Wall / slab strip"),
    ("column_enforce",     "6  Column XY enforce"),
    ("joint_repair",  "9  Joint repair (close-joint merge + brace cross)"),
    ("manual_edits",       "10 Manual edits (EIL)"),
]

TOL_PARAMS = [
    ("tol",          "Node merge tolerance", "m"),
    ("snap_col_tol", "Beam-column snap",     "m"),
    ("z_tol",        "Z level tolerance",    "m"),
    ("snap_max",     "Brace snap max",       "m"),
    ("tol_eps",      "Column XY epsilon",    "m"),
]

JOINT_PARAMS = [
    ("safe_joint_merge_tol", "Close-joint merge tol", "m"),
    ("brace_cross_max_gap",  "Brace-cross max gap",   "m"),
    ("brace_cross_max_move", "Brace-cross max move",  "m"),
]


def _load(path, default):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            print(f"[panel][WARN] {path}: {exc}")
    return default


class ControlConfigPanel(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Control — Configuration")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.saved = _load(CONFIG_FILE, {})
        cfg = json.loads(json.dumps(DEFAULTS))
        cfg.update({k: v for k, v in self.saved.items()
                    if k not in ("steps", "joint_repair")})
        cfg["steps"].update(self.saved.get("steps", {}))
        cfg["joint_repair"].update(self.saved.get("joint_repair", {}))
        self.edits = _load(EDITS_FILE, None)
        self.vars = {}
        self._build_ui(cfg)

    def _row(self, label, var, unit):
        row = tk.Frame(self, bg=BG)
        row.pack(fill="x", padx=16, pady=2)
        tk.Label(row, text=label, bg=BG, fg=FG, font=("Consolas", 9),
                 width=28, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var, bg=ENTRY_BG, fg=FG, font=("Consolas", 9),
                 width=8, relief="flat", insertbackground=FG).pack(side="left", padx=4)
        tk.Label(row, text=unit, bg=BG, fg=MUTED, font=("Consolas", 8)).pack(side="left")

    def _head(self, text):
        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=16, pady=6)
        tk.Label(self, text=text, bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=16)

    def _build_ui(self, cfg):
        tk.Label(self, text="Control — Parameters", bg=BG, fg=ACCENT,
                 font=("Consolas", 11, "bold")).pack(pady=(12, 0))
        tk.Label(self, text=CONFIG_FILE, bg=BG, fg=MUTED,
                 font=("Consolas", 7)).pack(padx=16)

        self._head("TOLERANCES")
        for key, label, unit in TOL_PARAMS:
            self.vars[key] = tk.StringVar(value=str(cfg[key]))
            self._row(label, self.vars[key], unit)

        self._head("STEPS")
        for key, label in STEP_LABELS:
            var = tk.BooleanVar(value=bool(cfg["steps"].get(key, True)))
            self.vars[f"step_{key}"] = var
            tk.Checkbutton(self, text=label, variable=var, bg=BG, fg=FG,
                           selectcolor=BG2, activebackground=BG,
                           font=("Consolas", 9), anchor="w").pack(fill="x", padx=16)

        self._head("JOINT REPAIR (step 9)")
        self.vars["jm_on"] = tk.BooleanVar(
            value=bool(cfg["joint_repair"].get("safe_joint_merge_enabled", True)))
        tk.Checkbutton(self, text="Close-joint merge enabled", variable=self.vars["jm_on"],
                       bg=BG, fg=FG, selectcolor=BG2, activebackground=BG,
                       font=("Consolas", 9), anchor="w").pack(fill="x", padx=16)
        for key, label, unit in JOINT_PARAMS:
            self.vars[f"j_{key}"] = tk.StringVar(value=str(cfg["joint_repair"].get(key)))
            self._row(label, self.vars[f"j_{key}"], unit)

        self._head("MANUAL EDITS (step 10)")
        if self.edits is not None:
            self.vars["coord_tol"] = tk.StringVar(value=str(self.edits.get("coord_tol", 0.30)))
            self._row("Edit matching tolerance", self.vars["coord_tol"], "m")
        else:
            tk.Label(self, text="no manual_edits.json yet", bg=BG, fg=YELLOW,
                     font=("Consolas", 8)).pack(anchor="w", padx=16)

        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=16, pady=8)
        btn = tk.Frame(self, bg=BG)
        btn.pack(fill="x", padx=16, pady=(0, 12))
        tk.Button(btn, text="✔  Save", bg=GREEN, fg=BG, font=("Consolas", 10, "bold"),
                  relief="flat", cursor="hand2", command=self._save
                  ).pack(side="left", fill="x", expand=True)
        tk.Button(btn, text="✖  Cancel", bg=BG2, fg=MUTED, font=("Consolas", 9),
                  relief="flat", cursor="hand2", command=self.destroy
                  ).pack(side="right", padx=(6, 0))
        self.status = tk.Label(self, text="", bg=BG, fg=GREEN, font=("Consolas", 8))
        self.status.pack(pady=(0, 6))

    @staticmethod
    def _num(var, default):
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def _save(self):
        config = json.loads(json.dumps(self.saved))          # keep unknown keys
        for key, _, _ in TOL_PARAMS:
            config[key] = self._num(self.vars[key], DEFAULTS[key])
        config["steps"] = {**config.get("steps", {}),
                           **{k: bool(self.vars[f"step_{k}"].get()) for k, _ in STEP_LABELS}}
        jr = dict(config.get("joint_repair", {}))
        jr["safe_joint_merge_enabled"] = bool(self.vars["jm_on"].get())
        for key, _, _ in JOINT_PARAMS:
            jr[key] = self._num(self.vars[f"j_{key}"], DEFAULTS["joint_repair"][key])
        config["joint_repair"] = jr

        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        if self.edits is not None and "coord_tol" in self.vars:
            fresh = _load(EDITS_FILE, None)                 # re-read: viewers may have written
            if fresh is not None:
                fresh["coord_tol"] = self._num(self.vars["coord_tol"], fresh.get("coord_tol", 0.30))
                with open(EDITS_FILE, "w", encoding="utf-8") as f:
                    json.dump(fresh, f, indent=2, ensure_ascii=False)

        self.status.config(text="✔ Saved — re-run Control")
        self.after(1200, self.destroy)


if __name__ == "__main__":
    ControlConfigPanel().mainloop()
