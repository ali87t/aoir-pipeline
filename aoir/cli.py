"""
aoir — command line entry point.

    python -m aoir                                        Home window (all cases, status, tools)
    python -m aoir status                                 status of every case (text)
    python -m aoir list                                   cases in ./cases
    python -m aoir new <name> --ifc <file.ifc>            scaffold a new case
    python -m aoir --case <name> run [--from S] [--to S] [--only S,S]
    python -m aoir --case <name> pso [--config F] [--no-plots]
    python -m aoir --case <name> sensitivity [--config F]
    python -m aoir --case <name> families [RUN_DIR ...] [--selection min_J|min_J_plausible]
    python -m aoir --case <name> identifiability [--run locked] [--step 0.05]
    python -m aoir --case <name> validate --oma-dir DIR [--run locked] [--calib REC,...]
    python -m aoir --case <name> envelope [--kmin K] [--kmax K] [--run locked]
    python -m aoir --case <name> compare-solvers [--model M] [--sap FILE ...] [--midas FILE ...]
    python -m aoir --case <name> eil-stats [--bulk 5] [--session-gap 30]
    python -m aoir --case <name> export [model.json ...] [--gravity]
    python -m aoir --case <name> compare releases|constraints|free_ends [--modes N] [--band F]
    python -m aoir --case <name> figs [updated]
    python -m aoir --case <name> gui                      pipeline launcher
    python -m aoir --case <name> gui-updating             PSO launcher
    python -m aoir --case <name> view  <abstraction|control|bc|fea|orientation|modal>
    python -m aoir --case <name> panel <model|control|bc>

Stages (in order): extract, gta, abstract, control, bc, fea, modal, static.
Every stage runs in its own Python process (no OpenSees state or stale
module carried between stages) with AOIR_CASE_DIR pointing at the case.
Logs: <case>/data/logs/<stage>.log.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CASES = REPO / "cases"

# stage name -> list of (module, extra args)
STAGES = {
    "extract":  [("aoir.extraction.ifc_extractor", [])],
    "gta":      [("aoir.model.build_geometry", []),
                 ("aoir.model.build_topology", []),
                 ("aoir.model.build_attributes", [])],
    "abstract": [("aoir.abstraction.model_abstraction", [])],
    "control":  [("aoir.control.control", [])],
    "bc":       [("aoir.bc.boundary_conditions", [])],
    "fea":      [("aoir.fea.fea_basic", [])],
    "modal":    [("aoir.fea.modal_basic", [])],
    "static":   [("aoir.fea.static_basic", [])],
}
ORDER = list(STAGES)

VIEWS = {
    "abstraction": "aoir.gui.view_abstraction",
    "control":     "aoir.gui.view_control",
    "bc":          "aoir.gui.view_bc",
    "fea":         "aoir.gui.view_fea",
    "orientation": "aoir.gui.view_orientation",
    "modal":       "aoir.gui.view_modal",
}
PANELS = {
    "model":   "aoir.gui.model_config_panel",
    "control": "aoir.gui.control_config_panel",
    "bc":      "aoir.gui.boundary_conditions_panel",
}


# ─────────────────────────────────────────────────────────────────────────────
def case_dir(arg: str) -> Path:
    """--case accepts a name under ./cases or a path to a case folder."""
    p = Path(arg)
    if p.is_dir() and (p / "case.json").exists():
        return p.resolve()
    p = CASES / arg
    if p.is_dir():
        return p.resolve()
    sys.exit(f"[aoir] unknown case '{arg}'. Known: {', '.join(list_cases()) or '(none)'}\n"
             f"       create one with: python -m aoir new {arg} --ifc <file.ifc>")


def list_cases():
    return sorted(d.name for d in CASES.glob("*") if (d / "case.json").exists())


def child_env(cdir: Path) -> dict:
    env = os.environ.copy()
    env["AOIR_CASE_DIR"] = str(cdir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"      # no stale __pycache__ trap
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run_module(cdir: Path, module: str, args=(), log_name=None, interactive=False) -> int:
    """Run `python -m module args` for the case; tee output to data/logs."""
    cmd = [sys.executable, "-m", module, *args]
    env = child_env(cdir)
    if interactive:
        return subprocess.call(cmd, cwd=str(REPO), env=env)
    log_dir = cdir / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{log_name or module.rsplit('.', 1)[-1]}.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace")
        for line in proc.stdout:
            lf.write(line)
            if os.environ.get("AOIR_QUIET") != "1":
                sys.stdout.write(line)
        return proc.wait()


# ─────────────────────────────────────────────────────────────────────────────
def cmd_run(cdir: Path, a) -> int:
    if a.only:
        todo = [s.strip() for s in a.only.split(",") if s.strip()]
    else:
        i0 = ORDER.index(a.start) if a.start else 0
        i1 = ORDER.index(a.stop) + 1 if a.stop else len(ORDER)
        todo = ORDER[i0:i1]
    bad = [s for s in todo if s not in STAGES]
    if bad:
        sys.exit(f"[aoir] unknown stage(s) {bad}. Stages: {', '.join(ORDER)}")
    from aoir import runlog
    run = runlog.start(str(cdir))
    for n, st in enumerate(todo):
        t0 = time.time()
        print(f"\n[aoir] ── {st} ──────────────────────────────── case: {cdir.name}", flush=True)
        for k, (mod, args) in enumerate(STAGES[st]):
            extra = [a.scale] if (st == "abstract" and a.scale) else []
            rc = run_module(cdir, mod, [*args, *extra],
                            log_name=st if len(STAGES[st]) == 1 else f"{st}_{k + 1}")
            if rc:
                print(f"[aoir] stage '{st}' FAILED (exit {rc}) — see data/logs/", flush=True)
                return rc
        dt = time.time() - t0
        runlog.record(str(cdir), run, st, dt, finished=(n == len(todo) - 1))
        print(f"[aoir] {st} done in {dt:.1f} s", flush=True)
    print(f"[aoir] stage times and model sizes -> data/logs/run_log.json", flush=True)
    return 0


def cmd_export(cdir: Path, a) -> int:
    models = a.models or [str(cdir / "data" / "fea" / "fea_basic.json")] + \
        sorted(glob.glob(str(cdir / "data" / "updating" / "*" / "fea_updated.json")))
    rc = 0
    for m in models:
        if not os.path.exists(m):
            print(f"[aoir] export: {m} not found — run the pipeline first")
            rc = 1
            continue
        rc |= run_module(cdir, "aoir.export.sap2000", [m], log_name="export_sap2000")
        rc |= run_module(cdir, "aoir.export.midas", [m], log_name="export_midas")
        if getattr(a, "gravity", False):
            rc |= run_module(cdir, "aoir.export.sap2000", [m, "--gravity"], log_name="export_sap2000_grav")
            rc |= run_module(cdir, "aoir.export.midas", [m, "--gravity"], log_name="export_midas_grav")
    return rc


# ─────────────────────────────────────────────────────────────────────────────
PSO_TEMPLATE = {
    "_note": "Edit with: python -m aoir --case <name> gui-updating. Paths are "
             "relative to the case folder. Add parameters (I_scale / EA_scale "
             "by section, K_trans by support group) and the identified modes.",
    "model_id": "run1",
    "io": {"fea_basic": "data/fea/fea_basic.json",
           "out_dir": "data/updating/run1",
           "sensor_config": ""},
    "model": {"release_i_factor": None},
    "support_groups": [],
    "parameters": [],
    "objective": {"lambda_f": 1.0, "lambda_m": 1.0, "eps_f": 0.05, "eps_mac": 0.1,
                  "use_mode_shapes": False, "pairing": "mac_baseline",
                  "modes": [], "oma_shapes": "", "mac_min": 0.5, "pair_window": 0.25},
    "pso": {"n_particles": 20, "n_iterations": 50, "w": 0.72, "c1": 1.49,
            "c2": 1.49, "seed": 42, "tol": 1e-08, "stall_iters": 0, "n_modes": 8},
    "mode_shapes": {},
}


def cmd_new(a) -> int:
    # a bare name -> ./cases/<name>; anything with a path separator -> that folder
    cdir = Path(a.name).resolve() if ("/" in a.name or os.sep in a.name) else CASES / a.name
    name = cdir.name
    if cdir.exists():
        sys.exit(f"[aoir] case '{name}' already exists: {cdir}")
    ifc = Path(a.ifc)
    if not ifc.exists():
        sys.exit(f"[aoir] IFC not found: {ifc}")
    for sub in ("config", "eil", "updating", "data"):
        (cdir / sub).mkdir(parents=True)
    shutil.copy2(ifc, cdir / "model.ifc")
    case = {"name": name, "ifc": "model.ifc", "scale": a.scale,
            "description": a.description or "",
            "figures": {"oma": [], "label": name}}
    (cdir / "case.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
    (cdir / "eil" / "manual_edits.json").write_text(json.dumps(
        {"enabled": True, "coord_tol": 0.30}, indent=2), encoding="utf-8")
    pso = json.loads(json.dumps(PSO_TEMPLATE))
    pso["model_id"] = "run1"
    (cdir / "updating" / "pso_config.json").write_text(json.dumps(pso, indent=2),
                                                         encoding="utf-8")
    # editable copy of the control defaults (the other config files are written
    # on first run: topology_config by gta, loads.json by bc, model_config and
    # aliases by the panels)
    env = child_env(cdir)
    subprocess.call([sys.executable, "-c",
                     "import json,aoir.control.control as c;"
                     "json.dump(c.DEFAULT_CONFIG, open(c.CFG,'w'), indent=2)"],
                    cwd=str(REPO), env=env)
    ref = name if cdir.parent == CASES else str(cdir)
    print(f"[aoir] new case: {cdir}")
    print(f"       next:  python -m aoir --case {ref} run")
    print(f"       then inspect/fix with the viewers (view control | bc | orientation)")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):     # never die on a symbol in a cp1252 pipe
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="python -m aoir", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", help="case name under ./cases, or a case folder")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("home", help="Home window (default when no command is given)")
    sub.add_parser("status", help="what each case contains and what to do next")
    sub.add_parser("list", help="list cases")

    p = sub.add_parser("new", help="scaffold a new case from an IFC")
    p.add_argument("name", help="case name (-> cases/<name>) or a folder path")
    p.add_argument("--ifc", required=True)
    p.add_argument("--scale", default="global", choices=["global", "detailed"])
    p.add_argument("--description", default="")

    p = sub.add_parser("run", help="run pipeline stages")
    p.add_argument("--from", dest="start", choices=ORDER)
    p.add_argument("--to", dest="stop", choices=ORDER)
    p.add_argument("--only", help="comma-separated stages")
    p.add_argument("--scale", choices=["global", "detailed"],
                   help="abstraction scale (default: case.json)")

    p = sub.add_parser("pso", help="PSO model updating")
    p.add_argument("--config")
    p.add_argument("--no-plots", action="store_true")

    p = sub.add_parser("sensitivity", help="per-parameter modal sensitivity")
    p.add_argument("--config")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("eil-stats", help="EIL records per operation/tool + authoring effort (R1.2)")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("validate", help="calibration / validation split on OMA records (R1.1)")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("identifiability", help="SVD / condition / correlation at a PSO solution (R3)")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("envelope", help="modes with the uncertain support springs at their bounds")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("compare-solvers", help="OpenSees vs SAP2000 / MIDAS tables: modal + gravity")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("families", help="PSO solution families + selection rule (R2.5)")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("export", help="SAP2000 .s2k + MIDAS .mgt from the OpenSees model")
    p.add_argument("models", nargs="*")
    p.add_argument("--gravity", action="store_true",
                   help="also the physical gravity case (+ OpenSees static reference)")

    p = sub.add_parser("compare", help="idealisation sensitivity: releases | constraints | free_ends")
    p.add_argument("which", choices=["releases", "constraints", "free_ends"])
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("figs", help="paper figures")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    sub.add_parser("gui", help="pipeline launcher (Tk)")
    sub.add_parser("gui-updating", help="PSO launcher (Tk)")
    p = sub.add_parser("view", help="open a 3D viewer")
    p.add_argument("which", choices=sorted(VIEWS))
    p = sub.add_parser("panel", help="open a config panel")
    p.add_argument("which", choices=sorted(PANELS))

    # options after a pass-through command (compare/families/... --flag) are not
    # captured by argparse.REMAINDER when they come first: collect them here
    a, extra = ap.parse_known_args(argv)
    if extra:
        if hasattr(a, "rest"):
            a.rest = list(extra) + list(a.rest or [])
        else:
            ap.error(f"unrecognized arguments: {' '.join(extra)}")

    if a.cmd in (None, "home") or (a.cmd == "gui" and not a.case and len(list_cases()) != 1):
        from aoir.gui.home import main as home
        home(select=a.case)
        return 0
    if a.cmd == "status":
        from aoir import status as st
        dirs = [str(case_dir(a.case))] if a.case else st.list_case_dirs(str(CASES))
        for d in dirs:
            print(st.format_text(st.summary(d)) + "\n")
        return 0
    if a.cmd == "list":
        for c in list_cases():
            print(c)
        return 0
    if a.cmd == "new":
        return cmd_new(a)

    if not a.case:
        if len(list_cases()) == 1:
            a.case = list_cases()[0]
        else:
            ap.error("--case is required (cases: " + ", ".join(list_cases()) + ")")
    cdir = case_dir(a.case)

    if a.cmd == "run":
        return cmd_run(cdir, a)
    if a.cmd == "pso":
        args = (["--config", a.config] if a.config else []) + (["--no-plots"] if a.no_plots else [])
        return run_module(cdir, "aoir.updating.pso_runner", args, log_name="pso")
    if a.cmd == "sensitivity":
        args = (["--config", a.config] if a.config else []) + list(a.rest)
        return run_module(cdir, "aoir.updating.sensitivity", args, log_name="sensitivity")
    if a.cmd == "eil-stats":
        return run_module(cdir, "aoir.eil_stats", list(a.rest), log_name="eil_stats")
    if a.cmd == "validate":
        return run_module(cdir, "aoir.updating.validate", list(a.rest), log_name="validate")
    if a.cmd == "compare-solvers":
        return run_module(cdir, "aoir.export.compare_solvers", list(a.rest), log_name="compare_solvers")
    if a.cmd == "envelope":
        return run_module(cdir, "aoir.updating.envelope", list(a.rest), log_name="envelope")
    if a.cmd == "identifiability":
        return run_module(cdir, "aoir.updating.identifiability", list(a.rest),
                          log_name="identifiability")
    if a.cmd == "families":
        return run_module(cdir, "aoir.updating.families", list(a.rest), log_name="families")
    if a.cmd == "export":
        return cmd_export(cdir, a)
    if a.cmd == "compare":
        return run_module(cdir, "aoir.fea.compare", [a.which, *a.rest],
                          log_name=f"compare_{a.which}")
    if a.cmd == "figs":
        return run_module(cdir, "aoir.viz.paper_figs", list(a.rest), log_name="figs")
    if a.cmd == "gui":
        return run_module(cdir, "aoir.gui.launcher", interactive=True)
    if a.cmd == "gui-updating":
        return run_module(cdir, "aoir.gui.updating_launcher", interactive=True)
    if a.cmd == "view":
        return run_module(cdir, VIEWS[a.which], interactive=True)
    if a.cmd == "panel":
        return run_module(cdir, PANELS[a.which], interactive=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
