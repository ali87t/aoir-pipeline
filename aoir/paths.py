"""
aoir.paths — every file location of the pipeline, resolved from ONE case folder.

A case is a folder  cases/<name>/  (or any folder given by AOIR_CASE_DIR):

    case.json            name, ifc file, abstraction scale, figure settings
    model.ifc            the BIM model (name set in case.json)
    config/              authored inputs, edited by the GUI panels
        model_config.json      abstraction rules            (model_config_panel)
        control_config.json    control steps on/off         (control_config_panel)
        topology_config.json   topology repair steps
        loads.json             masses, connections, springs (boundary_conditions_panel;
                               boundary_conditions.py fills missing levels, never
                               overwrites authored entries)
        aliases.json           section-name aliases (e.g. HE120B -> HEB120)
        sections_extra.json    case-only sections added to the library (optional)
    eil/                 Engineer Interaction Layer
        manual_edits.json      add/remove/move/orient/support edits (viewers write here)
        manual_edits.log
    updating/            model-updating inputs
        pso_config.json, oma_shapes.json, sensors.json
    data/                everything the pipeline GENERATES — safe to delete
        ao_ir/ ao_ir_abstracted/ ao_ir_refined/ boundary_conditions/ fea/
        updating/<run>/ figures/ logs/

The active case is chosen by the CLI (python -m aoir --case <name> ...), which
exports AOIR_CASE_DIR to every stage it launches. Stages never use the working
directory, so they can be started from anywhere.
"""

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LIBRARY_DIR = str(REPO / "library")
SEC_LIB_DIR = str(REPO / "library" / "sections")
CASES_DIR = str(REPO / "cases")


def _resolve_case_dir() -> Path:
    d = os.environ.get("AOIR_CASE_DIR")
    if d:
        return Path(d).resolve()
    name = os.environ.get("AOIR_CASE")
    if name:
        return (Path(CASES_DIR) / name).resolve()
    raise SystemExit("[aoir] no case selected. Run through the CLI:\n"
                     "       python -m aoir --case <name> <command>\n"
                     "       (or set AOIR_CASE=<name> / AOIR_CASE_DIR=<folder>)")


CASE_DIR = str(_resolve_case_dir())
if not os.path.isdir(CASE_DIR):
    raise SystemExit(f"[aoir] case folder not found: {CASE_DIR}\n"
                     f"       create one with: python -m aoir new <name> --ifc <file.ifc>")
CASE_NAME = os.path.basename(CASE_DIR)
CASE_FILE = os.path.join(CASE_DIR, "case.json")


def case_config() -> dict:
    """Contents of case.json ({} if absent)."""
    if os.path.exists(CASE_FILE):
        with open(CASE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


_CFG = case_config()

# ── authored inputs ──────────────────────────────────────────────────────────
IFC_FILE = os.path.join(CASE_DIR, _CFG.get("ifc", "model.ifc"))
CONFIG_DIR = os.path.join(CASE_DIR, "config")
EIL_DIR = os.path.join(CASE_DIR, "eil")
UPD_CFG_DIR = os.path.join(CASE_DIR, "updating")

MODEL_CONFIG = os.path.join(CONFIG_DIR, "model_config.json")
CONTROL_CONFIG = os.path.join(CONFIG_DIR, "control_config.json")
TOPOLOGY_CONFIG = os.path.join(CONFIG_DIR, "topology_config.json")
LOADS_FILE = os.path.join(CONFIG_DIR, "loads.json")
ALIASES_FILE = os.path.join(CONFIG_DIR, "aliases.json")
SECTIONS_EXTRA = os.path.join(CONFIG_DIR, "sections_extra.json")
EDITS_FILE = os.path.join(EIL_DIR, "manual_edits.json")
EDITS_LOG = os.path.join(EIL_DIR, "manual_edits.log")
PSO_CONFIG = os.path.join(UPD_CFG_DIR, "pso_config.json")

# a case may override the shared material library with config/materials.json
MAT_FILE = (os.path.join(CONFIG_DIR, "materials.json")
            if os.path.exists(os.path.join(CONFIG_DIR, "materials.json"))
            else os.path.join(LIBRARY_DIR, "materials.json"))

# ── generated data ───────────────────────────────────────────────────────────
DATA_DIR = os.path.join(CASE_DIR, "data")
AO_IR_DIR = os.path.join(DATA_DIR, "ao_ir")
ABSTRACT_DIR = os.path.join(DATA_DIR, "ao_ir_abstracted")
REFINED_DIR = os.path.join(DATA_DIR, "ao_ir_refined")
BC_DIR = os.path.join(DATA_DIR, "boundary_conditions")
FEA_DIR = os.path.join(DATA_DIR, "fea")
UPDATING_DIR = os.path.join(DATA_DIR, "updating")
FIG_DIR = os.path.join(DATA_DIR, "figures")
LOG_DIR = os.path.join(DATA_DIR, "logs")

RAW_EXTRACTED = os.path.join(AO_IR_DIR, "raw_extracted.json")
EDITS_REPORT = os.path.join(REFINED_DIR, "manual_edits_report.json")
FEA_BASIC = os.path.join(FEA_DIR, "fea_basic.json")


def ensure(*dirs):
    """mkdir -p for each directory; returns the first one."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs[0] if dirs else None


def resolve(p: str) -> str:
    """Resolve a path written in a case config: absolute stays, relative is
    taken relative to the case folder."""
    if not p:
        return p
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(CASE_DIR, p))
