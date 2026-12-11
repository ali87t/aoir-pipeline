"""
aoir.runlog — stage timing and model size log (R1.3).

`python -m aoir --case <name> run` calls record() after every stage; the log is
data/logs/run_log.json:

    {"runs": [ {"started", "finished", "stages": {stage: {"wall_s", "counts"}},
                "total_wall_s"} , ... ],     # most recent last, at most 20 kept
     "last": {stage: {"wall_s", "counts", "at"}}}   # latest record per stage

counts are read from the files the stage just wrote (nothing is recomputed):
  extract   IFC file size, storeys, IFC elements extracted / skipped
  gta       AO-IR nodes, members
  abstract  abstracted nodes, members; members to FE model / load geometry / excluded
  control   refined nodes, members; EIL records replayed
  bc        supports, free-end candidates
  fea       FE nodes, elements (frame / truss), supports, diaphragms, DOFs
            (6 per node), DOFs fixed at supports, total mass
  modal     modes returned, eigen solver
  static    equilibrium error, max vertical displacement
"""

import json
import os
import time

KEEP_RUNS = 20


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _n(x, key):
    v = (x or {}).get(key)
    return len(v) if isinstance(v, (list, dict)) else None


def eil_records(eil):
    if not isinstance(eil, dict):
        return None
    return sum(len(v) for k, v in eil.items()
               if isinstance(v, list) and not k.startswith("_"))


def counts(cdir: str, stage: str) -> dict:
    d = os.path.join(cdir, "data")
    if stage == "extract":
        meta = _load(os.path.join(d, "ao_ir", "model_meta.json")) or {}
        case = _load(os.path.join(cdir, "case.json")) or {}
        ifc = os.path.join(cdir, case.get("ifc", "model.ifc"))
        c = meta.get("counts", {})
        return {"ifc_mb": round(os.path.getsize(ifc) / 1e6, 2) if os.path.isfile(ifc) else None,
                "storeys": len(meta.get("storeys", [])),
                "ifc_elements_extracted": c.get("elements_extracted"),
                "ifc_elements_skipped": c.get("elements_skipped")}
    if stage == "gta":
        t = _load(os.path.join(d, "ao_ir", "topology.json"))
        return {"aoir_nodes": _n(t, "nodes"), "aoir_members": _n(t, "elements")}
    if stage == "abstract":
        t = _load(os.path.join(d, "ao_ir_abstracted", "topology.json"))
        r = (_load(os.path.join(d, "ao_ir_abstracted", "abstraction_report.json")) or {}).get("summary", {})
        return {"abstracted_nodes": _n(t, "nodes"), "abstracted_members": _n(t, "elements"),
                "to_fe_model": r.get("fea_model"), "load_geometry": r.get("load_geometry"),
                "excluded": r.get("excluded")}
    if stage == "control":
        t = _load(os.path.join(d, "ao_ir_refined", "topology.json"))
        eil = _load(os.path.join(cdir, "eil", "manual_edits.json"))
        return {"refined_nodes": _n(t, "nodes"), "refined_members": _n(t, "elements"),
                "eil_records": eil_records(eil)}
    if stage == "bc":
        conn = _load(os.path.join(d, "boundary_conditions", "connections.json")) or {}
        ms = _load(os.path.join(d, "boundary_conditions", "manual_supports.json")) or {}
        return {"supports_auto": _n(conn, "node_supports"),
                "supports_manual": _n(ms, "node_supports"),
                "free_end_candidates": _n(conn, "free_ends")}
    if stage == "fea":
        m = _load(os.path.join(d, "fea", "fea_basic.json"))
        if not m:
            return {}
        el = m.get("elements", [])
        sup = m.get("supports", [])
        nn = len(m.get("nodes", []))
        return {"fe_nodes": nn, "fe_elements": len(el),
                "frame": sum(e.get("element_type") != "truss" for e in el),
                "truss": sum(e.get("element_type") == "truss" for e in el),
                "supports": len(sup), "diaphragms": len(m.get("diaphragms", [])),
                "dofs": 6 * nn,
                "dofs_fixed_at_supports": int(sum(sum(int(f) for f in s.get("fix", [])) for s in sup)),
                "total_mass_kg": (m.get("audit") or {}).get("total_mass_kg")}
    if stage == "modal":
        p = os.path.join(d, "fea", "modal_results.txt")
        out = {}
        if os.path.isfile(p):
            for ln in open(p, encoding="utf-8", errors="replace"):
                if ln.startswith("Eigen solver:"):
                    out["solver"] = ln.split(":", 1)[1].strip()
                elif ln.startswith("Returned modes:"):
                    out["modes"] = int(ln.split(":", 1)[1])
        return out
    if stage == "static":
        s = _load(os.path.join(d, "fea", "static_check.json")) or {}
        return {"equilibrium_error_pct": s.get("equilibrium_error_pct"),
                "max_vertical_disp_mm": s.get("max_vertical_disp_mm")}
    return {}


def start(cdir: str) -> dict:
    return {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": {}, "_t0": time.time()}


def record(cdir: str, run: dict, stage: str, wall_s: float, finished: bool = False):
    """Add one stage to the current run and rewrite data/logs/run_log.json."""
    try:
        c = counts(cdir, stage)
    except Exception as exc:                       # noqa: BLE001 — logging must not break a run
        c = {"error": str(exc)}
    run["stages"][stage] = {"wall_s": round(wall_s, 3), "counts": c}
    p = os.path.join(cdir, "data", "logs", "run_log.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    log = _load(p) or {"runs": [], "last": {}}
    entry = {k: v for k, v in run.items() if not k.startswith("_")}
    entry["total_wall_s"] = round(sum(s["wall_s"] for s in run["stages"].values()), 3)
    if finished:
        entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    runs = [r for r in log.get("runs", []) if r.get("started") != run["started"]]
    runs.append(entry)
    log["runs"] = runs[-KEEP_RUNS:]
    log.setdefault("last", {})[stage] = {"wall_s": round(wall_s, 3), "counts": c,
                                         "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(p, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
