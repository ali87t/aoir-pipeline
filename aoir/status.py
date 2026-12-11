"""
aoir.status — what a case contains, which stages are up to date, what to do next.

    python -m aoir status                  all cases
    python -m aoir --case esedra status    one case

Works on file timestamps only (no case environment, nothing imported from the
pipeline), so the Home window can call it for every case.
"""

import glob
import json
import os
import re
from datetime import datetime

TOL = 2.0          # s — a stage writes several files; ignore sub-second order


def _mt(p):
    return os.path.getmtime(p) if p and os.path.exists(p) else None


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _ago(t):
    if t is None:
        return ""
    return datetime.fromtimestamp(t).strftime("%d %b %H:%M")


def stages(cdir):
    """[(stage, state, detail)] with state in done / stale / missing."""
    j = lambda *p: os.path.join(cdir, *p)
    case = _load(j("case.json")) or {}
    ifc = j(case.get("ifc", "model.ifc"))
    D = lambda *p: j("data", *p)
    # stage -> (outputs that prove it ran, inputs that make it stale)
    spec = [
        ("extract",  [D("ao_ir", "raw_extracted.json")], [ifc]),
        ("gta",      [D("ao_ir", "attributes.json")],
                     [D("ao_ir", "raw_extracted.json"), j("config", "topology_config.json")]),
        ("abstract", [D("ao_ir_abstracted", "geometry.json")],
                     [D("ao_ir", "attributes.json"), j("config", "model_config.json")]),
        ("control",  [D("ao_ir_refined", "geometry.json")],
                     [D("ao_ir_abstracted", "geometry.json"), j("config", "control_config.json"),
                      j("eil", "manual_edits.json")]),
        ("bc",       [D("boundary_conditions", "connections.json")],
                     [D("ao_ir_refined", "geometry.json"),
                      D("boundary_conditions", "manual_supports.json")]),
        ("fea",      [D("fea", "fea_basic.json")],
                     [D("boundary_conditions", "connections.json"), j("config", "loads.json"),
                      j("config", "aliases.json"), j("config", "sections_extra.json")]),
        ("modal",    [D("fea", "modal_results.txt")], [D("fea", "fea_basic.json")]),
        ("static",   [D("fea", "static_check.json")], [D("fea", "fea_basic.json")]),
    ]
    out = []
    for name, outs, ins in spec:
        t_out = [_mt(p) for p in outs]
        if None in t_out:
            out.append((name, "missing", "not run"))
            continue
        t0 = min(t_out)
        newer = [os.path.relpath(p, cdir).replace(os.sep, "/") for p in ins
                 if _mt(p) is not None and _mt(p) > t0 + TOL]
        if newer:
            out.append((name, "stale", "changed since: " + ", ".join(newer)))
        else:
            out.append((name, "done", _ago(t0)))
    # a stale stage makes everything after it stale too
    hit = False
    for i, (n, s, d) in enumerate(out):
        if hit and s == "done":
            out[i] = (n, "stale", "an earlier stage is out of date")
        hit = hit or s == "stale"
    return out


def summary(cdir):
    """dict with everything the Home window / status command shows."""
    j = lambda *p: os.path.join(cdir, *p)
    case = _load(j("case.json")) or {}
    ifc = j(case.get("ifc", "model.ifc"))
    s = {"name": os.path.basename(cdir), "dir": cdir,
         "title": case.get("title") or case.get("name") or os.path.basename(cdir),
         "description": case.get("description", ""),
         "ifc": ifc, "ifc_ok": os.path.exists(ifc),
         "ifc_mb": round(os.path.getsize(ifc) / 1e6, 1) if os.path.exists(ifc) else None,
         "stages": stages(cdir)}

    fea = _load(j("data", "fea", "fea_basic.json"))
    if fea:
        a = fea.get("audit", {})
        s["model"] = {"nodes": len(fea.get("nodes", [])), "elements": len(fea.get("elements", [])),
                      "supports": len(fea.get("supports", [])),
                      "diaphragms": len(fea.get("diaphragms", [])),
                      "mass_t": round(a.get("total_mass_kg", 0) / 1000, 1),
                      "warnings": len(a.get("warnings", [])), "errors": len(a.get("errors", []))}
    mr = j("data", "fea", "modal_results.txt")
    if os.path.exists(mr):
        s["freqs"] = [float(x) for x in re.findall(r"Mode \d+: ([\d.]+) Hz", open(mr).read())]

    eil = _load(j("eil", "manual_edits.json")) or {}
    s["eil"] = {k: len(v) for k, v in eil.items() if isinstance(v, list) and v}

    runs = []
    for d in sorted(glob.glob(j("data", "updating", "*"))):
        log = _load(os.path.join(d, "pso_log.json"))
        if log and "updated" in log:
            runs.append({"run": os.path.basename(d), "J0": log.get("baseline", {}).get("J"),
                         "J": log["updated"].get("J"),
                         "f": (log["updated"].get("freqs") or [])[:3],
                         "when": _ago(_mt(os.path.join(d, "pso_log.json")))})
    s["pso_runs"] = runs
    cfg = _load(j("updating", "pso_config.json")) or {}
    s["pso_ready"] = bool([p for p in cfg.get("parameters", []) if p.get("enabled")]
                          and (cfg.get("objective") or {}).get("modes"))
    s["exports"] = sorted(os.path.relpath(p, cdir).replace(os.sep, "/")
                          for p in glob.glob(j("data", "**", "*_sap.s2k"), recursive=True)
                          + glob.glob(j("data", "**", "*_midas.mgt"), recursive=True))
    s["figures"] = len(glob.glob(j("data", "figures", "*.pdf")))
    s["next"] = next_steps(s)
    return s


def next_steps(s):
    st = {n: (state, d) for n, state, d in s["stages"]}
    if not s["ifc_ok"]:
        return [f"IFC missing: put the model at {os.path.relpath(s['ifc'], s['dir'])} "
                f"(case.json \"ifc\")"]
    first_bad = next((n for n, state, _ in s["stages"] if state != "done"), None)
    if first_bad == "extract" and st["extract"][0] == "missing":
        return ["Run the pipeline (Run all)."]
    if first_bad:
        return [f"Re-run from '{first_bad}' — {st[first_bad][1]}."]
    out = []
    m = s.get("model", {})
    if m.get("errors"):
        out.append(f"fea_basic has {m['errors']} error(s): see data/logs/fea.log.")
    out.append("Check the model in the viewers (control, bc, orientation, modal); "
               "edits go to eil/ and config/, then re-run from the stage you changed.")
    if not s["pso_ready"]:
        out.append("Model updating: set parameters and measured modes (Model updating window).")
    elif not s["pso_runs"]:
        out.append("Model updating is configured: run PSO.")
    if not s["exports"]:
        out.append("Export SAP2000 / MIDAS when the model is final.")
    return out


def format_text(s):
    sym = {"done": "✓", "stale": "!", "missing": "·"}
    L = [f"── {s['name']}  ({s['title']})", f"   {s['description']}" if s["description"] else None,
         f"   IFC: {os.path.relpath(s['ifc'], s['dir'])} "
         + (f"({s['ifc_mb']} MB)" if s["ifc_ok"] else "— MISSING")]
    for n, state, d in s["stages"]:
        L.append(f"   {sym[state]} {n:9s} {d}")
    if s.get("model"):
        m = s["model"]
        L.append(f"   model: {m['nodes']} nodes, {m['elements']} elements, {m['supports']} supports, "
                 f"{m['diaphragms']} diaphragms, {m['mass_t']} t")
    if s.get("freqs"):
        L.append("   f [Hz]: " + "  ".join(f"{x:.3f}" for x in s["freqs"][:6]))
    if s["eil"]:
        L.append("   manual edits: " + ", ".join(f"{k} {v}" for k, v in s["eil"].items()))
    for r in s["pso_runs"]:
        L.append(f"   PSO {r['run']:8s} J {r['J0']:.4g} -> {r['J']:.4g}   {r['when']}")
    if s["exports"]:
        L.append(f"   exports: {len(s['exports'])} file(s)")
    L.append("   next: " + "\n         ".join(s["next"]))
    return "\n".join(x for x in L if x is not None)


def list_case_dirs(cases_root):
    return sorted(os.path.join(cases_root, d) for d in os.listdir(cases_root)
                  if os.path.exists(os.path.join(cases_root, d, "case.json")))
