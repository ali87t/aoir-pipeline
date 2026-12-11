"""
modal_basic.py — BIM-FEA Pipeline Stage 4 (OpenSees)
Eigenvalue (modal) analysis — thin CLI adapter over ops_builder.

Reads   : fea_basic.json   (canonical model from fea_basic.py)
Outputs : modal_results.txt   (frequencies per mode)
          mode_shapes.json    (eigenvectors per node)

Design rules
------------
  * This file contains NO OpenSees model-building calls. Every ops.* call that
    defines the structure lives in ops_builder.py, which is the single source
    of truth shared with static_basic.py and aoir/updating/modal.py.
    That is deliberate: this file used to carry its own duplicate build, and
    the two copies drifted (release factor, constraint handler) until the PSO
    inner loop was silently analysing a different structure.
  * Idealisation settings (release_i_factor, n_modes) are read from the AO-IR
    model["analysis"] block written by fea_basic.py — not from constants here.
  * Precondition check: aborts if fea_basic.json audit.errors is non-empty so
    modal never runs on a broken model.

This file's only remaining jobs: file I/O, preconditions, reporting.
"""

import json
import math
import os

import openseespy.opensees as ops

from aoir import paths
from aoir.fea import ops_builder

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
FEA_FILE = paths.FEA_BASIC
OUT_DIR = paths.FEA_DIR

# Fallback only — model["analysis"]["n_modes"] wins when present.
DEFAULT_NUM_MODES = 12


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────
with open(FEA_FILE) as f:
    model = json.load(f)

audit = model.get("audit", {})
analysis = model.get("analysis", {}) or {}

NUM_MODES = int(analysis.get("n_modes", DEFAULT_NUM_MODES))

# ── Precondition check — abort before touching OpenSees ──────────────────────
_errors = audit.get("errors", [])
_warnings = audit.get("warnings", [])

if _warnings:
    print("[modal_basic] fea_basic warnings:")
    for w in _warnings:
        print(f"  !  {w}")

if _errors:
    print("[modal_basic] fea_basic ERRORS — aborting:")
    for e in _errors:
        print(f"  x  {e}")
    raise SystemExit(
        "\nFix the errors in fea_basic.py before running modal analysis."
    )

print(f"[modal_basic] model loaded: "
      f"{len(model['nodes'])} nodes  {len(model['elements'])} elements  "
      f"{len(model.get('diaphragms', []))} diaphragms  "
      f"total_mass={audit.get('total_mass_kg', 0):.0f} kg")

if not analysis:
    print("[modal_basic] NOTE: no 'analysis' block in fea_basic.json — "
          f"using ops_builder defaults "
          f"(release_i_factor={ops_builder.DEFAULT_RELEASE_I_FACTOR})")


# ─────────────────────────────────────────────────────────────────────────────
# Build — every structural decision happens inside ops_builder
# ─────────────────────────────────────────────────────────────────────────────
info = ops_builder.build(model, verbose=True)

nodes = info["nodes"]
node_map = info["node_map"]
node_remap = info["node_remap"]
elements = info["elements"]
diaphragms = info["diaphragms"]
nodal_mass_json = model.get("nodal_mass", {})


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics — printed once, before eigen
# ─────────────────────────────────────────────────────────────────────────────
print("\n-- pre-eigen diagnostics --------------------------------------------")
print(f"  nodes: {len(nodes)}  elements: {len(elements)}  "
      f"areas: {len(model.get('areas', []))}  diaphragms: {len(diaphragms)}")
print(f"  total lumped mass: {info['total_mass']:.1f} kg")
print(f"  mass applied to {info['mass_applied']} nodes")
print(f"  truss-only nodes pinned: {len(info['truss_only_nodes'])}")
print(f"  zero-mass floor nodes pinned: {info['pinned_zero_mass']}")
if info["spring_nodes"]:
    print(f"  support springs: {len(info['spring_nodes'])}")

print("  node masses (non-zero):")
for nid_str, m in sorted(nodal_mass_json.items(), key=lambda kv: int(kv[0])):
    if m.get("mx", 0) > 0:
        nid = node_remap.get(int(nid_str), int(nid_str))
        z = node_map.get(nid, [0, 0, 0])[2]
        print(f"    node {nid:6d}  z={z:6.2f}  mx={m['mx']:9.1f} kg"
              + (f"  mrz={m['mrz']:.0f}" if m.get("mrz") else ""))

print("  element sample (first 3):")
for e in elements[:3]:
    print(f"    {e['id']} [{e.get('element_type','?')}] "
          f"E={e['E']:.2e}  A={e['Area']:.3e}  "
          f"I33={e['I33']:.3e}  I22={e['I22']:.3e}")

print("  diaphragm groups:")
for d in diaphragms:
    print(f"    {d.get('name','?')}  z={d.get('level',0):.2f}  "
          f"master={d['master']}  slaves={len(d['slaves'])}"
          + ("  [synthetic]" if d.get("synthetic") else ""))
print("---------------------------------------------------------------------\n")


# ─────────────────────────────────────────────────────────────────────────────
# Modal analysis
# ─────────────────────────────────────────────────────────────────────────────
# Solver strategy and the analysis setup (Transformation constraint handler —
# required for equalDOF diaphragms) both live in ops_builder.eigen().
frequencies, EIGEN_SOLVER_USED = ops_builder.eigen(NUM_MODES, verbose=True)
ACTUAL_MODES = len(frequencies)

print("Modal frequencies (Hz):")
for i, freq in enumerate(frequencies):
    if freq <= 0.0:
        print(f"  Mode {i+1}: 0.0000 Hz   <- non-positive eigenvalue "
              f"(rigid body / unrestrained DOF)")
    else:
        print(f"  Mode {i+1}: {freq:.4f} Hz   (T = {1/freq:.3f} s)")


# ─────────────────────────────────────────────────────────────────────────────
# Save results
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)

results_path = os.path.join(OUT_DIR, "modal_results.txt")
with open(results_path, "w") as f:
    f.write(f"Eigen solver: {EIGEN_SOLVER_USED}\n")
    f.write(f"Requested modes: {NUM_MODES}\n")
    f.write(f"Returned modes: {ACTUAL_MODES}\n")
    f.write(f"release_i_factor: "
            f"{analysis.get('release_i_factor', ops_builder.DEFAULT_RELEASE_I_FACTOR)}\n")
    # idealisation switches, written only when not the published defaults
    if info["end_release"]["model"] != "reduced_I":
        f.write(f"end_release: {json.dumps({k: v for k, v in info['end_release'].items() if k != 'forced'})}\n")
    if info["constraint_settings"]["massless_floor_nodes"] != "pin":
        f.write(f"auto_constraints: {json.dumps(info['constraint_settings'])}\n")
    f.write("\n")
    for i, freq in enumerate(frequencies):
        f.write(f"Mode {i+1}: {freq:.6f} Hz\n")

mode_shapes = {}
for mode in range(1, ACTUAL_MODES + 1):
    mode_shapes[str(mode)] = {}
    for n in nodes:
        nid = n["node_id"]
        mode_shapes[str(mode)][nid] = ops.nodeEigenvector(nid, mode)

shapes_path = os.path.join(OUT_DIR, "mode_shapes.json")
with open(shapes_path, "w") as f:
    json.dump(mode_shapes, f, indent=2)

# audit of every automatic constraint (R2.3): rule, node, coord, DOFs, reason
audit_path = os.path.join(OUT_DIR, "constraint_audit.json")
_by_rule = {}
for a in info["auto_constraints"]:
    _by_rule.setdefault(a["rule"], []).append(a)
with open(audit_path, "w", encoding="utf-8") as f:
    json.dump({"settings": info["constraint_settings"],
               "end_release": {k: v for k, v in info["end_release"].items() if k != "forced"},
               "counts": {r: len(v) for r, v in _by_rule.items()},
               "constraints": info["auto_constraints"]}, f, indent=1)
print("automatic constraints (data/fea/constraint_audit.json):")
for r, v in _by_rule.items():
    print(f"  {r:22s} {len(v):4d} nodes  dofs {sorted({d for a in v for d in a['dofs']})}")

print(f"\nSaved: {results_path}")
print(f"Saved: {shapes_path}")
print(f"Saved: {audit_path}")
