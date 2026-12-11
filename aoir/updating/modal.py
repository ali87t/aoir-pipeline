"""
modal.py — modal analysis for the PSO inner loop.

Wraps aoir/fea/ops_builder.py. No file I/O, no prints. Returns frequencies
and mode shapes sampled at the sensor DOFs.

    res = run(fea_dict, n_modes=6, sensors=[...])
    res.freqs    -> np.ndarray (n_modes,)              Hz
    res.shapes   -> np.ndarray (n_modes, n_sensor_dof) eigenvector components
    res.ok       -> bool

Sensor spec (sensor_config.json):
    {"sensors": [{"node_id": 47, "dofs": ["UX", "UY"]}, ...]}

Note on this model class: floor nodes share UX/UY/RZ with their diaphragm
master via equalDOF, and 96 zero-mass floor nodes have UZ/RX/RY pinned. A
sensor on any floor node therefore returns that floor's rigid-body motion —
placement is effectively per-floor, not per-node. Sampling the masters is the
honest choice; sampling several nodes on one floor adds no information and
inflates MAC toward 1.
"""

import os
import sys

import numpy as np

from aoir.fea import ops_builder

DOF_INDEX = {"UX": 0, "UY": 1, "UZ": 2, "RX": 3, "RY": 4, "RZ": 5}

# Frequencies returned when the model fails to build or solve. Large enough
# that any objective drives the swarm away, without inf/nan poisoning the PSO.
FAIL_FREQ = 1e6


class ModalResult:
    __slots__ = ("freqs", "shapes", "ok", "solver", "error")

    def __init__(self, freqs, shapes, ok=True, solver="", error=""):
        self.freqs = freqs
        self.shapes = shapes
        self.ok = ok
        self.solver = solver
        self.error = error

    def __repr__(self):
        return (f"ModalResult(ok={self.ok}, "
                f"freqs={np.round(self.freqs, 4).tolist()})")


# ---------------------------------------------------------------------------
def parse_sensors(sensor_cfg: dict) -> list:
    """sensor_config dict -> flat list of (node_id, dof_index) pairs."""
    out = []
    for s in sensor_cfg.get("sensors", []):
        nid = int(s["node_id"])
        for d in s.get("dofs", ["UX", "UY"]):
            key = str(d).upper()
            if key not in DOF_INDEX:
                raise ValueError(f"unknown DOF '{d}' for node {nid}")
            out.append((nid, DOF_INDEX[key]))
    return out


def sensor_labels(sensor_cfg: dict) -> list:
    inv = {v: k for k, v in DOF_INDEX.items()}
    return [f"{nid}:{inv[d]}" for nid, d in parse_sensors(sensor_cfg)]


# ---------------------------------------------------------------------------
# OMA channels (oma_shapes.json): sensors that sit between nodes, in any plan
# direction. A channel is a dict {"name", "nodes": [(nid, w), ...], "dir": [3]}
# and samples  sum_k w_k * u_k(UX,UY,UZ) . dir  — the same interpolation as
# paper_figs.fe_at_sensors (vertical line of nodes at the sensor's plan
# position, linear in z). It can be mixed with (node_id, dof) sensors.
def oma_channels(fea: dict, oma: dict, tol_xy: float = 0.6) -> list:
    nodes = [(int(n["node_id"]), [float(v) for v in n["coord"]])
             for n in fea.get("nodes", [])]
    out = []
    for ch in oma.get("channels", []):
        p = [float(v) for v in ch["point"]]
        line = [(nid, c) for nid, c in nodes
                if ((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2) ** 0.5 < tol_xy]
        if not line:
            nid, _ = min(nodes, key=lambda t: sum((t[1][i] - p[i]) ** 2
                                                   for i in range(3)))
            w = [(nid, 1.0)]
        else:
            # one node per level: the one closest in plan (a girder node a few
            # dm off the pillar axis must not replace the pillar node itself)
            best = {}
            for nid, c in line:
                key = round(c[2], 2)
                dxy = ((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2) ** 0.5
                if key not in best or dxy < best[key][0]:
                    best[key] = (dxy, nid, c)
            line = [(nid, c) for _, (dxy, nid, c) in sorted(best.items())]
            z = [c[2] for _, c in line]
            k = int(np.searchsorted(z, p[2]))
            if k <= 0:
                w = [(line[0][0], 1.0)]
            elif k >= len(z):
                w = [(line[-1][0], 1.0)]
            else:
                t = (p[2] - z[k - 1]) / ((z[k] - z[k - 1]) or 1.0)
                w = [(line[k - 1][0], 1.0 - t), (line[k][0], t)]
        out.append({"name": ch.get("name", ""), "nodes": w,
                    "dir": [float(v) for v in ch["dir"]]})
    return out


def oma_targets(oma: dict, modes: list, log=None):
    """Rows of measured shapes aligned with objective modes. Each objective
    mode maps to an OMA mode by "oma_id" if given, else by nearest f_target.
    Returns (meas_shapes (n_modes, n_channels), [oma ids])."""
    om = oma.get("modes", [])
    rows, ids = [], []
    for m in modes:
        if m.get("oma_id"):
            o = next(x for x in om if x["id"] == m["oma_id"])
        else:
            o = min(om, key=lambda x: abs(float(x["f_target"]) - float(m["f_meas"])))
        rows.append([float(v) for v in o["shape"]])
        ids.append(o["id"])
        if log:
            log(f"target {m['id']} ({m['f_meas']} Hz) <- OMA {o['id']} "
                f"({o['f_target']} Hz)")
    return np.array(rows, dtype=float), ids


def sensor_label(s) -> str:
    if isinstance(s, dict):
        return s.get("name", "ch")
    inv = {v: k for k, v in DOF_INDEX.items()}
    return f"{s[0]}:{inv[s[1]]}"


def _sample(s, m):
    if isinstance(s, dict):
        v = 0.0
        for nid, w in s["nodes"]:
            u = ops_builder.ops.nodeEigenvector(int(nid), m + 1)
            v += w * (u[0] * s["dir"][0] + u[1] * s["dir"][1] + u[2] * s["dir"][2])
        return float(v)
    nid, dof = s
    return float(ops_builder.ops.nodeEigenvector(nid, m + 1)[dof])


# ---------------------------------------------------------------------------
def master_sensors(fea: dict, dofs=("UX", "UY", "RZ")) -> list:
    """Sensor list (node_id, dof_index) covering every diaphragm master on the
    given DOFs. Natural probe for mac_baseline pairing: the masters carry each
    floor's rigid-body plan motion (translation + torsion), which distinguishes
    the mode branches."""
    idx = [DOF_INDEX[str(d).upper()] for d in dofs]
    out = []
    for d in fea.get("diaphragms", []):
        m = int(d["master"])
        for i in idx:
            out.append((m, i))
    return out


def run(fea: dict, n_modes: int = 6, sensors: list = None,
        release_i_factor: float = None) -> ModalResult:
    """
    Build + eigen. `sensors` is the list from parse_sensors(); pass None or []
    to skip shape extraction (frequency-only objective).

    Never raises: a failed candidate returns ok=False with FAIL_FREQ, so the
    PSO loop keeps running.
    """
    sensors = sensors or []
    try:
        ops_builder.build(fea, release_i_factor=release_i_factor, verbose=False)
        freqs, solver = ops_builder.eigen(n_modes, verbose=False)
        freqs = np.asarray(freqs, dtype=float)

        if sensors:
            shapes = np.zeros((len(freqs), len(sensors)), dtype=float)
            for m in range(len(freqs)):
                for k, sn in enumerate(sensors):
                    shapes[m, k] = _sample(sn, m)
        else:
            shapes = np.zeros((len(freqs), 0), dtype=float)

        if not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
            return ModalResult(np.full(n_modes, FAIL_FREQ),
                               np.zeros((n_modes, len(sensors))),
                               ok=False, solver=solver,
                               error="non-positive or non-finite frequency")

        return ModalResult(freqs, shapes, ok=True, solver=solver)

    except Exception as exc:
        try:
            ops_builder.ops.wipe()
        except Exception:
            pass
        return ModalResult(np.full(n_modes, FAIL_FREQ),
                           np.zeros((n_modes, len(sensors))),
                           ok=False, error=f"{type(exc).__name__}: {exc}")
