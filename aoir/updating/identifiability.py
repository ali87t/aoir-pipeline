"""
identifiability.py — local identifiability of the updating parameters (R3).

    python -m aoir --case <name> identifiability [--run locked] [--step 0.05]
                                                 [--config pso_config.json]

At the identified solution of a PSO run (data/updating/<run>/pso_log.json) it
builds the weighted sensitivity matrix of the observables used by the
objective with respect to log10 of every active parameter:

    rows  : frequency of each target with q > 0   r_f = sqrt(q) (f - f_meas) / (eps_f f_meas)
            MAC of each target with q > 0 (when mode shapes are used)
                                                   r_m = sqrt(q) (1 - MAC) / eps_mac
    cols  : d / d log10(theta_j), central differences (step --step in log10,
            one-sided at a bound)

Modes are tracked through the perturbations by MAC with the solution's paired
modes (same model, same DOFs), so a close pair cannot swap inside a difference.

Reports: singular values, condition number, the weakest parameter combinations
(right singular vectors), parameter correlation from (S^T S)^+, column norms
(overall leverage of each parameter); with measured shapes, the same with each
sensor removed in turn (effect of sensor number/placement); and the modal mass
participation (MX, MY, RMZ) of each paired target mode.

Writes data/updating/<run>/identifiability.json.
"""

import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

from aoir import paths
from aoir.fea import ops_builder
from aoir.updating import modal, objective, patcher
from aoir.updating import param_space as ps


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _mac(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (a @ a) * (b @ b)
    return float((a @ b) ** 2 / d) if d > 0 else 0.0


def analyse(S):
    """SVD-based summary of a sensitivity matrix (rows observables, cols params)."""
    if S.size == 0:
        return None
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    C = np.linalg.pinv(S.T @ S)
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    corr = C / np.outer(d, d)
    return {"singular_values": s.tolist(),
            "rel_singular_values": (s / s[0]).tolist() if s[0] > 0 else s.tolist(),
            "condition_number": cond,
            "rank_1e-3": int(np.sum(s > 1e-3 * s[0])),
            "V": Vt.T.tolist(), "corr": corr.tolist(),
            "col_norm": np.linalg.norm(S, axis=0).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="identifiability")
    ap.add_argument("--run", default="locked", help="run folder name or path")
    ap.add_argument("--config", default=None)
    ap.add_argument("--step", type=float, default=0.05, help="log10 step (0.05 = +/-12%)")
    a = ap.parse_args(argv)

    run_dir = a.run if os.path.isdir(a.run) else os.path.join(paths.UPDATING_DIR, a.run)
    log = _load(os.path.join(run_dir, "pso_log.json"))
    cfg_path = a.config or (os.path.join(run_dir, "pso_config.json")
                            if os.path.isfile(os.path.join(run_dir, "pso_config.json"))
                            else paths.PSO_CONFIG)
    cfg = _load(cfg_path)
    io_ = {k: paths.resolve(v) for k, v in cfg["io"].items()}
    fea = _load(io_["fea_basic"])
    o = cfg["objective"]
    n_modes = int(cfg["pso"].get("n_modes", 6))
    rif = cfg.get("model", {}).get("release_i_factor")
    rif = None if rif is None else float(rif)

    use_shapes = bool(o.get("use_mode_shapes"))
    sensors, meas = [], None
    if o.get("oma_shapes"):
        oma = _load(paths.resolve(o["oma_shapes"]))
        sensors = modal.oma_channels(fea, oma, float(o.get("sensor_tol_xy", 0.6)))
        meas, _ = modal.oma_targets(oma, o["modes"])
    baseline_shapes = None
    if o.get("pairing") == "mac_baseline" or not sensors:
        sensors = modal.master_sensors(fea)
        r_ref = modal.run(fea, n_modes, sensors, release_i_factor=rif)
        baseline_shapes = r_ref.shapes[:len(o["modes"]), :]
    labels = [modal.sensor_label(s) for s in sensors]

    params = ps.bind_groups(cfg["parameters"], cfg.get("support_groups", []), fea,
                            log=lambda m: None) if cfg.get("support_groups") else cfg["parameters"]
    space = ps.ParamSpace(params)
    theta = {t["name"]: float(t["value"]) for t in log["theta"]}
    names = space.names

    modes = o["modes"]
    q = np.array([float(m.get("q", 1.0)) for m in modes])
    q = q / q.sum() if q.sum() > 0 else q
    f_meas = np.array([float(m["f_meas"]) for m in modes])
    eps_f = float(o.get("eps_f", 0.02))
    eps_m = float(o.get("eps_mac", 0.05))
    act = [j for j in range(len(modes)) if q[j] > 0]
    ids = [str(modes[j]["id"]) for j in act]

    # -- solution: pairing and reference shapes for tracking --------------------
    res0 = modal.run(patcher.apply(fea, params, theta), n_modes, sensors, release_i_factor=rif)
    e0 = objective.evaluate(res0, o, meas if use_shapes else None, baseline_shapes=baseline_shapes)
    pairs0 = e0["pairs"]
    if any(pairs0[j] is None for j in act):
        sys.exit(f"[identifiability] a target with q>0 is unpaired at the solution: {pairs0}")
    track = {j: res0.shapes[pairs0[j]] for j in act}

    def observe(vals):
        res = modal.run(patcher.apply(fea, params, vals), n_modes, sensors, release_i_factor=rif)
        if not res.ok:
            raise RuntimeError("modal analysis failed at a perturbed point")
        used, idx = set(), {}
        for j in act:           # track each paired mode by shape (one-to-one)
            k = max((k for k in range(len(res.freqs)) if k not in used),
                    key=lambda k: _mac(res.shapes[k], track[j]))
            used.add(k)
            idx[j] = k
        return res, idx

    def residuals(res, idx, keep=None):
        r = [np.sqrt(q[j]) * (res.freqs[idx[j]] - f_meas[j]) / (eps_f * f_meas[j]) for j in act]
        if use_shapes and meas is not None:
            cols = slice(None) if keep is None else keep
            r += [np.sqrt(q[j]) * (1 - _mac(res.shapes[idx[j]][cols], meas[j][cols])) / eps_m
                  for j in act]
        return np.array(r)

    # every parameter is differentiated w.r.t. log10(theta) whatever its PSO
    # scale: relative sensitivities, comparable across stiffnesses and factors
    def to_x(n, v):
        return np.log10(v)

    def from_x(n, x):
        return 10 ** x

    lbounds = {}
    for p in space.active:
        lo, hi = float(p["min"]), float(p["max"])
        if lo <= 0 or theta[p["name"]] <= 0:
            sys.exit(f"[identifiability] {p['name']}: log10 sensitivity needs positive "
                     f"values and bounds")
        lbounds[p["name"]] = (np.log10(lo), np.log10(hi))

    # central differences in log10 theta
    print(f"[identifiability] run {os.path.basename(os.path.normpath(run_dir))}: "
          f"{len(names)} parameters, targets {ids}, shapes {'on' if use_shapes else 'off'}, "
          f"step {a.step:g} (log10)")
    pert = []                 # (j, (res+, idx+, h+), (res-, idx-, h-))
    for n in names:
        x0 = to_x(n, theta[n])
        lo, hi = lbounds[n]
        xp, xm = min(x0 + a.step, hi), max(x0 - a.step, lo)
        vp, vm = dict(theta), dict(theta)
        vp[n], vm[n] = from_x(n, xp), from_x(n, xm)
        rp, ip = observe(vp)
        rm, im = observe(vm)
        pert.append((n, (rp, ip, xp - x0), (rm, im, x0 - xm)))

    def jac(keep=None):
        cols = []
        for n, (rp, ip, hp), (rm, im, hm) in pert:
            cols.append((residuals(rp, ip, keep) - residuals(rm, im, keep)) / (hp + hm))
        return np.array(cols).T

    S = jac()
    full = analyse(S)

    # -- sensor removal (measured shapes only) -----------------------------------
    by_sensor = {}
    if use_shapes and meas is not None:
        groups = {}
        for c, lab in enumerate(labels):
            groups.setdefault(lab.split("-")[0], []).append(c)
        for sname, chans in groups.items():
            keep = [c for c in range(len(labels)) if c not in chans]
            an = analyse(jac(keep))
            by_sensor[sname] = {"condition_number": an["condition_number"],
                                "rel_singular_values": an["rel_singular_values"]}

    # -- modal mass participation at the solution --------------------------------
    mpr = None
    try:
        ops_builder.build(patcher.apply(fea, params, theta), release_i_factor=rif)
        ops_builder.eigen(n_modes)
        with contextlib.redirect_stdout(io.StringIO()):
            d = ops_builder.ops.modalProperties("-return")
        mpr = {ids[i]: {k: round(float(d[f"partiMassRatios{k}"][pairs0[j]]), 2)
                        for k in ("MX", "MY", "RMZ")}
               for i, j in enumerate(act)}
        ops_builder.ops.wipe()
    except Exception as exc:                      # noqa: BLE001
        print(f"[identifiability] modal mass participation skipped: {exc}")

    obs = [f"f_{i}" for i in ids] + ([f"MAC_{i}" for i in ids] if use_shapes and meas is not None else [])
    out = {"run": os.path.basename(os.path.normpath(run_dir)), "parameters": names,
           "theta": {n: theta[n] for n in names}, "observables": obs, "step_log10": a.step,
           "pairs_at_solution": pairs0, "S": S.tolist(), "analysis": full,
           "drop_one_sensor": by_sensor, "mass_participation_pct": mpr}
    with open(os.path.join(run_dir, "identifiability.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    # -- console -------------------------------------------------------------------
    s = np.array(full["rel_singular_values"])
    print(f"\n observables {len(obs)} x parameters {len(names)}; "
          f"condition number {full['condition_number']:.3g}; rank (sigma > 1e-3 sigma_max) "
          f"{full['rank_1e-3']}")
    print(" singular values (relative): " + "  ".join(f"{x:.3g}" for x in s))
    print("\n leverage |S_col| per parameter:")
    for n, c in sorted(zip(names, full["col_norm"]), key=lambda t: -t[1]):
        print(f"   {n:22s} {c:9.3g}")
    V = np.array(full["V"])
    print("\n weakest directions (smallest singular values) — dominant parameters:")
    for k in range(len(s) - 1, max(len(s) - 3, -1), -1):
        v = V[:, k]
        top = sorted(zip(names, v), key=lambda t: -abs(t[1]))[:3]
        print(f"   sigma_rel {s[k]:.3g}: " + ", ".join(f"{n} {w:+.2f}" for n, w in top))
    C = np.array(full["corr"])
    strong = [(names[i], names[k], C[i, k]) for i in range(len(names))
              for k in range(i + 1, len(names)) if abs(C[i, k]) >= 0.8]
    print("\n strongly correlated pairs (|rho| >= 0.8): "
          + (", ".join(f"{p}~{r} {c:+.2f}" for p, r, c in strong) if strong else "none"))
    if by_sensor:
        print("\n condition number with one sensor removed:")
        for sname, v in by_sensor.items():
            print(f"   without {sname}: {v['condition_number']:.3g}")
    if mpr:
        print("\n modal mass participation of the paired target modes (%):")
        for i, v in mpr.items():
            print(f"   {i}: MX {v['MX']:6.2f}  MY {v['MY']:6.2f}  RMZ {v['RMZ']:6.2f}")
    print(f"\n-> {os.path.join(run_dir, 'identifiability.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
