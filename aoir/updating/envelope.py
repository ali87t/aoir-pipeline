"""
envelope.py — what the uncertain support springs can do to the modes.

    python -m aoir --case <name> envelope [--kmin K] [--kmax K] [--run locked]
                                          [--groups N1,N2,...] [--config pso_config.json]

Translational support springs whose stiffness is not known (e.g. wall bearings:
vertically fixed, horizontally uncertain) are the K_trans parameters of the
support groups in pso_config.json. This tool evaluates the case's FE model
(data/fea/fea_basic.json) with those springs at fixed values, with no updating:

    model        springs as built (loads.json support_springs)
    all_min      every group spring, UX and UY, at the lower bound
    all_max      every group spring, UX and UY, at the upper bound
    run          the springs of a PSO run (--run), applied to this model
    <G>_min/max  one group (UX and UY) at a bound, the others as built

Bounds: --kmin/--kmax, else the min/max of the K_trans parameters in the config.
Each scenario: first modes, targets paired as in the objective (pairing rule
of pso_config), frequency, MAC, J. The spread all_min ↔ all_max is the
frequency range the spring uncertainty alone can produce; the one-at-a-time
rows show which group matters.

Writes data/updating/envelope.json and envelope.csv.
"""

import argparse
import copy
import csv
import json
import os

import numpy as np

from aoir import paths
from aoir.updating import modal, objective, patcher
from aoir.updating import param_space as ps


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="envelope")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="PSO run whose springs are also evaluated")
    ap.add_argument("--kmin", type=float, default=None)
    ap.add_argument("--kmax", type=float, default=None)
    ap.add_argument("--groups", default=None, help="comma list (default: every support group)")
    ap.add_argument("--modes", type=int, default=None, help="modes computed (default pso n_modes)")
    a = ap.parse_args(argv)

    cfg = _load(a.config or paths.PSO_CONFIG)
    fea = _load(paths.FEA_BASIC)
    o = cfg["objective"]
    n_modes = a.modes or int(cfg["pso"].get("n_modes", 6))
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

    groups = cfg.get("support_groups", [])
    gnames = [g["name"] for g in groups]
    if a.groups:
        gnames = [g for g in a.groups.split(",") if g]
    # one K_trans parameter per (group, dof), enabled for this tool whatever the config says
    kparams = [p for p in cfg["parameters"]
               if p["kind"] == "K_trans" and p.get("select", {}).get("group") in gnames]
    for p in kparams:
        p["enabled"] = True
    have = {(p["select"]["group"], tuple(p["select"].get("dofs") or ())) for p in kparams}
    for g in gnames:                       # add missing UX / UY entries
        for d in ("UX", "UY"):
            if (g, (d,)) not in have:
                kparams.append({"name": f"K_{g}_{d}", "kind": "K_trans", "enabled": True,
                                "select": {"group": g, "dofs": [d]},
                                "min": 1e5, "max": 1e8})
    kparams = ps.bind_groups(kparams, groups, fea, log=None)
    kmin = a.kmin or min(float(p["min"]) for p in kparams)
    kmax = a.kmax or max(float(p["max"]) for p in kparams)

    # PSO run springs (only those this tool knows)
    run_vals = None
    if a.run:
        rd = a.run if os.path.isdir(a.run) else os.path.join(paths.UPDATING_DIR, a.run)
        log = _load(os.path.join(rd, "pso_log.json"))
        th = {t["name"]: float(t["value"]) for t in log["theta"]}
        run_vals = {p["name"]: th[p["name"]] for p in kparams if p["name"] in th}

    def evaluate(vals):
        params = [p for p in kparams if p["name"] in vals]
        res = modal.run(patcher.apply(fea, params, vals), n_modes, sensors,
                        release_i_factor=rif)
        e = objective.evaluate(res, o, meas if use_shapes else None,
                               baseline_shapes=baseline_shapes)
        return res, e

    allk = lambda v: {p["name"]: v for p in kparams}
    scen = [("model", {}), ("all_min", allk(kmin)), ("all_max", allk(kmax))]
    if run_vals:
        scen.append((f"run:{os.path.basename(os.path.normpath(a.run))}", run_vals))
    for g in gnames:
        names = [p["name"] for p in kparams if p["select"]["group"] == g]
        scen.append((f"{g}_min", {n: kmin for n in names}))
        scen.append((f"{g}_max", {n: kmax for n in names}))

    ids = [str(m["id"]) for m in o["modes"]]
    fm = [float(m["f_meas"]) for m in o["modes"]]
    rows, out = [], []
    print(f"[envelope] {len(kparams)} spring parameters on groups {gnames}; "
          f"bounds {kmin:.0e} .. {kmax:.0e} N/m; targets {ids} {fm}")
    for name, vals in scen:
        res, e = evaluate(vals)
        f_t = [None if f is None else round(float(f), 4) for f in e["f_model"]]
        mac_t = [round(float(m), 3) for m in e["mac"]]
        rec = {"scenario": name, "values": vals, "ok": bool(res.ok),
               "freqs": [round(float(f), 4) for f in res.freqs],
               "pairs": e["pairs"], "f_target": f_t, "mac": mac_t, "J": float(e["J"])}
        out.append(rec)
        row = {"scenario": name, "J": round(float(e["J"]), 4)}
        for i, t in enumerate(ids):
            row[f"f_{t}"] = f_t[i]
            row[f"df%_{t}"] = (None if f_t[i] is None else round(100 * (f_t[i] - fm[i]) / fm[i], 2))
            row[f"mac_{t}"] = mac_t[i]
        row.update({f"f{k + 1}": round(float(f), 3) for k, f in enumerate(res.freqs[:6])})
        rows.append(row)
        print(f"  {name:<14s} f1-4 " + " ".join(f"{float(f):.2f}" for f in res.freqs[:4]) +
              f"  J {e['J']:8.3f}  " +
              "  ".join(f"{t} {('—' if f_t[i] is None else f'{f_t[i]:.3f}')} "
                        f"({mac_t[i]:.2f})" for i, t in enumerate(ids)))

    lo = next(r for r in out if r["scenario"] == "all_min")
    hi = next(r for r in out if r["scenario"] == "all_max")
    rng = {t: [lo["f_target"][i], hi["f_target"][i]] for i, t in enumerate(ids)}
    print("  range all_min → all_max (paired; — = no FE mode within the pairing window): " +
          ", ".join(f"{t} {v[0] or '—'} → {v[1] or '—'}" for t, v in rng.items()))
    print(f"  first mode all_min → all_max: {lo['freqs'][0]} → {hi['freqs'][0]} Hz")

    od = paths.UPDATING_DIR
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "envelope.json"), "w", encoding="utf-8") as f:
        json.dump({"kmin": kmin, "kmax": kmax, "groups": gnames, "targets": ids,
                   "f_meas": fm, "range": rng, "scenarios": out}, f, indent=1)
    with open(os.path.join(od, "envelope.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> data/updating/envelope.json, envelope.csv")


if __name__ == "__main__":
    main()
