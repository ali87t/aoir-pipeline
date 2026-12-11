"""
families.py — PSO solution families and an explicit selection rule (R2.5).

    python -m aoir --case <name> families [RUN_DIR ...] [--selection min_J_plausible]
                                          [--dup-mac 0.8] [--range-margin 0.0]
                                          [--conv-window 5] [--conv-tol 1e-3]

Reads every PSO run (default: each data/updating/<run>/ holding a pso_log.json),
re-evaluates its identified parameters on the case model and reports, per run
and per family:

  J (logged and re-evaluated), frequency errors, MAC of the paired modes, the
  full MAC matrix FE x measured (excluded targets included), convergence, and a
  plausibility check.

Family     = runs with the same pairing signature (which FE mode is paired to each
             measured mode). Parameter spread is reported inside each family.
Converged  = J changed by less than --conv-tol (relative) over the last
             --conv-window iterations.
Plausible  = no UNPAIRED FE mode inside the measured frequency range
             [min f_meas, max f_meas] x (1 -/+ range_margin) has MAC >= dup_mac
             with a measured shape while lying more than close_sep (relative)
             from that measured frequency: such a mode is a spurious duplicate
             of an observed shape that the measurements do not show, and J —
             which scores only the paired modes — cannot see it. A duplicate
             within close_sep is a close pair the sensor set cannot separate:
             reported (shape ambiguity, see the PSO pairing report), not rejected.
Selection  = among converged runs:
             min_J            lowest J
             min_J_plausible  lowest J among the plausible ones (default)

Writes data/updating/families.json and families.csv.
Rule settings may also be given in pso_config.json "selection":
  {"rule": "min_J_plausible", "dup_mac": 0.8, "range_margin": 0.0,
   "close_sep": 0.10, "conv_window": 5, "conv_tol": 1e-3}
"""

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

from aoir import paths
from aoir.updating import modal, objective, patcher
from aoir.updating import param_space as ps

DEFAULTS = {"rule": "min_J_plausible", "dup_mac": 0.8, "range_margin": 0.0,
            "close_sep": 0.10, "conv_window": 5, "conv_tol": 1e-3}


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def converged(history, window, tol):
    if len(history) <= window:
        return False
    a, b = float(history[-1 - window]), float(history[-1])
    return abs(a - b) <= tol * max(abs(b), 1e-300)


def plausibility(freqs, pairs, M_all, f_meas, dup_mac, margin, close_sep):
    """unpaired FE modes inside the measured range whose MAC with a measured
    shape reaches dup_mac -> (spurious, close_pairs), each a list of
    {fe, f, target, mac, sep}; spurious when farther than close_sep from the
    measured frequency of that shape."""
    lo, hi = min(f_meas) * (1 - margin), max(f_meas) * (1 + margin)
    paired = {p for p in pairs if p is not None}
    spurious, close = [], []
    for k, f in enumerate(freqs):
        if k in paired or not (lo <= f <= hi) or M_all is None:
            continue
        j = int(np.argmax(M_all[k]))
        if M_all[k, j] >= dup_mac:
            sep = abs(f / f_meas[j] - 1.0)
            rec = {"fe": k + 1, "f": round(float(f), 4), "target": j,
                   "mac": round(float(M_all[k, j]), 3), "sep": round(float(sep), 3)}
            (spurious if sep > close_sep else close).append(rec)
    return spurious, close


def main(argv=None):
    ap = argparse.ArgumentParser(prog="families")
    ap.add_argument("runs", nargs="*", help="run folders (default: data/updating/*/)")
    ap.add_argument("--config", default=None, help="pso_config.json (default: case)")
    ap.add_argument("--selection", choices=["min_J", "min_J_plausible"], default=None)
    ap.add_argument("--dup-mac", type=float, default=None)
    ap.add_argument("--range-margin", type=float, default=None)
    ap.add_argument("--close-sep", type=float, default=None)
    ap.add_argument("--conv-window", type=int, default=None)
    ap.add_argument("--conv-tol", type=float, default=None)
    a = ap.parse_args(argv)

    cfg = _load(a.config or paths.PSO_CONFIG)
    sel = dict(DEFAULTS)
    sel.update(cfg.get("selection") or {})
    for k, v in (("rule", a.selection), ("dup_mac", a.dup_mac),
                 ("range_margin", a.range_margin), ("close_sep", a.close_sep),
                 ("conv_window", a.conv_window),
                 ("conv_tol", a.conv_tol)):
        if v is not None:
            sel[k] = v

    io = {k: paths.resolve(v) for k, v in cfg["io"].items()}
    fea = _load(io["fea_basic"])
    o = cfg["objective"]
    n_modes = int(cfg["pso"].get("n_modes", 6))
    rif = cfg.get("model", {}).get("release_i_factor")
    rif = None if rif is None else float(rif)
    ids = [str(m["id"]) for m in o["modes"]]
    f_meas = [float(m["f_meas"]) for m in o["modes"]]

    sensors, meas_all = [], None
    if o.get("oma_shapes"):
        oma = _load(paths.resolve(o["oma_shapes"]))
        sensors = modal.oma_channels(fea, oma, float(o.get("sensor_tol_xy", 0.6)))
        meas_all, _ = modal.oma_targets(oma, o["modes"])
    meas_obj = meas_all if o.get("use_mode_shapes") else None
    params = ps.bind_groups(cfg["parameters"], cfg.get("support_groups", []), fea,
                            log=lambda m: None) if cfg.get("support_groups") else cfg["parameters"]

    baseline_shapes = None
    if o.get("pairing") == "mac_baseline":
        mac_sensors = modal.master_sensors(fea)
        r_ref = modal.run(fea, n_modes, mac_sensors, release_i_factor=rif)
        baseline_shapes = r_ref.shapes[:len(o["modes"]), :]
        sensors = mac_sensors

    runs = a.runs or sorted(d for d in glob.glob(os.path.join(paths.UPDATING_DIR, "*"))
                            if os.path.isfile(os.path.join(d, "pso_log.json")))
    if not runs:
        sys.exit(f"[families] no runs with pso_log.json under {paths.UPDATING_DIR}")

    rows = []
    for d in runs:
        log = _load(os.path.join(d, "pso_log.json"))
        vals = {t["name"]: t["value"] for t in log["theta"]}
        res = modal.run(patcher.apply(fea, params, vals), n_modes, sensors,
                        release_i_factor=rif)
        e = objective.evaluate(res, o, meas_obj, baseline_shapes=baseline_shapes)
        M_all = (objective.mac_matrix(res.shapes, meas_all)
                 if (meas_all is not None and res.ok and res.shapes is not None
                     and np.size(res.shapes)) else None)
        conv = converged(log.get("history", []), int(sel["conv_window"]), float(sel["conv_tol"]))
        dup, close = plausibility(res.freqs, e["pairs"], M_all, f_meas,
                                  float(sel["dup_mac"]), float(sel["range_margin"]),
                                  float(sel["close_sep"]))
        p = log.get("pso", {})
        rows.append({
            "run": os.path.basename(os.path.normpath(d)),
            "budget": f"{p.get('n_particles', '?')}x{p.get('n_iterations', '?')}",
            "seed": p.get("seed"),
            "J_log": round(float(log["updated"]["J"]), 6),
            "J": round(float(e["J"]), 6),
            "signature": "/".join("-" if x is None else str(x + 1) for x in e["pairs"]),
            "pairs": e["pairs"],
            "f_err_pct": [None if fm is None else round(100 * (fm / f - 1), 2)
                          for fm, f in zip(e["f_model"], f_meas)],
            "mac": [None if (m is None or (isinstance(m, float) and math.isnan(m)))
                    else round(float(m), 3) for m in e["mac"]],
            "converged": conv,
            "plausible": not dup,
            "spurious": dup,
            "close_pairs": close,
            "theta": vals,
            "freqs": [round(float(f), 4) for f in res.freqs],
            "mac_all": None if M_all is None else np.round(M_all, 3).tolist(),
        })

    # families by pairing signature
    fam = {}
    for r in rows:
        fam.setdefault(r["signature"], []).append(r)
    families = []
    for k, (sig, rs) in enumerate(sorted(fam.items(), key=lambda kv: min(r["J"] for r in kv[1]))):
        names = sorted({n for r in rs for n in r["theta"]})
        spread = {}
        for n in names:
            v = [r["theta"][n] for r in rs if n in r["theta"]]
            spread[n] = {"min": min(v), "max": max(v),
                         "log10_range": round(math.log10(max(v) / min(v)), 3)
                         if min(v) > 0 else None}
        for r in rs:
            r["family"] = k + 1
        families.append({"family": k + 1, "signature": sig,
                         "runs": [r["run"] for r in rs],
                         "J_min": min(r["J"] for r in rs), "J_max": max(r["J"] for r in rs),
                         "converged_runs": [r["run"] for r in rs if r["converged"]],
                         "plausible": all(r["plausible"] for r in rs),
                         "theta_spread": spread})

    pool = [r for r in rows if r["converged"]] or rows
    cand = pool if sel["rule"] == "min_J" else [r for r in pool if r["plausible"]]
    chosen = min(cand, key=lambda r: r["J"]) if cand else None

    out_dir = paths.UPDATING_DIR
    with open(os.path.join(out_dir, "families.json"), "w", encoding="utf-8") as f:
        json.dump({"selection": sel, "targets": ids, "f_meas": f_meas,
                   "measured_range_hz": [min(f_meas) * (1 - sel["range_margin"]),
                                         max(f_meas) * (1 + sel["range_margin"])],
                   "chosen": chosen["run"] if chosen else None,
                   "families": families, "runs": rows}, f, indent=1)
    with open(os.path.join(out_dir, "families.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "family", "budget", "seed", "J_log", "J", "converged", "plausible",
                    "signature"] + [f"err_{i}_pct" for i in ids] + [f"mac_{i}" for i in ids]
                   + sorted(rows[0]["theta"]))
        for r in rows:
            w.writerow([r["run"], r["family"], r["budget"], r["seed"], r["J_log"], r["J"],
                        r["converged"], r["plausible"], r["signature"]] + r["f_err_pct"]
                       + r["mac"] + [r["theta"][n] for n in sorted(r["theta"])])

    # console
    print(f"[families] {len(rows)} runs, {len(families)} families "
          f"(by pairing signature FE per target {'/'.join(ids)})")
    print(f"  plausibility: no unpaired FE mode in {min(f_meas):.3f}-{max(f_meas):.3f} Hz "
          f"(margin {sel['range_margin']:g}) with MAC >= {sel['dup_mac']:g} to a measured shape "
          f"farther than {sel['close_sep'] * 100:.0f}% from its frequency"
          + ("" if meas_all is not None else
             "\n  (no measured shapes in this case: plausibility cannot be checked, all runs pass)"))
    print(f"\n {'run':8s} fam {'budget':7s} {'J':>8s} {'conv':>4s} {'plaus':>5s}  "
          f"{'pairs':10s} " + " ".join(f"{'err' + i:>7s}" for i in ids)
          + " " + " ".join(f"{'MAC' + i:>6s}" for i in ids))
    for r in sorted(rows, key=lambda r: (r["family"], r["J"])):
        print(f" {r['run']:8s} {r['family']:3d} {r['budget']:7s} {r['J']:8.4f} "
              f"{'yes' if r['converged'] else 'no':>4s} {'yes' if r['plausible'] else 'NO':>5s}  "
              f"{r['signature']:10s} "
              + " ".join(f"{'' if x is None else f'{x:+.2f}':>7s}" for x in r["f_err_pct"]) + " "
              + " ".join(f"{'' if x is None else f'{x:.3f}':>6s}" for x in r["mac"]))
        for s in r["spurious"]:
            print(f"          ! FE{s['fe']} {s['f']:.3f} Hz unpaired, MAC {s['mac']:.2f} with "
                  f"target {ids[s['target']]} ({s['sep'] * 100:.0f}% away) -> spurious duplicate")
        for s in r["close_pairs"]:
            print(f"          ~ FE{s['fe']} {s['f']:.3f} Hz unpaired, MAC {s['mac']:.2f} with "
                  f"target {ids[s['target']]} ({s['sep'] * 100:.0f}% away) -> close pair (shape-ambiguous)")
        if abs(r["J"] - r["J_log"]) > 1e-3 * max(r["J_log"], 1e-12):
            print(f"          note: logged J {r['J_log']:.4f} (re-evaluated on this model)")
    print("\n families:")
    for fm in families:
        wide = [n for n, s in fm["theta_spread"].items()
                if s["log10_range"] is not None and s["log10_range"] > 0.3]
        print(f"  {fm['family']}: pairs {fm['signature']}  runs {', '.join(fm['runs'])}  "
              f"J {fm['J_min']:.3f}-{fm['J_max']:.3f}  "
              f"{'plausible' if fm['plausible'] else 'NOT plausible'}"
              + (f"  (parameters spread > x2 within family: {', '.join(wide)})" if wide else ""))
    pick = (f"{chosen['run']} (J {chosen['J']:.4f}, family {chosen['family']})"
            if chosen else "none")
    print(f"\n selection rule '{sel['rule']}' among "
          f"{'converged' if any(r['converged'] for r in rows) else 'all'} runs -> {pick}")
    print(f"\n-> {os.path.join(out_dir, 'families.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
