"""
pso_runner.py — model updating entry point.

    python -m aoir --case <name> pso [--config <pso_config.json>] [--no-plots]

Reads everything from the config (default <case>/updating/pso_config.json);
io.* and objective.oma_shapes paths are relative to the case folder.
Writes to io.out_dir:
    fea_updated.json    AO-IR with theta* applied  -> feeds any exporter
    pso_config.json     snapshot of the config actually used
    pso_log.json        history, best theta, freqs, MAC, errors
    plots/              convergence.png, frequencies.png, parameters.png

fea_basic.json is never modified. Nothing solver-specific is written here:
fea_updated.json is the AO-IR, and OpenSees/SAP2000/Midas exporters consume it
downstream exactly as they consume fea_basic.json.

Progress lines go to stdout unbuffered so the launcher can stream them.
"""

import argparse
import copy
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np



from aoir.updating import modal
from aoir.updating import objective
from aoir.updating import param_space as ps
from aoir.updating import patcher
from aoir.updating.pso_core import PSO


# ---------------------------------------------------------------------------
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def meas_shape_matrix(cfg: dict, sensors: list) -> np.ndarray:
    """
    config["mode_shapes"] = {"<mode_id>": {"<node_id>": [ux, uy, uz, ...]}}
    -> (n_meas, n_sensor_dof), rows aligned with objective.modes.

    Missing entries are zero: MAC then simply ignores that DOF's contribution
    rather than inventing a value.
    """
    modes = cfg["objective"]["modes"]
    ms = cfg.get("mode_shapes", {})
    out = np.zeros((len(modes), len(sensors)), dtype=float)
    for j, m in enumerate(modes):
        entry = ms.get(str(m["id"]), {})
        for k, (nid, dof) in enumerate(sensors):
            vec = entry.get(str(nid))
            if vec is not None and dof < len(vec):
                out[j, k] = float(vec[dof])
    return out


def check(cfg: dict, fea: dict, params: list, sensors: list) -> list:
    errs = ps.validate(params, fea)
    o = cfg["objective"]

    if not [p for p in params if p.get("enabled")]:
        errs.append("no parameters enabled")
    if not o.get("modes"):
        errs.append("no measured modes")
    if float(o.get("eps_f", 0)) <= 0:
        errs.append("eps_f must be > 0")

    if o.get("use_mode_shapes"):
        if float(o.get("eps_mac", 0)) <= 0:
            errs.append("eps_mac must be > 0")
        if not o.get("oma_shapes"):
            if not sensors:
                errs.append("use_mode_shapes is on but sensor_config has no sensors")
            if not cfg.get("mode_shapes"):
                errs.append("use_mode_shapes is on but no measured mode shapes given")

    n_modes = int(cfg["pso"].get("n_modes", 6))
    if o.get("modes") and len(o["modes"]) > n_modes:
        errs.append(f"{len(o['modes'])} measured modes but only {n_modes} "
                    f"computed — raise pso.n_modes")

    node_ids = {int(n["node_id"]) for n in fea["nodes"]}
    for sn in sensors:
        if isinstance(sn, dict):        # OMA channel: nodes resolved from fea
            continue
        nid = sn[0]
        if nid not in node_ids:
            errs.append(f"sensor node {nid} not in model")
    return errs


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="PSO model updating")
    ap.add_argument("--config", default=None,
                    help="default: <case>/updating/pso_config.json")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    from aoir import paths
    args.config = args.config or paths.PSO_CONFIG
    cfg = load_config(args.config)
    io = cfg["io"]

    # io / oma_shapes paths in the config are relative to the case folder
    _resolve = paths.resolve
    io = {k: _resolve(v) for k, v in io.items()}

    fea_path = io["fea_basic"]
    out_dir = io["out_dir"]
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print(f"[PSO] config     : {args.config}", flush=True)
    print(f"[PSO] fea_basic  : {fea_path}", flush=True)
    print(f"[PSO] out_dir    : {out_dir}", flush=True)

    with open(fea_path, "r", encoding="utf-8") as f:
        fea = json.load(f)

    # -- guard: brace_eff_area must be 1.0 in loads.json ---------------------
    # patcher.apply does element["Area"] *= alpha, which is correct only when
    # element["Area"] is the GROSS area — i.e. loads.json applied no reduction.
    # A non-unity factor there would compound with the PSO multiplier and the
    # search over [lo, hi] would silently explore [lo*f, hi*f].
    _loads_path = io.get("loads")
    if _loads_path and os.path.isfile(_loads_path):
        try:
            with open(_loads_path, "r", encoding="utf-8") as f:
                _loads = json.load(f)
            _bef = _loads.get("brace_eff_area", {}) or {}
            _bad = {k: v for k, v in _bef.items() if abs(float(v) - 1.0) > 1e-9}
            if _bad:
                print("[PSO] ERROR: brace_eff_area != 1.0 in loads.json for "
                      f"{list(_bad)}. PSO area multipliers would compound with "
                      "these. Set them to 1.0 (the reduction becomes the "
                      "identified EA_scale parameter instead).", flush=True)
                raise SystemExit(1)
        except SystemExit:
            raise
        except Exception as _exc:
            print(f"[PSO] WARNING: could not check brace_eff_area: {_exc}",
                  flush=True)

    sensors = []
    if io.get("sensor_config") and os.path.isfile(io["sensor_config"]):
        with open(io["sensor_config"], "r", encoding="utf-8") as f:
            sensors = modal.parse_sensors(json.load(f))

    # -- OMA shapes (objective.oma_shapes): channels between nodes, any dir ---
    oma = None
    if cfg["objective"].get("oma_shapes"):
        _op = _resolve(cfg["objective"]["oma_shapes"])
        with open(_op, "r", encoding="utf-8") as f:
            oma = json.load(f)
        sensors = modal.oma_channels(
            fea, oma, float(cfg["objective"].get("sensor_tol_xy", 0.6)))
        print(f"[PSO] oma_shapes : {_op}  ({len(sensors)} channels)", flush=True)

    # support groups: rule -> node ids of THIS fea_basic.json (config keeps rule)
    params = ps.bind_groups(cfg["parameters"], cfg.get("support_groups", []),
                            fea, log=lambda m: print("[PSO] " + m, flush=True)) \
        if cfg.get("support_groups") else cfg["parameters"]
    errs = check(cfg, fea, params, sensors)
    if errs:
        print("\n[PSO] configuration errors:", flush=True)
        for e in errs:
            print(f"  x  {e}", flush=True)
        raise SystemExit(1)

    space = ps.ParamSpace(params)
    o = cfg["objective"]
    p = cfg["pso"]
    n_modes = int(p.get("n_modes", 6))
    rif = cfg.get("model", {}).get("release_i_factor", None)
    if rif is not None:
        rif = float(rif)

    if oma is not None and o.get("use_mode_shapes"):
        meas_shapes, _ids = modal.oma_targets(
            oma, o["modes"], log=lambda m: print("[PSO] " + m, flush=True))
    else:
        meas_shapes = meas_shape_matrix(cfg, sensors) if o.get("use_mode_shapes") else None
    f_meas = [m["f_meas"] for m in o["modes"]]

    print(f"[PSO] parameters : {space.ndim} active — {', '.join(space.names)}",
          flush=True)
    print(f"[PSO] measured   : {f_meas} Hz", flush=True)
    print(f"[PSO] shapes     : {'on' if o.get('use_mode_shapes') else 'off'}"
          f"  sensors={len(sensors)}  pairing={o.get('pairing')}", flush=True)
    print(f"[PSO] swarm      : {p['n_particles']} particles x "
          f"{p['n_iterations']} iters  w={p['w']} c1={p['c1']} c2={p['c2']}",
          flush=True)
    print("-" * 68, flush=True)

    # -- baseline ------------------------------------------------------------
    base_vals = space.baseline()
    # -- mac_baseline pairing: reference shapes from the untouched model ------
    # Computed here (option B) rather than read from a file, so the reference
    # always matches the exact model being calibrated. The masters carry each
    # floor's rigid-body plan motion; measured target j is matched to baseline
    # branch j by shape, robust to eigenvalue crossings during the search.
    baseline_shapes = None
    mac_sensors = sensors
    if o.get("pairing") == "mac_baseline":
        mac_sensors = modal.master_sensors(fea)
        r_ref = modal.run(fea, n_modes, mac_sensors, release_i_factor=rif)
        if not r_ref.ok:
            print("[PSO] ERROR: baseline modal run failed — cannot build "
                  "mac_baseline reference shapes.", flush=True)
            raise SystemExit(1)
        n_branch = len(o["modes"])
        baseline_shapes = r_ref.shapes[:n_branch, :]
        print(f"[PSO] mac_baseline: reference shapes from {len(mac_sensors)} "
              f"master DOFs, {n_branch} branches", flush=True)

    r_base = modal.run(fea, n_modes, mac_sensors, release_i_factor=rif)
    e_base = objective.evaluate(r_base, o, meas_shapes,
                                baseline_shapes=baseline_shapes)
    print(f"[PSO] baseline   : {np.round(r_base.freqs, 4).tolist()} Hz  "
          f"J={e_base['J']:.4e}", flush=True)

    if e_base.get("unpaired"):
        print(f"[PSO] WARNING    : measured mode(s) {e_base['unpaired']} could "
              f"not be paired at all (fewer model modes than measured).",
              flush=True)
    for s in e_base.get("suspect", []):
        print(f"[PSO] WARNING    : measured mode {s['id']} ({s['f_meas']:.3f} Hz) "
              f"paired to {s['f_model']:.3f} Hz — {s['dev_pct']:.1f}% off.",
              flush=True)
    if e_base.get("suspect"):
        print(f"[PSO]              The baseline has no counterpart for these. "
              f"Their residual dominates J and no", flush=True)
        print(f"[PSO]              parameter can reduce it — the swarm will "
              f"drift to a bound. Set q = 0, or", flush=True)
        print(f"[PSO]              explain the mode in the model first.",
              flush=True)
    print("-" * 68, flush=True)

    # -- objective -----------------------------------------------------------
    n_eval = [0]
    n_fail = [0]
    # pairing diagnostics over ALL evaluations (R2.4): per target, how often
    # the runner-up candidate was within ambiguity_gap of the paired one
    n_amb = [0] * len(o["modes"])
    n_det = [0]

    def f_obj(x):  # noqa: E306
        n_eval[0] += 1
        vals = space.decode(x)
        res = modal.run(patcher.apply(fea, params, vals), n_modes, mac_sensors,
                        release_i_factor=rif)
        if not res.ok:
            n_fail[0] += 1
        e = objective.evaluate(res, o, meas_shapes, baseline_shapes=baseline_shapes)
        if e.get("pair_detail"):
            n_det[0] += 1
            for j, d in enumerate(e["pair_detail"]):
                n_amb[j] += int(d["ambiguous"])
        return e["J"]

    # -- run -----------------------------------------------------------------
    history = []
    freq_hist = []
    pair_hist = []          # global best, per iteration: pairs + MAC gap per target
    stall = int(p.get("stall_iters", 0) or 0)
    tol = float(p.get("tol", 0.0) or 0.0)
    # stall test: J_best changed by less than stall_rel_tol (relative) over the
    # last stall_iters iterations. None (default) keeps the original test,
    # an absolute change < 1e-14 (i.e. "no change at all").
    stall_rel = p.get("stall_rel_tol")
    stall_rel = None if stall_rel in (None, "", 0) else float(stall_rel)
    stop_reason = ["max_iterations"]
    last_pos = [None]       # global best position at the latest iteration
    t0 = time.time()

    def cb(it, val, pos):
        history.append(val)
        last_pos[0] = pos
        # Per-iteration paired frequencies for the per-mode convergence plot.
        _r = modal.run(patcher.apply(fea, params, space.decode(pos)),
                       n_modes, mac_sensors, release_i_factor=rif)
        _e = objective.evaluate(_r, o, meas_shapes,
                                baseline_shapes=baseline_shapes)
        freq_hist.append([None if f is None else float(f)
                          for f in _e["f_model"]])
        pair_hist.append({"pairs": _e["pairs"],
                          "detail": _e.get("pair_detail")})
        if (it + 1) % 5 == 0 or it == 0:
            vals = space.decode(pos)
            s = "  ".join(f"{k}={v:.4g}" for k, v in vals.items()
                          if k in space.names)
            print(f"  [{it+1:4d}/{p['n_iterations']}]  J={val:.6e}   {s}",
                  flush=True)
        if stall and len(history) > stall:
            recent = history[-stall:]
            d = abs(recent[0] - recent[-1])
            if (d < 1e-14) if stall_rel is None else (d <= stall_rel * max(abs(recent[-1]), 1e-300)):
                stop_reason[0] = "stall"
                raise StopIteration

    try:
        best, val, _ = PSO(n_particles=int(p["n_particles"]),
                           bounds=space.bounds(),
                           w=float(p["w"]), c1=float(p["c1"]),
                           c2=float(p["c2"]),
                           seed=int(p.get("seed", 0))).run(
            f_obj, n_iter=int(p["n_iterations"]), conv_tol=tol, callback=cb)
    except StopIteration:
        # the swarm's global best at the stall iteration IS the result
        print(f"[PSO] stopped: no improvement in {stall} iterations", flush=True)
        best, val = last_pos[0], history[-1] if history else float("inf")

    dt = time.time() - t0
    if stop_reason[0] == "max_iterations" and tol > 0 and history and history[-1] < tol:
        stop_reason[0] = "target_J"

    if best is None:
        print("[PSO] no result — aborting", flush=True)
        raise SystemExit(1)

    # -- best ----------------------------------------------------------------
    theta = space.decode(best)
    fea_upd = patcher.apply(fea, params, theta)
    r_best = modal.run(fea_upd, n_modes, mac_sensors, release_i_factor=rif)
    e_best = objective.evaluate(r_best, o, meas_shapes,
                                baseline_shapes=baseline_shapes)

    print("\n" + "=" * 68, flush=True)
    print(f"[PSO] done: {n_eval[0]} evals in {dt:.1f}s "
          f"({dt/max(n_eval[0],1)*1000:.1f} ms/eval), {n_fail[0]} failed",
          flush=True)
    print(f"  J  {e_base['J']:.4e}  ->  {e_best['J']:.4e}", flush=True)
    print(f"  {'mode':>4} {'meas':>9} {'baseline':>9} {'updated':>9} "
          f"{'err%':>8} {'MAC':>6} {'FE':>4}", flush=True)
    for j, m in enumerate(o["modes"]):
        fb = e_base["f_model"][j]
        fu = e_best["f_model"][j]
        err = (fu - m["f_meas"]) / m["f_meas"] * 100 if fu else float("nan")
        mc = e_best["mac"][j]
        print(f"  {m['id']:>4} {m['f_meas']:>9.4f} "
              f"{(fb if fb else float('nan')):>9.4f} "
              f"{(fu if fu else float('nan')):>9.4f} "
              f"{err:>8.3f} {mc:>6.3f} "
              f"{'-' if e_best['pairs'][j] is None else e_best['pairs'][j] + 1:>4}",
              flush=True)
    # stopping report (R2 minor 3): what was configured and what actually stopped it
    def _rel_change(k):
        if len(history) <= k:
            return None
        a, b = history[-1 - k], history[-1]
        return round(abs(a - b) / max(abs(b), 1e-300), 8)
    _last_impr = max((i for i in range(1, len(history)) if history[i] < history[i - 1]),
                     default=0)
    stopping = {
        "stopped_by": stop_reason[0],
        "iterations_run": len(history),
        "max_iterations": int(p["n_iterations"]),
        "n_particles": int(p["n_particles"]),
        "evaluations": n_eval[0],
        "target_J": {"tol": tol, "rule": "stop when J_best < tol (0 = off)",
                     "active": tol > 0},
        "stall": {"stall_iters": stall,
                  "rule": ("off" if not stall else
                           (f"stop when |dJ_best| over the last {stall} iterations < 1e-14"
                            if stall_rel is None else
                            f"stop when |dJ_best|/J_best over the last {stall} iterations "
                            f"<= {stall_rel:g}"))},
        "last_improvement_iteration": _last_impr + 1 if history else None,
        "rel_change_last_5": _rel_change(5),
        "rel_change_last_10": _rel_change(10),
    }
    print(f"\n  stopping: {stopping['stopped_by']} after {stopping['iterations_run']}/"
          f"{stopping['max_iterations']} iterations ({stopping['evaluations']} evaluations); "
          f"target J<{tol:g} {'on' if tol > 0 else 'off'}, stall: {stopping['stall']['rule']}",
          flush=True)
    print(f"            last improvement at iteration {stopping['last_improvement_iteration']}; "
          f"relative J change over last 5 / 10 iterations: "
          f"{stopping['rel_change_last_5']} / {stopping['rel_change_last_10']}", flush=True)

    # pairing report (R2.4)
    amb_gap = float(o.get("ambiguity_gap", 0.05))
    pairing_report = {
        "method": o.get("pairing", "mac"),
        "one_to_one": True,
        "tie_break_gap": o.get("tie_break_gap"),
        "ambiguity_gap": amb_gap,
        "n_evaluations_with_detail": n_det[0],
        "ambiguous_share": {str(m["id"]): (round(n_amb[j] / n_det[0], 4) if n_det[0] else None)
                            for j, m in enumerate(o["modes"])},
        "final": e_best.get("pair_detail"),
        "pair_changes": sum(1 for a, b in zip(pair_hist, pair_hist[1:])
                            if a["pairs"] != b["pairs"]),
    }
    if e_best.get("pair_detail"):
        print(f"\n  pairing ({pairing_report['method']}, one-to-one"
              + (f", tie-break {o.get('tie_break_gap')}" if o.get("tie_break_gap") else "")
              + f"): runner-up within {amb_gap:g} of the paired MAC =", flush=True)
        for j, m in enumerate(o["modes"]):
            d = e_best["pair_detail"][j]
            sh = pairing_report["ambiguous_share"][str(m["id"])]
            print(f"    {m['id']:>4}  FE {('-' if d['pair'] is None else d['pair'] + 1):>2} "
                  f"MAC {d['mac']:.3f}  runner-up FE "
                  f"{('-' if d['runner_up'] is None else d['runner_up'] + 1):>2} "
                  f"{d['runner_mac']:.3f}  gap {d['gap']:+.3f}"
                  f"{'  AMBIGUOUS' if d['ambiguous'] else ''}"
                  + (f"   ambiguous in {sh * 100:.0f}% of evaluations" if sh is not None else ""),
                  flush=True)
        print(f"    best-particle pairing changed {pairing_report['pair_changes']} times "
              f"over {len(pair_hist)} iterations", flush=True)

    print("\n  theta*:", flush=True)
    for row in patcher.summarize(params, theta):
        tag = "" if not row["fixed"] else "  (fixed)"
        print(f"    {row['name']:28s} {row['kind']:9s} "
              f"{row['value']:.6g}{tag}", flush=True)
    print("=" * 68, flush=True)

    # -- outputs -------------------------------------------------------------
    upd_path = os.path.join(out_dir, "fea_updated.json")
    with open(upd_path, "w", encoding="utf-8") as f:
        json.dump(fea_upd, f, indent=2)
    print(f"\n[PSO] fea_updated.json -> {upd_path}", flush=True)
    print("[PSO] fea_basic.json untouched", flush=True)

    snap = os.path.join(out_dir, "pso_config.json")
    if os.path.abspath(snap) != os.path.abspath(args.config):
        shutil.copy2(args.config, snap)

    log = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_id": cfg.get("model_id", ""),
        "fea_basic": fea_path,
        "elapsed_s": round(dt, 2),
        "n_evaluations": n_eval[0],
        "n_failed": n_fail[0],
        "solver": r_best.solver,
        "n_modes": n_modes,
        "release_i_factor": rif,
        "pso": p,
        "objective": o,
        "sensors": [modal.sensor_label(sn) for sn in sensors],
        "measured_freqs": f_meas,
        "baseline": {"freqs": np.round(r_base.freqs, 6).tolist(),
                     "J": e_base["J"], "paired": e_base["f_model"],
                     "mac": e_base["mac"], "pairs": e_base["pairs"]},
        "updated": {"freqs": np.round(r_best.freqs, 6).tolist(),
                    "J": e_best["J"], "paired": e_best["f_model"],
                    "mac": e_best["mac"], "pairs": e_best["pairs"]},
        "theta": patcher.summarize(params, theta),
        "history": [float(h) for h in history],
        "freq_history": freq_hist,
        "stopping": stopping,
        "pairing": pairing_report,
        "pair_history": pair_hist,
    }
    log_path = os.path.join(out_dir, "pso_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"[PSO] pso_log.json     -> {log_path}", flush=True)

    if not args.no_plots:
        try:
            from aoir.updating.plot_results import save_all_plots
            save_all_plots(log, plots_dir)
            print(f"[PSO] plots            -> {plots_dir}", flush=True)
        except Exception as exc:
            print(f"[PSO] plots skipped: {exc}", flush=True)

    print("\n[PSO] Done.", flush=True)


if __name__ == "__main__":
    main()
