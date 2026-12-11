"""
sensitivity.py — per-parameter modal sensitivity for model updating.

    python -m aoir --case <name> sensitivity [--config <pso_config.json>]

For each candidate parameter it perturbs that parameter alone (all others at
their nominal / baseline value) and records how each measured-mode frequency
responds. The output answers the question the PSO runs could only hint at:

    which parameter moves which mode, and can any parameter move one target
    mode WITHOUT also moving the others?

If no parameter has leverage on a residual mode, that residual is not a
calibration problem — it is model form, and the record here is the evidence.

Reads the parameter list, targets and paths from the same pso_config.json the
updating uses, so it always probes exactly the parameters that are available
to the optimiser. Pairing is by mac_baseline (baseline shapes computed once),
so a mode is tracked by its shape as its frequency moves — the same logic the
objective uses.

Output:
    - a table to stdout (param x mode, percent change per unit perturbation)
    - sensitivity.csv  in the out_dir
    - sensitivity.png  heatmap in out_dir/plots
"""

import argparse
import json
import os
import sys

import numpy as np



from aoir.updating import modal
from aoir.updating import objective
from aoir.updating import param_space as ps
from aoir.updating import patcher


# ---------------------------------------------------------------------------
def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


MEAS = None          # OMA target shapes when objective.oma_shapes is set


def paired_freqs(fea, params, vals, n_modes, rif, mac_sensors,
                 baseline_shapes, obj):
    """Frequencies of the model at `vals`, ordered by measured-mode branch via
    mac_baseline pairing. Missing pairs come back as nan."""
    res = modal.run(patcher.apply(fea, params, vals), n_modes, mac_sensors,
                    release_i_factor=rif)
    e = objective.evaluate(res, obj, MEAS, baseline_shapes=baseline_shapes)
    return np.array([np.nan if f is None else float(f)
                     for f in e["f_model"]], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="default: <case>/updating/pso_config.json")
    ap.add_argument("--rel", type=float, default=0.20,
                    help="relative perturbation for scale params (default 0.20)")
    ap.add_argument("--eta-abs", type=float, default=0.20,
                    help="absolute perturbation for eta params (default 0.20). "
                         "eta sensitivity must be measured around a non-zero "
                         "value, not as a fraction of a near-zero nominal.")
    args = ap.parse_args()

    from aoir import paths
    cfg = load(args.config or paths.PSO_CONFIG)
    io = {k: paths.resolve(v) for k, v in cfg["io"].items()}
    fea = load(io["fea_basic"])
    out_dir = io["out_dir"]
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    rif = cfg.get("model", {}).get("release_i_factor", None)
    if rif is not None:
        rif = float(rif)

    p = cfg["pso"]
    n_modes = int(p.get("n_modes", 8))
    obj = cfg["objective"]
    modes = obj["modes"]
    all_params = cfg["parameters"]
    if cfg.get("support_groups"):
        all_params = ps.bind_groups(all_params, cfg["support_groups"], fea,
                                    log=print)

    # OMA targets: pair by MAC against the measured shapes (same as the run)
    global MEAS
    if obj.get("oma_shapes"):
        with open(paths.resolve(obj["oma_shapes"]), "r", encoding="utf-8") as f:
            oma = json.load(f)
        mac_sensors = modal.oma_channels(fea, oma,
                                         float(obj.get("sensor_tol_xy", 0.6)))
        MEAS, _ = modal.oma_targets(oma, modes, log=print)
        obj = dict(obj, use_mode_shapes=True, pairing="mac")
        print(f"pairing: MAC vs OMA shapes ({len(mac_sensors)} channels)")
    else:
        # baseline shapes for mac_baseline pairing (option B: from the model)
        mac_sensors = modal.master_sensors(fea)
    r_ref = modal.run(fea, n_modes, mac_sensors, release_i_factor=rif)
    if not r_ref.ok:
        print("baseline modal run failed:", r_ref.error)
        raise SystemExit(1)
    baseline_shapes = r_ref.shapes[:len(modes), :]

    # nominal frequencies (paired)
    f0 = paired_freqs(fea, [], {}, n_modes, rif, mac_sensors,
                      baseline_shapes, obj)
    print("nominal paired freqs:",
          [None if np.isnan(x) else round(x, 4) for x in f0])
    print()

    # probe every parameter that has a defined perturbation
    rows = []          # (name, kind, [dfi/f0 % per mode], note)
    for prm in all_params:
        name = prm["name"]
        kind = prm["kind"]
        nominal = ps.KIND_DEFAULT.get(kind, 1.0)

        if kind in ("E_scale", "EA_scale", "I_scale", "rho_scale"):
            lo = nominal * (1 - args.rel)
            hi = nominal * (1 + args.rel)
            unit = f"±{args.rel:.0%}"
        elif kind in ("K_rot_eta",):
            # measure around a non-zero eta, absolute step
            lo = max(0.0, args.eta_abs - args.eta_abs)      # = 0
            hi = args.eta_abs + args.eta_abs                # = 2*eta_abs
            lo, hi = args.eta_abs * 0.5, args.eta_abs * 1.5
            unit = f"eta {args.eta_abs}±50%"
        elif kind in ("K_rot", "K_trans"):
            # log-ish: perturb by a decade around a mid value
            if prm["select"].get("group") is not None:
                # group springs: one decade centred on init (or authored k)
                mid = prm.get("init") or ps.current_k_trans(
                    fea, prm["select"].get("node_ids", []),
                    (prm["select"].get("dofs") or [None])[0]) or 1e6
                lo, hi = mid / 10 ** 0.5, mid * 10 ** 0.5
            else:
                mid = float(prm.get("min", 1e6))
                mid = max(mid, 1e5)
                lo, hi = mid, mid * 10.0
            unit = "x10"
        else:
            continue

        try:
            f_lo = paired_freqs(fea, [dict(prm, enabled=True)], {name: lo},
                                n_modes, rif, mac_sensors, baseline_shapes, obj)
            f_hi = paired_freqs(fea, [dict(prm, enabled=True)], {name: hi},
                                n_modes, rif, mac_sensors, baseline_shapes, obj)
        except Exception as exc:
            rows.append((name, kind, [np.nan] * len(modes), f"error: {exc}"))
            continue

        # central-ish relative sensitivity: (f_hi - f_lo)/f0 in percent
        with np.errstate(invalid="ignore", divide="ignore"):
            dpct = (f_hi - f_lo) / f0 * 100.0
        rows.append((name, kind, dpct.tolist(), unit))

    # -- print table ---------------------------------------------------------
    hdr = ["parameter", "kind"] + [f"m{m['id']}({m['f_meas']:.2f})"
                                   for m in modes] + ["perturb"]
    w0 = max(len(r[0]) for r in rows + [("parameter",)]) + 1
    print(f"{'parameter':<{w0}} {'kind':<10} " +
          " ".join(f"{h:>12}" for h in hdr[2:-1]) + "  perturb")
    print("-" * (w0 + 12 + 14 * len(modes)))
    # sort by absolute effect on the short mode (mode index 1) descending
    def short_effect(r):
        v = r[2][1] if len(r[2]) > 1 else 0.0
        return -abs(v) if np.isfinite(v) else 0.0
    for name, kind, dpct, note in sorted(rows, key=short_effect):
        cells = "  ".join(
            (f"{v:>10.2f}%" if np.isfinite(v) else f"{'—':>11}")
            for v in dpct)
        print(f"{name:<{w0}} {kind:<10} {cells}  {note}")

    # -- csv -----------------------------------------------------------------
    csv_path = os.path.join(out_dir, "sensitivity.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("parameter,kind," +
                ",".join(f"m{m['id']}_{m['f_meas']}" for m in modes) +
                ",perturb\n")
        for name, kind, dpct, note in rows:
            f.write(f"{name},{kind}," +
                    ",".join(("" if not np.isfinite(v) else f"{v:.4f}")
                             for v in dpct) + f",{note}\n")
    print(f"\nsensitivity.csv -> {csv_path}")

    # -- heatmap -------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # keep only params with any finite, non-trivial effect
        keep = [(n, k, d) for (n, k, d, _) in rows
                if any(np.isfinite(v) and abs(v) > 0.05 for v in d)]
        if keep:
            M = np.array([d for _, _, d in keep], dtype=float)
            names = [n for n, _, _ in keep]
            fig, ax = plt.subplots(
                figsize=(1.6 + 1.2 * len(modes), 0.5 + 0.4 * len(keep)))
            vmax = np.nanmax(np.abs(M)) or 1.0
            im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           aspect="auto")
            ax.set_xticks(range(len(modes)))
            ax.set_xticklabels([f"m{m['id']}\n{m['f_meas']:.2f}Hz"
                                for m in modes])
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=8)
            for i in range(len(names)):
                for j in range(len(modes)):
                    v = M[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                                fontsize=7,
                                color="k" if abs(v) < vmax * 0.6 else "w")
            ax.set_title("Modal sensitivity  (% Δf per perturbation)")
            fig.colorbar(im, ax=ax, shrink=0.8, label="% Δf")
            fig.tight_layout()
            hp = os.path.join(plots_dir, "sensitivity.png")
            fig.savefig(hp, dpi=150)
            plt.close(fig)
            print(f"sensitivity.png -> {hp}")
    except Exception as exc:
        print(f"heatmap skipped: {exc}")

    # -- verdict on the short mode ------------------------------------------
    print("\n" + "=" * 60)
    print("Short-mode (m2) leverage summary:")
    short = []
    for name, kind, dpct, _ in rows:
        if len(dpct) > 1 and np.isfinite(dpct[1]):
            short.append((abs(dpct[1]), name, dpct))
    short.sort(reverse=True)
    for s, name, dpct in short[:6]:
        tor = dpct[2] if len(dpct) > 2 and np.isfinite(dpct[2]) else float("nan")
        ratio = (dpct[1] / tor) if (np.isfinite(tor) and abs(tor) > 1e-6) \
            else float("inf")
        print(f"  {name:<24} Δm2={dpct[1]:+7.2f}%  Δm3(tors)={tor:+7.2f}%  "
              f"m2/m3={ratio:+.2f}")
    print("\n  A parameter with short-only leverage has large |Δm2| and small")
    print("  |Δm3|. If every row moves m2 and m3 together (ratio near a shared")
    print("  constant), short cannot be decoupled from torsion by any available")
    print("  parameter — the short residual is model form, not calibration.")
    print("=" * 60)


if __name__ == "__main__":
    main()
