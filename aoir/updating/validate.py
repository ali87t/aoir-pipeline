"""
validate.py — calibration / validation split on independent OMA records (R1.1).

    python -m aoir --case <name> validate --oma-dir updating/oma_hours
                                          [--run locked] [--calib REC,REC,...]
                                          [--min-id-mac 0.8] [--exclude PREFIX,...]

Evaluates the updated model of a PSO run (data/updating/<run>/pso_log.json,
parameters theta) — and the baseline model for reference — against every
oma_shapes_<record>.json in --oma-dir (from tools/oma_batch.py). For each
record the measured targets are that record's FDD peak frequencies and shapes;
pairing, windows and weights are the objective's (pso_config.json), so each
record is scored exactly as the calibration data were.

Identification quality gate: in a record, a mode whose identified shape has
MAC < --min-id-mac with the published (template) shape is an identification
failure (the SV1 peak caught noise or another mode), not model error; it is
left out for that record (weight 0) and counted. --exclude drops whole records
by name prefix (e.g. hours with forced-vibration tests).

Records listed in --calib (or pso_config "validation": {"calib_records": [...]})
are the calibration set; all others are held out. Reported per record and per
set: frequency error and MAC of every target with q > 0, J, plus the measured
frequency scatter across records (environmental variability) as the yardstick
for the held-out errors.

Writes data/updating/<run>/validation.json and validation.csv.
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

from aoir import paths
from aoir.updating import modal, objective, patcher
from aoir.updating import param_space as ps


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _stats(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)) if v.size > 1 else 0.0, 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "mean_abs": round(float(np.abs(v).mean()), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="validate")
    ap.add_argument("--oma-dir", required=False, default=None)
    ap.add_argument("--run", default="locked")
    ap.add_argument("--calib", default=None, help="comma-separated calibration record names")
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-id-mac", type=float, default=None,
                    help="per-record mode gate on MAC vs the template shape (default 0.8)")
    ap.add_argument("--exclude", default=None, help="comma-separated record name prefixes")
    a = ap.parse_args(argv)

    run_dir = a.run if os.path.isdir(a.run) else os.path.join(paths.UPDATING_DIR, a.run)
    log = _load(os.path.join(run_dir, "pso_log.json"))
    cfg = _load(a.config or paths.PSO_CONFIG)
    vcfg = cfg.get("validation") or {}
    oma_dir = paths.resolve(a.oma_dir or vcfg.get("oma_dir") or "updating/oma_hours")
    calib = ([c.strip() for c in a.calib.split(",") if c.strip()] if a.calib
             else list(vcfg.get("calib_records", [])))
    min_id = float(a.min_id_mac if a.min_id_mac is not None else vcfg.get("min_id_mac", 0.8))
    excl = ([e.strip() for e in a.exclude.split(",") if e.strip()] if a.exclude
            else list(vcfg.get("exclude", [])))
    files = sorted(glob.glob(os.path.join(oma_dir, "oma_shapes_*.json")))
    files = [f for f in files
             if not any(os.path.basename(f)[len("oma_shapes_"):].startswith(e) for e in excl)]
    if not files:
        sys.exit(f"[validate] no oma_shapes_*.json in {oma_dir} — run tools/oma_batch.py first")

    io_ = {k: paths.resolve(v) for k, v in cfg["io"].items()}
    fea = _load(io_["fea_basic"])
    o = dict(cfg["objective"])
    if not o.get("oma_shapes"):
        sys.exit("[validate] the objective has no oma_shapes: record-wise validation needs "
                 "measured shapes (channel definitions)")
    n_modes = int(cfg["pso"].get("n_modes", 6))
    rif = cfg.get("model", {}).get("release_i_factor")
    rif = None if rif is None else float(rif)
    params = ps.bind_groups(cfg["parameters"], cfg.get("support_groups", []), fea,
                            log=lambda m: None) if cfg.get("support_groups") else cfg["parameters"]
    theta = {t["name"]: float(t["value"]) for t in log["theta"]}
    tpl = _load(paths.resolve(o["oma_shapes"]))
    sensors = modal.oma_channels(fea, tpl, float(o.get("sensor_tol_xy", 0.6)))

    # model responses do not depend on the record: compute once
    r_upd = modal.run(patcher.apply(fea, params, theta), n_modes, sensors, release_i_factor=rif)
    r_base = modal.run(fea, n_modes, sensors, release_i_factor=rif)
    targets = [m for m in o["modes"]]
    act = [j for j, m in enumerate(targets) if float(m.get("q", 1.0)) > 0]
    ids = [str(targets[j]["id"]) for j in act]

    rows, meas_f = [], {str(m["id"]): [] for m in targets}
    for fp in files:
        rec_d = _load(fp)
        rec = rec_d.get("record") or os.path.basename(fp)[len("oma_shapes_"):-5]
        # objective targets for this record: same mode mapping as the calibration
        # (nearest f_target / oma_id), f_meas = this record's FDD peak
        om = {m["id"]: m for m in rec_d["modes"]}
        o_rec = dict(o)
        mods, gated = [], []
        for m in targets:
            src = (om[m["oma_id"]] if m.get("oma_id") else
                   min(rec_d["modes"], key=lambda x: abs(float(x["f_target"]) - float(m["f_meas"]))))
            ok = float(src.get("mac_vs_template", 1.0)) >= min_id
            mm = dict(m, f_meas=float(src["f_fdd_peak"]), _oma=src["id"])
            if not ok:
                mm["q"] = 0.0
                if float(m.get("q", 1.0)) > 0:
                    gated.append(str(m["id"]))
            mods.append(mm)
            if ok:
                meas_f[str(m["id"])].append(float(src["f_fdd_peak"]))
        o_rec["modes"] = mods
        meas, _ = modal.oma_targets(rec_d, [dict(m, oma_id=m["_oma"]) for m in mods])
        row = {"record": rec, "set": "calibration" if rec in calib else "validation",
               "f_meas": {str(m["id"]): m["f_meas"] for m in mods}, "gated": gated}
        if len(gated) == len(act):
            row["skipped"] = True
            rows.append(row)
            continue
        for tag, res in (("updated", r_upd), ("baseline", r_base)):
            e = objective.evaluate(res, o_rec, meas if o.get("use_mode_shapes") else None)
            row[tag] = {"J": round(float(e["J"]), 5),
                        "err_pct": {str(mods[j]["id"]): (None if (e["f_model"][j] is None
                                                                or str(mods[j]["id"]) in gated) else
                                    round(100 * (e["f_model"][j] / mods[j]["f_meas"] - 1), 3))
                                    for j in act},
                        "mac": {str(mods[j]["id"]): (None if (e["pairs"][j] is None
                                                            or str(mods[j]["id"]) in gated) else
                                round(float(e["mac"][j]), 4)) for j in act},
                        "pairs": e["pairs"]}
        rows.append(row)

    summ = {}
    for st in ("calibration", "validation"):
        rs = [r for r in rows if r["set"] == st and not r.get("skipped")]
        if not rs:
            continue
        summ[st] = {"n_records": len(rs)}
        for tag in ("updated", "baseline"):
            summ[st][tag] = {
                "J": _stats([r[tag]["J"] for r in rs]),
                "err_pct": {i: _stats([r[tag]["err_pct"][i] for r in rs]) for i in ids},
                "mac": {i: _stats([r[tag]["mac"][i] for r in rs]) for i in ids}}
    scatter = {i: _stats(v) for i, v in meas_f.items()}

    n_gated = {i: sum(i in r["gated"] for r in rows) for i in ids}
    out = {"run": os.path.basename(os.path.normpath(run_dir)), "oma_dir": oma_dir,
           "calib_records": calib, "n_records": len(rows), "targets": ids,
           "min_id_mac": min_id, "excluded_prefixes": excl, "gated_modes": n_gated,
           "measured_f_scatter": scatter, "summary": summ, "records": rows}
    with open(os.path.join(run_dir, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(run_dir, "validation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["record", "set"] + [f"f_meas_{i}" for i in ids]
                   + [f"err_upd_{i}" for i in ids] + [f"mac_upd_{i}" for i in ids] + ["J_upd"]
                   + [f"err_base_{i}" for i in ids] + [f"mac_base_{i}" for i in ids] + ["J_base"])
        for r in rows:
            if r.get("skipped"):
                continue
            w.writerow([r["record"], r["set"]] + [r["f_meas"][i] for i in ids]
                       + [r["updated"]["err_pct"][i] for i in ids]
                       + [r["updated"]["mac"][i] for i in ids] + [r["updated"]["J"]]
                       + [r["baseline"]["err_pct"][i] for i in ids]
                       + [r["baseline"]["mac"][i] for i in ids] + [r["baseline"]["J"]])

    # console
    missing = [c for c in calib if c not in {r["record"] for r in rows}]
    print(f"[validate] run {out['run']}: {len(rows)} records "
          f"({sum(r['set'] == 'calibration' for r in rows)} calibration, "
          f"{sum(r['set'] == 'validation' for r in rows)} held out)"
          + (f"; calibration records not found: {missing}" if missing else ""))
    print(f"  identification gate MAC vs template >= {min_id:g}: modes left out "
          + ", ".join(f"{i} {n}" for i, n in n_gated.items())
          + (f"; excluded records: {excl}" if excl else ""))
    print("\n measured frequency scatter across all records that pass the gate (Hz):")
    for i, s in scatter.items():
        if s:
            print(f"   {i}: mean {s['mean']:.4f}  std {s['std']:.4f}  range {s['min']:.3f}-{s['max']:.3f}"
                  f"  (std {100 * s['std'] / s['mean']:.2f}%)")
    for st, sm in summ.items():
        print(f"\n {st} ({sm['n_records']} records)   updated model  [baseline]")
        for i in ids:
            eu, mu = sm["updated"]["err_pct"][i], sm["updated"]["mac"][i]
            eb, mb = sm["baseline"]["err_pct"][i], sm["baseline"]["mac"][i]
            print(f"   {i}: f err mean {eu['mean']:+.2f}%  |err| {eu['mean_abs']:.2f}%  "
                  f"range {eu['min']:+.2f}..{eu['max']:+.2f}%   MAC mean {mu['mean']:.3f} min {mu['min']:.3f}"
                  f"   [{eb['mean']:+.2f}%, MAC {mb['mean']:.3f}]" if eu and mu and eb and mb else f"   {i}: n/a")
        print(f"   J mean {sm['updated']['J']['mean']:.3f} (max {sm['updated']['J']['max']:.3f})"
              f"   [baseline {sm['baseline']['J']['mean']:.3f}]")
    print(f"\n-> {os.path.join(run_dir, 'validation.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
