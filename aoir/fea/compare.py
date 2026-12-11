"""
compare.py — modal sensitivity to idealisation choices (R2.2, R2.3).

    python -m aoir --case <name> compare releases    [--gamma 0.25,0.5,0.75] [common]
    python -m aoir --case <name> compare constraints                        [common]
    python -m aoir --case <name> compare free_ends                          [common]
    common: [--modes 10] [--band FMAX_HZ] [--model path/to/fea.json]

Builds the SAME model (data/fea/fea_basic.json by default) once per variant and
compares every variant with the reference (the model as authored):

  releases     reduced_I | release | spring gamma        (loads.json end_release)
               reduced_I: I33/I22 x release_i_factor on released members
               release:   exact moment release per end / axis
               spring:    rotational end springs, k = 3 gamma E I / ((1 - gamma) L)
  constraints  pin | pin_uz | pin_rot | free             (auto_constraints.
               massless_floor_nodes: which of UZ, RX, RY are fixed at diaphragm
               nodes without nodal mass)
  free_ends    legacy | ignore                           (loads.json
               free_end_candidates; the FE model is rebuilt in memory from the
               refined AO-IR for each variant — --model is not used)

Modes are paired one-to-one by MAC (Hungarian assignment on the translational
DOFs of all structural nodes), not by frequency order. The summary line covers
the modes inside the measured band: f_ref <= --band, default 1.5 x the highest
OMA target in updating/pso_config.json (all modes when there is none).

Writes data/fea/compare_<which>.csv and .json:
    variant, ref_mode, f_ref, var_mode, f_var, df_pct, mac, in_band
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

from aoir import paths
from aoir.fea import ops_builder


def _fea_model(free_end_candidates=None):
    """FE model rebuilt in memory from the refined AO-IR (stage output silenced)."""
    import contextlib
    import io
    from aoir.fea import fea_basic
    from aoir.fea.fea_helpers.defaults import load_eil
    rd = fea_basic.AOIR_DIR
    G = json.load(open(os.path.join(rd, "geometry.json"), encoding="utf-8"))
    T = json.load(open(os.path.join(rd, "topology.json"), encoding="utf-8"))
    A = json.load(open(os.path.join(rd, "attributes.json"), encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):
        conn, loads_cfg = load_eil(paths.BC_DIR, paths.LOADS_FILE)
        loads_cfg = dict(loads_cfg or {})
        if free_end_candidates is not None:
            loads_cfg["free_end_candidates"] = free_end_candidates
        model, _ = fea_basic.build_fea_model(G, T, A, conn, loads_cfg)
    return json.loads(json.dumps(model))          # same types as a saved file


def variants(which, gammas):
    if which == "releases":
        out = [("reduced_I", {"end_release": {"model": "reduced_I"}}),
               ("release", {"end_release": {"model": "release"}})]
        out += [(f"spring_g{g:g}", {"end_release": {"model": "spring", "fixity": g}})
                for g in gammas]
        return out
    if which == "free_ends":
        return [(r, {"_model": r}) for r in ("legacy", "ignore")]
    return [(r, {"auto_constraints": {"massless_floor_nodes": r}})
            for r in ("pin", "pin_uz", "pin_rot", "free")]


def modes(model, n_modes, **build_kw):
    """frequencies + translational shapes at the structural nodes."""
    info = ops_builder.build(model, verbose=False, **build_kw)
    freqs, _ = ops_builder.eigen(n_modes, verbose=False)
    nids = sorted(n["node_id"] for n in model["nodes"] if n["node_id"] in info["node_map"])
    phi = np.array([[c for nid in nids for c in ops_builder.ops.nodeEigenvector(int(nid), m + 1)[:3]]
                    for m in range(n_modes)])
    ops_builder.ops.wipe()
    return np.array(freqs), phi, info


def mac_matrix(A, B):
    """MAC between the rows of A (n x d) and B (m x d)."""
    num = (A @ B.T) ** 2
    den = np.outer(np.einsum("ij,ij->i", A, A), np.einsum("ij,ij->i", B, B))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def pair(M):
    """one-to-one assignment maximising total MAC -> list of (ref, var)."""
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-M)
        return list(zip(r.tolist(), c.tolist()))
    except ImportError:                      # greedy fallback
        used, out = set(), []
        for i in range(M.shape[0]):
            j = max((j for j in range(M.shape[1]) if j not in used), key=lambda j: M[i, j])
            used.add(j)
            out.append((i, j))
        return out


def default_band():
    """1.5 x the highest measured target frequency, or None."""
    p = os.path.join(paths.CASE_DIR, "updating", "pso_config.json")
    try:
        cfg = json.load(open(p, encoding="utf-8"))
        f = [float(m["f_meas"]) for m in cfg["objective"]["modes"] if m.get("f_meas")]
        return 1.5 * max(f) if f else None
    except (OSError, KeyError, ValueError, TypeError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="compare")
    ap.add_argument("which", choices=["releases", "constraints", "free_ends"])
    ap.add_argument("--modes", type=int, default=10)
    ap.add_argument("--gamma", default="0.25,0.5,0.75",
                    help="releases: comma-separated fixity factors of the spring variants")
    ap.add_argument("--band", type=float, default=None,
                    help="summary over modes with f_ref <= BAND Hz (default 1.5 x max OMA target)")
    ap.add_argument("--model", default=None, help="model json (default data/fea/fea_basic.json)")
    a = ap.parse_args(argv)

    if a.which == "free_ends":
        src = os.path.join(paths.REFINED_DIR, "topology.json")
        if not os.path.isfile(src):
            sys.exit(f"[compare] {src} not found — run the pipeline first:\n"
                     f"          python -m aoir --case {paths.CASE_NAME} run")
        model = _fea_model()                     # as authored in loads.json
        built = {r: _fea_model(r) for r in ("legacy", "ignore")}
    else:
        src = a.model or os.path.join(paths.CASE_DIR, "data", "fea", "fea_basic.json")
        if not os.path.isfile(src):
            sys.exit(f"[compare] {src} not found — run the pipeline first:\n"
                     f"          python -m aoir --case {paths.CASE_NAME} run")
        model = json.load(open(src, encoding="utf-8"))
    gammas = [float(g) for g in a.gamma.split(",") if g.strip()]
    n = a.modes
    band = a.band if a.band is not None else default_band()
    var = variants(a.which, gammas)

    f0, p0, info0 = modes(model, n)
    ref = {"end_release": {k: v for k, v in info0["end_release"].items() if k != "forced"},
           "auto_constraints": info0["constraint_settings"]}
    print(f"[compare {a.which}] {os.path.relpath(src, paths.CASE_DIR)}: "
          f"{len(model['elements'])} elements; reference = model as authored "
          f"(end_release {ref['end_release']['model']}, massless_floor_nodes "
          f"{ref['auto_constraints']['massless_floor_nodes']})")
    if a.which == "free_ends":
        def _nrel(m):
            return sum(1 for e in m["elements"] if any(e["releases"]["i"] + e["releases"]["j"]))
        print(f"  members with releases: legacy {_nrel(built['legacy'])}, "
              f"ignore {_nrel(built['ignore'])}; reference free_end_candidates = "
              f"{model.get('idealisation', {}).get('free_end_candidates', 'legacy')}")
    elif a.which == "releases":
        n_rel = sum(1 for e in model["elements"]
                    if any(e.get("releases", {}).get(x, [0] * 6)[k] for x in ("i", "j") for k in (4, 5)))
        print(f"  {n_rel} members with bending releases")
    else:
        cnt = {}
        for c in info0["auto_constraints"]:
            cnt[c["rule"]] = cnt.get(c["rule"], 0) + 1
        print(f"  automatic constraints in the reference: {cnt or 'none'}")
    print(f"  summary band: " + (f"f_ref <= {band:.2f} Hz" if band else "all modes"))

    rows, summary = [], {}
    for name, kw in var:
        if "_model" in kw:
            f1, p1, info1 = modes(built[kw["_model"]], n)
        else:
            f1, p1, info1 = modes(model, n, **kw)
        M = mac_matrix(p0, p1)
        summary[name] = {"freqs": [round(float(x), 6) for x in f1],
                         "stabilised_nodes": len(info1["stabilised_nodes"]),
                         "auto_constraints": len(info1["auto_constraints"])}
        for i, j in pair(M):
            df = 100.0 * (f1[j] / f0[i] - 1.0) if f0[i] > 0 else float("nan")
            rows.append({"variant": name, "ref_mode": i + 1, "f_ref": round(float(f0[i]), 6),
                         "var_mode": j + 1, "f_var": round(float(f1[j]), 6),
                         "df_pct": round(float(df), 3), "mac": round(float(M[i, j]), 4),
                         "in_band": bool(band is None or f0[i] <= band)})

    out_dir = os.path.join(paths.CASE_DIR, "data", "fea")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"compare_{a.which}")
    with open(stem + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"which": a.which, "source": os.path.relpath(src, paths.CASE_DIR),
                   "n_modes": n, "band_hz": band, "reference": ref,
                   "reference_freqs": [round(float(x), 6) for x in f0],
                   "variants": summary, "pairs": rows}, fh, indent=1)

    names = [v for v, _ in var]
    by = {(r["variant"], r["ref_mode"]): r for r in rows}
    print("\n mode  f_ref  | " + " | ".join(f"{v:>15s}" for v in names))
    for i in range(n):
        cells = []
        for v in names:
            r = by.get((v, i + 1))
            cells.append(f"{r['f_var']:7.3f} {r['df_pct']:+6.1f}%" if r else " " * 15)
        mark = " " if (band is None or f0[i] <= band) else "*"
        print(f" {i + 1:3d}{mark} {f0[i]:7.3f} | " + " | ".join(cells))
    if band is not None and any(f > band for f in f0):
        print(" (* outside the summary band)")
    inb = [r for r in rows if r["in_band"]]
    if inb:
        print("\n in band — max |df| / min MAC: " + "  ".join(
            f"{v} {max(abs(r['df_pct']) for r in inb if r['variant'] == v):.1f}%/"
            f"{min(r['mac'] for r in inb if r['variant'] == v):.3f}" for v in names))
    st = {v: s["stabilised_nodes"] for v, s in summary.items() if s["stabilised_nodes"]}
    if st:
        print(f" rotational stabilisers added: {st}")
    print(f"\n-> {stem}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
