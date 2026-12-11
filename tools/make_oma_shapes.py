"""
make_oma_shapes.py — build oma_shapes.json (the format used by the updating
runner, paper_figs and calib_results) from an FDD result.

    python tools/make_oma_shapes.py fdd.npz sensors.json --case cases/<name>
        -> cases/<name>/updating/oma_shapes.json
    python tools/make_oma_shapes.py fdd.npz sensors.json -o some/oma_shapes.json

fdd.npz   : f (nf,), S (nf, nch) singular values, U (nf, nch, nch) singular
            vectors, chans (nch, 2) = [[sensor, axis], ...]   (OMA script output)

sensors.json (authored once per structure):
{
  "modes": [{"id": "O1", "f_target": 3.162}, ...],     # targets (e.g. SSI / report)
  "search_bw": 0.08,                                    # Hz, SV1 peak search half-band
  "axes": {"X": [1, 0, 0], "Y": [0, 1, 0]},             # sensor axis -> MODEL unit vector
  "sensors": {                                          # sensor -> MODEL point
      "B2": {"node": 12},                               #   a model node id (fea_basic.json) ...
      "B3": {"point": [0.0, 0.0, 7.2]}                  #   ... or explicit x, y, z
  },
  "fea_basic": "data/fea/fea_basic.json"                # needed only for "node";
}                                                       # relative to --case if given
Per-sensor overrides are allowed: "B4": {"node": 40, "axes": {"X": [-1,0,0], ...}}.

Shapes: SV1 vector at the SV1 peak within f_target ± search_bw, rotated so the
largest component is real, real part, normalised to max |.| = 1 (MAC is scale
and sign invariant). MPC and SV1/SV2 are stored for each mode as quality data.
"""

import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fdd")
    ap.add_argument("sensors")
    ap.add_argument("--case", help="case folder: default output and relative paths")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    base = a.case or "."
    a.out = a.out or os.path.join(base, "updating", "oma_shapes.json")

    F = np.load(a.fdd, allow_pickle=True)
    f, S, U = F["f"], F["S"], F["U"]
    chans = [tuple(map(str, c)) for c in F["chans"].tolist()]
    cfg = json.load(open(a.sensors, encoding="utf-8"))

    nodes = {}
    if any("node" in v for v in cfg["sensors"].values()):
        fp = cfg.get("fea_basic", "data/fea/fea_basic.json")
        fp = fp if os.path.isabs(fp) else os.path.join(base, fp)
        fea = json.load(open(fp, encoding="utf-8"))
        nodes = {int(n["node_id"]): n["coord"] for n in fea["nodes"]}

    channels = []
    for sname, ax in chans:
        sc = cfg["sensors"][sname]
        p = (nodes[int(sc["node"])] if "node" in sc else sc["point"])
        axes = sc.get("axes", cfg["axes"])
        d = np.asarray(axes[ax], float)
        d = d / np.linalg.norm(d)
        channels.append({"name": f"{sname}-{ax}", "point": [float(v) for v in p],
                         "dir": [round(float(v), 6) for v in d]})

    bw = float(cfg.get("search_bw", 0.08))
    modes = []
    for m in cfg["modes"]:
        ft = float(m["f_target"])
        sel = np.where((f > ft - bw) & (f < ft + bw))[0]
        i = sel[np.argmax(S[sel, 0])]
        u = U[i, :, 0]
        u = u * np.exp(-1j * np.angle(u[np.argmax(np.abs(u))]))
        mpc = float(abs(np.sum(u ** 2)) ** 2 / np.sum(np.abs(u) ** 2) ** 2)
        shp = np.real(u) / np.max(np.abs(np.real(u)))
        modes.append({"id": m["id"], "f_target": ft, "f_fdd_peak": round(float(f[i]), 4),
                      "sv1_sv2": round(float(S[i, 0] / S[i, 1]), 1), "mpc": round(mpc, 3),
                      "shape": [round(float(v), 5) for v in shp]})
        print(f"{m['id']}  target {ft:.3f}  FDD peak {f[i]:.3f}  SV1/SV2 {S[i,0]/S[i,1]:6.1f}"
              f"  MPC {mpc:.3f}  {np.round(shp, 3)}")

    out = {"_note": "FDD SV1 at the peak (real part after phase rotation, max-normalised). "
                    "Channels in the MODEL frame: point [m], unit direction. "
                    f"Built by make_oma_shapes.py from {os.path.basename(a.fdd)}.",
           "channels": channels, "modes": modes}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"-> {a.out}  ({len(channels)} channels, {len(modes)} modes)")


if __name__ == "__main__":
    main()
