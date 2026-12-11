"""
demo_synthetic_targets.py — write a PSO config for a case whose "measured"
frequencies are synthetic: the model's own modes after a KNOWN parameter change.
PSO should then recover the known values (identifiability / recovery check).

    python tools/demo_synthetic_targets.py --case demo
    python -m aoir --case demo pso

Default truth: long-side braces (L100X100X10) at 50 % and short-side braces
(L80X80X8) at 70 % of their gross axial stiffness — e.g. connection slip.
Each brace set governs one sway direction, so both are identifiable from the
first modes. Edit TRUTH / PARAMS for another case.
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PARAMS = [
    {"name": "EA_L100X100X10", "kind": "EA_scale", "select": {"section": "L100X100X10"},
     "min": 0.1, "max": 1.0, "scale": "lin", "init": None, "enabled": True},
    {"name": "EA_L80X80X8", "kind": "EA_scale", "select": {"section": "L80X80X8"},
     "min": 0.1, "max": 1.0, "scale": "lin", "init": None, "enabled": True},
]
TRUTH = {"EA_L100X100X10": 0.5, "EA_L80X80X8": 0.7}
N_TARGETS = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    a = ap.parse_args()
    cdir = a.case if os.path.isdir(a.case) else os.path.join(REPO, "cases", a.case)
    os.environ["AOIR_CASE_DIR"] = os.path.abspath(cdir)
    sys.path.insert(0, REPO)
    from aoir import paths
    from aoir.updating import modal, patcher

    fea = json.load(open(paths.FEA_BASIC, encoding="utf-8"))
    res = modal.run(patcher.apply(fea, PARAMS, TRUTH), N_TARGETS + 3, [])
    f = [round(float(x), 4) for x in res.freqs[:N_TARGETS]]

    cfg = json.load(open(paths.PSO_CONFIG, encoding="utf-8"))
    cfg["_note"] = (f"SYNTHETIC targets: modes of this model with {TRUTH} "
                    "(tools/demo_synthetic_targets.py). PSO should recover these values.")
    cfg["parameters"] = PARAMS
    cfg["objective"].update({"use_mode_shapes": False, "pairing": "mac_baseline",
                             "modes": [{"id": i + 1, "f_meas": fi, "q": 1.0 / N_TARGETS}
                                       for i, fi in enumerate(f)]})
    cfg["pso"].update({"n_particles": 12, "n_iterations": 30})
    json.dump(cfg, open(paths.PSO_CONFIG, "w", encoding="utf-8"), indent=2)
    print(f"[demo] targets {f} Hz from truth {TRUTH} -> {paths.PSO_CONFIG}")


if __name__ == "__main__":
    main()
