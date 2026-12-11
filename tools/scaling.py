"""
scaling.py — pipeline wall time vs model size on synthetic frames (R1.3).

    python tools/scaling.py --out <folder> [--sizes 2x1x2,4x2x4,8x4x6,12x6x8,16x8x10]

Each size BXxBYxS is a synthetic braced steel frame (tools/make_demo_frame.py,
BX x BY bays, S storeys) written as IFC, scaffolded as a new case
(`python -m aoir new`) and run through every stage with nothing authored.
Stage wall times and model sizes are taken from the case's data/logs/run_log.json.

Writes <out>/scaling.csv and <out>/scaling.json; the cases stay in <out>/cases/
(delete them freely). Wall times include one Python start-up per stage
(~0.2-0.4 s), which dominates the smallest models.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STAGES = ["extract", "gta", "abstract", "control", "bc", "fea", "modal", "static"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scaling")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="2x1x2,4x2x4,8x4x6,12x6x8,16x8x10")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "cases"), exist_ok=True)
    env = dict(os.environ, AOIR_QUIET="1", PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    rows = []
    for size in [s.strip() for s in a.sizes.split(",") if s.strip()]:
        bx, by, st = (int(v) for v in size.lower().split("x"))
        tag = f"frame_{bx}x{by}x{st}"
        ifc = os.path.join(out, f"{tag}.ifc")
        cdir = os.path.join(out, "cases", tag)
        if subprocess.call([sys.executable, os.path.join(HERE, "make_demo_frame.py"), ifc,
                            "--bays-x", str(bx), "--bays-y", str(by), "--storeys", str(st)],
                           cwd=REPO, env=env, stdout=subprocess.DEVNULL):
            print(f"[scaling] {size}: IFC generation failed"); continue
        if not os.path.isdir(cdir):
            if subprocess.call([sys.executable, "-m", "aoir", "new", cdir, "--ifc", ifc],
                               cwd=REPO, env=env, stdout=subprocess.DEVNULL):
                print(f"[scaling] {size}: new case failed"); continue
        rc = subprocess.call([sys.executable, "-m", "aoir", "--case", cdir, "run"],
                             cwd=REPO, env=env, stdout=subprocess.DEVNULL)
        log = json.load(open(os.path.join(cdir, "data", "logs", "run_log.json"), encoding="utf-8"))
        run = log["runs"][-1]
        s = run["stages"]
        g = lambda st_, k: (s.get(st_, {}).get("counts") or {}).get(k)  # noqa: E731
        row = {"size": size, "ok": rc == 0,
               "ifc_elements": g("extract", "ifc_elements_extracted"),
               "aoir_members": g("gta", "aoir_members"),
               "fe_nodes": g("fea", "fe_nodes"), "fe_elements": g("fea", "fe_elements"),
               "dofs": g("fea", "dofs"), "total_s": run.get("total_wall_s")}
        row.update({f"{st_}_s": s.get(st_, {}).get("wall_s") for st_ in STAGES})
        rows.append(row)
        print(f"[scaling] {size:>9s}: {row['ifc_elements']} IFC members -> {row['fe_elements']} FE "
              f"elements, {row['dofs']} DOFs: total {row['total_s']} s"
              + ("" if rc == 0 else "  (a stage FAILED)"))
    if rows:
        with open(os.path.join(out, "scaling.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        json.dump(rows, open(os.path.join(out, "scaling.json"), "w"), indent=1)
        print(f"-> {os.path.join(out, 'scaling.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
