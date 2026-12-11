"""
Regression gate for the AO-IR pipeline.

    python tests/regression.py                      new-case smoke test + every case with a
                                                    baseline, full chain IFC -> modal -> export
    python tests/regression.py --case stella        one case
    python tests/regression.py --pso                also re-run the locked PSO results
    python tests/regression.py --update             rewrite expected.json from this run

What is checked, against baselines/<case>/ (recorded from the legacy
Esedra_V4 / Stella_V6 code on 2026-10-17; reproduced bit-for-bit on Linux):
  * every AO-IR file from abstraction on (abstracted, refined, BC, loads,
    fea_basic, static check) and the SAP2000 .s2k / MIDAS .mgt exports —
    compared with the reference copies in reference/ (numbers to 1e-9 / 1e-6)
  * the raw IFC-extraction stage — reported, not gated (ifcopenshell-version
    and platform dependent: vertex order, last-digit noise)
  * modal frequencies — relative tolerance 1e-6
  * fea_basic counts (nodes, elements, supports, diaphragms, mass)
  * --pso: the locked PSO result (J, theta, updated frequencies), re-run on the
    frozen fea_basic.json it was computed from (baselines/<case>/pso_locked/).

The case is copied to a temporary folder first, so the real case data are not
touched.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BASE = os.path.join(HERE, "baselines")

# compared with the legacy reference copies (baselines/<case>/reference/*.gz):
# GATED must match (numbers to FLOAT_RTOL); INFO is reported only, because the
# raw IFC extraction depends on the ifcopenshell version / platform (vertex
# order, last-digit float noise) without changing the model downstream.
INFO = ["data/ao_ir/model_meta.json", "data/ao_ir/geometry.json",
        "data/ao_ir/topology.json", "data/ao_ir/attributes.json"]
GATED = [
    "data/ao_ir_abstracted/abstraction_report.json", "data/ao_ir_abstracted/geometry.json",
    "data/ao_ir_abstracted/topology.json", "data/ao_ir_abstracted/attributes.json",
    "data/ao_ir_refined/geometry.json", "data/ao_ir_refined/topology.json",
    "data/ao_ir_refined/attributes.json",
    "data/boundary_conditions/connections.json", "data/boundary_conditions/manual_supports.json",
    "config/loads.json",
    "data/fea/fea_basic.json", "data/fea/static_check.json",
    "data/fea/fea_basic_sap.s2k", "data/fea/fea_basic_midas.mgt",
]
FLOAT_RTOL = 1e-9          # model files: last-digit platform noise only
# solver results (static_check): a value below STATIC_ZERO x the largest |value|
# in the file is numerical zero (e.g. horizontal reactions under gravity, ~1e-10 N
# against ~1e6 N) and differs between BLAS builds / platforms
STATIC_ZERO = 1e-12
TEXT_RTOL = 1e-6           # exports print 7 significant digits
FREQ_RTOL = 1e-6
PSO_RTOL = 1e-9
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _ref(case, rel):
    return os.path.join(BASE, case, "reference", rel.replace("/", "__") + ".gz")


def _close(a, b, rtol, atol=1e-12):
    return a == b or abs(a - b) <= rtol * max(abs(a), abs(b)) or abs(a - b) < atol


def _max_abs(v):
    if isinstance(v, bool):
        return 0.0
    if isinstance(v, (int, float)):
        return abs(float(v))
    if isinstance(v, dict):
        return max((_max_abs(x) for x in v.values()), default=0.0)
    if isinstance(v, list):
        return max((_max_abs(x) for x in v), default=0.0)
    return 0.0


def _fe_part(rep):
    """FE-relevant projection of abstraction_report.json (see compare_file)."""
    simp = rep.get("simplification", {})
    return {
        "scale": rep.get("scale"),
        "fea_model": rep.get("summary", {}).get("fea_model"),
        "roles_fea_model": {k: v.get("fea_model") for k, v in rep.get("roles", {}).items()},
        "levels": [{k: v for k, v in lev.items() if k != "candidates"}
                   for lev in simp.get("levels", [])],
        "gathers": [{k: g.get(k) for k in ("label", "band", "target_z")}
                    for g in simp.get("gathers", [])],
        "remaps": simp.get("remaps", []),
        "fe_elements": sorted((e for e in rep.get("elements", []) if e.get("tag") == "fea_model"),
                              key=lambda e: str(e.get("element_id"))),
    }


def json_diff(a, b, rtol, path="$", atol=1e-12):
    """first difference between two JSON values (floats to rtol), or None"""
    if isinstance(a, bool) or isinstance(b, bool) or not (
            isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if type(a) != type(b):
            return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in a.keys() | b.keys():
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'reference' if k in b else 'new'}"
            d = json_diff(a[k], b[k], rtol, f"{path}.{k}", atol)
            if d:
                return d
    elif isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = json_diff(x, y, rtol, f"{path}[{i}]", atol)
            if d:
                return d
    elif isinstance(a, float) or isinstance(b, float):
        if not _close(float(a), float(b), rtol, atol):
            return f"{path}: {a!r} vs {b!r}"
    elif a != b:
        return f"{path}: {str(a)[:60]!r} vs {str(b)[:60]!r}"
    return None


def text_diff(a, b, rtol):
    """token-wise comparison of two text files, numbers to rtol"""
    la, lb = a.splitlines(), b.splitlines()
    if len(la) != len(lb):
        return f"{len(la)} vs {len(lb)} lines"
    for n, (x, y) in enumerate(zip(la, lb), 1):
        if x == y:
            continue
        tx, ty = re.split(r"([\s,=;]+)", x), re.split(r"([\s,=;]+)", y)
        if len(tx) != len(ty):
            return f"line {n}: {x[:60]!r} vs {y[:60]!r}"
        for p, q in zip(tx, ty):
            if p != q and not (_NUM.match(p) and _NUM.match(q) and _close(float(p), float(q), rtol)):
                return f"line {n}: {p!r} vs {q!r}"
    return None


def compare_file(case, cdir, rel):
    import gzip
    with gzip.open(_ref(case, rel), "rt", encoding="utf-8") as f:
        ref = f.read()
    new = open(os.path.join(cdir, rel), encoding="utf-8").read()
    if rel.endswith(".json"):
        a, b = json.loads(new), json.loads(ref)
        if rel.endswith("model_meta.json"):
            a.pop("source_file", None)
            b.pop("source_file", None)
        if rel.endswith("abstraction_report.json"):
            # gate only what enters the FE model: the elements routed to the
            # FE model, their counts, and the level / gather decisions. Counts and
            # rows of non-structural (load_geometry / excluded) elements are
            # statistics of the RAW IFC extraction, which is info-only
            # (ifcopenshell / platform dependent: e.g. 2017 vs 2018 raw elements)
            a, b = _fe_part(a), _fe_part(b)
        atol = 1e-12
        if rel.endswith("static_check.json"):
            atol = max(atol, STATIC_ZERO * _max_abs(b))
        return json_diff(a, b, FLOAT_RTOL, atol=atol)
    return text_diff(new.replace("\r\n", "\n"), ref, TEXT_RTOL)


def freqs(case_dir):
    txt = open(os.path.join(case_dir, "data/fea/modal_results.txt")).read()
    return [float(x) for x in re.findall(r"Mode \d+: ([\d.]+) Hz", txt)]


def counts(case_dir):
    fea = json.load(open(os.path.join(case_dir, "data/fea/fea_basic.json"), encoding="utf-8"))
    return {"nodes": len(fea["nodes"]), "elements": len(fea["elements"]),
            "supports": len(fea["supports"]), "diaphragms": len(fea["diaphragms"]),
            "diaphragm_slaves": [len(d["slaves"]) for d in fea["diaphragms"]],
            "total_mass_kg": fea["audit"]["total_mass_kg"]}


def aoir(args, quiet=True):
    env = dict(os.environ, AOIR_QUIET="1" if quiet else "0", MPLBACKEND="Agg",
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.call([sys.executable, "-m", "aoir", *args], cwd=REPO, env=env)


def copy_case(name, tmp):
    src = os.path.join(REPO, "cases", name)
    dst = os.path.join(tmp, name)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("data"))
    return dst


def check_pipeline(name, tmp, update):
    cdir = copy_case(name, tmp)
    print(f"\n=== {name}: pipeline extract -> static -> export ===", flush=True)
    if aoir(["--case", cdir, "run"]) or aoir(["--case", cdir, "export"]):
        print(f"  FAIL  pipeline crashed — see {cdir}/data/logs")
        return False
    got = {"modal_freqs_hz": freqs(cdir), "fea_basic": counts(cdir)}
    exp_path = os.path.join(BASE, name, "expected.json")
    if update:
        old = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
        old.update(got)
        json.dump(old, open(exp_path, "w"), indent=1)
        print(f"  expected.json updated ({exp_path}) — reference/ copies NOT touched")
        return True
    exp = json.load(open(exp_path))
    ok = True
    for rel in INFO:
        d = compare_file(name, cdir, rel)
        print(f"  {'ok  ' if not d else 'info'}  {rel}" + (f"   ({d})" if d else ""))
    for rel in GATED:
        d = compare_file(name, cdir, rel)
        ok &= d is None
        print(f"  {'ok  ' if not d else 'FAIL'}  {rel}" + (f"   ({d})" if d else ""))
    fe, fg = exp["modal_freqs_hz"], got["modal_freqs_hz"]
    rel = max(abs(g / e - 1) for g, e in zip(fg, fe)) if len(fe) == len(fg) else float("inf")
    print(f"  {'ok  ' if rel <= FREQ_RTOL else 'FAIL'}  modal frequencies  max rel {rel:.1e}  "
          f"{fg[:4]}")
    ce, cg = exp["fea_basic"], got["fea_basic"]
    same = json_diff(cg, ce, FLOAT_RTOL) is None
    print(f"  {'ok  ' if same else 'FAIL'}  fea_basic counts {cg}")
    return ok and rel <= FREQ_RTOL and same


def check_fresh_case(tmp, update):
    """The "new frame" path: synthetic IFC -> `aoir new` -> run -> export,
    with nothing authored. Baseline: baselines/demo_fresh/expected.json."""
    print("\n=== demo_fresh: new case from a synthetic IFC ===", flush=True)
    ifc = os.path.join(tmp, "demo_frame.ifc")
    cdir = os.path.join(tmp, "demo_fresh")
    if subprocess.call([sys.executable, os.path.join(REPO, "tools", "make_demo_frame.py"), ifc],
                       cwd=REPO, stdout=subprocess.DEVNULL) \
            or aoir(["new", cdir, "--ifc", ifc]) \
            or aoir(["--case", cdir, "run"]) or aoir(["--case", cdir, "export"]):
        print("  FAIL  new-case pipeline crashed")
        return False
    # the generated IFC gets new GUIDs every time -> compare physics, not hashes
    got = {"modal_freqs_hz": freqs(cdir), "fea_basic": counts(cdir)}
    exp_path = os.path.join(BASE, "demo_fresh", "expected.json")
    if update or not os.path.exists(exp_path):
        os.makedirs(os.path.dirname(exp_path), exist_ok=True)
        json.dump({"_provenance": "smoke baseline of the new-case path (no legacy reference)", **got},
                  open(exp_path, "w"), indent=1)
        print(f"  expected.json written ({exp_path})")
        return True
    exp = json.load(open(exp_path))
    rel = max(abs(g / e - 1) for g, e in zip(got["modal_freqs_hz"], exp["modal_freqs_hz"]))
    ok = rel <= FREQ_RTOL and got["fea_basic"] == exp["fea_basic"]
    print(f"  {'ok  ' if ok else 'FAIL'}  {got['fea_basic']}  f1-3 {got['modal_freqs_hz'][:3]}"
          f"  max rel {rel:.1e}")
    return ok


def check_pso(name, tmp):
    print(f"\n=== {name}: locked PSO result ===", flush=True)
    src = os.path.join(BASE, name, "pso_locked")
    cdir = os.path.join(tmp, name + "_pso")
    os.makedirs(os.path.join(cdir, "data", "fea"))
    os.makedirs(os.path.join(cdir, "updating"))
    json.dump({"name": name + "_pso"}, open(os.path.join(cdir, "case.json"), "w"))
    shutil.copy(os.path.join(src, "fea_basic.json"), os.path.join(cdir, "data/fea/fea_basic.json"))
    for f in ("pso_config.json", "oma_shapes.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(cdir, "updating", f))
    if aoir(["--case", cdir, "pso", "--no-plots"]):
        print("  FAIL  pso crashed")
        return False
    got = json.load(open(os.path.join(cdir, "data/updating/locked/pso_log.json")))
    exp = json.load(open(os.path.join(src, "pso_log_expected.json")))
    rJ = abs(got["updated"]["J"] / exp["updated"]["J"] - 1)
    rT = max(abs(a["value"] / b["value"] - 1) for a, b in zip(got["theta"], exp["theta"]))
    rF = max(abs(a / b - 1) for a, b in zip(got["updated"]["freqs"], exp["updated"]["freqs"]))
    ok = max(rJ, rT, rF) <= PSO_RTOL
    print(f"  {'ok  ' if ok else 'FAIL'}  J={got['updated']['J']:.10g} (locked "
          f"{exp['updated']['J']:.10g})  rel J {rJ:.1e}  theta {rT:.1e}  f {rF:.1e}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append",
                    help="case(s) to check (default: every case with a baseline)")
    ap.add_argument("--pso", action="store_true", help="also re-run the locked PSO")
    ap.add_argument("--update", action="store_true", help="rewrite expected.json")
    ap.add_argument("--keep", action="store_true", help="keep the temp folder")
    a = ap.parse_args()
    cases = a.case or [d for d in sorted(os.listdir(BASE))
                       if os.path.isdir(os.path.join(BASE, d)) and d != "demo_fresh"]
    tmp = tempfile.mkdtemp(prefix="aoir_regress_")
    ok = True
    try:
        if not a.case:
            ok &= check_fresh_case(tmp, a.update)
        for c in cases:
            if not os.path.isdir(os.path.join(REPO, "cases", c)):
                print(f"\n=== {c}: case folder not present — skipped ===")
                continue
            ok &= check_pipeline(c, tmp, a.update)
            if a.pso:
                ok &= check_pso(c, tmp)
    finally:
        if a.keep:
            print(f"\n(temp kept: {tmp})")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print("\nREGRESSION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
