"""
compare_solvers.py — OpenSees vs SAP2000 and/or MIDAS Gen, modal and gravity
(R1.4, R2.7), for a model exported with `python -m aoir --case C export
[model.json] --gravity`.

    python -m aoir --case <name> compare-solvers [--model data/updating/rev_c/fea_updated.json]
                                                 [--sap FILE ...] [--midas FILE ...]

References (written by the exporters next to the model):
    <stem>_ops_modes.json    OpenSees frequencies, mass participation, mode shapes
    <stem>_ops_static.json   OpenSees gravity case: applied load, reactions,
                             displacements at all joints

Solver tables (.xlsx with one table per sheet, or .csv/.txt; several files may
be given, tables are recognised by their column headers):
  SAP2000 (Display > Show Tables):
    Modal Periods And Frequencies (StepNum, Frequency)
    Modal Participating Mass Ratios (StepNum, UX, UY, RZ)
    Joint Displacements (Joint, OutputCase, StepNum, U1, U2, U3) — MODAL and/or GRAV
    Joint Reactions (Joint, OutputCase, F1, F2, F3) or Base Reactions (OutputCase, GlobalFZ)
  MIDAS Gen (Results > Result Tables, copied to Excel):
    Eigenvalue analysis (Mode, Frequency (cycle/sec), TRAN-X/TRAN-Y/ROTN-Z MASS(%))
    Vibration mode shape (Node, Mode, UX/DX, UY/DY, UZ/DZ)
    Displacements (Node, Load, DX, DY, DZ)  — load case GRAV
    Reactions (Node, Load, FX, FY, FZ [kN])
  Units: SAP files from the export are in N, m; MIDAS in kN, m.

Modal: frequency difference per mode, MAC (translations at all joints) of each
OpenSees mode with the same-index and the best-matching solver mode, mass
participation. Gravity: total vertical reaction vs applied load, max |UZ| and
its joint, relative difference of the whole displacement field
||u_solver − u_OS|| / ||u_OS|| on the joints both report.

Writes <stem>_solver_compare.json and _solver_compare.csv.
"""

import argparse
import csv
import json
import os
import re

import numpy as np

from aoir import paths
from aoir.export.compare_sap import _rows_from_text, _rows_from_xlsx


def _norm(h):
    h = str(h or "").strip().lower()
    h = re.sub(r"\(.*?\)|\[.*?\]", "", h)
    return re.sub(r"[^a-z0-9%]", "", h)


def _num(v):
    try:
        return float(str(v).replace(",", "")) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _s2k_tables(path):
    """SAP text export (TABLE: blocks of Key=Value rows); rows may omit keys
    (e.g. StepNum on static cases), so columns are the union of the keys."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    if "TABLE:" not in txt or "=" not in txt:
        return None
    out, cur = [], None
    for line in txt.splitlines():
        if line.startswith("TABLE:"):
            cur = []
            out.append(cur)
            continue
        kv = re.findall(r'(\w+)=("[^"]*"|\S+)', line)
        if cur is not None and kv:
            cur.append({k: v.strip('"') for k, v in kv})
    sheets = []
    for rows in out:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        sheets.append([keys] + [[r.get(k) for k in keys] for r in rows])
    return sheets


def _rows_from_ods(path):
    """LibreOffice / OpenOffice .ods (needs pandas + odfpy)."""
    try:
        import pandas as pd
        book = pd.read_excel(path, sheet_name=None, header=None, engine="odf")
    except ImportError:
        raise SystemExit("reading .ods needs pandas and odfpy: pip install pandas odfpy "
                         "(or save the sheets as .xlsx)")
    return [[[None if (isinstance(v, float) and v != v) else v for v in row]
             for row in df.itertuples(index=False, name=None)] for df in book.values()]


# SAP2000 tables pasted without their header rows: standard column order,
# recognised by the "MODAL"/"Mode" cells and the number of columns that follow
_SAP_NOHDR = {
    7: ["OutputCase", "StepType", "StepNum", "Period", "Frequency", "CircFreq", "Eigenvalue"],
    16: ["OutputCase", "StepType", "StepNum", "Period", "UX", "UY", "UZ", "SumUX", "SumUY",
         "SumUZ", "RX", "RY", "RZ", "SumRX", "SumRY", "SumRZ"],
}


_SAP_STATIC_DISP = ["Joint", "OutputCase", "CaseType", "U1", "U2", "U3", "R1", "R2", "R3"]
_SAP_STATIC_REAC = ["Joint", "OutputCase", "CaseType", "F1", "F2", "F3", "M1", "M2", "M3"]


def _sap_headerless(sheet, name=""):
    rows = [list(r) for r in sheet if any(c not in (None, "") for c in r)]
    if not rows:
        return None
    r0 = [str(c).strip() if c is not None else "" for c in rows[0]]
    if "MODAL" in r0:
        k = r0.index("MODAL")
        width = len([c for c in r0[k:] if c != ""])
        names = _SAP_NOHDR.get(width)
        if not names:
            return None
        return [""] * k + names, [r[:k + width] for r in rows]
    st = next((i for i, c in enumerate(r0) if c.lower() in ("linstatic", "linear static")), None)
    if st is None or st < 2:
        return None
    k = st - 2                                   # Joint, OutputCase, CaseType
    if len(r0) - k < 9:
        return None
    nm = name.lower()
    if "reac" in nm or "force" in nm:
        names = _SAP_STATIC_REAC
    elif "disp" in nm:
        names = _SAP_STATIC_DISP
    else:                                        # magnitudes: reactions in N, displacements in m
        big = max((abs(_num(r[k + 5]) or 0.0) for r in rows), default=0.0)
        names = _SAP_STATIC_REAC if big > 1.0 else _SAP_STATIC_DISP
    return [""] * k + names, [r[:k + 9] for r in rows]


def _rows_from_xls(path):
    """legacy Excel 97-2003 .xls (needs pandas + xlrd)."""
    try:
        import pandas as pd
        book = pd.read_excel(path, sheet_name=None, header=None)
    except ImportError:
        raise SystemExit("reading .xls needs pandas and xlrd: pip install pandas xlrd "
                         "(or save as .xlsx)")
    return [[[None if (isinstance(v, float) and v != v) else v for v in row]
             for row in df.itertuples(index=False, name=None)] for df in book.values()]


def _names(p):
    """sheet names in reading order (for headerless tables), else []"""
    low = p.lower()
    try:
        if low.endswith((".xlsx", ".xlsm")):
            from openpyxl import load_workbook
            return load_workbook(p, read_only=True).sheetnames
        if low.endswith((".xls", ".ods")):
            import pandas as pd
            return list(pd.ExcelFile(p).sheet_names)
    except Exception:
        pass
    return []


def _book(p):
    low = p.lower()
    return _rows_from_xlsx(p) if low.endswith((".xlsx", ".xlsm")) else \
        _rows_from_xls(p) if low.endswith(".xls") else \
        _rows_from_ods(p) if low.endswith(".ods") else \
        (_s2k_tables(p) or _rows_from_text(p))


def _sheets(files):
    for p in files:
        sh = _book(p)
        names = _names(p)
        for si, s in enumerate(sh):
            # header = first row (of the first 8) with ≥ 3 text cells
            for i, r in enumerate(s[:8]):
                cells = [str(c).strip() if c is not None else "" for c in r]
                if sum(1 for c in cells if c and _num(c) is None) >= 3:
                    rows = []
                    for rr in s[i + 1:]:
                        rr = list(rr) + [None] * (len(cells) - len(rr))
                        if any(_num(x) is not None for x in rr):
                            rows.append(rr)
                    yield p, cells, rows
                    break
            else:
                hl = _sap_headerless(s, names[si] if si < len(names) else "")
                if hl:
                    yield p, hl[0], hl[1]


def _col(hdr, *names, contains=None):
    nh = [_norm(h) for h in hdr]
    for n in names:
        if n in nh:
            return nh.index(n)
    if contains:
        for k, h in enumerate(hdr):
            if all(c in str(h).lower() for c in contains):
                return k
    return None


def _midas_out(path):
    """MIDAS Gen analysis output (*.OUT): eigenvalue table and modal
    participation masses (%). -> (freqs {mode: Hz}, mpr {mode: [X, Y, RZ] %})"""
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    freqs, mpr = {}, {}
    for i, ln in enumerate(lines):
        if "F  R  E  Q  U  E  N  C  Y" in ln:
            for row in lines[i + 3:]:
                t = row.split()
                if len(t) < 3 or not t[0].isdigit():
                    if freqs:
                        break
                    continue
                freqs[int(t[0])] = float(t[2])
        if "MODAL PARTICIPATION MASSES(PERCENT)" in ln:
            for row in lines[i + 2:]:
                t = row.split()
                if t and t[0].isdigit() and len(t) >= 13:
                    v = [float(x) for x in t[1:13]]
                    mpr[int(t[0])] = [v[0], v[2], v[10]]   # TRAN-X, TRAN-Y, ROTN-Z mass
                elif mpr and not row.strip():
                    break
    return freqs, mpr


def _midas_blocks(sheets):
    """MIDAS result tables pasted as one sheet with two-row headers
    ("Mode No" / "Frequency" over "(cycle/sec)", "TRAN-X" over "MASS(%)")."""
    freqs, mpr = {}, {}
    for sh in sheets:
        rows = [[str(c).strip() if c is not None else "" for c in r] for r in sh]
        i = 0
        while i < len(rows) - 2:
            r, r2 = rows[i], rows[i + 1]
            mode_c = next((k for k, c in enumerate(r) if c.lower().startswith("mode")), None)
            if mode_c is None:
                i += 1
                continue
            cyc = next((k for k, c in enumerate(r2) if "cycle" in c.lower()), None)
            tx = next((k for k, c in enumerate(r) if c.upper() == "TRAN-X"), None)
            ty = next((k for k, c in enumerate(r) if c.upper() == "TRAN-Y"), None)
            rz = next((k for k, c in enumerate(r) if c.upper() == "ROTN-Z"), None)
            pct = any("%" in c for c in r2)
            j = i + 2
            while j < len(rows) and _num(rows[j][mode_c]) is not None:
                m = int(_num(rows[j][mode_c]))
                if cyc is not None:
                    freqs[m] = _num(rows[j][cyc])
                elif None not in (tx, ty, rz) and pct and m not in mpr:
                    mpr[m] = [_num(rows[j][c]) or 0.0 for c in (tx, ty, rz)]
                j += 1
            i = max(j, i + 1)
    return freqs, mpr


def read_solver(files, solver, static_case="GRAV"):
    """-> dict freqs {mode: f}, mpr {mode: [x,y,rz] %}, shapes {mode: {joint: [ux,uy,uz]}},
    disp {joint: [ux,uy,uz]} (static case), rz_total (N), tables used."""
    out = {"freqs": {}, "mpr": {}, "shapes": {}, "disp": {}, "rz": {}, "base_rz": None,
           "tables": []}
    kN = 1e3 if solver == "midas" else 1.0
    if solver == "midas":
        for p in files:
            low = p.lower()
            if low.endswith(".out"):
                f, m = _midas_out(p)
            elif low.endswith((".xls", ".xlsx", ".xlsm", ".ods")):
                f, m = _midas_blocks(_book(p))
            else:
                continue
            if f or m:
                out["freqs"].update(f)
                out["mpr"].update(m)
                out["tables"].append(f"{os.path.basename(p)}: MIDAS eigenvalues ({len(f)} modes)"
                                     + (", participation masses" if m else ""))
        files = [p for p in files if not p.lower().endswith(".out")]
    for p, hdr, rows in _sheets(files):
        nh = [_norm(h) for h in hdr]
        mode_c = _col(hdr, "stepnum", "mode", "modeno", "modenumber")
        node_c = _col(hdr, "joint", "node")
        case_c = _col(hdr, "outputcase", "load", "loadcase", "case")
        fr_c = _col(hdr, contains=("cycle",))                  # MIDAS: cycle/sec
        if fr_c is None:
            fr_c = _col(hdr, contains=("hz",))
        if fr_c is None:
            fr_c = _col(hdr, "frequency")                       # SAP (Hz)
        ux = _col(hdr, "u1", "ux", "dx"); uy = _col(hdr, "u2", "uy", "dy"); uz = _col(hdr, "u3", "uz", "dz")
        fz = _col(hdr, "f3", "fz")
        gfz = _col(hdr, "globalfz")
        mx = _col(hdr, "ux", "tranx", "tranxmass%", "tranxmass", contains=("tran", "x"))
        my = _col(hdr, "uy", "trany", "tranymass%", "tranymass", contains=("tran", "y"))
        mrz = _col(hdr, "rz", "rotnz", "rotnzmass%", "rotnzmass", contains=("rotn", "z"))
        used = None

        def case_ok(r, want):
            if case_c is None:
                return True
            return str(r[case_c]).strip().upper().startswith(want)

        if fr_c is not None and mode_c is not None and node_c is None:
            for r in rows:
                m, f = _num(r[mode_c]), _num(r[fr_c])
                if m is not None and f is not None:
                    out["freqs"][int(m)] = f
            used = "frequencies"
            # MIDAS puts mass participation in the same table
            if solver == "midas" and None not in (mx, my, mrz) and mx != ux:
                for r in rows:
                    m = _num(r[mode_c])
                    if m is not None:
                        out["mpr"][int(m)] = [_num(r[c]) or 0.0 for c in (mx, my, mrz)]
                used += "+mass participation"
        elif node_c is None and mode_c is not None and None not in (mx, my, mrz) and fr_c is None:
            scale = 100.0 if solver == "sap" else 1.0
            for r in rows:
                m = _num(r[mode_c])
                if m is not None and case_ok(r, "MODAL"):
                    out["mpr"][int(m)] = [scale * (_num(r[c]) or 0.0) for c in (mx, my, mrz)]
            used = "mass participation"
        elif node_c is not None and None not in (ux, uy, uz):
            for r in rows:
                j = str(r[node_c]).strip()
                if j.endswith(".0"):
                    j = j[:-2]
                v = [_num(r[c]) or 0.0 for c in (ux, uy, uz)]
                if mode_c is not None and (case_c is None or case_ok(r, "MODAL")):
                    m = _num(r[mode_c])
                    if m is not None:
                        out["shapes"].setdefault(int(m), {})[j] = v
                elif case_ok(r, static_case):
                    out["disp"][j] = v
            used = "joint displacements"
        elif node_c is not None and fz is not None:
            for r in rows:
                if case_ok(r, static_case) and _num(r[node_c]) is not None:   # skips SUMMATION rows
                    j = str(r[node_c]).strip()
                    out["rz"][j.removesuffix(".0")] = (_num(r[fz]) or 0.0) * kN
            used = "joint reactions"
        elif gfz is not None:
            for r in rows:
                if case_ok(r, static_case):
                    out["base_rz"] = (_num(r[gfz]) or 0.0) * kN
            used = "base reactions"
        if used:
            out["tables"].append(f"{os.path.basename(p)}: {used} ({len(rows)} rows)")
    return out


def _mac(a, b):
    return float(np.abs(a @ b) ** 2 / ((a @ a) * (b @ b))) if (a @ a) > 0 and (b @ b) > 0 else 0.0


def compare(ref_m, ref_s, S, name):
    res = {"solver": name, "tables": S["tables"]}
    if ref_m and S["freqs"]:
        f_os = ref_m["freqs"]
        joints = list(ref_m["shapes"])
        A = [np.array([c for j in joints for c in ref_m["shapes"][j][k]]) for k in range(len(f_os))]
        B = {}
        for m, sh in S["shapes"].items():
            if all(j in sh for j in joints[:5]):
                B[m] = np.array([c for j in joints for c in sh.get(j, [0.0] * 3)])
        mo = ref_m.get("mpr_pct") or {}
        rows = []
        for k in range(min(len(f_os), max(S["freqs"]))):
            fs = S["freqs"].get(k + 1)
            if fs is None:
                continue
            row = {"mode": k + 1, "f_opensees": round(f_os[k], 5), f"f_{name}": round(fs, 5),
                   "df_pct": round(100 * (fs / f_os[k] - 1), 4)}
            if B:
                macs = {m: _mac(A[k], b) for m, b in B.items()}
                best = max(macs, key=macs.get)
                row.update(mac_same=round(macs.get(k + 1, 0.0), 4), best_mode=best,
                           mac_best=round(macs[best], 4))
            if k + 1 in S["mpr"] and all(c in mo for c in ("MX", "MY", "RMZ")):
                row.update(mpr_os=[round(mo[c][k], 2) for c in ("MX", "MY", "RMZ")],
                           mpr_solver=[round(v, 2) for v in S["mpr"][k + 1]])
            rows.append(row)
        res["modal"] = rows
        if rows:
            res["modal_max_abs_df_pct"] = max(abs(r["df_pct"]) for r in rows)
            if "mac_same" in rows[0]:
                res["modal_min_mac_same"] = min(r["mac_same"] for r in rows)
    if ref_s and (S["disp"] or S["rz"] or S["base_rz"] is not None):
        st = {"applied_kN": round(ref_s["applied_N"] / 1e3, 3),
              "os_sum_Rz_kN": round(ref_s["total_reaction_N"][2] / 1e3, 3)}
        rz = S["base_rz"] if S["base_rz"] is not None else (sum(S["rz"].values()) if S["rz"] else None)
        if rz is not None:
            st[f"{name}_sum_Rz_kN"] = round(rz / 1e3, 3)
            st["sum_Rz_diff_pct"] = round(100 * (abs(rz) / abs(ref_s["total_reaction_N"][2]) - 1), 4)
        if S["rz"] and ref_s.get("reactions"):
            R = {j: v[2] for j, v in ref_s["reactions"].items()}
            cj = [j for j in S["rz"] if j in R]
            if cj:
                st.update(supports_compared=len(cj),
                          max_abs_dRz_support_N=round(max(abs(S["rz"][j] - R[j]) for j in cj), 3),
                          max_abs_Rz_support_kN=round(max(abs(R[j]) for j in cj) / 1e3, 3))
        if S["disp"]:
            common = [j for j in ref_s["disp"] if j in S["disp"]]
            U = np.array([ref_s["disp"][j][:3] for j in common])
            V = np.array([S["disp"][j] for j in common])
            ko, ks = int(np.argmax(np.abs(U[:, 2]))), int(np.argmax(np.abs(V[:, 2])))
            st.update(joints_compared=len(common),
                      os_max_abs_uz_mm=round(abs(U[ko, 2]) * 1e3, 4), os_max_joint=common[ko],
                      **{f"{name}_max_abs_uz_mm": round(abs(V[ks, 2]) * 1e3, 4),
                         f"{name}_max_joint": common[ks]},
                      max_uz_diff_pct=round(100 * (abs(V[ks, 2]) / abs(U[ko, 2]) - 1), 4),
                      field_rel_diff_pct=round(100 * np.linalg.norm(V - U) / np.linalg.norm(U), 4))
        res["gravity"] = st
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="compare-solvers")
    ap.add_argument("--model", default=None, help="model json the export was made from "
                    "(default: the selected run's fea_updated.json from families.json, else fea_basic)")
    ap.add_argument("--sap", nargs="*", default=[])
    ap.add_argument("--midas", nargs="*", default=[])
    a = ap.parse_args(argv)
    model = a.model
    if model is None:
        fam = os.path.join(paths.UPDATING_DIR, "families.json")
        sel = None
        if os.path.exists(fam):
            sel = json.load(open(fam, encoding="utf-8")).get("chosen")
        cand = os.path.join(paths.UPDATING_DIR, sel, "fea_updated.json") if sel else None
        model = cand if cand and os.path.exists(cand) else paths.FEA_BASIC
    if not os.path.isabs(model):
        model = paths.resolve(model)
    stem = os.path.splitext(model)[0]
    rm, rs = stem + "_ops_modes.json", stem + "_ops_static.json"
    ref_m = json.load(open(rm, encoding="utf-8")) if os.path.exists(rm) else None
    ref_s = json.load(open(rs, encoding="utf-8")) if os.path.exists(rs) else None
    if not (ref_m or ref_s):
        raise SystemExit(f"no OpenSees reference next to {model}: run "
                         f"`python -m aoir --case <name> export {model} --gravity` first")
    print(f"[compare-solvers] model {model}")
    missing = [f for f in a.sap + a.midas if not os.path.exists(f)]
    if missing:
        raise SystemExit("result table(s) not found: " + ", ".join(missing))
    if any(f.lower().endswith((".xlsx", ".xlsm")) for f in a.sap + a.midas):
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            raise SystemExit("reading .xlsx needs openpyxl: pip install openpyxl "
                             "(or save the tables as .csv)")
    out = []
    for name, files in (("sap", a.sap), ("midas", a.midas)):
        if not files:
            continue
        S = read_solver(files, name)
        for t in S["tables"]:
            print(f"  {name}: {t}")
        r = compare(ref_m, ref_s, S, name)
        out.append(r)
        if "modal" in r:
            print(f"\n  {name.upper()} modal  mode  f_OS      f_{name:<6} df%      MAC(same) best")
            for x in r["modal"]:
                print(f"               {x['mode']:>4}  {x['f_opensees']:<8.4f}  {x[f'f_{name}']:<8.4f} "
                      f"{x['df_pct']:+8.4f}  " + (f"{x['mac_same']:.4f}    {x['best_mode']}"
                                                  if "mac_same" in x else ""))
            print(f"    max |df| {r['modal_max_abs_df_pct']:.4f} %" +
                  (f", min MAC {r['modal_min_mac_same']:.4f}" if "modal_min_mac_same" in r else ""))
        if "gravity" in r:
            print(f"\n  {name.upper()} gravity  " + ", ".join(f"{k} {v}" for k, v in r["gravity"].items()))
    if not out:
        raise SystemExit("give --sap and/or --midas result tables")
    js = stem + "_solver_compare.json"
    json.dump({"model": os.path.basename(model), "results": out}, open(js, "w", encoding="utf-8"), indent=1)
    rows = [dict(solver=r["solver"], **x) for r in out for x in r.get("modal", [])]
    if rows:
        keys = sorted({k for x in rows for k in x}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(stem + "_solver_compare.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"\n  -> {js}")


if __name__ == "__main__":
    main()
