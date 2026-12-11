"""
compare_sap.py — SAP2000 modal results vs the OpenSees reference written by
aoir.export.sap2000.

    python -m aoir.export.compare_sap <name>_ops_modes.json <sap tables> [...]

<sap tables>: one or more files exported from SAP2000 after running MODAL
(Display > Show Tables > Analysis Results), as .xlsx, .csv or .txt:
    "Modal Periods And Frequencies"     -> frequencies          (required)
    "Modal Participating Mass Ratios"   -> MPR UX/UY/RZ          (optional)
    "Joint Displacements" (case MODAL)  -> mode shapes for MAC  (optional)
Both tables may be in one Excel workbook (one sheet each) or separate files.

Writes <name>_sap_compare.csv next to the reference and prints the table.
"""

import csv
import json
import os
import re
import sys

import numpy as np


def _rows_from_xlsx(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        out.append([[c for c in r] for r in ws.iter_rows(values_only=True)])
    return out


def _rows_from_text(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    if "TABLE:" in txt and "=" in txt:              # s2k-style export
        sheets, cur = [], None
        for line in txt.splitlines():
            if line.startswith("TABLE:"):
                cur = []
                sheets.append(cur)
                continue
            kv = re.findall(r'(\w+)=("[^"]*"|\S+)', line)
            if cur is not None and kv:
                if not cur:
                    cur.append([k for k, _ in kv])
                cur.append([v.strip('"') for _, v in kv])
        return sheets
    head = txt[:8192]
    delim = max(",;\t", key=head.count)
    return [list(csv.reader(txt.splitlines(), delimiter=delim))]


def _tables(paths):
    """-> list of (header, rows) for every sheet/table found."""
    out = []
    for p in paths:
        sheets = _rows_from_xlsx(p) if p.lower().endswith((".xlsx", ".xlsm")) \
            else _rows_from_text(p)
        for sh in sheets:
            for i, r in enumerate(sh[:6]):          # header row: has StepNum
                cells = [str(c).strip() if c is not None else "" for c in r]
                if "StepNum" in cells or "Frequency" in cells:
                    out.append((cells, sh[i + 1:]))
                    break
    return out


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(1)
    ref = json.load(open(sys.argv[1], encoding="utf-8"))
    f_ops = np.array(ref["freqs"])
    joints = list(ref["shapes"])
    A = np.array([[c for j in joints for c in ref["shapes"][j][m]]
                  for m in range(len(f_ops))])

    f_sap, disp, mpr_sap = {}, {}, {}
    for hdr, rows in _tables(sys.argv[2:]):
        ix = {h: k for k, h in enumerate(hdr)}
        if "Frequency" in ix and "StepNum" in ix:
            for r in rows:
                s, fr = _num(r[ix["StepNum"]]), _num(r[ix["Frequency"]])
                if s is not None and fr is not None:
                    f_sap[int(s)] = fr
        elif {"StepNum", "UX", "UY", "RZ"} <= set(ix):       # participating mass ratios
            for r in rows:
                st = _num(r[ix["StepNum"]])
                if st is None:
                    continue
                mpr_sap[int(st)] = [100.0 * (_num(r[ix[c]]) or 0.0) for c in ("UX", "UY", "RZ")]
        elif {"Joint", "StepNum", "U1", "U2", "U3"} <= set(ix):
            for r in rows:
                s = _num(r[ix["StepNum"]])
                if s is None:
                    continue
                if "OutputCase" in ix and str(r[ix["OutputCase"]]).upper() != "MODAL":
                    continue
                disp.setdefault(int(s), {})[str(r[ix["Joint"]]).strip()] = \
                    [_num(r[ix[c]]) or 0.0 for c in ("U1", "U2", "U3")]
    if not f_sap:
        print("No 'Modal Periods And Frequencies' table found.")
        raise SystemExit(1)

    n = min(len(f_ops), len(f_sap))
    fs = np.array([f_sap[k + 1] for k in range(n)])
    mac = None
    if disp:
        B = np.array([[c for j in joints for c in disp.get(k + 1, {}).get(j, [0.0] * 3)]
                      for k in range(n)])
        mac = np.abs(A[:n] @ B.T) ** 2 / np.outer((A[:n] ** 2).sum(1), (B ** 2).sum(1))

    mo = ref.get("mpr_pct") or {}
    m_ops = (np.array([mo["MX"], mo["MY"], mo["RMZ"]]).T[:n]
             if all(k in mo for k in ("MX", "MY", "RMZ")) else None)
    m_sap = (np.array([mpr_sap.get(k + 1, [np.nan] * 3) for k in range(n)])
             if mpr_sap else None)
    rows = []
    print(f"{'mode':>4} {'f_OpenSees':>11} {'f_SAP2000':>10} {'df %':>8}"
          + ("  MAC  best-SAP" if mac is not None else "")
          + ("   MPR X/Y/RZ % OpenSees" if m_ops is not None else "")
          + ("   MPR X/Y/RZ % SAP" if m_sap is not None else ""))
    for k in range(n):
        d = (fs[k] / f_ops[k] - 1) * 100
        line = f"{k+1:>4} {f_ops[k]:>11.4f} {fs[k]:>10.4f} {d:>+8.3f}"
        row = {"mode": k + 1, "f_opensees": round(f_ops[k], 5),
               "f_sap2000": round(fs[k], 5), "df_pct": round(d, 3)}
        if mac is not None:
            j = int(np.argmax(mac[k]))
            line += f"  {mac[k, k]:.3f}  {j+1}"
            row.update(mac_same_index=round(float(mac[k, k]), 4), best_sap_mode=j + 1,
                       mac_best=round(float(mac[k, j]), 4))
        for tag, M in (("ops", m_ops), ("sap", m_sap)):
            if M is not None:
                line += "   " + "/".join(f"{v:5.1f}" for v in M[k])
                row.update({f"mpr_{c}_{tag}": round(float(v), 2)
                            for c, v in zip(("x", "y", "rz"), M[k])})
        print(line)
        rows.append(row)
    print(f"max |df| = {np.max(np.abs(fs / f_ops[:n] - 1)) * 100:.3f} %")

    out = sys.argv[1].replace("_ops_modes.json", "_sap_compare.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
