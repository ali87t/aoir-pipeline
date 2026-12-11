"""
midas.py — AO-IR model (fea_basic.json or fea_updated.json) -> MIDAS Gen .mgt
that reproduces the OpenSees reference model, same principle as sap2000.py.

    python -m aoir --case <name> export                 # both exporters
    python -m aoir.export.midas <path/to/fea_*.json>    # any model file

Writes <name>_midas.mgt next to the input (MIDAS Gen: Tools > MGT Command
Shell, or File > Import > MIDAS/Gen MGT File). sap2000.py writes
<name>_ops_modes.json, the OpenSees reference for the comparison.

Principle: export what OpenSees actually builds. The model is built with
ops_builder.build() and read back from the OpenSees domain:
  * nodes, restraints, lumped masses -> getNodeTags / getFixedDOFs / nodeMass,
    so truss-only pins, zero-mass floor-node pins, synthetic masters and floor
    Izz all travel.
  * frames -> user (VALUE) sections with the stiffness OpenSees uses:
    A, J, Iyy = I33*f, Izz = I22*f (f = release_i_factor on released members,
    which OpenSees keeps continuous with reduced I, so NO end releases are
    written); shear areas 0 and shear deformation off (Euler-Bernoulli).
    MIDAS local (y, z) = SAP local (3, 2), so the beta angle is the SAP angle
    of sap2000._sap_angle.
  * support springs -> point springs on the free DOFs, same rule as
    ops_builder.
  * rigid diaphragms -> rigid links master -> slaves on DX, DY, RZ (rigid
    in-plane kinematics, as rigidDiaphragm), same joint filtering.
  * mass -> nodal masses only; material density and unit weight 0 and
    self-weight not converted to mass, so nothing is counted twice.

Units: kN, m (E in kN/m2, springs in kN/m and kN m/rad, mass in t).
"""

import json
import os
import sys

from aoir.fea import ops_builder as ob
from aoir.export.sap2000 import _springs, _sap_angle

ops = ob.ops


def _e(v):
    return f"{v:.6e}"


KN = 1e-3          # N -> kN, N/m -> kN/m, kg -> t (kN s^2/m)


def _node_list(ids):
    return " ".join(str(i) for i in ids)


def export(model_path, n_modes=12, gravity=False):
    """gravity=True: physical gravity case (static load case GRAV, nodal loads)
    on the gravity build -> <name>_grav_midas.mgt (see sap2000.export)."""
    with open(model_path, encoding="utf-8") as f:
        model = json.load(f)
    if gravity:
        from aoir.export import gravity as gv
        r = ob.build(model, verbose=False, gravity=True)
        P, _, _ = gv.loads(model, r)
        freqs = []
    else:
        r = ob.build(model, verbose=False)
        freqs, _ = ob.eigen(n_modes, verbose=False)

    node_map = r["node_map"]
    spring_nodes = set(r["spring_nodes"])
    joints = [n for n in ops.getNodeTags() if n not in spring_nodes]
    fixed = {n: ops.getFixedDOFs(n) for n in ops.getFixedNodes()
             if n not in spring_nodes}
    masses = {}
    for n in joints:
        m = [float(v) for v in ops.nodeMass(n)]
        if any(abs(v) > 0 for v in m):
            masses[n] = m

    analysis = model.get("analysis", {}) or {}
    rif = float(analysis.get("release_i_factor", ob.DEFAULT_RELEASE_I_FACTOR))

    # -- sections keyed by the stiffness OpenSees uses ------------------------
    secs, frames = {}, []
    for e in r["elements"]:
        truss = e.get("element_type") == "truss"
        if truss:
            props = dict(A=e["Area"], E=e["E"], nu=0.3,
                         J=1e-12, I33=1e-12, I22=1e-12)
            key = ("T", round(e["Area"], 12), e["E"])
        else:
            rel = e.get("releases", {"i": [0] * 6, "j": [0] * 6})
            released = bool(rel["i"][4] or rel["i"][5] or rel["j"][4] or rel["j"][5])
            f_el = e.get("release_i_factor")
            fct = ((float(f_el) if f_el is not None else rif) if released else 1.0)
            props = dict(A=e["Area"], E=e["E"], nu=ob._poisson(e["material"]),
                         J=e["J"], I33=e["I33"] * fct, I22=e["I22"] * fct)
            key = ("F", e.get("section", "S"), round(fct, 9),
                   tuple(float(f"{props[k]:.9e}") for k in ("A", "E", "J", "I33", "I22")))
        if key not in secs:
            secs[key] = (len(secs) + 1, props,
                         str(e.get("section", "S")).replace(" ", "_").replace(",", "")[:16]
                         + ("_T" if truss else ("" if key[2] == 1.0 else f"_f{key[2]:g}")))
        frames.append((e, secs[key][0], truss))

    mats = {}
    for _, p, _n in secs.values():
        mk = (p["E"], round(p["nu"], 4))
        if mk not in mats:
            mats[mk] = len(mats) + 1

    # -- diaphragms: same joint filtering as ops_builder ----------------------
    sup_ids = set(r["support_ids"])
    dia = []
    for d in r["diaphragms"]:
        m = d["master"]
        if m not in node_map or not d.get("slaves"):
            continue
        zt = node_map[m][2]
        sl = [x for x in d["slaves"] if x not in sup_ids and x != m and x in node_map
              and abs(node_map[x][2] - zt) <= 1e-4]
        if sl:
            dia.append((m, sl))

    # -- write ------------------------------------------------------------------
    # header copied from a MIDAS-written file: MIDAS silently ignores the whole
    # file when the header deviates (tested). Units kN, m -> mass in t.
    L = [";---------------------------------------------------------------------------",
         ";  midas Gen Text(MGT) File.",
         ";---------------------------------------------------------------------------",
         "", "*VERSION", "   9.6.0", "",
         "*UNIT    ; Unit System", "; FORCE, LENGTH, HEAT, TEMPER",
         "   KN   , M, BTU, F", "",
         "*PROJINFO    ; Project Information",
         "   USER=BIM-FEA AO-IR export", "",
         "*STRUCTYPE    ; Structure Type",
         "; iSTYP, iMASS, iSMAS, bMASSOFFSET, bSELFWEIGHT, GRAV, TEMPER, bALIGNBEAM, bALIGNSLAB, bROTRIGID",
         "     0, 1, 2, NO, YES, 9.806, 0, NO, NO, NO", "",
         "*REBAR-MATL-CODE    ; Rebar Material Code",
         "; CONC_CODE, CONC_MDB, SRC_CODE, SRC_MDB",
         " EN04(RC), Class A, ASTM(RC), Grade 60", ""]

    L += ["*NODE    ; Nodes", "; iNO, X, Y, Z"]
    for n in joints:
        x, y, z = ops.nodeCoord(n)
        L.append(f"   {n}, {x:.6f}, {y:.6f}, {z:.6f}")
    L.append("")

    # sequential element numbers (MIDAS needs integers); map kept in a comment
    L += ["*ELEMENT    ; Elements", "; iEL, TYPE, iMAT, iPRO, iN1, iN2, ANGLE, iSUB"]
    sec_props = {sid: p for sid, p, _ in secs.values()}
    for k, (e, sid, truss) in enumerate(frames, start=1):
        p = sec_props[sid]
        mid = mats[(p["E"], round(p["nu"], 4))]
        if truss:
            L.append(f"   {k}, TRUSS, {mid}, {sid}, {e['node_i']}, {e['node_j']}, 0, 0")
        else:
            a = _sap_angle(node_map[e["node_i"]], node_map[e["node_j"]], e.get("angle", 0.0))
            L.append(f"   {k}, BEAM, {mid}, {sid}, {e['node_i']}, {e['node_j']}, {a:.6f}, 0")
    L.append("")

    L += ["*MATERIAL    ; Material",
          "; iMAT, TYPE, MNAME, SPHEAT, HEATCO, PLAST, TUNIT, bMASS, DAMPRATIO, [DATA]"]
    for (E, nu), mid in mats.items():
        # user-defined: ELAST, POISN, THERMAL, DEN (unit weight), MASS (density) = 0
        L.append(f"   {mid}, STEEL, MAT{mid}, 0, 0, , F, NO, 0.02, 2, {_e(E * KN)}, {nu:.4f}, 1.2e-05, 0, 0")
    L.append("")

    L += ["*SECTION    ; Section",
          "; iSEC, TYPE, SNAME, [OFFSET], bSD, bWE, SHAPE, BLT, D1..D8, iCEL",
          ";       AREA, ASy, ASz, Ixx, Iyy, Izz",
          ";       CyP, CyM, CzP, CzM, QyB, QzB, PERI_OUT, PERI_IN, Cy, Cz",
          ";       Y1, Y2, Y3, Y4, Z1, Z2, Z3, Z4, Zyy, Zzz"]
    for sid, p, name in secs.values():
        h = 0.1
        L.append(f"   {sid}, VALUE, {name}, CC, 0, 0, 0, 0, 0, 0, NO, NO, SB, "
                 f"BUILT, {h}, {h}, 0, 0, 0, 0, 0, 0, 0")
        L.append(f"      {_e(p['A'])}, 0, 0, {_e(p['J'])}, {_e(p['I33'])}, {_e(p['I22'])}")
        L.append(f"      {h/2}, {h/2}, {h/2}, {h/2}, 0, 0, {4*h}, 0, 0, 0")
        L.append(f"      {-h/2}, {h/2}, {h/2}, {-h/2}, {-h/2}, {-h/2}, {h/2}, {h/2}, 0, 0")
    L.append("")

    by_pat = {}
    for n, dofs in sorted(fixed.items()):
        fx = ["0"] * 6
        for d in dofs:
            fx[int(d) - 1] = "1"
        by_pat.setdefault("".join(fx), []).append(n)
    L += ["*CONSTRAINT    ; Supports", "; NODE_LIST, CONST(Dx,Dy,Dz,Rx,Ry,Rz), GROUP"]
    for pat, ns in by_pat.items():
        L.append(f"   {_node_list(ns)}, {pat}, ")
    L.append("")

    spr = []
    for s in r["supports"]:
        k = _springs(s)
        if any(v > 0 for v in k):
            spr.append((s["node_id"], k))
    if spr:
        # syntax copied from a MIDAS-written file (LINEAR point spring)
        L += ["*SPRING    ; Point Spring Supports",
              "; NODE_LIST, Type, F_SDx, F_SDy, F_SDz, F_SRx, F_SRy, F_SRz, SDx, SDy, SDz, SRx, SRy, SRz ...",
              ";                  DAMPING, Cx, Cy, Cz, CRx, CRy, CRz, GROUP, [DATA1]"]
        for n, k in spr:
            L.append(f"   {n}, LINEAR, NO, NO, NO, NO, NO, NO, "
                     + ", ".join(f"{v * KN:.6g}" for v in k)
                     + ", NO, 0, 0, 0, 0, 0, 0, , 0, 0, 0, 0, 0")
        L.append("")

    if masses:
        L += ["*NODALMASS    ; Nodal Masses", "; NODE_LIST, mX, mY, mZ, rmX, rmY, rmZ"]
        for n, m in masses.items():
            L.append(f"   {n}, " + ", ".join(_e(v * KN) for v in m))
        L.append("")

    if dia:
        L += ["*RIGIDLINK    ; Rigid Link (floor diaphragm: DX, DY, RZ)",
              "; M-NODE, DOF, S-NODE LIST, GROUP"]
        for m, sl in dia:
            L.append(f"   {m}, 110001, {_node_list(sl)}, ")
        L.append("")

    if gravity:
        L += ["*STLDCASE    ; Static Load Cases", "; LCNAME, LCTYPE, DESC",
              "   GRAV, D, AO-IR gravity (self-weight + floor mass x g)", "",
              "*USE-STLD, GRAV", "",
              "*CONLOAD    ; Nodal Loads", "; NODE_LIST, FX, FY, FZ, MX, MY, MZ, GROUP"]
        for n, w in sorted(P.items()):
            L.append(f"   {n}, 0, 0, {_e(-w * KN)}, 0, 0, 0, ")
        L += ["", "*ENDDATA"]
    else:
        L += ["*EIGEN-CTRL    ; Eigenvalue Analysis Control",
              "; TYPE, iFREQ, iITER, iDIM, TOL, bMINMAX, FRMIN, FRMAX, bSTRUM",
              f"   EIGEN, {n_modes}, 30, 1, 1e-10, NO, 0, 0, NO", "",
              "*ENDDATA"]

    stem = os.path.splitext(model_path)[0]
    out = stem + ("_grav_midas.mgt" if gravity else "_midas.mgt")
    with open(out, "w", encoding="cp1252", newline="\r\n") as fh:   # MIDAS expects CRLF
        fh.write("\n".join(L) + "\n")

    print(f"[export-mgt] {os.path.basename(model_path)}: {len(joints)} nodes, "
          f"{len(frames)} elements, {len(secs)} sections, {len(fixed)} restrained, "
          f"{len(spr)} springs, {len(masses)} masses, {len(dia)} diaphragm link group(s)")
    print(f"[export-mgt] OpenSees f [Hz]: {[round(float(x), 4) for x in freqs]}")
    print(f"[export-mgt] -> {out}")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    for p in [a for a in sys.argv[1:] if a != "--gravity"]:
        export(p, gravity="--gravity" in sys.argv[1:])
