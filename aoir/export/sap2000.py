"""
sap2000.py — AO-IR model (fea_basic.json or fea_updated.json) -> SAP2000 .s2k
that reproduces the OpenSees reference model exactly.

    python -m aoir --case <name> export                  # fea_basic + latest fea_updated
    python -m aoir.export.sap2000 <path/to/fea_*.json>   # any model file
    ... --gravity    also: physical gravity case (R1.4) -> <name>_grav_sap.s2k
                     + <name>_ops_static.json (OpenSees reference)

Writes, next to the input:
    <name>_sap.s2k          SAP2000 text model (File > Import > SAP2000 .s2k)
    <name>_ops_modes.json   OpenSees reference: frequencies + mode shapes at all
                            joints (for compare_sap.py)

Principle: export what OpenSees actually builds. The model is built with
ops_builder.build() (the single source of truth) and then read back:
  * joints, restraints, lumped masses  -> queried from the built OpenSees domain
                                          (getNodeTags / getFixedDOFs / nodeMass),
                                          so every implicit idealisation travels:
                                          truss-only pins, zero-mass floor-node
                                          pins, synthetic masters, Izz.
  * frames                             -> General sections with the stiffness
                                          OpenSees uses: A, J, I33*f, I22*f
                                          (f = release_i_factor on released
                                          members — OpenSees keeps them
                                          continuous with reduced I, so NO SAP
                                          end releases are written); shear
                                          areas 0 (Euler-Bernoulli, as
                                          elasticBeamColumn). Local-axis angle
                                          maps 1:1 (OpenSees local y = SAP 3,
                                          local z = SAP 2, for vertical and
                                          non-vertical members alike).
  * support springs (k_trans, k_rot, k_trans_map, k_rot_map)
                                       -> SAP joint springs on the free DOFs,
                                          same per-DOF rule as ops_builder.
  * rigid diaphragms                   -> SAP Diaphragm constraints, same
                                          joint filtering as ops_builder
                                          (flexible levels: none).
  * mass                               -> joint masses only; material UnitMass
                                          = 0 and mass source = joint masses,
                                          so nothing is counted twice.
"""

import json
import math
import os
import sys

from aoir.fea import ops_builder as ob

ops = ob.ops
DOFN = ("UX", "UY", "UZ", "RX", "RY", "RZ")


def _fmt(v):
    return f"{v:.6e}"


def _springs(s):
    """Per-DOF spring stiffness of one support, same rule as ops_builder."""
    fix = [int(f) for f in s["fix"]]
    k = [0.0] * 6
    k_tr = float(s.get("k_trans", 0.0) or 0.0)
    k_ro = float(s.get("k_rot", 0.0) or 0.0)
    kt_map = {str(a).upper(): float(b or 0.0)
              for a, b in (s.get("k_trans_map") or {}).items()}
    for d, dn in enumerate(DOFN[:3]):
        if fix[d] == 0:
            k[d] += kt_map.get(dn, k_tr) if kt_map else k_tr
    for d in range(3, 6):
        if fix[d] == 0 and k_ro > 0:
            k[d] += k_ro
    for dn, kd in (s.get("k_rot_map") or {}).items():
        i = DOFN.index(str(dn).upper())
        if fix[i] == 0:
            k[i] += float(kd or 0.0)          # added on top, as ops_builder
    return k


def _sap_angle(pi, pj, angle_deg):
    """SAP local-axis angle that puts SAP local 2 on OpenSees local z.
    OpenSees: vecxz = X for 'steep' members (dz > dx, dy), else Z, rotated by
    the section angle about the member axis. SAP default local 2: +X for
    exactly vertical members, else the upward normal in the (1, Z) plane.
    The two defaults differ for steep non-vertical members, so the angle is
    computed, not copied."""
    ax = [pj[i] - pi[i] for i in range(3)]
    Lx = math.sqrt(sum(a * a for a in ax)) or 1.0
    x = [a / Lx for a in ax]
    dx, dy, dz = abs(ax[0]), abs(ax[1]), abs(ax[2])
    base = (1.0, 0.0, 0.0) if (dz > dx and dz > dy) else (0.0, 0.0, 1.0)
    v = ob._rotate_about(tuple(x), base, float(angle_deg or 0.0))

    def perp(u):
        d = sum(u[i] * x[i] for i in range(3))
        w = [u[i] - d * x[i] for i in range(3)]
        n = math.sqrt(sum(c * c for c in w)) or 1.0
        return [c / n for c in w]
    z_ops = perp(v)
    # SAP treats a member as vertical only when it is (numerically) vertical
    d2 = [1.0, 0.0, 0.0] if abs(x[2]) > 1.0 - 5e-7 else perp((0.0, 0.0, 1.0))
    cr = [d2[1] * z_ops[2] - d2[2] * z_ops[1], d2[2] * z_ops[0] - d2[0] * z_ops[2],
          d2[0] * z_ops[1] - d2[1] * z_ops[0]]
    sn = sum(cr[i] * x[i] for i in range(3))
    cs = sum(d2[i] * z_ops[i] for i in range(3))
    return math.degrees(math.atan2(sn, cs))


def export(model_path, n_modes=12, gravity=False):
    """gravity=False: modal model (published path, unchanged).
    gravity=True: the physical gravity case of static_basic as load pattern
    DEAD / linear static case GRAV on the gravity build (UZ live at mass-less
    floor nodes, no masses) -> <name>_grav_sap.s2k + <name>_ops_static.json."""
    with open(model_path, encoding="utf-8") as f:
        model = json.load(f)
    if gravity:
        from aoir.export import gravity as gv
        r = ob.build(model, verbose=False, gravity=True)
        P, sw, fl = gv.loads(model, r)
        freqs, solver, mpr, tot_mass = [], None, {}, []
    else:
        r = ob.build(model, verbose=False)
        freqs, solver = ob.eigen(n_modes, verbose=False)
    try:                                      # mass participation (%), as SAP
        if gravity:
            raise ValueError
        mp = ops.modalProperties("-return")
        mpr = {k: [float(v) for v in mp[f"partiMassRatios{k}"][:len(freqs)]]
               for k in ("MX", "MY", "RMZ")}
        tot_mass = [float(v) for v in mp.get("totalMass", [])]
    except Exception:
        mpr, tot_mass = {}, []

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

    # release factor exactly as ops_builder resolves it
    analysis = model.get("analysis", {}) or {}
    rif = float(analysis.get("release_i_factor", ob.DEFAULT_RELEASE_I_FACTOR))

    # -- frames -> General sections keyed by stiffness ----------------------
    secs, frames = {}, []
    for e in r["elements"]:
        if e.get("element_type") == "truss":
            key = ("T", round(e["Area"], 12), e["E"])
            props = dict(A=e["Area"], E=e["E"], G=e["E"] / 2.6, J=1e-12,
                         I33=1e-12, I22=1e-12, nu=0.3)
        else:
            rel = e.get("releases", {"i": [0] * 6, "j": [0] * 6})
            released = bool(rel["i"][4] or rel["i"][5] or rel["j"][4] or rel["j"][5])
            f_el = e.get("release_i_factor")
            fct = ((float(f_el) if f_el is not None else rif) if released else 1.0)
            nu = ob._poisson(e["material"])
            props = dict(A=e["Area"], E=e["E"], G=e["E"] / (2 * (1 + nu)),
                         J=e["J"], I33=e["I33"] * fct, I22=e["I22"] * fct, nu=nu)
            key = ("F", e.get("section", "S"), round(fct, 9),
                   tuple(float(f"{props[k]:.9e}") for k in ("A", "E", "G", "J", "I33", "I22")))
        if key not in secs:
            base = str(e.get("section", "S")).replace(" ", "_")[:20]
            tag = "T" if key[0] == "T" else ("" if key[2] == 1.0 else f"_f{key[2]:g}")
            name = f"{base}{tag}"
            while name in {v[0] for v in secs.values()}:
                name += "x"
            secs[key] = (name, props)
        frames.append((e, secs[key][0]))

    mats = {}
    for name, p in secs.values():
        mk = (p["E"], round(p["nu"], 4))
        if mk not in mats:
            mats[mk] = f"MAT{len(mats) + 1}"

    # -- diaphragms: same joint filtering as ops_builder --------------------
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
            dia.append((d.get("name", f"D{m}"), [m] + sl))

    # -- write ----------------------------------------------------------------
    L = ['TABLE:  "PROGRAM CONTROL"',
         '   ProgramName=SAP2000   Version=26.2.0   ProgLevel=Ultimate   LicenseOS=Yes'
         '   CurrUnits="N, m, C"',
         '',
         'TABLE:  "ACTIVE DEGREES OF FREEDOM"',
         '   UX=Yes   UY=Yes   UZ=Yes   RX=Yes   RY=Yes   RZ=Yes', '',
         'TABLE:  "JOINT COORDINATES"']
    # joints with no frame (synthetic diaphragm master) must be "special", or
    # SAP2000 deletes them on import together with their mass and constraint
    framed = {e["node_i"] for e in r["elements"]} | {e["node_j"] for e in r["elements"]}
    for n in joints:
        x, y, z = ops.nodeCoord(n)
        sj = "No" if n in framed else "Yes"
        L.append(f'   Joint={n}   CoordSys=GLOBAL   CoordType=Cartesian'
                 f'   XorR={x:.6f}   Y={y:.6f}   Z={z:.6f}   SpecialJt={sj}')
    L.append('')

    L.append('TABLE:  "JOINT RESTRAINT ASSIGNMENTS"')
    for n, dofs in sorted(fixed.items()):
        fx = [0] * 6
        for d in dofs:
            fx[int(d) - 1] = 1
        L.append(f'   Joint={n}   ' + '   '.join(
            f'{k}={"Yes" if v else "No"}' for k, v in
            zip(("U1", "U2", "U3", "R1", "R2", "R3"), fx)))
    L.append('')

    spr = []
    for s in r["supports"]:
        k = _springs(s)
        if any(v > 0 for v in k):
            spr.append((s["node_id"], k))
    if spr:
        L.append('TABLE:  "JOINT SPRING ASSIGNMENTS 1 - UNCOUPLED"')
        for n, k in spr:
            L.append(f'   Joint={n}   CoordSys=GLOBAL   ' + '   '.join(
                f'{nm}={_fmt(v)}' for nm, v in zip(("U1", "U2", "U3", "R1", "R2", "R3"), k)))
        L.append('')

    if masses:
        L.append('TABLE:  "JOINT ADDED MASS ASSIGNMENTS"')
        for n, m in masses.items():
            L.append(f'   Joint={n}   CoordSys=GLOBAL   Mass1={_fmt(m[0])}   Mass2={_fmt(m[1])}'
                     f'   Mass3={_fmt(m[2])}   MMI1={_fmt(m[3])}   MMI2={_fmt(m[4])}'
                     f'   MMI3={_fmt(m[5])}')
        L.append('')

    L.append('TABLE:  "MATERIAL PROPERTIES 01 - GENERAL"')
    for (E, nu), mn in mats.items():
        L.append(f'   Material={mn}   Type=Steel   Grade=AOIR   SymType=Isotropic   TempDepend=No')
    L += ['', 'TABLE:  "MATERIAL PROPERTIES 02 - BASIC MECHANICAL PROPERTIES"']
    for (E, nu), mn in mats.items():
        L.append(f'   Material={mn}   UnitWeight=0   UnitMass=0   E1={_fmt(E)}'
                 f'   G12={_fmt(E / (2 * (1 + nu)))}   U12={nu:.4f}   A1=0')
    L += ['', 'TABLE:  "MATERIAL PROPERTIES 03A - STEEL DATA"']
    for (E, nu), mn in mats.items():
        L.append(f'   Material={mn}   Fy=2.35E+08   Fu=3.6E+08   EffFy=2.585E+08'
                 f'   EffFu=3.96E+08   SSCurveOpt=Simple   SSHysType=Kinematic'
                 f'   SHard=0.015   SMax=0.11   SRup=0.17   FinalSlope=-0.1'
                 f'   CoupModType="Von Mises"')
    L.append('')

    L.append('TABLE:  "FRAME SECTION PROPERTIES 01 - GENERAL"')
    for name, p in secs.values():
        mn = mats[(p["E"], round(p["nu"], 4))]
        L.append(f'   SectionName={name}   Material={mn}   Shape=General'
                 f'   t3=0.1   t2=0.1   Area={_fmt(p["A"])}   TorsConst={_fmt(p["J"])}'
                 f'   I33={_fmt(p["I33"])}   I22={_fmt(p["I22"])}   I23=0'
                 f'   AS2=0   AS3=0   AMod=1   A2Mod=1   A3Mod=1   JMod=1'
                 f'   I2Mod=1   I3Mod=1   MMod=1   WMod=1')
    L.append('')

    L.append('TABLE:  "CONNECTIVITY - FRAME"')
    for e, _ in frames:
        L.append(f'   Frame={e["id"]}   JointI={e["node_i"]}   JointJ={e["node_j"]}   IsCurved=No')
    L += ['', 'TABLE:  "FRAME SECTION ASSIGNMENTS"']
    for e, sn in frames:
        L.append(f'   Frame={e["id"]}   SectionType=General   AutoSelect=N.A.'
                 f'   AnalSect={sn}   MatProp=Default')
    # no SAP auto-meshing: a frame must not be split (and connected) at joints
    # or frames lying along it — OpenSees connects members only at their ends
    L += ['', 'TABLE:  "FRAME AUTO MESH ASSIGNMENTS"']
    for e, _ in frames:
        L.append(f'   Frame={e["id"]}   AutoMesh=No   AtJoints=No   AtFrames=No'
                 f'   NumSegments=0   MaxLength=0   MaxDegrees=0')
    L += ['', 'TABLE:  "FRAME LOCAL AXES ASSIGNMENTS 1 - TYPICAL"']
    for e, _ in frames:
        a = _sap_angle(node_map[e["node_i"]], node_map[e["node_j"]], e.get("angle", 0.0))
        L.append(f'   Frame={e["id"]}   Angle={a:.6f}   AdvanceAxes=No')
    L.append('')

    if dia:
        L.append('TABLE:  "CONSTRAINT DEFINITIONS - DIAPHRAGM"')
        for nm, _ in dia:
            L.append(f'   Name={nm}   CoordSys=GLOBAL   Axis=Z   MultiLevel=No')
        L += ['', 'TABLE:  "JOINT CONSTRAINT ASSIGNMENTS"']
        for nm, js in dia:
            for n in js:
                L.append(f'   Joint={n}   Constraint={nm}   Type=Diaphragm')
        L.append('')

    if gravity:
        L += ['TABLE:  "LOAD PATTERN DEFINITIONS"',
              '   LoadPat=DEAD   DesignType=Dead   SelfWtMult=0', '',
              'TABLE:  "JOINT LOADS - FORCE"']
        for n, w in sorted(P.items()):
            L.append(f'   Joint={n}   LoadPat=DEAD   CoordSys=GLOBAL   F1=0   F2=0'
                     f'   F3={_fmt(-w)}   M1=0   M2=0   M3=0')
        L += ['', 'TABLE:  "LOAD CASE DEFINITIONS"',
              '   Case=GRAV   Type=LinStatic   InitialCond=Zero   RunCase=Yes', '',
              'TABLE:  "CASE - STATIC 1 - LOAD ASSIGNMENTS"',
              '   Case=GRAV   LoadType="Load pattern"   LoadName=DEAD   LoadSF=1', '',
              'END TABLE DATA']
    else:
        L += ['TABLE:  "MASS SOURCE"',
              '   MassSource=MSSSRC1   Elements=Yes   Masses=Yes   Loads=No   IsDefault=Yes', '',
              'TABLE:  "LOAD PATTERN DEFINITIONS"',
              '   LoadPat=DEAD   DesignType=Dead   SelfWtMult=0', '',
              'TABLE:  "LOAD CASE DEFINITIONS"',
              '   Case=MODAL   Type=LinModal   InitialCond=Zero   MassSource=MSSSRC1'
              '   RunCase=Yes', '',
              'TABLE:  "CASE - MODAL 1 - GENERAL"',
              f'   Case=MODAL   ModeType=Eigen   MaxNumModes={n_modes}   MinNumModes=1'
              '   EigenShift=0   EigenCutoff=0   EigenTol=1E-09   AutoShift=Yes', '',
              'END TABLE DATA']

    stem = os.path.splitext(model_path)[0]
    if gravity:
        s2k = stem + "_grav_sap.s2k"
        with open(s2k, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        res = gv.solve(r, P)
        ref = stem + "_ops_static.json"
        gv.write_reference(ref, model_path, res, sw, fl)
        uz = max((abs(d[2]), j) for j, d in res["disp"].items())
        print(f"[export] gravity {os.path.basename(model_path)}: {len(joints)} joints, "
              f"{len(frames)} frames, {len(P)} loaded joints, applied "
              f"{res['applied_N'] / 1e3:.2f} kN (self-weight {sw / 1e3:.2f}, floor {fl / 1e3:.2f}), "
              f"sum Rz {res['total_reaction_N'][2] / 1e3:.2f} kN, max |UZ| "
              f"{uz[0] * 1e3:.3f} mm at joint {uz[1]}")
        print(f"[export] -> {s2k}")
        print(f"[export] -> {ref}")
        return s2k, ref
    s2k = stem + "_sap.s2k"
    with open(s2k, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    shapes = {str(n): [[float(v) for v in ops.nodeEigenvector(n, k + 1)[:3]]
                       for k in range(len(freqs))] for n in joints}
    ref = stem + "_ops_modes.json"
    with open(ref, "w", encoding="utf-8") as fh:
        json.dump({"model": os.path.abspath(model_path), "solver": solver,
                   "freqs": [float(x) for x in freqs], "mpr_pct": mpr,
                   "total_mass": tot_mass, "shapes": shapes}, fh)

    print(f"[export] {os.path.basename(model_path)}: {len(joints)} joints, "
          f"{len(frames)} frames, {len(secs)} sections, {len(fixed)} restrained, "
          f"{len(spr)} springs, {len(masses)} masses, "
          f"{sum(len(j) for _, j in dia)} diaphragm joints in {len(dia)} diaphragm(s)")
    print(f"[export] OpenSees f [Hz]: {[round(float(x), 4) for x in freqs]}")
    print(f"[export] -> {s2k}")
    print(f"[export] -> {ref}")
    return s2k, ref


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--gravity"]
    if not args:
        print(__doc__)
        raise SystemExit(1)
    for p in args:
        export(p, gravity="--gravity" in sys.argv[1:])
