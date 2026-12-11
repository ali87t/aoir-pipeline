"""
make_demo_frame.py — write a small synthetic steel frame IFC (IFC4) for trying the
pipeline on a "new" structure without any project data.

    python tools/make_demo_frame.py [out.ifc] [--bays-x 2] [--bays-y 1] [--storeys 2]

Frame: columns HEB200, beams IPE300, X-bracing L100X100X10 on the long sides and
L80X80X8 on the short sides, S275.
Members carry a swept-profile Body, an Axis line, a material profile set and are
contained in IfcBuildingStorey — the same information a Revit/Tekla export gives.
"""

import argparse
import math
import os

import numpy as np
import ifcopenshell
import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.geometry
import ifcopenshell.api.material
import ifcopenshell.api.project
import ifcopenshell.api.pset
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.unit

api = ifcopenshell.api


def _placement_matrix(p0, p1):
    """4x4 matrix: origin p0, local Z along p0->p1, local X horizontal if possible."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    z = (p1 - p0) / np.linalg.norm(p1 - p0)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, p0
    return m


def build(out, bays_x=2, bays_y=1, storeys=2, span_x=6.0, span_y=5.0, h=3.5):
    f = api.project.create_file(version="IFC4")
    project = api.root.create_entity(f, ifc_class="IfcProject", name="Demo frame")
    api.unit.assign_unit(f, length={"is_metric": True, "raw": "METRE"})
    model = api.context.add_context(f, context_type="Model")
    body = api.context.add_context(f, context_type="Model", context_identifier="Body",
                                   target_view="MODEL_VIEW", parent=model)
    axis = api.context.add_context(f, context_type="Model", context_identifier="Axis",
                                   target_view="GRAPH_VIEW", parent=model)

    site = api.root.create_entity(f, ifc_class="IfcSite", name="Site")
    bldg = api.root.create_entity(f, ifc_class="IfcBuilding", name="Demo")
    api.aggregate.assign_object(f, relating_object=project, products=[site])
    api.aggregate.assign_object(f, relating_object=site, products=[bldg])
    levels = []
    for k in range(storeys + 1):
        st = api.root.create_entity(f, ifc_class="IfcBuildingStorey", name=f"Level {k}")
        st.Elevation = k * h
        api.geometry.edit_object_placement(f, product=st, matrix=_translation(0, 0, k * h))
        api.aggregate.assign_object(f, relating_object=bldg, products=[st])
        levels.append(st)

    steel = api.material.add_material(f, name="S275", category="steel")

    def iprof(name, d, b, tw, tf, r):
        return f.create_entity("IfcIShapeProfileDef", ProfileType="AREA", ProfileName=name,
                               OverallWidth=b, OverallDepth=d, WebThickness=tw,
                               FlangeThickness=tf, FilletRadius=r)

    profiles = {
        "HEB200": iprof("HEB200", 0.200, 0.200, 0.009, 0.015, 0.018),
        "IPE300": iprof("IPE300", 0.300, 0.150, 0.0071, 0.0107, 0.015),
        "L100X100X10": f.create_entity("IfcLShapeProfileDef", ProfileType="AREA",
                                       ProfileName="L100X100X10", Depth=0.1, Width=0.1,
                                       Thickness=0.01, FilletRadius=0.012),
        "L80X80X8": f.create_entity("IfcLShapeProfileDef", ProfileType="AREA",
                                    ProfileName="L80X80X8", Depth=0.08, Width=0.08,
                                    Thickness=0.008, FilletRadius=0.01),
    }

    def member(ifc_class, name, prof, p0, p1, storey):
        el = api.root.create_entity(f, ifc_class=ifc_class, name=name,
                                    predefined_type={"IfcColumn": "COLUMN", "IfcBeam": "BEAM",
                                                     "IfcMember": "BRACE"}[ifc_class])
        L = float(np.linalg.norm(np.subtract(p1, p0)))
        rep = api.geometry.add_profile_representation(f, context=body, profile=profiles[prof], depth=L)
        api.geometry.assign_representation(f, product=el, representation=rep)
        ax = api.geometry.add_axis_representation(f, context=axis, axis=[(0.0, 0.0, 0.0), (0.0, 0.0, L)])
        api.geometry.assign_representation(f, product=el, representation=ax)
        api.geometry.edit_object_placement(f, product=el, matrix=_placement_matrix(p0, p1))
        mset = api.material.add_material_set(f, name=prof, set_type="IfcMaterialProfileSet")
        api.material.add_profile(f, profile_set=mset, material=steel, profile=profiles[prof])
        api.material.assign_material(f, products=[el], material=mset)
        api.spatial.assign_container(f, relating_structure=storey, products=[el])
        pset = api.pset.add_pset(f, product=el, name="Pset_" + ifc_class[3:] + "Common")
        api.pset.edit_pset(f, pset=pset, properties={"LoadBearing": True, "Reference": prof})
        return el

    xs = [i * span_x for i in range(bays_x + 1)]
    ys = [j * span_y for j in range(bays_y + 1)]
    n = 0
    for k in range(storeys):
        z0, z1 = k * h, (k + 1) * h
        for x in xs:
            for y in ys:
                n += 1
                member("IfcColumn", f"C{n}", "HEB200", (x, y, z0), (x, y, z1), levels[k])
        for y in ys:
            for i in range(bays_x):
                n += 1
                member("IfcBeam", f"BX{n}", "IPE300", (xs[i], y, z1), (xs[i + 1], y, z1), levels[k + 1])
        for x in xs:
            for j in range(bays_y):
                n += 1
                member("IfcBeam", f"BY{n}", "IPE300", (x, ys[j], z1), (x, ys[j + 1], z1), levels[k + 1])
        # X-bracing: first bay of each long side, and each short side
        for y in ys:
            n += 1
            member("IfcMember", f"XB{n}", "L100X100X10", (xs[0], y, z0), (xs[1], y, z1), levels[k])
            n += 1
            member("IfcMember", f"XB{n}", "L100X100X10", (xs[1], y, z0), (xs[0], y, z1), levels[k])
        for x in (xs[0], xs[-1]):
            n += 1
            member("IfcMember", f"YB{n}", "L80X80X8", (x, ys[0], z0), (x, ys[1], z1), levels[k])
            n += 1
            member("IfcMember", f"YB{n}", "L80X80X8", (x, ys[1], z0), (x, ys[0], z1), levels[k])

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    f.write(out)
    print(f"[demo] {out}: {n} members, {storeys} storeys, {bays_x}x{bays_y} bays")


def _translation(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="examples/demo_frame.ifc")
    ap.add_argument("--bays-x", type=int, default=2)
    ap.add_argument("--bays-y", type=int, default=1)
    ap.add_argument("--storeys", type=int, default=2)
    a = ap.parse_args()
    build(a.out, a.bays_x, a.bays_y, a.storeys)
