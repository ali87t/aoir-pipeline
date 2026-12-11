"""
topo_brace_repair — extend/trim brace endpoints to structural frame joints.

Brace endpoints extracted from physical solids stop short of analytical
joints; this step snaps them to the reconstructed joint grid.
"""

import numpy as np

from .shared import np3, unit, dist3d, is_linear, is_brace, update_linear_geometry


def candidate_joints_for_endpoint(pt, joints, tol):
    p = np3(pt)
    out = []
    for j in joints:
        d = float(np.linalg.norm(p - np3(j)))
        if d <= tol:
            out.append((d, j))
    out.sort(key=lambda x: x[0])
    return out


def candidate_joints_near_line(start, end, joints, joint_tol, line_tol):
    a = np3(start)
    b = np3(end)
    d = unit(b - a)
    if d is None:
        return []
    L = float(np.linalg.norm(b - a))
    out = []
    for j in joints:
        p = np3(j)
        t = float(np.dot(p - a, d))
        foot = a + t * d
        perp = float(np.linalg.norm(p - foot))
        if -joint_tol <= t <= L + joint_tol and perp <= line_tol:
            out.append((perp, j))
    out.sort(key=lambda x: x[0])
    return out


def repair_single_brace(g, joints, cfg):
    tols = cfg["tolerances"]
    joint_tol = tols["brace_joint"]
    line_tol = tols["brace_line"]
    min_seg = tols["min_seg"]

    s0 = np3(g["geometry"]["start"])
    e0 = np3(g["geometry"]["end"])
    axis = unit(e0 - s0)
    if axis is None:
        return False

    L0 = float(np.linalg.norm(e0 - s0))

    start_cands = candidate_joints_for_endpoint(s0, joints, joint_tol)
    end_cands = candidate_joints_for_endpoint(e0, joints, joint_tol)
    line_cands = candidate_joints_near_line(s0, e0, joints, joint_tol, line_tol)
    line_joints = [j for _, j in line_cands[:20]]

    cands = [j for _, j in start_cands[:10]]
    cands += [j for _, j in end_cands[:10]]
    cands += line_joints

    uniq, seen = [], set()
    for j in cands:
        key = tuple(round(float(v), 6) for v in j)
        if key not in seen:
            seen.add(key)
            uniq.append(j)

    if len(uniq) < 2:
        # fallback: snap endpoints independently
        changed = False
        s = list(s0)
        e = list(e0)
        if start_cands:
            s = list(start_cands[0][1])
            changed = True
        if end_cands:
            e = list(end_cands[0][1])
            changed = True
        if changed and dist3d(s, e) >= min_seg:
            update_linear_geometry(g, s, e)
            return True
        return False

    best = None
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            p = np3(uniq[i])
            q = np3(uniq[j])
            L = float(np.linalg.norm(q - p))
            if L < min_seg:
                continue
            cand_axis = unit(q - p)
            if cand_axis is None:
                continue
            alignment = abs(float(np.dot(cand_axis, axis)))
            if alignment < 0.45:
                continue

            score_pq = dist3d(s0, p) + dist3d(e0, q)
            score_qp = dist3d(s0, q) + dist3d(e0, p)
            if score_qp < score_pq:
                p_use, q_use = q, p
                endpoint_score = score_qp
            else:
                p_use, q_use = p, q
                endpoint_score = score_pq

            length_penalty = abs(L - L0) / max(L0, 1e-6)
            score = endpoint_score + 2.0 * (1.0 - alignment) + 0.5 * length_penalty

            if best is None or score < best[0]:
                best = (score, p_use, q_use, alignment, endpoint_score)

    if best is None:
        return False

    score, p_use, q_use, alignment, endpoint_score = best

    # Guard against jumping to a wrong bay: large endpoint moves are only
    # accepted when line alignment is very strong.
    if endpoint_score > 2.2 * joint_tol and alignment < 0.85:
        return False

    update_linear_geometry(g, p_use, q_use)
    return True


def repair_brace_endpoints(geometry_data, joints, cfg):
    updated = 0
    for g in geometry_data:
        if not is_linear(g) or not is_brace(g):
            continue
        if repair_single_brace(g, joints, cfg):
            updated += 1
    print(f"[topology] Brace endpoint repair: {updated} braces updated")
    return geometry_data
