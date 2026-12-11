"""
objective.py — MAC, mode pairing, and the model-updating cost function.

                N                                    2         N
    J(theta) = lam_f * SUM q_i ( (f_i^mod - f_i^meas) )   +  lam_m * SUM q_i (1 - MAC_i)
                i=1        ( eps_f * f_i^meas      )              i=1      -----------
                                                                            eps_MAC

Design notes
------------
* eps_f / eps_MAC are measurement tolerances, not tuning knobs. They make each
  residual dimensionless AND interpretable: a mode sitting exactly at its
  tolerance contributes q_i to J. That is what lets lam_f = lam_m = 1 be a
  defensible default rather than a fudge factor.
* q_i are per-mode confidence weights, normalised to sum to 1 by the caller
  (the GUI does this on save). lam, q and eps are formally redundant —
  q_i/eps^2 collapses to one effective weight — so the paper must state
  lam_f = lam_m = 1 and sum(q_i) = 1, or a reviewer will read it as tuned.
* The frequency term is quadratic in the residual; the MAC term is linear in
  (1 - MAC). This is intentional: MAC deficiency is already quadratic in shape
  error, so a linear penalty keeps both terms of comparable order.
* Pairing by MAC, not by index. Modes switch order during a PSO run; index
  pairing silently compares mode 1 against whatever happens to be first and
  corrupts J without any visible symptom.
* A measured mode the model cannot reproduce at all is EXCLUDED by giving it
  q_i = 0 — that is the supported mechanism, and it is exact: every term is
  multiplied by q_i. If such a mode is left with q_i > 0 it cannot be paired,
  and evaluate() charges `unpaired_penalty` (per unit q) instead of a residual.
  That penalty is a convention, not a derived quantity: it exists only so a
  model that fails to produce a required mode is not silently rewarded. Runs
  that rely on it are reported in the result dict under "unpaired" so the
  caller can warn. Set q_i = 0 rather than tuning it.
"""

import numpy as np

FAIL_COST = 1e12


# ---------------------------------------------------------------------------
def mac(a, b) -> float:
    """
    Modal Assurance Criterion between two shape vectors.
    Scale- and sign-invariant, so measured shapes need no normalisation.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    na = float(a @ a)
    nb = float(b @ b)
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    return float((a @ b) ** 2 / (na * nb))


def mac_matrix(model_shapes, meas_shapes) -> np.ndarray:
    """(n_model, n_meas) MAC matrix."""
    model_shapes = np.atleast_2d(model_shapes)
    meas_shapes = np.atleast_2d(meas_shapes)
    M = np.zeros((model_shapes.shape[0], meas_shapes.shape[0]))
    for i in range(model_shapes.shape[0]):
        for j in range(meas_shapes.shape[0]):
            M[i, j] = mac(model_shapes[i], meas_shapes[j])
    return M


# ---------------------------------------------------------------------------
def _windowed_mac(model_freqs, meas_freqs, model_shapes, meas_shapes, f_window):
    """MAC(model i, measured j) with candidates outside the relative frequency
    window zeroed — the matrix the "mac" pairings work on."""
    M = mac_matrix(model_shapes, meas_shapes)
    if f_window:
        fm = np.asarray(model_freqs, dtype=float)[:, None]
        fx = np.asarray(meas_freqs, dtype=float)[None, :]
        M = np.where(np.abs(fm - fx) / fx > float(f_window), 0.0, M)
    return M


def _tie_break(pairs, M, model_freqs, meas_freqs, gap, thr):
    """Within a MAC tie (candidates within `gap` of the paired MAC, above the
    threshold, not used by another target) take the candidate closest in
    frequency. One-to-one is preserved."""
    pairs = list(pairs)
    for j, i in enumerate(pairs):
        if i is None:
            continue
        taken = {p for jj, p in enumerate(pairs) if jj != j and p is not None}
        cand = [k for k in range(M.shape[0])
                if k not in taken and M[k, j] > 0.0 and M[k, j] >= thr
                and M[k, j] >= M[i, j] - gap]
        if cand:
            pairs[j] = int(min(cand, key=lambda k: abs(model_freqs[k] - meas_freqs[j])))
    return pairs


def pair_detail(M, pairs, ambiguity_gap=0.05):
    """Per target: paired candidate, its MAC, the best OTHER candidate (runner-up)
    and the MAC gap; ambiguous when the gap is below ambiguity_gap.
    M is (n_candidates, n_targets); pairs as returned by pair_modes."""
    out = []
    for j in range(M.shape[1]):
        i = pairs[j]
        col = M[:, j]
        others = [k for k in range(M.shape[0]) if k != i]
        r = max(others, key=lambda k: col[k]) if others else None
        m_i = float(col[i]) if i is not None else 0.0
        m_r = float(col[r]) if r is not None else 0.0
        out.append({"pair": i, "mac": round(m_i, 4),
                    "runner_up": r, "runner_mac": round(m_r, 4),
                    "gap": round(m_i - m_r, 4),
                    "ambiguous": bool(i is not None and m_i - m_r < ambiguity_gap)})
    return out


def pair_modes(model_freqs, meas_freqs, model_shapes=None, meas_shapes=None,
               method="mac", baseline_shapes=None, mac_min=0.0,
               f_window=None, tie_break_gap=None) -> list:
    """
    Assign each measured mode a model mode index.

    Returns a list of length len(meas_freqs); entry j is the model index paired
    to measured mode j, or None if nothing could be paired.

    method="mac_hungarian": as "mac" but the one-to-one assignment maximises the
                            TOTAL MAC (Hungarian, scipy linear_sum_assignment)
                            on the same windowed, thresholded matrix.
    tie_break_gap         : "mac" / "mac_hungarian" only. When another free
                            candidate's MAC is within this of the paired one,
                            the candidate closest in frequency wins. None/0
                            (default) = off, the published behaviour.
    method="mac"          : greedy best-MAC matching against MEASURED shapes.
                            mac_min : a pair below this MAC is left unpaired
                                      (charged unpaired_penalty unless q = 0).
                            f_window: candidates further than this relative
                                      distance from f_meas are not considered.
                            Defaults (0, None) reproduce the old behaviour.
    method="index"        : measured mode j -> model mode j.
    method="freq"         : nearest frequency, each model mode used at most once.
    method="mac_baseline" : match candidate modes to the BASELINE branch shapes
                            (same model, same DOFs) by MAC, one-to-one
                            (Hungarian). Measured mode j corresponds to baseline
                            branch j by position. Robust to eigenvalue crossings
                            and to the model having several modes of one type at
                            similar frequency — the pairing follows the shape,
                            not the index or frequency. baseline_shapes is
                            (n_branch, n_dof), rows ordered as the measured
                            targets.
    """
    n_meas = len(meas_freqs)
    n_mod = len(model_freqs)

    if method == "mac_baseline" and baseline_shapes is not None \
            and model_shapes is not None \
            and np.size(baseline_shapes) and np.size(model_shapes):
        base = np.atleast_2d(np.asarray(baseline_shapes, dtype=float))
        cand = np.atleast_2d(np.asarray(model_shapes, dtype=float))
        n_branch = base.shape[0]
        # M[c, b] = MAC(candidate c, baseline branch b)
        M = np.zeros((cand.shape[0], n_branch))
        for c in range(cand.shape[0]):
            for b in range(n_branch):
                M[c, b] = mac(cand[c], base[b])
        # one-to-one assignment maximising total MAC
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(-M)
            branch_to_cand = {int(b): int(c) for c, b in zip(rows, cols)}
        except Exception:
            # greedy fallback: strongest correspondence first
            branch_to_cand, used_c, used_b = {}, set(), set()
            order = np.dstack(np.unravel_index(np.argsort(M, axis=None)[::-1],
                                               M.shape))[0]
            for c, b in order:
                if b not in used_b and c not in used_c and M[c, b] > 0.0:
                    branch_to_cand[int(b)] = int(c)
                    used_b.add(int(b)); used_c.add(int(c))
                if len(used_b) == n_branch:
                    break
        # measured mode j -> baseline branch j -> candidate index
        return [branch_to_cand.get(j) for j in range(n_meas)]

    if method == "index":
        return [j if j < n_mod else None for j in range(n_meas)]

    if method in ("mac", "mac_hungarian") and model_shapes is not None \
            and meas_shapes is not None \
            and np.size(model_shapes) and np.size(meas_shapes):
        M = _windowed_mac(model_freqs, meas_freqs, model_shapes, meas_shapes, f_window)
        thr = max(float(mac_min or 0.0), 0.0)
        if method == "mac_hungarian":
            from scipy.optimize import linear_sum_assignment
            Mh = np.where(M >= thr, M, 0.0)
            rows, cols = linear_sum_assignment(-Mh)
            pairs = [None] * n_meas
            for i, j in zip(rows, cols):
                if Mh[i, j] > 0.0:
                    pairs[int(j)] = int(i)
            if tie_break_gap:
                pairs = _tie_break(pairs, M, model_freqs, meas_freqs, float(tie_break_gap), thr)
            return pairs
        pairs = [None] * n_meas
        used = set()
        # greedy over the whole matrix: strongest correspondence wins first
        order = np.dstack(np.unravel_index(np.argsort(M, axis=None)[::-1],
                                           M.shape))[0]
        for i, j in order:
            if pairs[j] is None and i not in used and M[i, j] > 0.0 \
                    and M[i, j] >= thr:
                pairs[j] = int(i)
                used.add(int(i))
            if all(p is not None for p in pairs) or len(used) == n_mod:
                break
        if tie_break_gap:
            pairs = _tie_break(pairs, M, model_freqs, meas_freqs, float(tie_break_gap), thr)
        return pairs

    # nearest frequency
    pairs = [None] * n_meas
    used = set()
    d = np.abs(np.asarray(model_freqs)[:, None] - np.asarray(meas_freqs)[None, :])
    order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
    for i, j in order:
        if pairs[j] is None and i not in used:
            pairs[j] = int(i)
            used.add(int(i))
        if all(p is not None for p in pairs) or len(used) == n_mod:
            break
    return pairs


# ---------------------------------------------------------------------------
def evaluate(res, obj_cfg: dict, meas_shapes=None, baseline_shapes=None) -> dict:
    """
    Compute J and its breakdown for one modal result.

    res       : modal.ModalResult
    obj_cfg   : {"lambda_f","lambda_m","eps_f","eps_mac","use_mode_shapes",
                 "pairing","modes":[{"id","f_meas","q"}, ...]}
    meas_shapes : (n_meas, n_sensor_dof) array, rows aligned with obj_cfg["modes"].
                  Required when use_mode_shapes is true.

    Returns
    -------
    {"J", "J_freq", "J_mac", "pairs", "f_model", "mac", "ok", "pair_detail"}
    pair_detail: per target {pair, mac, runner_up, runner_mac, gap, ambiguous}
                 (None when the pairing has no shape matrix)
    """
    modes = obj_cfg["modes"]
    f_meas = np.array([m["f_meas"] for m in modes], dtype=float)
    q = np.array([m.get("q", 1.0) for m in modes], dtype=float)
    if q.sum() > 0:
        q = q / q.sum()

    if not res.ok:
        return {"J": FAIL_COST, "J_freq": FAIL_COST, "J_mac": 0.0,
                "pairs": [None] * len(modes),
                "f_model": [None] * len(modes),
                "mac": [0.0] * len(modes), "unpaired": [], "suspect": [],
                "ok": False}

    lam_f = float(obj_cfg.get("lambda_f", 1.0))
    lam_m = float(obj_cfg.get("lambda_m", 1.0))
    eps_f = float(obj_cfg.get("eps_f", 0.02))
    eps_m = float(obj_cfg.get("eps_mac", 0.05))
    use_shapes = bool(obj_cfg.get("use_mode_shapes", False))
    unpaired_penalty = float(obj_cfg.get("unpaired_penalty", 1.0))
    # Relative frequency deviation above which a pairing is reported as
    # implausible. 0.25 = 25%: far outside any credible measurement or
    # modelling error, so the "match" is almost certainly spurious.
    suspect_dev = float(obj_cfg.get("suspect_dev", 0.25))

    pairing = obj_cfg.get("pairing", "mac")
    # mac_baseline needs the candidate shapes regardless of use_mode_shapes
    # (which controls the MAC *objective term*, not pairing).
    _model_shapes = res.shapes if (use_shapes or pairing == "mac_baseline") else None
    pairs = pair_modes(res.freqs, f_meas,
                       _model_shapes,
                       meas_shapes if use_shapes else None,
                       method=pairing,
                       baseline_shapes=baseline_shapes,
                       mac_min=obj_cfg.get("mac_min", 0.0),
                       f_window=obj_cfg.get("pair_window"),
                       tie_break_gap=obj_cfg.get("tie_break_gap"))

    # pairing diagnostics (R2.4): runner-up candidate and MAC gap per target,
    # on the matrix the pairing used. Does not enter J.
    amb_gap = float(obj_cfg.get("ambiguity_gap", 0.05))
    detail = None
    if pairing in ("mac", "mac_hungarian") and use_shapes and meas_shapes is not None \
            and res.shapes is not None and np.size(res.shapes):
        detail = pair_detail(_windowed_mac(res.freqs, f_meas, res.shapes, meas_shapes,
                                           obj_cfg.get("pair_window")), pairs, amb_gap)
    elif pairing == "mac_baseline" and baseline_shapes is not None \
            and res.shapes is not None and np.size(res.shapes):
        detail = pair_detail(mac_matrix(res.shapes, baseline_shapes), pairs, amb_gap)

    J_freq = 0.0
    J_mac = 0.0
    f_model, macs, unpaired = [], [], []

    for j, p in enumerate(pairs):
        if p is None:
            # No model mode corresponds to this measured one. Charge the
            # convention penalty, scaled by q — so q = 0 excludes the mode
            # exactly, and a required mode is not silently free.
            f_model.append(None)
            macs.append(0.0)
            if q[j] > 0.0:
                unpaired.append(modes[j]["id"])
            J_freq += q[j] * unpaired_penalty
            if use_shapes:
                J_mac += q[j] * unpaired_penalty / eps_m
            continue

        fm = float(res.freqs[p])
        f_model.append(fm)
        r = (fm - f_meas[j]) / (eps_f * f_meas[j])
        J_freq += q[j] * r * r

        if use_shapes and meas_shapes is not None:
            mv = mac(res.shapes[p], np.asarray(meas_shapes)[j])
            macs.append(mv)
            J_mac += q[j] * (1.0 - mv) / eps_m
        else:
            macs.append(float("nan"))

    # Pairing is greedy: every measured mode is assigned a model mode as long
    # as one is left, so a mode the model cannot reproduce does NOT come back
    # as None — it comes back paired to something absurd. Flag those by residual
    # size instead, or they silently dominate J with a term no parameter can
    # reduce.
    suspect = []
    for j, p in enumerate(pairs):
        if p is None or q[j] <= 0.0:
            continue
        dev = abs(res.freqs[p] - f_meas[j]) / f_meas[j]
        if dev > suspect_dev:
            suspect.append({"id": modes[j]["id"], "f_meas": float(f_meas[j]),
                            "f_model": float(res.freqs[p]),
                            "dev_pct": float(dev * 100)})

    J = lam_f * J_freq + (lam_m * J_mac if use_shapes else 0.0)
    return {"J": float(J), "J_freq": float(J_freq), "J_mac": float(J_mac),
            "pairs": pairs, "f_model": f_model, "mac": macs,
            "unpaired": unpaired, "suspect": suspect, "ok": True,
            "pair_detail": detail}
