"""
calib_results.py — fig_calib_results.pdf (2 rows x 3 columns, STELLA + Exedra Hall)

    (a)/(d) frequency error baseline o -> updated *     (one row per OMA mode)
    (b)/(e) identified parameters across repeated PSO runs (one axis per parameter)
    (c)/(f) updated mode shapes of the paired modes

    python -m aoir.viz.calib_results            export both cases (if no cache) + figure
    python -m aoir.viz.calib_results fresh      re-run the modal export of both cases
    python -m aoir.viz.calib_results --config other.json

The per-case content (targets, parameters, runs, families) is in
paper/calib_results.json; each case is cases/<case>/ and its PSO runs are
data/updating/<run>/ inside it. Each case is exported in a subprocess with that
case active (aoir.fea.ops_builder + aoir.updating.objective), so pairs, MAC and J
are those of the PSO run. Cache: <out_dir>/_calib_<case>.json.
Output: <out_dir>/fig_calib_results.{pdf,png}
"""

import json
import math
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG = os.path.join(REPO, "paper", "calib_results.json")

# ═════════════════════════════════════════════════════════════════════════════
CFG = {
    "out_dir": os.path.join(REPO, "paper", "figures"),
    "formats": ["pdf", "png"],
    "dpi": 600,
    "width_mm": 180,               # drawn at final print size (18 cm x 12.7 cm)
    "height_mm": 127,
    "font": ["Times New Roman", "Times", "DejaVu Serif"],
    "font_size": 8,
    "font_small": 7,               # ticks, bounds, MAC, legend, mode labels (>= 7 pt)
    "view": {"elev": 28, "azim": -58},
    "mode_scale_frac": 0.10,
    "mode_zoom": 1.3,              # default 3D zoom of (c)/(f); per case: "mode_zoom"
    "sensor_tol_xy": 0.6,
}


def load_cfg(path=DEFAULT_CONFIG):
    """Merge the paper config (cases, out_dir) into CFG."""
    with open(path, encoding="utf-8") as f:
        user = json.load(f)
    for c in user["cases"].values():
        c["families"] = {int(k): v for k, v in (c.get("families") or {}).items()}
    CFG["cases"] = user["cases"]
    if user.get("out_dir"):
        CFG["out_dir"] = os.path.join(REPO, user["out_dir"])

# Wong / Okabe-Ito
BLUE, VERM = "#0072B2", "#D55E00"
FAM_COLOR = {1: BLUE, 2: VERM}
INK, INK2, GHOST = "#111111", "#555555", "#c8c8c8"
MODE_RAMP = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]


def _pkey(p):
    return "|".join(p["key"])


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ═════════════════════════════════════════════════════════════════════════════
# 1) EXPORT — runs inside one repo (subprocess, cwd = repo)
# ═════════════════════════════════════════════════════════════════════════════
def _fe_at_sensors(U, nm, J):
    ids = list(nm)
    C = np.array([nm[i] for i in ids])
    out = []
    for ch in J["channels"]:
        p, d = np.array(ch["point"], float), np.array(ch["dir"], float)
        dxy = np.hypot(C[:, 0] - p[0], C[:, 1] - p[1])
        line = [ids[i] for i in np.where(dxy < CFG["sensor_tol_xy"])[0]]
        if not line:
            u = U[ids[int(np.argmin(np.linalg.norm(C - p, axis=1)))]]
        else:
            best = {}
            for i in line:
                key = round(nm[i][2], 2)
                dd = math.hypot(nm[i][0] - p[0], nm[i][1] - p[1])
                if key not in best or dd < best[key][0]:
                    best[key] = (dd, i)
            line = [best[k][1] for k in sorted(best)]
            z = [nm[i][2] for i in line]
            k = int(np.searchsorted(z, p[2]))
            if k <= 0 or k >= len(z):
                u = U[line[0 if k <= 0 else -1]]
            else:
                a, b = line[k - 1], line[k]
                w = (p[2] - z[k - 1]) / ((z[k] - z[k - 1]) or 1.0)
                u = (1 - w) * U[a] + w * U[b]
        out.append(u @ d)
    return np.array(out).T


class _Res:
    def __init__(self, f, s):
        self.ok, self.freqs, self.shapes = True, np.asarray(f), np.asarray(s)


def export(case, out_path):
    """Runs in a subprocess with AOIR_CASE_DIR = cases/<case>."""
    c = CFG["cases"][case]
    from aoir import paths
    from aoir.fea import ops_builder as ob
    from aoir.updating import objective as objm
    import openseespy.opensees as ops
    repo = paths.CASE_DIR

    upd = paths.resolve(c["updating_dir"])
    pc = _load(os.path.join(upd, "pso_config.json"))
    oc = pc["objective"]
    nmod = int(pc.get("pso", {}).get("n_modes", 12))
    base_p = paths.resolve((pc.get("io") or {}).get("fea_basic") or "data/fea/fea_basic.json")

    oma, meas = None, None
    sp = oc.get("oma_shapes")
    if oc.get("use_mode_shapes") and sp:
        sp = paths.resolve(sp)
        if os.path.exists(sp):
            oma = _load(sp)
            rows = [int(np.argmin([abs(x["f_target"] - m["f_meas"]) for x in oma["modes"]]))
                    for m in oc["modes"]]
            meas = np.array([oma["modes"][k]["shape"] for k in rows])
        else:
            print(f"  WARNING: {sp} not found — MAC not available")

    res = {"case": case, "repo": repo, "updating_dir": c["updating_dir"],
           "baseline_file": base_p, "n_modes": nmod,
           "targets": [{"f_meas": float(m["f_meas"]), "q": float(m.get("q", 1.0))}
                       for m in oc["modes"]]}
    for tag, path in (("baseline", base_p), ("updated", os.path.join(upd, "fea_updated.json"))):
        M = _load(path)
        r = ob.build(M)
        f, _ = ob.eigen(nmod)
        f = np.asarray(f, float)[:nmod]
        nm = r["node_map"]
        U = {nid: np.array([ops.nodeEigenvector(nid, k + 1)[:3] for k in range(nmod)])
             for nid in nm}
        S = _fe_at_sensors(U, nm, oma) if oma is not None else np.zeros((nmod, 1))
        ev = objm.evaluate(_Res(f, S), oc, meas_shapes=meas)
        res[tag] = {"f": f.tolist(), "pairs": ev["pairs"], "mac": ev["mac"],
                    "J": ev["J"], "J_freq": ev["J_freq"], "J_mac": ev["J_mac"],
                    "file": path}
        if tag == "updated":
            want = sorted({p for p, t in zip(ev["pairs"], res["targets"])
                           if p is not None and t["q"] > 0})
            res["geom"] = {"nodes": {str(k): list(map(float, v)) for k, v in nm.items()},
                           "els": [[e["node_i"], e["node_j"]] for e in r["elements"]],
                           "U": {str(k): {str(n): U[n][k].tolist() for n in nm} for k in want}}
    with open(out_path, "w") as fh:
        json.dump(res, fh)
    print(f"  [{case}] exported -> {out_path}")


def _case_dir(case):
    d = os.path.join(REPO, "cases", CFG["cases"][case].get("case", case))
    if not os.path.isdir(d):
        sys.exit(f"  [{case}] case folder not found: {d} — fix 'case' in the config")
    return d


def _get_case(case, fresh):
    os.makedirs(CFG["out_dir"], exist_ok=True)
    p = os.path.join(CFG["out_dir"], f"_calib_{case}.json")
    if fresh or not os.path.exists(p):
        cdir = _case_dir(case)
        print(f"  [{case}] exporting from {cdir}")
        env = dict(os.environ, AOIR_CASE_DIR=cdir, PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
        subprocess.run([sys.executable, "-m", "aoir.viz.calib_results", "_export", case, p,
                        "--config", _CONFIG_PATH], cwd=REPO, env=env, check=True)
    return _load(p)


# ═════════════════════════════════════════════════════════════════════════════
# 2) DATA ASSEMBLY
# ═════════════════════════════════════════════════════════════════════════════
def _rows(case, D):
    """One row per OMA label: f_oma, baseline/updated Δf and MAC, updated FE mode."""
    c = CFG["cases"][case]
    act = sorted([j for j, t in enumerate(D["targets"]) if t["q"] > 0],
                 key=lambda j: D["targets"][j]["f_meas"])
    rep = [t for t in c["targets"] if not t.get("nr")]
    if len(rep) != len(act):
        sys.exit(f"  [{case}] {len(rep)} reproduced labels in CFG but {len(act)} "
                 f"targets with q > 0 in pso_config — fix CFG targets")
    jmap = dict(zip([t["label"] for t in rep], act))
    rows = []
    for t in c["targets"]:
        if t.get("nr"):
            rows.append({"label": t["label"], "f": t["f"], "nr": True, "ftxt": f"{t['f']:g}"})
            continue
        j = jmap[t["label"]]
        fm = D["targets"][j]["f_meas"]
        r = {"label": t["label"], "f": fm, "nr": False, "ftxt": f"{fm:.3f}"}
        ov = (c.get("pair_override") or {})
        for tag in ("baseline", "updated"):
            p = D[tag]["pairs"][j]
            fo = (ov.get(tag) or {}).get(t["label"])
            if fo is not None:
                p = int(np.argmin([abs(x - fo) for x in D[tag]["f"]]))
                if abs(D[tag]["f"][p] - fo) > 0.01 * fo:
                    print(f"  WARNING [{case}] {tag} {t['label']}: no FE mode near {fo} Hz "
                          f"(nearest {D[tag]['f'][p]:.3f})")
            r[tag] = None if p is None else {
                "mode": p, "f_fe": D[tag]["f"][p],
                "df": 100 * (D[tag]["f"][p] - fm) / fm,
                "mac": D[tag]["mac"][j]}
        rows.append(r)
    return rows


def _theta_value(log, keys):
    th = log.get("theta") if isinstance(log, dict) else None
    if not isinstance(th, list):
        return None
    for t in th:
        s = json.dumps({k: v for k, v in t.items() if k != "value"})
        if all(k in s for k in keys) and "value" in t:
            return float(t["value"])
    return None


def _runs(case):
    c = CFG["cases"][case]
    out = []
    for r in c["runs"]:
        if r.get("use", True) is False:
            continue
        vals, src = dict(r["values"]), "doc"
        root = c.get("runs_root")
        if root and not os.path.isabs(root):
            root = os.path.join(_case_dir(case), root)
        lp = os.path.join(root, r["name"], "pso_log.json") if root else None
        if lp and os.path.exists(lp):
            log = _load(lp)
            got = {_pkey(p): _theta_value(log, p["key"]) for p in c["params"]}
            if all(v is not None for v in got.values()):
                vals, src = got, "pso_log"
        out.append({**r, "values": vals, "src": src})
    return out


# ═════════════════════════════════════════════════════════════════════════════
# 3) PLOTTING
# ═════════════════════════════════════════════════════════════════════════════
def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": CFG["font"], "mathtext.fontset": "stix",
        "font.size": CFG["font_size"], "axes.titlesize": CFG["font_size"],
        "legend.fontsize": CFG["font_small"], "axes.linewidth": 0.5,
        "xtick.labelsize": CFG["font_small"], "ytick.labelsize": CFG["font_size"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 0,
    })


def _clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def panel_freq(ax, case, rows):
    from matplotlib.lines import Line2D
    c = CFG["cases"][case]
    n = len(rows)
    xs = [r[t]["df"] for r in rows if not r["nr"] for t in ("baseline", "updated") if r[t]]
    lo, hi = min(xs + [0.0]), max(xs + [0.0])
    pad = 0.08 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    hi_data = hi
    if c["show_mac"]:
        hi += 1.6 * (hi - lo)              # room for the MAC column inside the axis
    ax.axvline(0, color=INK2, lw=0.5, zorder=1)
    for i, r in enumerate(rows):
        y = n - 1 - i
        if r["nr"]:
            ax.text(lo, y, "  not reproduced", va="center",
                    color=INK2, style="italic", fontsize=CFG["font_small"], zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            continue
        b, u = r["baseline"], r["updated"]
        if b and u:
            ax.annotate("", xy=(u["df"], y), xytext=(b["df"], y),
                        arrowprops=dict(arrowstyle="-|>", color=GHOST, lw=1.0,
                                        shrinkA=3, shrinkB=3, mutation_scale=7), zorder=2)
        if b:
            ax.scatter(b["df"], y, s=20, facecolors="white", edgecolors=INK, lw=0.8, zorder=3)
        if u:
            ax.scatter(u["df"], y, s=20, color=BLUE, edgecolors="white", lw=0.6, zorder=4)
        if c["show_mac"] and b and u and b["mac"] is not None and np.isfinite(b["mac"]):
            ax.text(1.0, y, f"MAC {b['mac']:.2f}→{u['mac']:.2f}", va="center", ha="right",
                    color=INK2,
                    transform=ax.get_yaxis_transform(), fontsize=CFG["font_small"])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{r['label']}  {r['ftxt']} Hz" for r in rows][::-1])
    ax.set_xlim(lo, hi)
    if c["show_mac"]:                       # no ticks/grid under the MAC column
        from matplotlib.ticker import MaxNLocator
        ax.set_xticks([t for t in MaxNLocator(2, steps=[1, 2, 5, 10]).tick_values(lo, hi_data)
                       if lo <= t <= hi_data])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(r"$\Delta f$ [%]", labelpad=1)
    ax.grid(axis="x", color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)
    _clean(ax)
    return [Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4, label="Baseline"),
            Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", ms=4.5, label="Updated")]


def panel_params(ax, case, runs):
    from matplotlib.lines import Line2D
    c = CFG["cases"][case]
    P = c["params"]
    n = len(P)
    lg = c["params_log"]
    shared = len({tuple(p["bounds"]) for p in P}) == 1

    def tr(v, b):
        if lg:
            return (math.log10(v) - math.log10(b[0])) / (math.log10(b[1]) - math.log10(b[0]))
        return (v - b[0]) / (b[1] - b[0])

    for i, p in enumerate(P):
        y = n - 1 - i
        ax.plot([0, 1], [y, y], color=GHOST, lw=0.8, zorder=1, solid_capstyle="butt")
        ax.plot([0, 0], [y - 0.13, y + 0.13], color=GHOST, lw=0.8)
        ax.plot([1, 1], [y - 0.13, y + 0.13], color=GHOST, lw=0.8)
        if not shared or not lg:
            for x, v, ha in ((0, p["bounds"][0], "left"), (1, p["bounds"][1], "right")):
                ax.text(x, y - 0.2, f"{v:g}", ha=ha, va="top", color=INK2,
                        fontsize=CFG["font_small"])
        for r in sorted(runs, key=lambda r: r.get("reported", False)):
            v = r["values"].get(_pkey(p))
            if v is None:
                continue
            x = tr(v, p["bounds"])
            ax.scatter(x, y, s=18, marker="D", color=FAM_COLOR[r["family"]], edgecolors="white",
                       lw=0.4, alpha=0.9, zorder=3, clip_on=False)
            if r.get("reported"):
                ax.scatter(x, y, s=58, marker="s", facecolors="none", edgecolors=INK,
                           lw=0.7, zorder=4, clip_on=False)
    ax.set_yticks(range(n))
    ax.set_yticklabels([p["label"] for p in P][::-1])
    ax.set_xlim(-0.08, 1.06)
    ax.set_ylim(-0.7, n - 0.4)
    if shared and lg:
        b = P[0]["bounds"]
        e0, e1 = int(round(math.log10(b[0]))), int(round(math.log10(b[1])))
        ax.set_xticks([(e - e0) / (e1 - e0) for e in range(e0, e1 + 1)])
        ax.set_xticklabels([f"$10^{{{e}}}$" for e in range(e0, e1 + 1)])
        ax.set_xlabel("Support stiffness [N/m]", labelpad=1)
        ax.grid(axis="x", color="#eeeeee", lw=0.4)
        ax.set_axisbelow(True)
    else:
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)      # each line spans its bounds
    _clean(ax)
    fams = sorted({r["family"] for r in runs})
    h = [Line2D([], [], ls="", marker="o", mfc=FAM_COLOR[f], mec="white", ms=4.5,
                label=c["families"][f]) for f in fams]
    h.append(Line2D([], [], ls="", marker="s", mfc="none", mec=INK, ms=6,
                    label="Reported model"))
    return h


def panel_modes(fig, cell, case, D, rows):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    cmap = LinearSegmentedColormap.from_list("mode", MODE_RAMP)
    G = D["geom"]
    nm = {k: np.array(v) for k, v in G["nodes"].items()}
    els = [(str(i), str(j)) for i, j in G["els"] if str(i) in nm and str(j) in nm]
    P0 = np.array([nm[i] for e in els for i in e])
    L = np.ptp(P0[:, :2], 0).max()
    show = [r for r in rows if not r["nr"] and r["updated"]]
    c = CFG["cases"][case]
    sub = cell.subgridspec(1, len(show), wspace=c.get("mode_wspace", 0.0))
    lo, hi = P0.min(0), P0.max(0)
    pad = 0.06 * L
    for k, r in enumerate(show):
        m = r["updated"]["mode"]
        u = {n: np.array(v) for n, v in G["U"][str(m)].items()}
        umax = max(np.linalg.norm(u[i]) for e in els for i in e) or 1.0
        s = CFG["mode_scale_frac"] * L / umax
        ax = fig.add_subplot(sub[0, k], projection="3d")
        ax.view_init(**CFG["view"])
        ax.set_proj_type("ortho")
        ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_zlim(lo[2] - pad, hi[2] + pad)
        ax.set_box_aspect(tuple(np.maximum(hi - lo + 2 * pad, 1e-6)), zoom=c.get("mode_zoom", CFG["mode_zoom"]))
        ax.set_axis_off()
        ax.add_collection3d(Line3DCollection([[nm[i], nm[j]] for i, j in els],
                                             colors=GHOST, linewidths=0.25))
        mag = np.array([(np.linalg.norm(u[i]) + np.linalg.norm(u[j])) / 2 / umax
                        for i, j in els])
        ax.add_collection3d(Line3DCollection(
            [[nm[i] + s * u[i], nm[j] + s * u[j]] for i, j in els],
            colors=cmap(mag), linewidths=0.5))
        ax.set_title(f"{r['label']}  {r['updated']['f_fe']:.3f} Hz", pad=-2,
                     color=INK, fontsize=CFG["font_small"])


def figure(fresh=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()
    data = {k: _get_case(k, fresh) for k in ("stella", "exedra")}

    fig = plt.figure(figsize=(CFG["width_mm"] / 25.4, CFG["height_mm"] / 25.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 0.8, 1.95], left=0.135, right=0.995,
                          top=0.95, bottom=0.115, wspace=0.42, hspace=0.36)
    letters = iter("abcdef")
    for ri, case in enumerate(("stella", "exedra")):
        D = data[case]
        rows = _rows(case, D)
        runs = _runs(case)
        _report(case, D, rows, runs)
        a1 = fig.add_subplot(gs[ri, 0])
        h1 = panel_freq(a1, case, rows)
        a1.set_title(f"({next(letters)}) Frequency error", loc="left", color=INK)
        a2 = fig.add_subplot(gs[ri, 1])
        h2 = panel_params(a2, case, runs)
        a2.set_title(f"({next(letters)}) Parameters", loc="left", color=INK)
        panel_modes(fig, gs[ri, 2], case, D, rows)
        lt = next(letters)
        bb = gs[ri, 2].get_position(fig)
        fig.text(bb.x0, bb.y1 + 0.008, f"({lt}) Updated modes", color=INK,
                 ha="left", va="bottom")
        bb1 = gs[ri, 0].get_position(fig)
        fig.text(0.004, (bb1.y0 + bb1.y1) / 2, CFG["cases"][case]["title"], rotation=90,
                 ha="left", va="center", fontweight="bold", color=INK)
        hs = {h.get_label(): h for h in (h1 + h2)} if ri == 0 else {**hs, **{
            h.get_label(): h for h in (h1 + h2)}}
    # one legend line for the whole figure (family 1 = blue also marks the STELLA runs)
    from matplotlib.lines import Line2D
    leg = [hs["Baseline"], hs["Updated"],
           Line2D([], [], ls="", marker="D", mfc=FAM_COLOR[1], mec="white", ms=4,
                  label="PSO run, family 1"),
           Line2D([], [], ls="", marker="D", mfc=FAM_COLOR[2], mec="white", ms=4,
                  label="PSO run, family 2"),
           hs["Reported model"]]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=len(leg),
               frameon=False, handletextpad=0.25, columnspacing=1.4, borderaxespad=0)
    os.makedirs(CFG["out_dir"], exist_ok=True)
    for ext in CFG["formats"]:
        fig.savefig(os.path.join(CFG["out_dir"], f"fig_calib_results.{ext}"), dpi=CFG["dpi"])
    plt.close(fig)
    print("  figures/fig_calib_results.{" + ",".join(CFG["formats"]) + "}")


def _report(case, D, rows, runs):
    print(f"[{case}] updated = {os.path.join(D['repo'], D['updating_dir'])}   "
          f"J {D['baseline']['J']:.4f} -> {D['updated']['J']:.4f}")
    for r in rows:
        if r["nr"]:
            print(f"    {r['label']} {r['ftxt']:>6}  not reproduced")
            continue
        s = f"    {r['label']} {r['ftxt']:>6}"
        for t in ("baseline", "updated"):
            x = r[t]
            if x is None:
                s += f"  {t[:4]}: unpaired"
                continue
            mac = "" if x["mac"] is None or not np.isfinite(x["mac"]) else f" MAC {x['mac']:.2f}"
            s += f"  {t[:4]}: FE{x['mode'] + 1} {x['f_fe']:.3f} ({x['df']:+.2f}%){mac}"
        print(s)
    for r in runs:
        print(f"    run {r['name']:<7} fam {r['family']}  [{r['src']}]  " +
              "  ".join(f"{k.replace('|', ' ')}={v:.4g}" for k, v in r["values"].items()))


# ═════════════════════════════════════════════════════════════════════════════
_CONFIG_PATH = DEFAULT_CONFIG

if __name__ == "__main__":
    if "--config" in sys.argv:
        i = sys.argv.index("--config")
        _CONFIG_PATH = os.path.abspath(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    load_cfg(_CONFIG_PATH)
    if len(sys.argv) >= 4 and sys.argv[1] == "_export":
        export(sys.argv[2], sys.argv[3])
    else:
        figure(fresh="fresh" in sys.argv[1:])
