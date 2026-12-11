"""
plot_results.py — figures from pso_log.json.

    save_all_plots(log_dict, plots_dir)

Writes convergence.png, frequencies.png, parameters.png. Headless (Agg); the
launcher opens the PNGs with the system viewer rather than embedding a canvas.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 150,
})

C = {"meas": "#2c7bb6", "base": "#d7191c", "upd": "#1a9641", "conv": "#d95f02"}


def plot_convergence(log, d):
    h = np.asarray(log["history"], dtype=float)
    if h.size == 0:
        return
    it = np.arange(1, len(h) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    positive = h[h > 0]
    if positive.size:
        ax.semilogy(it, np.clip(h, positive.min() * 1e-2, None),
                    color=C["conv"], lw=1.8)
    else:
        ax.plot(it, h, color=C["conv"], lw=1.8)
    i = int(np.argmin(h))
    ax.scatter([i + 1], [h[i]], color=C["conv"], s=55, zorder=5,
               label=f"best {h[i]:.3e} @ iter {i+1}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective  J")
    ax.set_title("PSO convergence")
    ax.set_xlim(1, len(h))
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "convergence.png"))
    plt.close(fig)


def plot_frequencies(log, d):
    modes = log["objective"]["modes"]
    meas = np.array([m["f_meas"] for m in modes], float)
    base = np.array([np.nan if v is None else v for v in log["baseline"]["paired"]], float)
    upd = np.array([np.nan if v is None else v for v in log["updated"]["paired"]], float)
    if meas.size == 0:
        return

    x = np.arange(len(meas))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - w, meas, w, color=C["meas"], label="Measured", zorder=3)
    ax.bar(x, base, w, color=C["base"], alpha=0.75, label="Baseline", zorder=3)
    ax.bar(x + w, upd, w, color=C["upd"], label="Updated", zorder=3)

    top = np.nanmax(np.concatenate([meas, base, upd]))
    for i in range(len(meas)):
        if np.isfinite(upd[i]):
            e = (upd[i] - meas[i]) / meas[i] * 100
            ax.text(x[i] + w, upd[i] + top * 0.015, f"{e:+.2f}%",
                    ha="center", va="bottom", fontsize=8, color=C["upd"])
        if np.isfinite(base[i]):
            e = (base[i] - meas[i]) / meas[i] * 100
            ax.text(x[i], base[i] + top * 0.015, f"{e:+.1f}%",
                    ha="center", va="bottom", fontsize=7.5, color=C["base"],
                    alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Mode {m['id']}" for m in modes])
    ax.set_ylabel("Natural frequency (Hz)")
    ax.set_title("Measured vs baseline vs updated")
    ax.set_ylim(0, top * 1.2)
    ax.legend(framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "frequencies.png"))
    plt.close(fig)


def plot_parameters(log, d):
    rows = [r for r in log["theta"] if not r.get("fixed")]
    if not rows:
        return
    names = [r["name"] for r in rows]
    vals = [float(r["value"]) for r in rows]
    kinds = [r["kind"] for r in rows]

    # Springs live on a log scale and share no axis with multipliers.
    is_k = [k.startswith("K_") for k in kinds]
    n_ax = int(any(is_k)) + int(not all(is_k))
    fig, axes = plt.subplots(1, n_ax, figsize=(5.2 * n_ax, 4.2))
    axes = np.atleast_1d(axes)
    a = 0

    if not all(is_k):
        ax = axes[a]
        a += 1
        idx = [i for i, k in enumerate(is_k) if not k]
        ax.bar(range(len(idx)), [vals[i] for i in idx],
               color="#756bb1", width=0.55, zorder=3)
        ax.axhline(1.0, color="k", lw=1.1, ls="--", label="nominal")
        for j, i in enumerate(idx):
            ax.text(j, vals[i], f"{vals[i]:.4f}", ha="center", va="bottom",
                    fontsize=8.5)
        ax.set_xticks(range(len(idx)))
        ax.set_xticklabels([names[i] for i in idx], rotation=20, ha="right")
        ax.set_ylabel("multiplier")
        ax.set_title("Calibrated multipliers")
        ax.legend(framealpha=0.85)

    if any(is_k):
        ax = axes[a]
        idx = [i for i, k in enumerate(is_k) if k]
        ax.bar(range(len(idx)), [vals[i] for i in idx],
               color="#2c7bb6", width=0.55, zorder=3)
        ax.set_yscale("log")
        for j, i in enumerate(idx):
            ax.text(j, vals[i], f"{vals[i]:.3e}", ha="center", va="bottom",
                    fontsize=8.5)
        ax.set_xticks(range(len(idx)))
        ax.set_xticklabels([names[i] for i in idx], rotation=20, ha="right")
        ax.set_ylabel("stiffness  [N/m  |  N·m/rad]")
        ax.set_title("Calibrated springs")

    fig.tight_layout()
    fig.savefig(os.path.join(d, "parameters.png"))
    plt.close(fig)


def plot_freq_history(log, d):
    """Per-mode relative frequency error against iteration. Shows which modes
    drive the objective and which never move (no parameter has leverage)."""
    fh = log.get("freq_history")
    if not fh:
        return
    modes = log["objective"]["modes"]
    meas = np.array([m["f_meas"] for m in modes], float)
    A = np.array([[np.nan if v is None else v for v in row] for row in fh],
                 float)
    if A.size == 0:
        return
    err = (A - meas) / meas * 100.0
    it = np.arange(1, len(fh) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cmap = plt.get_cmap("tab10")
    for j, m in enumerate(modes):
        ax.plot(it, err[:, j], lw=1.7, color=cmap(j % 10),
                label=f"Mode {m['id']}  ({m['f_meas']:.2f} Hz)")
        if np.isfinite(err[-1, j]):
            ax.annotate(f"{err[-1, j]:+.2f}%", xy=(it[-1], err[-1, j]),
                        xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=cmap(j % 10))
    ax.axhline(0.0, color="k", lw=1.1, ls="--", zorder=1)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative frequency error (%)")
    ax.set_title("Per-mode convergence")
    ax.set_xlim(1, len(fh))
    ax.legend(framealpha=0.85, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "freq_history.png"))
    plt.close(fig)


def save_all_plots(log, plots_dir):
    os.makedirs(plots_dir, exist_ok=True)
    plot_convergence(log, plots_dir)
    plot_frequencies(log, plots_dir)
    plot_parameters(log, plots_dir)
    plot_freq_history(log, plots_dir)
