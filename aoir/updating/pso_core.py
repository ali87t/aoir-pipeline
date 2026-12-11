# =============================================================================
# pso_core.py — Particle Swarm Optimisation (pure Python + numpy)
# =============================================================================
"""
Minimises f(x) → float.

No external dependency beyond numpy.
Handles arbitrary parameter bounds, velocity clamping, and early stopping.
"""

import numpy as np
from typing import Callable, Optional


class PSO:
    """
    Standard PSO with inertia weight, cognitive and social components.

    Parameters
    ----------
    n_particles : int
    bounds      : list of (lo, hi) per dimension
    w           : inertia weight
    c1          : cognitive coefficient (particle ← personal best)
    c2          : social coefficient    (particle ← global  best)
    seed        : RNG seed for reproducibility
    """

    def __init__(
        self,
        n_particles : int,
        bounds      : list,
        w  : float = 0.70,
        c1 : float = 1.50,
        c2 : float = 1.50,
        seed: int  = 42,
    ):
        self.n_p    = n_particles
        self.bounds = np.asarray(bounds, dtype=float)   # (ndim, 2)
        self.ndim   = len(bounds)
        self.w      = w
        self.c1     = c1
        self.c2     = c2
        self.rng    = np.random.default_rng(seed)

        lo = self.bounds[:, 0]
        hi = self.bounds[:, 1]
        span = hi - lo

        # ── Initialise positions uniformly in bounds ──────────────────────────
        self.pos = lo + self.rng.random((self.n_p, self.ndim)) * span

        # ── Initialise velocities in [-span/2, +span/2] ───────────────────────
        self.vel = (self.rng.random((self.n_p, self.ndim)) - 0.5) * span

        # ── Personal and global bests ─────────────────────────────────────────
        self.pbest_pos = self.pos.copy()
        self.pbest_val = np.full(self.n_p, np.inf)

        self.gbest_pos = self.pos[0].copy()
        self.gbest_val = np.inf

    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate_all(self, f: Callable) -> np.ndarray:
        """Evaluate objective for all particles. Returns array of shape (n_p,)."""
        vals = np.empty(self.n_p)
        for i in range(self.n_p):
            vals[i] = f(self.pos[i])
        return vals

    def _update_bests(self, vals: np.ndarray):
        for i in range(self.n_p):
            if vals[i] < self.pbest_val[i]:
                self.pbest_val[i] = vals[i]
                self.pbest_pos[i] = self.pos[i].copy()
            if vals[i] < self.gbest_val:
                self.gbest_val = vals[i]
                self.gbest_pos = self.pos[i].copy()

    def _update_kinematics(self):
        lo    = self.bounds[:, 0]
        hi    = self.bounds[:, 1]
        v_max = (hi - lo) * 0.50   # velocity clamp = 50% of range

        r1 = self.rng.random((self.n_p, self.ndim))
        r2 = self.rng.random((self.n_p, self.ndim))

        self.vel = (
            self.w  * self.vel
            + self.c1 * r1 * (self.pbest_pos - self.pos)
            + self.c2 * r2 * (self.gbest_pos - self.pos)
        )
        self.vel = np.clip(self.vel, -v_max, v_max)
        self.pos = np.clip(self.pos + self.vel, lo, hi)

    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        f       : Callable,
        n_iter  : int,
        conv_tol: float = 0.0,
        callback: Optional[Callable] = None,
    ) -> tuple:
        """
        Run PSO for up to n_iter iterations.

        Parameters
        ----------
        f         : objective function  f(x: np.ndarray) → float
        n_iter    : maximum iterations
        conv_tol  : stop early if gbest_val < conv_tol  (0 = disabled)
        callback  : optional  callback(iter: int, gbest_val: float,
                                       gbest_pos: np.ndarray)

        Returns
        -------
        gbest_pos : np.ndarray — best parameter vector found
        gbest_val : float      — best objective value
        history   : list[float]— gbest_val per iteration
        """
        history = []

        for it in range(n_iter):
            vals = self._evaluate_all(f)
            self._update_bests(vals)
            self._update_kinematics()

            history.append(float(self.gbest_val))

            if callback is not None:
                callback(it, float(self.gbest_val), self.gbest_pos.copy())

            if conv_tol > 0 and self.gbest_val < conv_tol:
                break

        return self.gbest_pos.copy(), float(self.gbest_val), history
