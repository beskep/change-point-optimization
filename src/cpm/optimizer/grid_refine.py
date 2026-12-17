"""Grid search refined by bounded local optimization (``GridRefine``, the benchmark)."""

import dataclasses as dc

import numpy as np
from scipy import ndimage
from scipy import optimize as opt

from cpm.optimizer.base import EPSILON, ConvergenceError
from cpm.optimizer.trr import TRROptimizer


@dc.dataclass
class GridRefineOptimizer(TRROptimizer):
    """
    Grid search refined by bounded local optimization (GS+TRR).

    Used as the best-known least-squares benchmark. The objective is the
    profile SSE of the other OLS-based optimizers (``fit_linear_model``), and
    the search has three steps:

    1. The SSE is evaluated on a grid with step ``step`` over the feasible
       region ``xlim[0] <= T_h`` and ``T_h + MIN_GAP <= T_c <= xlim[1]``.
    2. The grid local minima are grouped into connected plateaus of equal
       SSE, one point per plateau is kept, and up to ``n_polish`` of them in
       ascending order of SSE are refined in the ``(T_h, s)``
       parameterization of ``TRROptimizer`` by a bounded Nelder-Mead search
       followed by TRR (``_polish``).
    3. The profile SSE has small local minima at the kinks of the observed
       temperatures, where the refinement can stop within the right basin.
       Around the ``n_zoom`` best distinct solutions, the SSE is therefore
       evaluated on a fine grid (``zoom_radius``, ``zoom_step``) and the best
       fine-grid point is refined again (``_zoom``).

    The solution with the lowest SSE among the grid minimum and all refined
    points is selected. Unlike ``scipy.optimize.brute(finish=optimize.fmin)``,
    whose Nelder-Mead refinement is unconstrained, the refinement respects the
    bounds. The global optimum is not guaranteed.

    Parameters
    ----------
    step
        Grid step [°C].
    n_polish
        Maximum number of grid local minima (one per plateau) to refine.
    tol
        ``ftol``, ``xtol`` and ``gtol`` of TRR and ``xatol``, ``fatol`` of
        Nelder-Mead in the refinement.
    max_restarts
        Maximum number of TRR restarts in each refinement.
    n_zoom
        Number of best distinct solutions around which the fine grid is
        evaluated.
    zoom_radius
        Half-width of the fine grid around each solution [°C].
    zoom_step
        Step of the fine grid [°C].

    Notes
    -----
    Only ``linear_model='OLS'``, ``object='SSE'`` and ``loss='linear'`` are
    supported. ``residuals`` takes ``(T_h, s)`` as in ``TRROptimizer``, so the
    SSE at change-points ``(T_h, T_c)`` is computed with ``_sse``. The grid
    SSE is computed from the normal equations; each grid point is counted as
    one linear-model fit.
    """

    step: float = 0.05
    n_polish: int = 50
    tol: float = 1e-12
    max_restarts: int = 3
    n_zoom: int = 3
    zoom_radius: float = 0.25
    zoom_step: float = 0.01

    def name(self):
        """Return ``GridRefine`` followed by the grid step, e.g. ``GridRefine0.05``."""
        return f'GridRefine{self.step}'

    def _sse(self, scp: np.ndarray) -> float:
        """SSE at standardized change-points (T_h, T_c), not counted."""
        return float(np.sum(self.fit_linear_model(scp, count=False).resid ** 2))

    def _grid_sse_row(self, th: float, tc: np.ndarray) -> np.ndarray:
        """
        OLS SSE for one T_h and several T_c, vectorized over T_c.

        Solves the 3x3 normal equations with a pseudo-inverse, so that an
        all-zero HDD or CDD column is handled like ``statsmodels.OLS``.

        Parameters
        ----------
        th
            Standardized T_h.
        tc
            Standardized T_c, shape (m,).

        Returns
        -------
        numpy.ndarray
            SSE in standardized units, shape (m,).
        """
        y = self._yscaled
        h = self._hinge_h(th)  # (n,)
        c = self._hinge_c(tc)  # (m, n)
        m = tc.size

        gram = np.empty((m, 3, 3))
        gram[:, 0, 0] = y.size
        gram[:, 0, 1] = gram[:, 1, 0] = h.sum()
        gram[:, 0, 2] = gram[:, 2, 0] = c.sum(axis=1)
        gram[:, 1, 1] = h @ h
        gram[:, 1, 2] = gram[:, 2, 1] = c @ h
        gram[:, 2, 2] = np.einsum('ij,ij->i', c, c)

        rhs = np.column_stack([np.full(m, y.sum()), np.full(m, h @ y), c @ y])
        coef = np.einsum('mij,mj->mi', np.linalg.pinv(gram), rhs)

        self._count_lm_fit += m
        self._count_obj_eval += m

        return np.maximum(0, y @ y - np.einsum('mi,mi->m', coef, rhs))

    def _grid(self):
        """
        Evaluate the SSE on the grid.

        Returns
        -------
        th, tc : numpy.ndarray
            Grid of T_h and T_c [°C].
        sse : numpy.ndarray
            SSE of shape (th.size, tc.size); infinite outside the feasible
            region.
        """
        low, high = self.xlim
        n = int(np.floor((high - low) / self.step + EPSILON)) + 1
        grid = low + self.step * np.arange(n)
        th = grid[grid <= high - self.MIN_GAP + EPSILON]

        return th, grid, self._sse_table(th, grid)

    def _sse_table(self, th: np.ndarray, tc: np.ndarray) -> np.ndarray:
        """
        SSE for every combination of T_h and T_c [°C].

        Parameters
        ----------
        th, tc
            Change-points [°C].

        Returns
        -------
        numpy.ndarray
            SSE of shape (th.size, tc.size); infinite outside the feasible
            region.
        """
        low, high = self.xlim
        sth = self._xscale(th)
        stc = self._xscale(tc)
        sse = np.full((th.size, tc.size), np.inf)

        for i, t in enumerate(th):
            feasible = (
                (tc >= t + self.MIN_GAP - EPSILON)
                & (tc <= high + EPSILON)
                & (t >= low - EPSILON)
            )
            if feasible.any():
                sse[i, feasible] = self._grid_sse_row(sth[i], stc[feasible])

        return sse

    def _sse_p(self, q: np.ndarray) -> float:
        """SSE at standardized (T_h, s), counted."""
        return float(np.sum(self.residuals(q) ** 2))

    def _polish(self, x0: np.ndarray) -> np.ndarray:
        """
        Refine a grid point in (T_h, s).

        The profile SSE has kinks at the observed temperatures, where TRR can
        stop early. A bounded Nelder-Mead search is therefore run first, and
        TRR is then restarted from its own solution, up to ``max_restarts``
        times, while the SSE decreases.

        Parameters
        ----------
        x0
            Initial change-points (T_h, T_c) [°C], with
            ``T_h < xlim[1] - MIN_GAP``.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c); the starting point if no
            step improves the SSE.
        """
        low, high, gap = self._bounds
        th0, tc0 = self._xscale(x0)
        p = np.array([
            th0,
            np.clip((tc0 - th0 - gap) / (high - gap - th0), 0.0, 1.0),
        ])

        # derivative-free step first: robust to the kinks of the profile SSE
        sstep = self.step / self._xscaler_std
        simplex = np.array([
            p,
            p + np.array([sstep, 0.0]),
            p + np.array([0.0, sstep / (high - gap - th0)]),
        ])
        nm = opt.minimize(
            self._sse_p,
            x0=p,
            method='Nelder-Mead',
            bounds=[(low, high - gap), (0.0, 1.0)],
            options={'initial_simplex': simplex, 'xatol': self.tol, 'fatol': self.tol},
        )

        best_sse = self._sse_p(p)
        if nm.fun <= best_sse:
            p, best_sse = nm.x, float(nm.fun)

        for _ in range(1 + self.max_restarts):
            r = opt.least_squares(
                fun=self.residuals,
                x0=p,
                bounds=([low, 0.0], [high - gap, 1.0]),
                method='trf',
                x_scale='jac',
                ftol=self.tol,
                xtol=self.tol,
                gtol=self.tol,
            )
            if not r.success:
                break

            sse = 2 * r.cost  # loss='linear': cost = SSE / 2
            if sse >= best_sse * (1 - 1e-14):
                break

            best_sse, p = sse, r.x

        return self._to_cp(p)

    def _zoom(self, scp: np.ndarray) -> list[np.ndarray]:
        """
        Search a fine grid around a solution and refine its best point.

        Parameters
        ----------
        scp
            Standardized change-points (T_h, T_c).

        Returns
        -------
        list of numpy.ndarray
            Standardized change-points of the best fine-grid point and of its
            refinement; empty if the fine grid has no feasible point.
        """
        low, high = self.xlim
        th0, tc0 = self._xscaler.inverse_transform(scp.reshape(-1, 1)).ravel()

        offset = self.zoom_step * np.arange(
            -round(self.zoom_radius / self.zoom_step),
            round(self.zoom_radius / self.zoom_step) + 1,
        )
        th = th0 + offset
        th = th[(th >= low - EPSILON) & (th < high - self.MIN_GAP - EPSILON)]
        tc = tc0 + offset
        if not th.size:
            return []

        sse = self._sse_table(th, tc)
        if not np.isfinite(sse).any():
            return []

        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        x0 = np.array([th[i], tc[j]])
        return [self._xscale(x0), self._polish(x0)]

    def optimize(self):
        """
        Search the grid and refine its local minima.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        dict
            Diagnostics: SSE of the best grid point (``gr.sse.grid``), of the
            best solution before the fine-grid step (``gr.sse.polish``) and of
            the solution (``gr.sse``) in standardized units, and the numbers
            of grid local-minimum plateaus (``gr.n_local_minima``) and of
            refined points (``gr.n_polished``).

        Raises
        ------
        ConvergenceError
            If the grid has no finite SSE.
        """
        th, tc, sse = self._grid()
        if not np.isfinite(sse).any():
            raise ConvergenceError

        # grid local minima (3x3 neighbourhood); one point per connected plateau
        local = sse == ndimage.minimum_filter(sse, size=3, mode='constant', cval=np.inf)
        local &= np.isfinite(sse)
        labels, n_plateau = ndimage.label(local, structure=np.ones((3, 3)))
        idx = np.array(
            ndimage.minimum_position(sse, labels, np.arange(1, n_plateau + 1)),
            dtype=int,
        ).reshape(-1, 2)
        idx = idx[np.argsort(sse[idx[:, 0], idx[:, 1]])][: self.n_polish]

        best_grid = np.unravel_index(np.argmin(sse), sse.shape)
        candidates = [self._xscale([th[best_grid[0]], tc[best_grid[1]]])]

        for i, j in idx:
            # (T_h, s) is degenerate at T_h = xlim[1] - MIN_GAP
            if th[i] >= self.xlim[1] - self.MIN_GAP - EPSILON:
                continue

            candidates.append(self._polish(np.array([th[i], tc[j]])))

        n_polished = len(candidates) - 1
        values = [self._sse(x) for x in candidates]
        sse_polish = min(values)

        # fine grid around the best distinct solutions
        distinct: list[np.ndarray] = []
        for k in np.argsort(values):
            x = candidates[k]
            if all(np.max(np.abs(x - d)) > EPSILON for d in distinct):
                distinct.append(x)
            if len(distinct) == self.n_zoom:
                break

        for x in distinct:
            zoomed = self._zoom(x)
            candidates.extend(zoomed)
            values.extend(self._sse(z) for z in zoomed)

        k = int(np.argmin(values))

        return candidates[k], {
            'gr.sse.grid': values[0],
            'gr.sse.polish': sse_polish,
            'gr.sse': values[k],
            'gr.n_local_minima': n_plateau,
            'gr.n_polished': n_polished,
        }

    def __call__(self):
        """
        Run the optimizer; see ``BaseOptimizer.__call__``.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If the linear model, objective or loss is not least squares.
        """
        if (self.linear_model, self.object, self.loss) != ('OLS', 'SSE', 'linear'):
            raise ValueError((self.linear_model, self.object, self.loss))

        return super().__call__()
