"""Trust-Region Reflective optimizers (``TRR`` and its multi-start variants)."""

import dataclasses as dc
import functools
from typing import ClassVar, Literal

import numpy as np
from scipy import optimize as opt

from cpm.optimizer.base import ConvergenceError, NumericalOptimizer


@dc.dataclass
class TRROptimizer(NumericalOptimizer):
    """
    Trust-Region Reflective least squares (``scipy.optimize.least_squares``).

    The change-points are optimized as ``(T_h, s)`` with

        T_c = T_h + MIN_GAP + s * (xlim[1] - MIN_GAP - T_h),

    whose box bounds ``xlim[0] <= T_h <= xlim[1] - MIN_GAP`` and
    ``0 <= s <= 1`` map one-to-one onto the feasible region ``xlim[0] <= T_h``
    and ``T_h + MIN_GAP <= T_c <= xlim[1]``. Every solution therefore
    satisfies the constraints. The map is degenerate only at
    ``T_h = xlim[1] - MIN_GAP``.

    Parameters
    ----------
    loss
        Loss function of ``scipy.optimize.least_squares``.

    Attributes
    ----------
    MIN_GAP
        Minimum gap between T_h and T_c [°C], equal to the final IMT step.
    """

    loss: Literal['linear', 'soft_l1'] = 'linear'

    MIN_GAP: ClassVar[float] = 0.25

    def name(self):
        """Return ``TRR`` followed by the loss, e.g. ``TRRLinear``."""
        loss = 'Linear' if self.loss == 'linear' else 'SoftL1'
        return f'{super().name()}{loss}'

    @functools.cached_property
    def _bounds(self) -> tuple[float, float, float]:
        """Standardized ``xlim[0]``, ``xlim[1]`` and ``MIN_GAP``."""
        low, high = self._xscale(self.xlim)
        return low, high, self.MIN_GAP / self._xscaler_std

    def _to_cp(self, p: np.ndarray) -> np.ndarray:
        """
        Convert (T_h, s) to change-points.

        Parameters
        ----------
        p
            Standardized T_h and s.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        """
        _, high, gap = self._bounds
        return np.array([p[0], p[0] + gap + p[1] * (high - gap - p[0])])

    def residuals(self, scp: np.ndarray):
        """
        Residuals for reparameterized change-points.

        Unlike ``BaseOptimizer.residuals``, the argument is ``(T_h, s)``, so
        ``object_function`` of this class must not be called with change-points
        (T_h, T_c).

        Parameters
        ----------
        scp
            Standardized T_h and s.

        Returns
        -------
        numpy.ndarray
            Residuals in standardized units.
        """
        return super().residuals(self._to_cp(scp))

    def _optimize(self, x0: np.ndarray):
        """
        Run TRR from an initial guess.

        Parameters
        ----------
        x0
            Initial guess (T_h, T_c) [°C].

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).

        Raises
        ------
        ConvergenceError
            If ``scipy.optimize.least_squares`` does not succeed.
        """
        low, high, gap = self._bounds
        th0, tc0 = self._xscale(x0)
        s0 = np.clip((tc0 - th0 - gap) / (high - gap - th0), 0.0, 1.0)

        r = opt.least_squares(
            fun=self.residuals,
            x0=np.array([th0, s0]),
            bounds=([low, 0.0], [high - gap, 1.0]),
            method='trf',
            x_scale='jac',
            loss=self.loss,
        )
        if not r.success:
            raise ConvergenceError

        return self._to_cp(r.x)

    def optimize(self):
        """
        Run TRR from ``x0``.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        dict
            Initial guess (``params.Th0``, ``params.Tc0``).
        """
        return (
            self._optimize(self.x0),
            {'params.Th0': self.x0[0], 'params.Tc0': self.x0[1]},
        )


@dc.dataclass
class MultiStartTRROptimizer(TRROptimizer):
    """
    TRR from several random initial guesses.

    Among the starts that converge, the solution with the smallest SSE is
    selected. Only the SSE objective is supported.

    Parameters
    ----------
    loss
        Loss function of ``scipy.optimize.least_squares``.
    multi_start
        Number of initial guesses.
    """

    loss: Literal['linear', 'soft_l1'] = 'linear'
    multi_start: int = 100

    def _initial_guesses(self) -> np.ndarray:
        """
        Draw the initial guesses uniformly from ``TH0`` and ``TC0``.

        The guesses are drawn as a ``(multi_start, 2)`` array, so that the
        first k guesses are the same for any ``multi_start >= k`` and the
        first guess equals ``TRROptimizer.x0``.

        Returns
        -------
        numpy.ndarray
            Initial guesses (T_h, T_c) [°C], shape ``(multi_start, 2)``.
        """
        return self.rng.uniform(
            low=(self.TH0[0], self.TC0[0]),
            high=(self.TH0[1], self.TC0[1]),
            size=(self.multi_start, 2),
        )

    def _iter(self):
        """
        Run TRR from each initial guess of ``_initial_guesses``.

        Yields
        ------
        numpy.ndarray or None
            Standardized change-points (T_h, T_c) of each start, in the order
            of the initial guesses; None if the start did not converge.
        """
        for x0 in self._initial_guesses():
            try:
                yield self._optimize(x0)
            except ConvergenceError:
                yield None

    def optimize(self):
        """
        Select the solution with the smallest SSE among the starts.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        dict
            Variance of the SSE across the converged starts in standardized
            units (``trr_ms.sse_var``), and the change-points [°C]
            (``trr_ms.t_h.per_start``, ``trr_ms.t_c.per_start``) and SSE in the
            units of ``metric.sse`` (``trr_ms.sse.per_start``) of every start,
            in the order of the initial guesses and NaN if not converged.

        Raises
        ------
        ConvergenceError
            If no start yields a valid solution.
        """
        scp = list(self._iter())
        sse = np.array([
            np.nan
            if x is None
            else np.sum(self.fit_linear_model(x, count=False).resid ** 2)
            for x in scp
        ])

        if np.isnan(sse).all():
            raise ConvergenceError

        idx = int(np.nanargmin(sse))
        cp = np.array([
            [np.nan, np.nan]
            if x is None
            else self._xscaler.inverse_transform(x.reshape(-1, 1)).ravel()
            for x in scp
        ])
        metric = {
            'trr_ms.sse_var': np.nanvar(sse),
            'trr_ms.t_h.per_start': cp[:, 0].tolist(),
            'trr_ms.t_c.per_start': cp[:, 1].tolist(),
            'trr_ms.sse.per_start': (sse * self._yscaler.var_[0]).tolist(),  # ty:ignore[not-subscriptable]
        }

        return scp[idx], metric

    def __call__(self):
        """
        Run the optimizer; see ``BaseOptimizer.__call__``.

        Returns
        -------
        dict
            Results of ``BaseOptimizer.__call__``.

        Raises
        ------
        ValueError
            If ``object`` is not ``'SSE'``.
        """
        if self.object != 'SSE':
            raise ValueError(self.object)

        return super().__call__()


@dc.dataclass
class UniformStartTRROptimizer(MultiStartTRROptimizer):
    """
    Multi-start TRR with initial guesses uniform over the feasible region.

    ``MultiStartTRROptimizer`` draws T_h and T_c independently from the fixed
    ranges ``TH0`` and ``TC0``. This class instead draws the initial guesses
    uniformly over the whole feasible region of the change-points,

        xlim[0] <= T_h,  T_h + MIN_GAP <= T_c <= xlim[1],

    i.e. without prior information on where the change-points lie. With
    ``u = T_h`` and ``v = T_c - MIN_GAP``, the region is the triangle
    ``xlim[0] <= u <= v <= xlim[1] - MIN_GAP``. The sorted pair of two
    independent uniform draws on ``[xlim[0], xlim[1] - MIN_GAP]`` is uniform
    on this triangle.

    Parameters
    ----------
    loss
        Loss function of ``scipy.optimize.least_squares``.
    multi_start
        Number of initial guesses.
    """

    def _initial_guesses(self) -> np.ndarray:
        """
        Draw the initial guesses uniformly over the feasible region.

        The pairs are drawn and sorted row by row, so that the first k guesses
        are the same for any ``multi_start >= k``.

        Returns
        -------
        numpy.ndarray
            Initial guesses (T_h, T_c) [°C], shape ``(multi_start, 2)``.
        """
        low, high = self.xlim
        uv = self.rng.uniform(low, high - self.MIN_GAP, size=(self.multi_start, 2))
        return np.sort(uv, axis=1) + np.array([0.0, self.MIN_GAP])


@dc.dataclass
class InformedStartTRROptimizer(TRROptimizer):
    """
    TRR with the initial guess informed by the reference change-points.

    T_h and T_c are drawn from ±2°C around 11.0°C and 16.1°C, the means of
    the distribution from which the reference change-points are sampled.
    """

    TH0: ClassVar[tuple[float, float]] = (9, 13)
    TC0: ClassVar[tuple[float, float]] = (14.1, 18.1)
