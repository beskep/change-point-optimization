"""Muggeo's iterative method (``piecewise_regression``)."""

import dataclasses as dc

import numpy as np
import piecewise_regression as pr

from cpm.optimizer.base import EPSILON, ConvergenceError, NumericalOptimizer


@dc.dataclass
class MuggeoOptimizer(NumericalOptimizer):
    """
    Muggeo's iterative method for segmented regression.

    A continuous three-segment piecewise-linear model is fitted with
    ``piecewise_regression.Fit``, including bootstrap restarting. The slope of
    the middle segment is not constrained to zero; the 5P linear model is
    refitted at the estimated breakpoints.
    """

    def optimize(self):
        """
        Run Muggeo's method from ``x0``.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c), sorted.
        dict
            Initial guess, slope of the middle (baseline) segment in original
            units (``muggeo.beta_baseline``), and the number of iterations of
            the best fit and of bootstrap restarts.

        Raises
        ------
        ConvergenceError
            If ``piecewise_regression`` does not converge.
        """
        x0 = self._xscale(self.x0)
        min_gap = 0.25 / self._xscaler_std / np.ptp(self._xscaled)  # 0.25℃
        fit = pr.Fit(
            xx=self._xscaled,
            yy=self._yscaled,
            start_values=x0,
            # SD(T)=9~11℃, SD(xscaled)=1
            # tolerance = 0.001 SD(x) -> approx. 0.01℃
            tolerance=0.001,
            min_distance_between_breakpoints=min_gap,
            min_distance_to_edge=EPSILON,
        )
        params = fit.get_params()

        if not params['converged']:
            raise ConvergenceError

        assert fit.best_muggeo is not None
        # fits on bootstrap-resampled data cannot be counted
        self._count_lm_fit = sum(len(m.fit_history) for m in fit.bootstrap_history)

        cp = np.sort([params['breakpoint1'], params['breakpoint2']])
        beta_baseline = (
            params['alpha2'] * self._yscaler.scale_[0] / self._xscaler.scale_[0]  # ty: ignore[not-subscriptable]
        )
        res = {
            'params.Th0': self.x0[0],
            'params.Tc0': self.x0[1],
            'muggeo.beta_baseline': beta_baseline,
            'muggeo.count.best_fit': len(fit.best_muggeo.fit_history),
            'muggeo.count.bootstrapping': len(fit.bootstrap_history),
        }
        return cp, res
