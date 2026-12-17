"""Degree-day predictors for monthly datasets (``Reference(DD)``, ``Benchmark(DD)``)."""

import dataclasses as dc
import functools
from typing import TYPE_CHECKING

import numpy as np

from cpm.optimizer.base import BaseOptimizer, ReferenceOptimizer
from cpm.optimizer.grid_refine import GridRefineOptimizer

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class _DegreeDayPredictors(BaseOptimizer):
    """
    Mixin replacing the CPM predictors with degree-day predictors.

    The heating and cooling predictors of month m are the monthly means of
    the daily ``max(0, T_h - T_i)`` and ``max(0, T_i - T_c)`` (variable-base
    degree days divided by the number of days), instead of the CPM evaluated
    at the monthly mean temperature. The parameters keep the meaning of the
    daily model, and the model matches monthly energy use aggregated from
    daily energy use.

    Notes
    -----
    Put before the optimizer class in the bases. Requires
    ``dataset.daily_temperature`` and ``dataset.daily_group``, which only
    monthly datasets have.
    """

    @functools.cached_property
    def _daily(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Daily temperature and the monthly averaging matrix.

        Returns
        -------
        temperature : numpy.ndarray
            Daily temperature [°C], shape (d,).
        scaled : numpy.ndarray
            Daily temperature standardized like the observations, shape (d,).
        average : numpy.ndarray
            Matrix of shape (n, d) whose product with a daily series gives
            its monthly means.

        Raises
        ------
        ValueError
            If the dataset has no daily temperature.
        """
        t = self.dataset.daily_temperature
        group = self.dataset.daily_group
        if t is None or group is None:
            msg = 'degree-day predictors require daily temperature'
            raise ValueError(msg)

        average = np.zeros((self._xscaled.size, t.size))
        average[group, np.arange(t.size)] = 1.0
        average /= average.sum(axis=1, keepdims=True)

        return t, self._xscale(t), average

    def _hinge_h(self, sth: ArrayLike) -> np.ndarray:
        """Monthly mean of the daily heating predictor; see ``BaseOptimizer``."""
        _, x, average = self._daily
        return np.maximum(0, np.asarray(sth)[..., None] - x) @ average.T

    def _hinge_c(self, stc: ArrayLike) -> np.ndarray:
        """Monthly mean of the daily cooling predictor; see ``BaseOptimizer``."""
        _, x, average = self._daily
        return np.maximum(0, x - np.asarray(stc)[..., None]) @ average.T

    def _predict(
        self,
        cp: np.ndarray,
        baseline: float,
        beta_h: float,
        beta_c: float,
    ) -> np.ndarray:
        """Predicted monthly energy use; see ``BaseOptimizer._predict``."""
        t, _, average = self._daily
        return (
            baseline
            + beta_h * (np.maximum(0, cp[0] - t) @ average.T)
            + beta_c * (np.maximum(0, t - cp[1]) @ average.T)
        )


@dc.dataclass
class DegreeDayGridRefineOptimizer(_DegreeDayPredictors, GridRefineOptimizer):
    """``GridRefineOptimizer`` with degree-day predictors (monthly datasets)."""

    def name(self):
        """Return ``GridRefineDD`` followed by the grid step."""
        return f'GridRefineDD{self.step}'


@dc.dataclass
class DegreeDayReferenceOptimizer(_DegreeDayPredictors, ReferenceOptimizer):
    """
    ``ReferenceOptimizer`` with degree-day predictors (monthly datasets).

    The reference change-points are fixed and only (E_b, beta_h, beta_c) are
    estimated with the degree-day predictors. It separates the error of
    ``DegreeDayGridRefineOptimizer`` into the slope estimation error and the
    statistical bias of the least-squares estimator, and its difference from
    ``ReferenceOptimizer`` is the model mismatch error of the
    monthly-mean-temperature CPM.
    """

    def name(self):  # ruff: ignore[unused-self]
        """Return ``ReferenceDD``."""
        return 'ReferenceDD'
