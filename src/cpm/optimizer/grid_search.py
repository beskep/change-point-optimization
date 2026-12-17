"""Grid search optimizers: ``IMT`` and ``GridSearch``."""

import dataclasses as dc
import functools
from typing import TYPE_CHECKING

import more_itertools as mi
import numpy as np
from scipy import optimize as opt

from cpm.optimizer.base import EPSILON, BaseOptimizer

if TYPE_CHECKING:
    from collections.abc import Sequence


@dc.dataclass
class _GridSearchOptimizer(BaseOptimizer):
    """Base class of the grid search optimizers (``scipy.optimize.brute``)."""

    @functools.cached_property
    def scaled_xlim(self):
        """``xlim`` in standardized units."""
        return self._xscale(self.xlim)

    def object_function(self, scp: np.ndarray):
        """
        Objective value; infinite unless T_h < T_c.

        Parameters
        ----------
        scp
            Standardized change-points (T_h, T_c).

        Returns
        -------
        float
        """
        if scp[0] + EPSILON >= scp[1]:
            return np.inf

        return super().object_function(scp)

    def _optimize(
        self,
        step: float,
        ranges: tuple[slice, slice] | None = None,
    ) -> np.ndarray:
        """
        Evaluate the objective on a grid and return its minimizer.

        Parameters
        ----------
        step
            Grid step [°C]. Used only if ``ranges`` is None, in which case both
            change-points are searched over ``xlim`` with this step.
        ranges
            Search ranges of (T_h, T_c) in standardized units, passed to
            ``scipy.optimize.brute``.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        """
        if ranges is not None:
            ranges_ = ranges
        else:
            n = int(np.floor((self.xlim[1] - self.xlim[0]) / step + EPSILON)) + 1
            s = slice(self.scaled_xlim[0], self.scaled_xlim[1], complex(0, n))
            ranges_ = (s, s)

        return opt.brute(
            func=self.object_function,
            ranges=ranges_,
            finish=None,
        )


@dc.dataclass
class IMTOptimizer(_GridSearchOptimizer):
    """
    Two-stage grid search of the Inverse Modeling Toolkit (IMT).

    The first stage searches ``xlim`` with ``steps[0]``; each subsequent stage
    searches ±(previous step) around the previous solution with the next
    step.

    Parameters
    ----------
    steps
        Grid step of each stage [°C].
    """

    # two-stage grid search (Kissock et al., 2003)
    # first step = (Xmax - Xmin)/10
    steps: Sequence[float] = (2.5, 0.25)

    def name(self):
        """Return ``IMT`` followed by the final step, e.g. ``IMT0.25``."""
        return f'{super().name()}{self.steps[-1]}'

    def optimize(self):
        """
        Run the multi-stage grid search.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        """
        lx, ux = self.scaled_xlim
        scale = self._xscaler_std
        res = self._optimize(step=self.steps[0])
        for s1, s2 in mi.windowed(self.steps, n=2):
            assert s1 is not None
            assert s2 is not None

            ss1 = s1 / scale
            ss2 = s2 / scale
            ranges = (
                slice(max(lx, res[0] - ss1), res[0] + ss1, ss2),
                slice(res[1] - ss1, min(ux, res[1] + ss1), ss2),
            )
            res = self._optimize(step=s2, ranges=ranges)

        return res


@dc.dataclass
class GridSearchOptimizer(_GridSearchOptimizer):
    """
    Single-stage grid search.

    Parameters
    ----------
    step
        Grid step [°C].
    """

    step: float = 0.15

    def name(self):
        """Return ``GridSearch`` followed by the step, e.g. ``GridSearch0.25``."""
        return f'{super().name()}{self.step}'

    def optimize(self):
        """
        Run the grid search.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        """
        return self._optimize(step=self.step)
