"""Exhaustive segmented regression over splits of the sorted data."""

import dataclasses as dc
import functools

import numpy as np

from cpm.optimizer.base import BaseOptimizer, ConvergenceError


@dc.dataclass(frozen=True)
class _SegmentedParams:
    """
    OLS result of a single segment, ``y = alpha + beta * x``.

    Parameters
    ----------
    alpha
        Intercept.
    beta
        Slope.
    sse
        Sum of squared residuals.
    """

    alpha: float
    beta: float
    sse: float


@dc.dataclass(frozen=True)
class _SegmentedData:
    """
    Sorted data with cumulative sums for O(1) segment regression.

    Each cumulative-sum array has a leading zero, so the sum over the
    samples ``[start, end)`` is ``s[end] - s[start]``.

    Parameters
    ----------
    xx, yy
        Standardized temperature and energy, sorted by temperature.
    sx, sy, sxx, syy, sxy
        Cumulative sums of x, y, x², y² and xy.
    """

    xx: np.ndarray
    yy: np.ndarray
    sx: np.ndarray
    sy: np.ndarray
    sxx: np.ndarray
    syy: np.ndarray
    sxy: np.ndarray

    @functools.cached_property
    def n(self):
        """Number of samples."""
        return self.xx.size

    def ols(self, start: int, end: int, threshold: float = 1e-12):
        """
        Fit a straight line to the samples ``[start, end)``.

        Parameters
        ----------
        start, end
            Sample range (end exclusive).
        threshold
            If the absolute determinant of the normal equations is below this
            value, the segment is treated as degenerate.

        Returns
        -------
        _SegmentedParams
            Fitted line; all zeros if the segment is degenerate.
        """
        size = end - start
        sx = self.sx[end] - self.sx[start]
        sy = self.sy[end] - self.sy[start]
        sxx = self.sxx[end] - self.sxx[start]
        syy = self.syy[end] - self.syy[start]
        sxy = self.sxy[end] - self.sxy[start]

        denom = size * sxx - sx**2
        if abs(denom) < threshold:
            return _SegmentedParams(0, 0, 0)

        beta = (size * sxy - sx * sy) / denom
        alpha = (sy - beta * sx) / size
        sse = syy - alpha * sy - beta * sxy
        return _SegmentedParams(alpha, beta, sse)


@dc.dataclass(frozen=True)
class _BestCase:
    """
    Best split found by ``SegmentedRegressionOptimizer``.

    Parameters
    ----------
    sse
        Total SSE of the three segments.
    th, tc
        Standardized change-points.
    heating_end
        Exclusive end index of the heating segment.
    cooling_start
        Start index of the cooling segment.
    """

    sse: float = np.inf
    th: float = np.nan
    tc: float = np.nan
    heating_end: int = -1
    cooling_start: int = -1


@dc.dataclass
class SegmentedRegressionOptimizer(BaseOptimizer):
    """
    Exhaustive search over splits of the data sorted by temperature.

    For every split into heating, baseline and cooling segments, a line is
    fitted to the heating and cooling segments and a constant to the
    baseline segment. Splits with a non-negative heating slope or a
    non-positive cooling slope are skipped. The change-points are the
    intersections of the heating and cooling lines with the baseline, and the
    split with the smallest total SSE that satisfies the constraints is
    selected.

    Parameters
    ----------
    min_gap
        Minimum gap between T_h and T_c [°C].
    """

    min_gap: float = 0.25

    def min_samples(self, threshold: int = 50):
        """
        Minimum number of samples per segment.

        Parameters
        ----------
        threshold
            Dataset size below which fewer samples are required.

        Returns
        -------
        int
            2 if the dataset has fewer than ``threshold`` samples (monthly dataset),
            otherwise 3 (daily dataset).
        """
        return 2 if self.dataset.temperature.size < threshold else 3

    @functools.cached_property
    def data(self):
        """Standardized data sorted by temperature, with cumulative sums."""
        index = np.argsort(self._xscaled)
        xx = self._xscaled[index]
        yy = self._yscaled[index]

        return _SegmentedData(
            xx=xx,
            yy=yy,
            sx=np.concatenate([[0], np.cumsum(xx)]),
            sy=np.concatenate([[0], np.cumsum(yy)]),
            sxx=np.concatenate([[0], np.cumsum(xx**2)]),
            syy=np.concatenate([[0], np.cumsum(yy**2)]),
            sxy=np.concatenate([[0], np.cumsum(xx * yy)]),
        )

    def _ols(self, start: int, end: int):
        """``_SegmetedData.ols``, incrementing the linear-model fit counter."""
        self._count_lm_fit += 1
        return self.data.ols(start, end)

    def optimize(self):  # ruff: ignore[too-many-locals]
        """
        Search all admissible splits.

        A split is admissible if ``xlim[0] <= T_h``,
        ``T_c - T_h > min_gap`` and ``T_c <= xlim[1]``.

        Returns
        -------
        numpy.ndarray
            Standardized change-points (T_h, T_c).
        dict
            Temperatures bracketing the selected splits
            (``sr.t_*.bracket.*``) and whether each estimated change-point
            lies between them (``sr.t_*.in_bracket``).

        Raises
        ------
        ConvergenceError
            If no admissible split is found.
        """
        m = self.min_samples()
        bound = self._xscale(self.xlim)
        min_gap = self.min_gap / self._xscaler_std
        cooling_fits = {
            j: self._ols(j, self.data.n) for j in range(2 * m, self.data.n - m + 1)
        }

        best = _BestCase()
        for i in range(m, self.data.n - 2 * m + 1):
            h = self._ols(0, i)
            if h.beta >= 0:
                continue

            for j in range(i + m, self.data.n - m + 1):
                self._count_obj_eval += 1

                c = cooling_fits[j]
                if c.beta <= 0:
                    continue

                sy_b = self.data.sy[j] - self.data.sy[i]
                syy_b = self.data.syy[j] - self.data.syy[i]
                sse_b = syy_b - (sy_b**2) / (j - i)

                sse = max(0, h.sse + sse_b + c.sse)
                if sse > best.sse:
                    continue

                baseline = sy_b / (j - i)
                th = (baseline - h.alpha) / h.beta
                tc = (baseline - c.alpha) / c.beta

                if not (bound[0] + min_gap <= th + min_gap < tc <= bound[1]):
                    continue

                best = _BestCase(
                    sse=sse,
                    th=th,
                    tc=tc,
                    heating_end=i,
                    cooling_start=j,
                )

        if np.isinf(best.sse):
            raise ConvergenceError

        temperature: np.ndarray = np.sort(self.dataset.temperature)  # not scaled
        results = {
            'sr.t_h.bracket.lower': temperature[best.heating_end - 1],
            'sr.t_h.bracket.upper': temperature[best.heating_end],
            'sr.t_c.bracket.lower': temperature[best.cooling_start - 1],
            'sr.t_c.bracket.upper': temperature[best.cooling_start],
            'sr.t_h.in_bracket': (
                self.data.xx[best.heating_end - 1]
                <= best.th
                <= self.data.xx[best.heating_end]
            ),
            'sr.t_c.in_bracket': (
                self.data.xx[best.cooling_start - 1]
                <= best.tc
                <= self.data.xx[best.cooling_start]
            ),
        }

        return np.array([best.th, best.tc]), results
