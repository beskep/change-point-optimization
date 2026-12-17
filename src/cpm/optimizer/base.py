"""Base class, reference model and shared components of the optimizers."""

import dataclasses as dc
import functools
import time
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
import statsmodels.api as sm
from sklearn import metrics
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from statsmodels.regression.linear_model import RegressionResultsWrapper

    from cpm import dataset


type LinearModel = Literal['OLS', 'HuberT']
"""Linear model for E_b, beta_h and beta_c: OLS or robust (Huber's T) regression."""

type ObjectFunction = Literal['SSE', 'HuberT']
"""Objective function of the change-point search: SSE or Huber loss of residuals."""


_HUBER_T = sm.robust.norms.HuberT()

EPSILON = 1e-8
"""Numerical tolerance of the change-point comparisons."""


def _metrics(ytrue: np.ndarray, ypred: np.ndarray, p: int = 5):
    """
    Goodness-of-fit metrics of a fitted model.

    RMSE, CV(RMSE) and NMBE use ``n - p`` degrees of freedom following
    ASHRAE Guideline 14.

    Parameters
    ----------
    ytrue
        Observed energy use.
    ypred
        Predicted energy use.
    p
        Number of model parameters.

    Returns
    -------
    dict of str to float
        ``metric.r2``, ``metric.sse``, ``metric.rmse``, ``metric.cvrmse``,
        ``metric.nmbe``, ``metric.mape`` and ``metric.mbe``. Both
        ``metric.nmbe`` and ``metric.mbe`` are based on ``ypred - ytrue``,
        i.e. the opposite sign of the NMBE in ASHRAE Guideline 14.
    """
    dof = ytrue.size - p
    error = ypred - ytrue
    ybar = np.mean(ytrue)

    nmbe = np.sum(error) / (dof * ybar)
    sse = np.sum(error**2)
    rmse = np.sqrt(sse / dof)

    return {
        'metric.r2': metrics.r2_score(ytrue, ypred),
        'metric.sse': sse,
        'metric.rmse': rmse,
        'metric.cvrmse': rmse / ybar,
        'metric.nmbe': nmbe,
        'metric.mape': metrics.mean_absolute_percentage_error(ytrue, ypred),
        'metric.mbe': np.mean(error),
    }


class ConvergenceError(RuntimeError):
    """Raised when an optimizer fails to find a valid solution."""


@dc.dataclass
class BaseOptimizer:
    """
    Base class of the change-point optimizers.

    Subclasses implement ``optimize``, which returns the change-points in
    standardized temperature units. Calling the optimizer runs ``optimize``,
    refits the linear model at the returned change-points, and reports the
    estimated parameters, goodness-of-fit metrics and diagnostics.

    Parameters
    ----------
    dataset
        Dataset to fit.
    linear_model
        Linear model used to estimate (E_b, beta_h, beta_c) for given
        change-points.
    object
        Objective function minimized over the change-points.
    xlim
        Admissible range of the change-points [°C]. Solutions with
        T_h < xlim[0] or T_c > xlim[1] are reported as not converged;
        solutions on the bounds (within ``EPSILON``) are admissible.

    Attributes
    ----------
    P
        Number of model parameters, used for the degrees of freedom of the
        metrics.
    """

    dataset: dataset.Dataset
    linear_model: LinearModel = 'OLS'
    object: ObjectFunction = 'SSE'

    xlim: tuple[float, float] = (0, 25)  # °C
    # NOTE: Kissock et al. (2003) suggested 41-80°F,
    # which differs from the results for Korean buildings

    _count_lm_fit: int = 0
    _count_obj_eval: int = 0
    _xscaler: StandardScaler = dc.field(default_factory=StandardScaler)
    _yscaler: StandardScaler = dc.field(default_factory=StandardScaler)
    _xscaled: np.ndarray = dc.field(init=False)
    _yscaled: np.ndarray = dc.field(init=False)

    P: ClassVar[int] = 5  # number of parameters

    def __post_init__(self):
        x = self.dataset.temperature
        y = self.dataset.energy
        self._xscaled = self._xscaler.fit_transform(x.reshape(-1, 1)).ravel()
        self._yscaled = self._yscaler.fit_transform(y.reshape(-1, 1)).ravel()

    def name(self):
        """
        Return the optimizer name: class name without ``Optimizer``.

        Returns
        -------
        str
        """
        return self.__class__.__name__.removesuffix('Optimizer')

    @functools.cached_property
    def _linear_model_criterion(self):
        """Robust norm of ``linear_model``, or None for OLS."""
        match self.linear_model:
            case 'OLS':
                return None
            case 'HuberT':
                return _HUBER_T

        raise ValueError(self.linear_model)

    @property
    def _xscaler_std(self) -> float:
        """Standard deviation of the temperature used for scaling [°C]."""
        return self._xscaler.scale_[0]  # ty: ignore[not-subscriptable]

    def hyper_params(self):
        """
        Return the public hyperparameters of the optimizer.

        Returns
        -------
        dict
            Public fields except ``dataset``, with keys prefixed by ``params.``.
        """
        d = dc.asdict(self)
        d.pop('dataset')
        return {f'params.{k}': v for k, v in d.items() if not k.startswith('_')}

    def _xscale(self, x: ArrayLike):
        """
        Standardize temperature value(s).

        Parameters
        ----------
        x
            Temperature [°C].

        Returns
        -------
        numpy.ndarray
            Standardized temperature, flattened.
        """
        return self._xscaler.transform(np.array(x).reshape(-1, 1)).ravel()

    def _hinge_h(self, sth: ArrayLike) -> np.ndarray:
        """
        Heating predictor ``max(0, T_h - T)`` in standardized units.

        Parameters
        ----------
        sth
            Standardized T_h, scalar or shape (m,).

        Returns
        -------
        numpy.ndarray
            Shape (n,) for a scalar, (m, n) otherwise; n is the number of
            observations.
        """
        return np.maximum(0, np.asarray(sth)[..., None] - self._xscaled)

    def _hinge_c(self, stc: ArrayLike) -> np.ndarray:
        """
        Cooling predictor ``max(0, T - T_c)`` in standardized units.

        Parameters
        ----------
        stc
            Standardized T_c, scalar or shape (m,).

        Returns
        -------
        numpy.ndarray
            Shape (n,) for a scalar, (m, n) otherwise.
        """
        return np.maximum(0, self._xscaled - np.asarray(stc)[..., None])

    def _predict(
        self,
        cp: np.ndarray,
        baseline: float,
        beta_h: float,
        beta_c: float,
    ) -> np.ndarray:
        """
        Predicted energy use in original units.

        Parameters
        ----------
        cp
            Change-points (T_h, T_c) [°C].
        baseline, beta_h, beta_c
            Model parameters in original units.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        t = self.dataset.temperature
        return (
            baseline
            + beta_h * np.maximum(0, cp[0] - t)
            + beta_c * np.maximum(0, t - cp[1])
        )

    def fit_linear_model(
        self,
        scp: np.ndarray,
        *,
        count: bool = True,
    ) -> RegressionResultsWrapper:
        """
        Fit the linear model for given change-points.

        Parameters
        ----------
        scp
            Standardized change-points (T_h, T_c).
        count
            Whether to add to the linear-model fit counter. For robust
            regression, the number of IRLS iterations is added.

        Returns
        -------
        statsmodels.regression.linear_model.RegressionResultsWrapper
            Fitted model in standardized units; ``params`` are
            (E_b, beta_h, beta_c).
        """
        hdd = self._hinge_h(scp[0])
        cdd = self._hinge_c(scp[1])
        x = np.column_stack([np.ones_like(self._xscaled), hdd, cdd])

        if (m := self._linear_model_criterion) is None:
            model = sm.OLS(endog=self._yscaled, exog=x).fit()
        else:
            model = sm.RLM(endog=self._yscaled, exog=x, M=m).fit()

        if count:
            self._count_lm_fit += (
                1
                if self._linear_model_criterion is None
                else model.fit_history['iteration']
            )

        # ``model.params`` = (baseline, beta_h, beta_c)
        return model

    def residuals(self, scp: np.ndarray) -> np.ndarray:
        """
        Residuals of the linear model for given change-points.

        Increments the objective evaluation counter.

        Parameters
        ----------
        scp
            Standardized change-points (T_h, T_c).

        Returns
        -------
        numpy.ndarray
            Residuals in standardized units.
        """
        self._count_obj_eval += 1
        model = self.fit_linear_model(scp)
        return model.resid

    def object_function(self, scp: np.ndarray) -> float:
        """
        Objective value for given change-points.

        Parameters
        ----------
        scp
            Standardized change-points (T_h, T_c).

        Returns
        -------
        float
            Sum of squared residuals (``'SSE'``) or sum of Huber's rho of
            the residuals (``'HuberT'``).

        Raises
        ------
        ValueError
            If ``object`` is unknown.
        """
        resid = self.residuals(scp)

        match self.object:
            case 'SSE':
                return np.sum(np.square(resid))
            case 'HuberT':
                return np.sum(_HUBER_T.rho(resid))
            case _:
                raise ValueError(self.object)

    def _model(self, scp: np.ndarray):
        """
        Model parameters and metrics in original units.

        Parameters
        ----------
        scp
            Standardized change-points (T_h, T_c).

        Returns
        -------
        dict
            Estimated parameters (``<name>.pred``), R² of the linear model
            (``metric.ols.*``; None for robust regression) and the metrics of
            ``_metrics``.
        """
        # change-points
        cp = self._xscaler.inverse_transform(scp.reshape(-1, 1)).ravel()

        # baseline
        model = self.fit_linear_model(scp, count=False)
        baseline = self._yscaler.inverse_transform([[model.params[0]]]).item()

        # beta
        r = np.sqrt(self._yscaler.var_[0] / self._xscaler.var_[0])  # std_y / std_x  # ty:ignore[not-subscriptable]
        beta_h = model.params[1] * r
        beta_c = model.params[2] * r

        # SSE
        ypred = self._predict(cp, baseline, beta_h, beta_c)
        ytrue = self.dataset.energy

        return {
            'baseline.pred': baseline,
            'beta_h.pred': beta_h,
            'beta_c.pred': beta_c,
            't_h.pred': cp[0],
            't_c.pred': cp[1],
            'metric.ols.r2': getattr(model, 'rsquared', None),
            'metric.ols.r2adj': getattr(model, 'rsquared_adj', None),
            'beta_h.tvalue': model.tvalues[1],
            'beta_c.tvalue': model.tvalues[2],
            **_metrics(ytrue, ypred, p=self.P),
        }

    def optimize(self) -> np.ndarray | tuple[np.ndarray, dict | None]:
        """
        Search the change-points.

        Returns
        -------
        numpy.ndarray or tuple of (numpy.ndarray, dict or None)
            Standardized change-points (T_h, T_c), optionally with additional
            diagnostics to be included in the results.

        Raises
        ------
        ConvergenceError
            If no valid solution is found.
        """
        raise NotImplementedError

    def __call__(self):
        """
        Run the optimizer and collect the results.

        Returns
        -------
        dict
            Optimizer name and hyperparameters, dataset statistics, estimated
            parameters and metrics, additional diagnostics, convergence flag,
            error code, run time [s] and evaluation counts. The error code is
            ``'Numerical'`` (optimizer failure), ``'CP'`` (T_h >= T_c),
            ``'Bound.Th'``/``'Bound.Tc'`` (change-point beyond ``xlim``),
            or an empty string if converged. Run time is None if not
            converged.
        """
        start = time.perf_counter()
        end = 0.0

        try:
            res = self.optimize()
        except ConvergenceError:
            model = {}
            additional = None
            converged = False
            error = 'Numerical'
        else:
            end = time.perf_counter()
            if isinstance(res, tuple):
                scp, additional = res
            else:
                scp = res
                additional = None

            model = self._model(scp)

            if model['t_h.pred'] >= model['t_c.pred']:
                converged = False
                error = 'CP'
            elif model['t_h.pred'] < self.xlim[0] - EPSILON:
                converged = False
                error = 'Bound.Th'
            elif model['t_c.pred'] > self.xlim[1] + EPSILON:
                converged = False
                error = 'Bound.Tc'
            else:
                converged = True
                error = ''

        return {
            'class': self.__class__.__name__,
            'optimizer': self.name(),
            **self.hyper_params(),
            **dict(self.dataset.stats()),
            **model,
            **(additional or {}),
            'converged': converged,
            'error': error,
            'duration': end - start if converged else None,
            'count.lm-fit': self._count_lm_fit,
            'count.obj-eval': self._count_obj_eval,
        }


@dc.dataclass
class ReferenceOptimizer(BaseOptimizer):
    """
    Reference model fitted at the reference change-points.

    Only (E_b, beta_h, beta_c) are estimated, so ``P`` is 3.
    """

    P: ClassVar[int] = 3

    def __call__(self):
        """
        Fit the linear model at the reference change-points.

        Returns
        -------
        dict
            Optimizer name, dataset statistics, estimated parameters and
            metrics; always converged.
        """
        cp = np.array([self.dataset.t_h, self.dataset.t_c])
        scp = self._xscaler.transform(cp.reshape(-1, 1)).ravel()
        model = self._model(scp)
        return {
            'class': self.__class__.__name__,
            'optimizer': self.name(),
            **dict(self.dataset.stats()),
            **model,
            'converged': True,
        }


@dc.dataclass
class NumericalOptimizer(BaseOptimizer):
    """
    Base class of the optimizers that start from an initial guess.

    The initial guess is drawn uniformly from ``TH0`` and ``TC0`` with a random
    number generator seeded by the station, year and repetition of the
    dataset.

    Attributes
    ----------
    TH0, TC0
        Ranges of the initial T_h and T_c [°C].
    """

    TH0: ClassVar[tuple[float, float]] = (0, 12)
    TC0: ClassVar[tuple[float, float]] = (13, 25)

    @functools.cached_property
    def rng(self):
        """Random number generator seeded by (station, year, repeat)."""
        return np.random.default_rng([
            self.dataset.station,
            self.dataset.year,
            self.dataset.repeat,
        ])

    @functools.cached_property
    def x0(self):
        """Initial guess (T_h, T_c) [°C]."""
        return [self.rng.uniform(*self.TH0), self.rng.uniform(*self.TC0)]
