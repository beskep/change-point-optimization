# ruff: file-ignore[non-empty-init-module]  # constants and the factory belong to the package
"""
Change-point optimizers for the five-parameter change-point model.

All optimizers estimate the heating and cooling change-points (T_h, T_c) of

    E = E_b + beta_h * max(0, T_h - T) + beta_c * max(0, T - T_c)

from a ``cpm.dataset.Dataset``. Optimization is carried out on standardized
temperature and energy; for given change-points, the remaining parameters
(E_b, beta_h, beta_c) are obtained by linear regression and converted back to
the original units.

Implemented optimizers (class name without the ``Optimizer`` suffix):

- ``Reference``: reference change-points (no optimization).
- ``GridRefine``: grid search refined by bounded local optimization (GS+TRR),
  used as the best-known least-squares benchmark.
- ``DegreeDayReference``, ``DegreeDayGridRefine``: ``Reference`` and
  ``GridRefine`` with degree-day predictors (monthly datasets).
- ``IMT``: two-stage grid search of the Inverse Modeling Toolkit (Kissock et al., 2003).
- ``GridSearch``: single-stage grid search with a fixed step.
- ``TRR``: Trust Region Reflective least squares from a random start.
- ``MultiStartTRR``: TRR from several random starts.
- ``UniformStartTRR``: ``MultiStartTRR`` with starts uniform over the feasible
  region of the change-points.
- ``InformedStartTRR``: TRR from a start informed by the population distribution
  of the reference change-points (i.e. with information leakage).
- ``Muggeo``: Muggeo's iterative piecewise regression (``piecewise_regression``).
- ``SegmentedRegression``: exhaustive search over splits of the sorted data.

Modules
-------
base
    ``BaseOptimizer``, ``ReferenceOptimizer`` and the components shared by
    the optimizers.
grid_search
    ``IMTOptimizer``, ``GridSearchOptimizer``.
trr
    ``TRROptimizer``, ``MultiStartTRROptimizer``, ``UniformStartTRROptimizer``,
    ``InformedStartTRROptimizer``.
muggeo
    ``MuggeoOptimizer``.
segmented
    ``SegmentedRegressionOptimizer``.
grid_refine
    ``GridRefineOptimizer`` (benchmark; built on ``TRROptimizer``).
degree_day
    ``DegreeDayReferenceOptimizer``, ``DegreeDayGridRefineOptimizer``.
"""

import sys

from cpm.optimizer.base import (
    BaseOptimizer,
    ConvergenceError,
    LinearModel,
    ObjectFunction,
    ReferenceOptimizer,
)
from cpm.optimizer.degree_day import (
    DegreeDayGridRefineOptimizer,
    DegreeDayReferenceOptimizer,
)
from cpm.optimizer.grid_refine import GridRefineOptimizer
from cpm.optimizer.grid_search import GridSearchOptimizer, IMTOptimizer
from cpm.optimizer.muggeo import MuggeoOptimizer
from cpm.optimizer.segmented import SegmentedRegressionOptimizer
from cpm.optimizer.trr import (
    InformedStartTRROptimizer,
    MultiStartTRROptimizer,
    TRROptimizer,
    UniformStartTRROptimizer,
)

__all__ = [
    'DEGREE_DAY',
    'OPTIMIZERS',
    'REFERENCES',
    'BaseOptimizer',
    'ConvergenceError',
    'DegreeDayGridRefineOptimizer',
    'DegreeDayReferenceOptimizer',
    'GridRefineOptimizer',
    'GridSearchOptimizer',
    'IMTOptimizer',
    'InformedStartTRROptimizer',
    'LinearModel',
    'MuggeoOptimizer',
    'MultiStartTRROptimizer',
    'ObjectFunction',
    'ReferenceOptimizer',
    'SegmentedRegressionOptimizer',
    'TRROptimizer',
    'UniformStartTRROptimizer',
    'optimizer',
]

OPTIMIZERS = (
    'Reference',
    'Reference(DD)',
    'Benchmark',
    'Benchmark(DD)',
    'IMT',
    'IMT(Huber)',
    'GS',
    'SR',
    'Muggeo',
    'TRR(Linear)',
    'TRR(SoftL1)',
    'TRR(MS)',
    'TRR(IS)',
)
"""Display names of the optimizers, in the order used in tables and figures."""

REFERENCES = ('Reference', 'Reference(DD)')
"""Display names of the reference models (change-points fixed at the truth)."""

DEGREE_DAY = ('Reference(DD)', 'Benchmark(DD)')


def optimizer(optimizer: str, **kwargs) -> BaseOptimizer:
    """
    Create an optimizer by name.

    Parameters
    ----------
    optimizer
        Class name exported by this package, with or without the ``Optimizer`` suffix
        (e.g. ``'TRR'`` or ``'TRROptimizer'``).
    **kwargs
        Passed to the optimizer class.

    Returns
    -------
    BaseOptimizer
    """
    opt = optimizer if optimizer.endswith('Optimizer') else f'{optimizer}Optimizer'
    cls = getattr(sys.modules[__name__], opt)
    return cls(**kwargs)
