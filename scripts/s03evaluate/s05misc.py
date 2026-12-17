"""Supplementary analyses."""

import dataclasses as dc
import functools
import itertools
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import polars as pl
import polars.selectors as cs
import rich
import structlog
from scipy import stats
from tqdm.rich import tqdm

import cpm.dataset as cd
from cpm import evaluate
from cpm.dirs import Dirs  # ruff:ignore[typing-only-first-party-import]
from cpm.evaluate import SORT_BY, app

if TYPE_CHECKING:
    from collections.abc import Sequence


logger = structlog.stdlib.get_logger()


def _fmt2(value: float):
    return f'{value:.2f}'


@app.command
class InvalidBeta(evaluate.Command):
    """
    Report the proportions of negative and non-positive slope estimates.

    The CPM slopes are expected to be positive but are not constrained in the
    estimation (``BaseOptimizer.fit_linear_model`` is an unconstrained OLS).
    For the converged models, two proportions of ``beta_h.pred`` and
    ``beta_c.pred`` are computed by condition and optimizer:

    - negative (``< 0``): the slope is estimated with the wrong sign;
    - non-positive (``<= 0``): additionally includes zero slopes, which arise
      when no observation lies in the heating (cooling) range, i.e. the HDD
      (CDD) column is all zero.

    Their difference is therefore the proportion of vanished heating
    (cooling) ranges.
    """

    def __call__(self):
        """
        Write the proportions to ``01.invalid-beta.csv``.

        Returns
        -------
        polars.DataFrame
            ``negative.beta_h``, ``negative.beta_c``, ``non-positive.beta_h``
            and ``non-positive.beta_c`` by resolution, beta and optimizer.
        """
        self.dirs.misc.mkdir(exist_ok=True)

        data = (
            pl
            .scan_parquet(self.dirs.evaluate / '01.models.parquet')
            .filter(pl.col('converged'))
            .group_by('dataset.resolution', 'dataset.beta', 'optimizer')
            .agg(
                (pl.col('beta_h.pred') < 0).mean().alias('negative.beta_h'),
                (pl.col('beta_c.pred') < 0).mean().alias('negative.beta_c'),
                (pl.col('beta_h.pred') <= 0).mean().alias('non-positive.beta_h'),
                (pl.col('beta_c.pred') <= 0).mean().alias('non-positive.beta_c'),
            )
            .sort(SORT_BY)
            .collect()
        )
        data.write_csv(self.dirs.misc / '01.invalid-beta.csv')

        return data


@app.command
class SrBracket(evaluate.Command):
    """Report how often the SR change-points lie within their bracketing samples."""

    def __call__(self):  # ruff: ignore[undocumented-public-method]
        return (
            self
            ._scan('models')
            .filter(pl.col('optimizer') == 'SR')
            .unpivot(
                ['sr.t_h.in_bracket', 'sr.t_c.in_bracket'],
                index=['dataset.resolution', 'dataset.beta'],
            )
            .group_by('dataset.resolution', 'dataset.beta')
            .agg(pl.mean('value') * 100)
            .sort(pl.all())
            .collect()
        )


@app.command
class MuggeoFailure(evaluate.Command):
    """Count the failures of Muggeo's method by cause."""

    def __call__(self):  # ruff: ignore[undocumented-public-method]
        return (
            self
            ._scan('models')
            .filter(pl.col('optimizer') == 'Muggeo', pl.col('converged').not_())
            .with_columns(
                pl.col('error').replace_strict({
                    'Bound.Th': 'bound',
                    'Bound.Tc': 'bound',
                    'Numerical': 'lib',
                })
            )
            .group_by('dataset.resolution', 'error')
            .agg(pl.len())
            .collect()
            .pivot('error', index='dataset.resolution', values='len', sort_columns=True)
            .with_columns(total=pl.sum_horizontal('bound', 'lib'))
            .with_columns(
                pl.col('bound', 'lib').truediv('total').round(3).name.suffix('.rate')
            )
            .sort(pl.all())
        )


@app.command
class MuggeoBaseSlope(evaluate.Command):
    """Summarise the baseline-segment slope estimated by Muggeo's method."""

    def __call__(self):  # ruff: ignore[undocumented-public-method]
        v = pl.col('muggeo.beta_baseline')
        return (
            self
            ._scan('models')
            .filter(pl.col('optimizer') == 'Muggeo')
            .with_columns(v * 1000)  # kWh/m²℃ -> Wh/m²℃
            .group_by('dataset.resolution', 'dataset.beta')
            .agg(
                v.mean().alias('avg'),
                v.std().alias('std'),
            )
            .with_columns(cs.float().round(2))
            .collect()
            .sort(pl.all())
        )


@app.command
@dc.dataclass
class EmpiricalPower(evaluate.Command):
    """
    Empirical power of the slope t-tests from the Monte Carlo results.

    For each converged model, the t-statistics of the slopes of the final OLS
    fit (``beta_h.tvalue``, ``beta_c.tvalue``) are compared with the critical
    value of a one-sided t-test (H1: slope > 0). Two residual degrees of
    freedom are used: ``n - 3``, as reported by OLS with the change-points
    treated as fixed, and ``n - 5``, counting the change-points as estimated
    parameters. For ``n - 5`` the t-statistics are rescaled by
    ``sqrt((n - 5) / (n - 3))``, so that the residual variance is
    ``SSE / (n - 5)``, and compared with the critical value of ``t(n - 5)``.
    Undefined t-statistics (NaN, e.g. an all-zero HDD column when the heating
    range vanishes) count as not significant.

    Parameters
    ----------
    alpha
        Significance level of the one-sided t-test.
    confidence
        Confidence level of the Wilson interval of the power.
    """

    alpha: float = 0.05
    confidence: float = 0.95

    DOF: ClassVar[dict[str, int]] = {'n-3': 3, 'n-5': 5}
    """Number of parameters subtracted from ``n`` for each degrees-of-freedom rule."""

    def data(self):
        """
        Slope t-statistics of the converged models in long format.

        Returns
        -------
        polars.DataFrame
            One row per model and slope (``variable``: ``beta_h``, ``beta_c``),
            with the number of observations ``dataset.count``.
        """
        index = ['optimizer', 'dataset.resolution', 'dataset.beta', 'dataset.count']
        return (
            self
            ._scan('models')
            .filter(pl.col('converged'))
            .select(*index, 'beta_h.tvalue', 'beta_c.tvalue')
            .unpivot(index=index, value_name='t_value')
            .with_columns(pl.col('variable').str.strip_suffix('.tvalue'))
            .collect()
        )

    def critical_values(self, counts: Sequence[int]):
        """
        One-sided critical t-values for each number of observations.

        Parameters
        ----------
        counts
            Numbers of observations.

        Returns
        -------
        polars.DataFrame
            ``dataset.count`` and one ``crit.<rule>`` column per ``DOF`` rule.
        """
        n = np.asarray(sorted(set(counts)))
        return pl.DataFrame({
            'dataset.count': n,
            **{
                f'crit.{k}': stats.t.ppf(1 - self.alpha, df=n - p)
                for k, p in self.DOF.items()
            },
        }).cast({'dataset.count': pl.Int64})

    @functools.cached_property
    def _z(self):
        """Two-sided standard normal quantile of ``confidence``."""
        return float(stats.norm.ppf(0.5 + self.confidence / 2))

    def _wilson(self, p: pl.Expr, n: pl.Expr):
        """
        Wilson score interval of a proportion.

        Parameters
        ----------
        p
            Proportion.
        n
            Number of trials.

        Returns
        -------
        tuple of polars.Expr
            Lower and upper limits.
        """
        z = self._z
        center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z / (1 + z**2 / n) * (p * (1 - p) / n + z**2 / (4 * n**2)).sqrt()
        return center - half, center + half

    def power(self, data: pl.DataFrame):
        """
        Proportion of significant slopes by condition, optimizer and slope.

        Parameters
        ----------
        data
            Output of ``data``.

        Returns
        -------
        polars.DataFrame
            Number of models (``n``), number of undefined t-statistics
            (``n.undefined``), and the power with its Wilson interval at the
            ``confidence`` level for each ``DOF`` rule.
        """
        crit = self.critical_values(data['dataset.count'].to_list())
        t = pl.col('t_value').fill_nan(None)  # NaN compares as larger than any value
        n = pl.col('dataset.count')

        significant = [
            (t * ((n - p) / (n - 3)).sqrt() > pl.col(f'crit.{k}'))
            .fill_null(value=False)
            .alias(f'sig.{k}')
            for k, p in self.DOF.items()
        ]
        group = ['dataset.resolution', 'dataset.beta', 'optimizer', 'variable']

        power = (
            data
            .with_columns(pl.col('dataset.count').cast(pl.Int64))
            .join(crit, on='dataset.count', how='left')
            .with_columns(*significant)
            .group_by(group)
            .agg(
                pl.len().alias('n'),
                t.is_null().sum().alias('n.undefined'),
                *(pl.mean(f'sig.{k}').alias(f'power.{k}') for k in self.DOF),
            )
        )

        n = pl.col('n')
        limits = []
        for k in self.DOF:
            low, high = self._wilson(pl.col(f'power.{k}'), n)
            limits.extend([
                low.alias(f'power.{k}.ci.low'),
                high.alias(f'power.{k}.ci.high'),
            ])

        return power.with_columns(limits).sort(*SORT_BY, 'variable')

    @staticmethod
    def _table(power: pl.DataFrame):
        # heating slope table
        return (
            power
            .filter(pl.col('variable') == 'beta_h')
            .drop('variable')
            .with_columns(
                pl.col('dataset.resolution').replace_strict({
                    'd': 'Daily',
                    'mo': 'Monthly',
                }),
                pl.col('n.undefined').truediv(pl.col('n')).alias('rate.undefined'),
            )
            .unpivot(
                ['power.n-3', 'rate.undefined'],
                index=['dataset.resolution', 'dataset.beta', 'optimizer'],
            )
            .filter(
                ~(
                    pl.col('dataset.resolution').eq('Daily')
                    & pl.col('variable').eq('rate.undefined')
                )
            )
            .with_columns(
                pl.format(
                    '{} {} {}',
                    'variable',
                    'dataset.resolution',
                    'dataset.beta',
                ).alias('on')
            )
            .pivot('on', index='optimizer', values='value', sort_columns=True)
            .with_columns(
                cs.contains('power.n-3').round(4),
                pl.format('{}%', cs.contains('rate.undefined').mul(100).round(1)),
            )
            .sort(SORT_BY)
            .with_columns(pl.format('[{}]', pl.all().fill_null('--')))
            .with_columns(pl.lit(None).alias('none'))
            .write_csv()
        )

    def __call__(self):
        """
        Write the empirical power (``02.empirical-power.*``).

        Returns
        -------
        polars.DataFrame
            Output of ``power``.
        """
        power = self.power(self.data())
        power.write_csv(self.dirs.misc / '02.empirical-power.csv', include_bom=True)
        table = self._table(power)
        self.dirs.misc.joinpath('02.empirical-power.table.txt').write_text(table)
        return power


@app.command
@dc.dataclass(frozen=True)
class Jensen:
    """
    Quantify the energy difference from monthly averaging (Jensen's inequality).

    For every daily synthetic dataset, the heating and cooling energy of the
    reference model are computed by two methods: ``daily`` from daily
    temperature and ``monthly`` from monthly mean temperature. Both are
    expressed as the sum of monthly mean daily energy.

    Parameters
    ----------
    repeat
        Number of Monte Carlo repetitions.
    """

    _: dc.KW_ONLY
    dirs: Dirs
    repeat: int = 20

    @functools.cached_property
    def _temperature(self):
        return cd.TemperatureSampler.create()

    def _energy(self, d: cd.Dataset):
        """
        Compute the heating and cooling energy of one dataset by both methods.

        Parameters
        ----------
        d
            Daily dataset providing the reference parameters.

        Returns
        -------
        polars.DataFrame
            Two rows (``daily``, ``monthly``) with ``E_h`` and ``E_c``.
        """
        eh = cd.energy_expr('h', beta=d.beta_h, change_point=d.t_h)
        ec = cd.energy_expr('c', beta=d.beta_c, change_point=d.t_c)

        temperature = self._temperature(station=d.station, year=d.year, resolution='d')

        monthly = (
            temperature
            .group_by_dynamic('date', every='1mo')
            .agg(pl.mean('temperature'))
            .with_columns(eh, ec)
            .select(pl.sum('E_h', 'E_c'), pl.lit('monthly').alias('method'))
        )
        daily = (
            temperature
            .with_columns(eh, ec)
            .group_by_dynamic('date', every='1mo')
            .agg(pl.mean('E_h', 'E_c'))
            .select(pl.sum('E_h', 'E_c'), pl.lit('daily').alias('method'))
        )
        return pl.concat([daily, monthly])

    def _calculate(self):
        for beta, repeat in tqdm(
            itertools.product(('10%', '50%'), range(self.repeat)),
            total=2 * self.repeat,
        ):
            gen = cd.Generator(repeat=repeat, resolution='d', beta=beta)
            for dataset in gen.iter():
                yield self._energy(dataset).with_columns(
                    pl.lit(v).alias(k) for k, v in dataset.keys().items()
                )

    def calculate(self):
        """
        Compute both energies for all conditions (cached in ``03.jensen.parquet``).

        Returns
        -------
        polars.DataFrame
        """
        if (path := self.dirs.misc / '03.jensen.parquet').exists():
            return pl.read_parquet(path)

        data = pl.concat(self._calculate(), how='diagonal_relaxed')
        data.write_parquet(path)

        return data

    def __call__(self):
        """
        Write the counts of zero energy and the statistics of the difference.

        Returns
        -------
        polars.DataFrame
            Daily and monthly energy of each case in wide format.
        """
        case = ['dataset.station', 'dataset.year', 'repeat']
        data = (
            self
            .calculate()
            .rename({'dataset.beta': 'beta'})
            .unpivot(['E_h', 'E_c'], index=['beta', 'method', *case])
            .pivot('method', index=['beta', *case, 'variable'], values='value')
        )
        zero = (
            data
            .group_by('beta', 'variable')
            .agg(
                pl.len(),
                (pl.col('daily') == 0).sum(),
                (pl.col('monthly') == 0).sum(),
            )
            .sort(pl.all())
        )
        stat = (
            data
            .with_columns((pl.col('daily') - pl.col('monthly')).alias('delta'))
            .unpivot(
                ['daily', 'monthly', 'delta'],
                variable_name='stat',
                index=['beta', 'variable'],
            )
            .group_by('beta', 'variable', 'stat', maintain_order=True)
            .agg(
                pl.col('value').mean().alias('mean'),
                pl.col('value').std().alias('std'),
                pl.col('value').min().alias('min'),
                pl.col('value').median().alias('median'),
                pl.col('value').max().alias('max'),
            )
        )

        zero.write_csv(self.dirs.misc / '03.jensen.zero.csv')
        stat.write_csv(self.dirs.misc / '03.jensen.stats.csv')

        return data


@app.command
class MonthlyParams(evaluate.Command):
    """
    Monthly parameter estimates relative to the true parameters.

    Compares the monthly-mean-temperature CPM (``Reference``, ``Benchmark``)
    with the degree-day CPM (``Reference(DD)``, ``Benchmark(DD)``) to
    separate the model mismatch from the change-point error: the slopes of
    ``Reference`` absorb the mismatch, those of ``Reference(DD)`` should not.
    """

    OPTIMIZERS: ClassVar[tuple[str, ...]] = (
        'Reference',
        'Reference(DD)',
        'Benchmark',
        'Benchmark(DD)',
    )

    def __call__(self):
        """
        Write ``04.monthly-params.csv``.

        Returns
        -------
        polars.DataFrame
            Mean, median and standard deviation of ``beta_h.pred /
            beta_h.true``, ``beta_c.pred / beta_c.true`` and
            ``baseline.pred / expected_baseline`` by beta and optimizer.
        """
        ratio = {
            'beta_h': pl.col('beta_h.pred') / pl.col('beta_h.true'),
            'beta_c': pl.col('beta_c.pred') / pl.col('beta_c.true'),
            'baseline': pl.col('baseline.pred') / pl.col('expected_baseline'),
        }
        data = (
            self
            ._scan('models')
            .filter(
                pl.col('dataset.resolution') == 'mo',
                pl.col('optimizer').is_in(self.OPTIMIZERS),
                pl.col('converged'),
            )
            .select('dataset.beta', 'optimizer', **ratio)
            .unpivot(index=['dataset.beta', 'optimizer'], value_name='ratio')
            .group_by('dataset.beta', 'optimizer', 'variable')
            .agg(
                pl.len().alias('n'),
                pl.mean('ratio').alias('mean'),
                pl.median('ratio').alias('median'),
                pl.std('ratio').alias('std'),
            )
            .collect()
            .sort(*SORT_BY, 'variable')
        )

        self.dirs.misc.mkdir(exist_ok=True)
        data.write_csv(self.dirs.misc / '04.monthly-params.csv')

        return data


@app.command
@dc.dataclass
class ErrorDecomposition(evaluate.Command):
    """
    Decompose the heating energy error of each optimizer into additive terms.

    The error of the predicted heating energy is split along a chain of
    models, from the true value to the prediction::

        daily:     E_true -> E_ref -> E_bench -> E_hat
        monthly:   E_true -> E_ref,DD -> E_ref -> E_bench -> E_hat
        DD models: E_true -> E_ref,DD -> E_bench,DD

    Each link is a paired difference named by ``_{term}``:

    - ``noise``: reference model (true change-points, OLS slopes) minus the
      truth, the effect of the noise on the slopes.
    - ``mismatch``: ``Reference`` minus ``Reference(DD)``, the effect of the
      monthly mean temperature model (monthly datasets only).
    - ``stat``: ``Benchmark`` minus the reference model, the statistical
      bias of the least-squares change-points.
    - ``num``: prediction minus ``Benchmark``, the numerical error.

    The chain of ``Reference``, ``Benchmark`` or the DD models ends at the
    model itself. Every term is computed on the datasets on which the
    optimizer converged, so the terms add up to ``total`` (prediction minus
    truth). Means and confidence half-widths are normalized by the mean true
    heating energy of the same datasets (%).

    Parameters
    ----------
    confidence
        Confidence level of the t-interval of the mean difference.
    """

    confidence: float = 0.95

    KEY: ClassVar[tuple[str, ...]] = (
        'dataset.resolution',
        'dataset.beta',
        'dataset.station',
        'dataset.year',
        'repeat',
    )
    TERMS: ClassVar[tuple[str, ...]] = ('total', 'noise', 'mismatch', 'stat', 'num')
    TABLE: ClassVar[tuple[str, ...]] = (
        'IMT',
        'IMT(Huber)',
        'GS',
        'SR',
        'Muggeo',
        'TRR(Linear)',
        'TRR(SoftL1)',
        'Benchmark(DD)',
    )
    """Optimizers shown in the Typst table."""

    @staticmethod
    def chain(optimizer: str, resolution: str):
        """
        Models from the truth to the prediction of an optimizer.

        Parameters
        ----------
        optimizer
            Optimizer name.
        resolution
            ``'d'`` or ``'mo'``.

        Returns
        -------
        list of str
            ``'true'`` followed by the reference and benchmark models and
            ``optimizer``.
        """
        if optimizer in {'Reference(DD)', 'Benchmark(DD)'}:
            levels = ['true', 'Reference(DD)', 'Benchmark(DD)']
        elif resolution == 'mo':
            levels = ['true', 'Reference(DD)', 'Reference', 'Benchmark']
        else:
            levels = ['true', 'Reference', 'Benchmark']

        if optimizer in levels:
            return levels[: levels.index(optimizer) + 1]
        return [*levels, optimizer]

    @staticmethod
    def _term(upper: str, lower: str):
        """Name of the difference ``upper - lower`` of adjacent models."""
        match (upper, lower):
            case (_, 'true'):
                return 'noise'
            case ('Reference', 'Reference(DD)'):
                return 'mismatch'
            case (_, 'Reference') | (_, 'Reference(DD)'):
                return 'stat'
            case _:
                return 'num'

    def _energy(self):
        """
        Heating energy of all optimizers and the truth in wide format.

        Returns
        -------
        polars.DataFrame
            One row per dataset with the ``true`` column and one column per
            optimizer; null where the optimizer did not converge.
        """
        key = list(self.KEY)
        pred = (
            pl
            .scan_parquet(self.dirs.evaluate / '04.02.energy.pred.parquet')
            .select(*key, 'optimizer', 'E_h')
            .collect()
            .pivot('optimizer', index=key, values='E_h')
        )
        ytrue = (
            pl
            .scan_parquet(self.dirs.evaluate / '04.02.energy.true.parquet')
            .select(*key, pl.col('E_h').alias('true'))
            .collect()
        )
        return ytrue.join(pred, on=key, how='left')

    def _decompose(self, data: pl.DataFrame, optimizer: str, resolution: str):
        """
        Mean terms of one optimizer and resolution by beta.

        Parameters
        ----------
        data
            Output of ``_energy`` for one resolution.
        optimizer
            Optimizer name.
        resolution
            ``'d'`` or ``'mo'``.

        Returns
        -------
        polars.DataFrame
            Long format with ``n``, ``term``, ``mean`` and ``ci`` (%).
        """
        chain = self.chain(optimizer, resolution)
        diff = {'total': pl.col(optimizer) - pl.col('true')}
        diff.update({
            self._term(upper, lower): pl.col(upper) - pl.col(lower)
            for lower, upper in itertools.pairwise(chain)
        })

        agg = (
            data
            .drop_nulls(chain)
            .group_by('dataset.beta')
            .agg(
                pl.len().alias('n'),
                pl.mean('true').alias('mean.true'),
                *(v.mean().alias(f'{k}.mean') for k, v in diff.items()),
                *(v.std().alias(f'{k}.std') for k, v in diff.items()),
            )
        )
        q = stats.t.ppf(0.5 + self.confidence / 2, df=agg['n'].to_numpy() - 1)

        return (
            agg
            .with_columns(pl.Series('q', q))
            .unpivot(
                cs.ends_with('.mean', '.std'),
                index=['dataset.beta', 'n', 'mean.true', 'q'],
            )
            .with_columns(pl.col('variable').str.split_exact('.', 1))
            .unnest('variable')
            .rename({'field_0': 'term', 'field_1': 'stat'})
            .pivot(
                'stat',
                index=['dataset.beta', 'n', 'mean.true', 'q', 'term'],
                values='value',
            )
            .select(
                pl.lit(resolution).alias('dataset.resolution'),
                'dataset.beta',
                pl.lit(optimizer).alias('optimizer'),
                'n',
                'term',
                (100 * pl.col('mean') / pl.col('mean.true')).alias('mean'),
                (
                    100
                    * pl.col('q')
                    * pl.col('std')
                    / pl.col('n').sqrt()
                    / pl.col('mean.true')
                ).alias('ci'),
            )
        )

    def decompose(self):
        """
        Decompose the errors of all optimizers.

        Returns
        -------
        polars.DataFrame
            ``dataset.resolution``, ``dataset.beta``, ``optimizer``, ``n``,
            ``term``, ``mean`` and ``ci`` (%).
        """
        energy = self._energy()

        def it():
            for (resolution,), data in energy.group_by('dataset.resolution'):
                optimizers = [
                    c
                    for c in data.columns
                    if c not in {*self.KEY, 'true'} and data[c].null_count() < len(data)
                ]
                for optimizer in optimizers:
                    yield self._decompose(data, optimizer, str(resolution))

        return pl.concat(it()).sort(
            *SORT_BY,
            pl.col('term').replace_strict({t: i for i, t in enumerate(self.TERMS)}),
        )

    def table(self, data: pl.DataFrame):
        """
        Format the decomposition of ``TABLE`` optimizers as a Typst table.

        Parameters
        ----------
        data
            Output of ``decompose``.

        Returns
        -------
        pl.DataFrame
            DataFrame with one ``mean+-ci`` column per term; ``--`` where the
            term does not apply.
        """
        table = (
            data
            .filter(pl.col('optimizer').is_in(self.TABLE))
            .with_columns(
                pl.format(
                    '{}+-{}',
                    pl.col('mean').map_elements(_fmt2, return_dtype=pl.String),
                    pl.col('ci').map_elements(_fmt2, return_dtype=pl.String),
                ).alias('value')
            )
            .pivot(
                'term',
                index=['dataset.resolution', 'dataset.beta', 'optimizer'],
                values='value',
            )
        )
        table = table.select(
            'dataset.resolution',
            'dataset.beta',
            'optimizer',
            *(
                pl.col(t) if t in table.columns else pl.lit(None, pl.String).alias(t)
                for t in self.TERMS
            ),
        )

        resolution = 'dataset.resolution'
        return {
            'd': table.filter(pl.col(resolution) == 'd').drop(resolution, 'mismatch'),
            'mo': table.filter(pl.col(resolution) == 'mo').drop(resolution),
        }

    def __call__(self):
        """
        Write ``05.error-decomposition.csv`` and its Typst table.

        Returns
        -------
        polars.DataFrame
            Output of ``decompose``.
        """
        data = self.decompose()

        output = self.dirs.misc
        output.mkdir(exist_ok=True)
        data.write_csv(output / '05.error-decomposition.csv')

        for resolution, table in self.table(data).items():
            table.write_csv(output / f'05.error-decomposition-table-{resolution}.csv')
            output.joinpath(
                f'05.error-decomposition-table-{resolution}.txt'
            ).write_text(evaluate.typst_table(table))

        return data


@app.command
class CriticalNumber(evaluate.Command):
    """
    Number of buildings beyond which the bias dominates aggregated energy.

    If the energy errors of ``N`` buildings are independent with mean ``b``
    and standard deviation ``sigma``, the bias of their sum grows as ``N b``
    and its random error as ``sqrt(N) sigma``. The two are equal at::

        N_crit = sigma^2 / b^2 = (RMSE / |MBE|)^2 - 1

    since ``RMSE^2 = b^2 + sigma^2`` (``RMSE`` and ``MBE`` over the
    datasets, as in ``04.04.CP.summary.true``). The ratio is taken from
    CV(RMSE) and NMBE, which share the same normalization.

    ``N_crit`` is meaningful only when the bias is significant: as ``MBE``
    approaches zero it diverges, so the p-value of the t-test of the mean
    error is kept alongside.
    """

    VARIABLES: ClassVar[tuple[str, ...]] = ('E_h', 'E_c', 'E_b')
    """Energy components (prefixes of the summary columns)."""

    def _critical_number(self):
        index = ['dataset.resolution', 'dataset.beta', 'optimizer']
        summary = pl.scan_parquet(self.dirs.evaluate / '04.04.CP.summary.true.parquet')
        return (
            pl
            .concat(
                summary.select(
                    *index,
                    pl.lit(variable).alias('variable'),
                    pl.col(f'{variable}.cvrmse').alias('cvrmse'),
                    pl.col(f'{variable}.nmbe').alias('nmbe'),
                    pl.col(f'{variable}.p-value').alias('p-value'),
                )
                for variable in self.VARIABLES
            )
            .drop_nulls(['cvrmse', 'nmbe'])
            .with_columns(
                (pl.col('cvrmse') / pl.col('nmbe').abs()).pow(2).sub(1).alias('n_crit')
            )
            .sort(*SORT_BY, 'variable')
            .collect()
        )

    def _table(self, data: pl.DataFrame):
        return (
            data
            .filter(pl.col('optimizer').is_in(['Benchmark', 'Benchmark(DD)']))
            .with_columns(pl.col('n_crit').round(1))
            .sort(
                pl.col('variable').replace_strict({
                    v: i for i, v in enumerate(self.VARIABLES)
                })
            )
            .pivot(
                'variable',
                index=['dataset.resolution', 'dataset.beta', 'optimizer'],
                values='n_crit',
            )
            .sort(SORT_BY)
        )

    def __call__(self):  # ruff: ignore[undocumented-public-method]
        data = self._critical_number()

        output = self.dirs.misc
        output.mkdir(exist_ok=True)
        data.write_csv(output / '06.critical-number.csv')
        table = self._table(data)
        table.write_csv(output / '06.critical-number-table.csv')
        output.joinpath('06.critical-number-table.txt').write_text(
            evaluate.typst_table(table)
        )

        return data


@app.default
def run(*, dirs: Dirs):
    """Run commands in order."""
    console = rich.get_console()

    for cls in (
        InvalidBeta,
        SrBracket,
        MuggeoFailure,
        MuggeoBaseSlope,
        EmpiricalPower,
        Jensen,
        MonthlyParams,
        ErrorDecomposition,
        CriticalNumber,
    ):
        logger.info(cls.__name__)
        if (r := cls(dirs=dirs)()) is not None:
            console.print(r)


if __name__ == '__main__':
    app()
