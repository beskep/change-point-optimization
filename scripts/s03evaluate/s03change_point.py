"""Evaluate the change-point errors and the resulting heating/cooling energy errors."""

import dataclasses as dc
import functools
from typing import ClassVar, Literal

import polars as pl
import polars.selectors as cs
import rich
import structlog
from scipy.stats import ttest_1samp
from tqdm.rich import tqdm

import cpm.dataset as cd
from cpm import evaluate
from cpm.dirs import Dirs  # ruff: ignore[typing-only-first-party-import]
from cpm.evaluate import SORT_BY, app
from cpm.optimizer import DEGREE_DAY, REFERENCES

type Target = Literal['true', 'reference']
"""Target of the energy errors (see ``EnergyStat``)."""

logger = structlog.stdlib.get_logger()


def t_test(
    data: pl.DataFrame,
    *,
    value: str = 'error',
    popmean: float = 0,
    alternative: Literal['two-sided', 'less', 'greater'] = 'two-sided',
    confidence_level: float = 0.95,
):
    """
    One-sample t-test of a group, for ``polars.GroupBy.map_groups``.

    Parameters
    ----------
    data
        Data of one group.
    value
        Column to test.
    popmean
        Expected mean under the null hypothesis.
    alternative
        Alternative hypothesis.
    confidence_level
        Confidence level of the confidence interval.

    Returns
    -------
    polars.DataFrame
        First row of ``data`` without ``value``, with the p-value, degrees of
        freedom and the confidence interval of the mean
        (``ci.low``, ``ci.high``, ``ci.half``).
    """
    array = data.select(value).to_numpy().ravel()
    r = ttest_1samp(array, popmean=popmean, alternative=alternative)
    ci = r.confidence_interval(confidence_level)
    return (
        data
        .head(n=1)
        .drop(value)
        .with_columns(
            pl.lit(r.pvalue).alias('p-value'),
            pl.lit(r.df).alias('df'),
            pl.lit(ci.low).alias('ci.low'),
            pl.lit(ci.high).alias('ci.high'),
            pl.lit((ci.high - ci.low) / 2.0).alias('ci.half'),
        )
    )


def _ci_columns(v: str):
    return [f'{v}.ci.low', f'{v}.ci.high', f'{v}.ci.half', f'{v}.p-value']


def _fmt2(value: float):
    return f'{value:.2f}'


def _fmt3(value: float):
    return f'{value:.3f}'


@app.command
@dc.dataclass
class ChangePointTTest(evaluate.Command):
    """Test whether the mean change-point error of each optimizer is zero."""

    def __call__(self):
        """
        Write the t-test results (``04.01.CP.t-test.*``).

        Returns
        -------
        polars.DataFrame
        """
        errors = (
            self
            ._scan('error')
            .filter(
                ~pl.col('optimizer').is_in(REFERENCES),
                pl.col('variable').is_in(['t_h', 't_c']),
            )
            .collect()
        )
        index = ['dataset.resolution', 'dataset.beta', 'optimizer', 'variable']
        t = (
            errors
            .select(*index, 'error')
            .group_by(index, maintain_order=True)
            .map_groups(t_test)
        )
        t.write_parquet(self.dirs.evaluate / '04.01.CP.t-test.parquet')
        t.write_csv(self.dirs.evaluate / '04.01.CP.t-test.csv')
        return t


@app.command
class PredictEnergy(evaluate.Command):
    """
    Calculate heating and cooling energy from the parameters of each optimizer.

    Monthly models are evaluated at the monthly mean temperature, except the
    degree-day models (``DEGREE_DAY``), whose monthly energy is the monthly
    mean of the daily energy.
    """

    DEGREE_DAY: ClassVar[tuple[str, ...]] = DEGREE_DAY

    @staticmethod
    def _energy(mode: Literal['h', 'c']):
        """
        Expression of the predicted heating (``E_h``) or cooling (``E_c``) energy.

        Parameters
        ----------
        mode
            Heating or cooling.

        Returns
        -------
        polars.Expr
        """
        return cd.energy_expr(
            mode,
            beta=pl.col(f'beta_{mode}.pred'),
            change_point=pl.col(f't_{mode}.pred'),
        )

    @staticmethod
    def _check_len(data: pl.DataFrame):
        """
        Check that every case has a full year of temperature data.

        Parameters
        ----------
        data
            Data with ``dataset.resolution`` and ``len`` columns.

        Raises
        ------
        ValueError
            If any case has fewer than 365 daily or 12 monthly values.
        """
        insufficient = (
            (data)
            .with_columns(
                pl
                .col('dataset.resolution')
                .replace_strict({'d': 365, 'mo': 12})
                .alias('required')
            )
            .filter(pl.col('len') < pl.col('required'))
        )

        if insufficient.height:
            raise ValueError(insufficient)

    @functools.cached_property
    def temperature(self):
        """Daily and monthly mean temperature of every station-year."""
        daily = (
            pl
            .scan_parquet('data/daily-outdoor-temperature.parquet')
            .select('station', 'year', 'date', 'temperature')
            .rename({'station': 'dataset.station', 'year': 'dataset.year'})
            .with_columns(pl.lit('d').alias('dataset.resolution'))
            .collect()
        )
        monthly = (
            daily
            .group_by_dynamic(
                'date', every='1mo', group_by=['dataset.station', 'dataset.year']
            )
            .agg(pl.mean('temperature'))
            .with_columns(pl.lit('mo').alias('dataset.resolution'))
        )

        return pl.concat([daily, monthly])

    @functools.cached_property
    def degree_day_temperature(self):
        """Daily temperature labelled as monthly, with the month of each day."""
        return (
            (self.temperature)
            .filter(pl.col('dataset.resolution') == 'd')
            .with_columns(
                pl.lit('mo').alias('dataset.resolution'),
                pl.col('date').dt.truncate('1mo').alias('month'),
            )
        )

    @functools.cached_property
    def models(self):
        """Estimated parameters of the converged models."""
        return (
            self
            ._scan('models')
            .filter(pl.col('converged'))
            .select(
                'optimizer',
                'repeat',
                cs.starts_with('dataset'),
                cs.ends_with('.pred'),
            )
            .collect()
        )

    def _calculate(self, optimizer: str):
        """
        Annual baseline, heating, cooling and total energy of one optimizer.

        Parameters
        ----------
        optimizer
            Optimizer display name.

        Returns
        -------
        polars.DataFrame
            One row per dataset with ``E_b``, ``E_h``, ``E_c`` and ``E``.
        """
        degree_day = optimizer in self.DEGREE_DAY
        data = (
            self.models
            .filter(pl.col('optimizer') == optimizer)
            .join(
                self.degree_day_temperature if degree_day else self.temperature,
                on=['dataset.resolution', 'dataset.station', 'dataset.year'],
            )
            .with_columns(
                self._energy('h'),
                self._energy('c'),
            )
        )
        if degree_day:
            data = (
                (data)
                .group_by('optimizer', *cd.DATASET_KEYS, 'month')
                .agg(pl.mean('E_h', 'E_c'), pl.first('baseline.pred'))
            )

        return (
            data
            .rename({'baseline.pred': 'E_b'})
            .with_columns(pl.sum_horizontal('E_b', 'E_h', 'E_c').alias('E'))
            .group_by([
                'optimizer',
                'dataset.resolution',
                'dataset.beta',
                'dataset.station',
                'dataset.year',
                'repeat',
            ])
            .agg(pl.sum('E_b', 'E_h', 'E_c', 'E'))
        )

    def __call__(self):
        """
        Write the predicted energy (``04.02.energy.*``).

        Returns
        -------
        polars.DataFrame
        """
        optimizers = self.models['optimizer'].unique(maintain_order=True).to_list()
        data = pl.concat([self._calculate(x) for x in tqdm(optimizers)]).sort(pl.all())
        data.write_parquet(self.dirs.evaluate / '04.02.energy.pred.parquet')
        data.describe(interpolation='linear').write_csv(
            self.dirs.evaluate / '04.02.energy.pred.summary.csv'
        )

        return data


@app.command
@dc.dataclass
class TrueEnergy(evaluate.Command):
    """
    Energy components of the original synthetic datasets.

    The datasets are regenerated with the seeds of ``s02optimize`` and checked
    against the reference parameters stored with the optimization results.

    Parameters
    ----------
    tol
        Tolerance of the reference parameter check.
    """

    tol: float = 1e-9

    PARAMS: ClassVar[tuple[str, ...]] = (
        't_h.true',
        't_c.true',
        'beta_h.true',
        'beta_c.true',
    )

    @functools.cached_property
    def models(self):
        """
        Reference parameters of every optimized dataset.

        Returns
        -------
        polars.DataFrame
            One row per dataset (``cpm.dataset.DATASET_KEYS``).

        Raises
        ------
        ValueError
            If a dataset has different reference parameters across optimizers.
        """
        data = (
            self
            ._scan('models')
            .select(*cd.DATASET_KEYS, *self.PARAMS)
            .unique()
            .collect()
        )
        if (dup := data.filter(pl.struct(cd.DATASET_KEYS).is_duplicated())).height:
            raise ValueError(dup)

        return data

    def _calculate(self):
        conditions = (
            self.models
            .select('dataset.resolution', 'dataset.beta', 'repeat')
            .unique()
            .sort(pl.all())
            .rows()
        )
        for resolution, beta, repeat in tqdm(conditions):
            gen = cd.Generator(repeat=repeat, resolution=resolution, beta=beta)
            for dataset in gen.iter():
                yield {**dataset.keys(), **dataset.components()}

    def calculate(self):
        """
        Regenerate the datasets and sum their energy components.

        Cached in ``04.02.energy.true.parquet``.

        Returns
        -------
        polars.DataFrame
            One row per dataset with ``E_b``, ``E_h``, ``E_c``, ``E`` and the
            reference parameters.
        """
        if (path := self.dirs.evaluate / '04.02.energy.true.parquet').exists():
            return pl.read_parquet(path)

        data = pl.from_dicts(self._calculate()).cast({
            k: self.models.schema[k] for k in cd.DATASET_KEYS
        })
        data.write_parquet(path)
        return data

    def _validate(self, data: pl.DataFrame):
        """
        Check that the regenerated datasets match the optimized ones.

        Parameters
        ----------
        data
            Output of ``calculate``.

        Raises
        ------
        ValueError
            If a dataset is missing or a reference parameter differs by more
            than ``tol``.
        """
        joined = self.models.join(
            data, on=cd.DATASET_KEYS, how='left', suffix='.regen', validate='1:1'
        )
        diff = joined.select(
            pl.col('E').is_null().sum().alias('missing'),
            *(
                (pl.col(p) - pl.col(f'{p}.regen')).abs().max().alias(p)
                for p in self.PARAMS
            ),
        )
        logger.info('regenerated datasets', **diff.row(0, named=True))

        if diff['missing'].item() or any(
            diff[p].item() > self.tol for p in self.PARAMS
        ):
            raise ValueError(diff)

    def __call__(self):
        """
        Write and check the true energy (``04.02.energy.true.parquet``).

        Returns
        -------
        polars.DataFrame
        """
        data = self.calculate()
        self._validate(data)
        return data


@app.command
@dc.dataclass
class EnergyStat(evaluate.Command):
    """
    Compare the predicted energy of each optimizer with two targets.

    ``true``
        Energy components of the original synthetic dataset
        (``TrueEnergy``): the sampled baseline and the heating and cooling
        energy of the reference parameters.
    ``reference``
        Energy predicted by the reference model (true change-points, slopes
        and baseline estimated by OLS) of the same dataset. Datasets where
        either value is zero are excluded, as in the submitted manuscript.
        The degree-day models (``DEGREE_DAY``) are evaluated against
        ``true`` only: ``Reference(DD)`` is unbiased against it, so this
        target would add nothing for them.
    """

    def errors(self):
        """
        Errors of the predicted energy against both targets.

        Returns
        -------
        polars.DataFrame
            Long format with ``target``, ``variable`` (``E_b``, ``E_h``,
            ``E_c``, ``E``), ``ypred``, ``yref`` and ``error = ypred - yref``.

        Raises
        ------
        ValueError
            If a dataset has no true energy.
        """
        index = list(cd.DATASET_KEYS)
        on = [*index, 'variable']

        ypred = (
            pl
            .scan_parquet(self.dirs.evaluate / '04.02.energy.pred.parquet')
            .unpivot(index=['optimizer', *index], value_name='ypred')
            .collect()
        )

        reference = (
            (ypred)
            .filter(pl.col('optimizer') == 'Reference')
            .drop('optimizer')
            .rename({'ypred': 'yref'})
        )
        by_reference = (
            ypred
            .filter(~pl.col('optimizer').is_in([*REFERENCES, *DEGREE_DAY]))
            .join(reference, on=on, how='left', validate='m:1')
            .filter(pl.col('ypred') != 0, pl.col('yref') != 0)
            .with_columns(pl.lit('reference').alias('target'))
        )

        ytrue = (
            pl
            .scan_parquet(self.dirs.evaluate / '04.02.energy.true.parquet')
            .unpivot(['E_b', 'E_h', 'E_c', 'E'], index=index, value_name='yref')
            .collect()
        )
        by_true = (
            (ypred)
            .join(ytrue, on=on, how='left', validate='m:1')
            .with_columns(pl.lit('true').alias('target'))
        )
        if (missing := by_true.filter(pl.col('yref').is_null())).height:
            raise ValueError(missing)

        return pl.concat([by_true, by_reference], how='diagonal').with_columns(
            (pl.col('ypred') - pl.col('yref')).alias('error')
        )

    def __call__(self):
        """
        Write the energy error statistics (``04.02.energy.stat.*``).

        CV(RMSE), NMBE and the confidence interval are normalized by the mean
        of the target.

        Returns
        -------
        polars.DataFrame
        """
        data = self.errors()

        index = [
            'target',
            'dataset.resolution',
            'dataset.beta',
            'optimizer',
            'variable',
        ]
        agg = (
            data
            .group_by(index)
            .agg(
                pl.len().alias('n'),
                pl.mean('yref').alias('yref.mean'),
                pl.col('error').pow(2).mean().sqrt().alias('rmse'),
                pl.mean('error').alias('mbe'),
            )
            .with_columns(
                (pl.col('rmse') / pl.col('yref.mean')).alias('cvrmse'),
                (pl.col('mbe') / pl.col('yref.mean')).alias('nmbe'),
            )
        )

        t = data.select(*index, 'error').group_by(index).map_groups(t_test)
        stats = (
            agg
            .join(t, on=index, validate='1:1')
            .with_columns(pl.col('ci.low', 'ci.high', 'ci.half') / pl.col('yref.mean'))
            .sort(index)
        )

        stats.write_parquet(self.dirs.evaluate / '04.03.energy.stat.parquet')
        stats.write_csv(self.dirs.evaluate / '04.03.energy.stat.csv')

        return stats


@app.command
@dc.dataclass
class Summary(evaluate.Command):
    """Summarise the change-point and energy errors into the paper table."""

    def stats(self):
        """
        RMSE and MBE of the change-point errors.

        Returns
        -------
        polars.DataFrame
        """
        return (
            self
            ._scan('error')
            .filter(
                ~pl.col('optimizer').is_in(REFERENCES),
                pl.col('variable').is_in(['t_h', 't_c']),
            )
            .group_by(['dataset.resolution', 'dataset.beta', 'optimizer', 'variable'])
            .agg(
                pl.col('error').pow(2).mean().sqrt().alias('rmse'),
                pl.mean('error').alias('mbe'),
            )
            .collect()
        )

    def summary(self, target: Target):
        """
        Join the change-point statistics, t-tests and energy statistics.

        Requires the outputs of ``ChangePointTTest`` and ``EnergyStat``.

        Parameters
        ----------
        target
            Target of the energy errors (see ``EnergyStat``).

        Returns
        -------
        polars.DataFrame
            One row per resolution, beta and optimizer evaluated against
            ``target``. With the ``true`` target, the reference models have
            energy statistics only.
        """
        index = ['dataset.resolution', 'dataset.beta', 'optimizer']
        index_var = [*index, 'variable']

        stats = self.stats()
        ttest = pl.read_parquet(self.dirs.evaluate / '04.01.CP.t-test.parquet')
        energy = (
            pl
            .read_parquet(self.dirs.evaluate / '04.03.energy.stat.parquet')
            .filter(pl.col('target') == target)
            .drop('target')
            .unpivot(
                ['cvrmse', 'nmbe', 'ci.low', 'ci.high', 'ci.half', 'p-value'],
                index=index_var,
                variable_name='stat',
            )
            .with_columns(pl.format('{}.{}', 'variable', 'stat').alias('variable'))
            .pivot('variable', index=index, values='value')
        )
        return (
            stats
            .join(energy, on=index, how='semi')  # optimizers evaluated on target
            .join(ttest, on=index_var, how='left', validate='1:1')
            .select(*index_var, pl.all().exclude(index_var))
            .unpivot(
                ['rmse', 'mbe', 'ci.low', 'ci.high', 'ci.half', 'p-value'],
                index=index_var,
                variable_name='stat',
            )
            .with_columns(pl.format('{}.{}', 'variable', 'stat').alias('on'))
            .pivot('on', index=index, values='value')
            .join(energy, on=index, how='full', coalesce=True, validate='1:1')
            .select(
                *index,
                't_h.rmse',
                't_h.mbe',
                *_ci_columns('t_h'),
                't_c.rmse',
                't_c.mbe',
                *_ci_columns('t_c'),
                'E_h.cvrmse',
                'E_h.nmbe',
                *_ci_columns('E_h'),
                'E_c.cvrmse',
                'E_c.nmbe',
                *_ci_columns('E_c'),
                'E_b.cvrmse',
                'E_b.nmbe',
                *_ci_columns('E_b'),
            )
            .sort(SORT_BY)
        )

    @staticmethod
    def table(data: pl.DataFrame):
        """
        Format the summary as a Typst table.

        Parameters
        ----------
        data
            Output of ``summary``.

        Returns
        -------
        pl.DataFrame
        """
        return data.select(
            'dataset.resolution',
            'dataset.beta',
            'optimizer',
            # CP
            pl.col('t_h.rmse').map_elements(_fmt3),
            pl.format(
                '{}+-{}',
                pl.col('t_h.mbe').map_elements(_fmt2),
                pl.col('t_h.ci.half').map_elements(_fmt2),
            ).alias('t_h.mbeci'),
            pl.col('t_c.rmse').map_elements(_fmt3),
            pl.format(
                '{}+-{}',
                pl.col('t_c.mbe').map_elements(_fmt2),
                pl.col('t_c.ci.half').map_elements(_fmt2),
            ).alias('t_c.mbeci'),
            # energy
            pl.col('E_h.cvrmse').mul(100).map_elements(_fmt2),
            pl.format(
                '{}+-{}',
                pl.col('E_h.nmbe').mul(100).map_elements(_fmt2),
                pl.col('E_h.ci.half').mul(100).map_elements(_fmt2),
            ).alias('E_h.mbeci'),
            pl.col('E_c.cvrmse').mul(100).map_elements(_fmt2),
            pl.format(
                '{}+-{}',
                pl.col('E_c.nmbe').mul(100).map_elements(_fmt2),
                pl.col('E_c.ci.half').mul(100).map_elements(_fmt2),
            ).alias('E_c.mbeci'),
        )

    def __call__(self):
        """
        Write the summary and the Typst table of each target.

        Outputs are ``04.04.CP.summary.<target>.*`` and
        ``04.05.CP.table.<target>.txt``.
        """
        output = self.dirs.evaluate
        for target in ('true', 'reference'):
            data = self.summary(target)
            data.write_parquet(output / f'04.04.CP.summary.{target}.parquet')
            data.write_csv(output / f'04.04.CP.summary.{target}.csv')

            table = self.table(data)
            table.write_csv(output / f'04.05.CP.table.{target}.csv')
            output.joinpath(f'04.05.CP.table.{target}.txt').write_text(
                evaluate.typst_table(table).replace('-0.00+-', '0.00+-')
            )


@app.default
def run(dirs: Dirs):
    """Run commands in order."""
    console = rich.get_console()

    for cls in (ChangePointTTest, PredictEnergy, TrueEnergy, EnergyStat, Summary):
        logger.info(cls.__name__)
        if (r := cls(dirs=dirs)()) is not None:
            console.print(r)


if __name__ == '__main__':
    app()
