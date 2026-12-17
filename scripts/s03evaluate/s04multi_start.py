"""Compare multi-start TRR with the least-squares benchmark by the number of starts."""

import dataclasses as dc
import functools
import itertools
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import polars as pl
import polars.selectors as cs
import rich
import structlog
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy import stats

from cpm import evaluate
from cpm.dirs import Dirs  # ruff: ignore[typing-only-first-party-import]
from cpm.evaluate import Color, app
from cpm.optimizer import REFERENCES, TRROptimizer

if TYPE_CHECKING:
    from matplotlib.axes import Axes

logger = structlog.stdlib.get_logger()


_CONDITION = ('dataset.resolution', 'dataset.beta')
_KEYS = (
    *_CONDITION,
    'dataset.station',
    'dataset.year',
    'dataset.repeat',
)
_EPSILON = 1e-8


@app.command
@dc.dataclass
class BenchmarkCheck(evaluate.Command):
    """
    Check whether any optimizer attains a lower SSE than the benchmark.

    A run *beats* the benchmark if its SSE is lower than the benchmark SSE of
    the same dataset by more than ``rtol`` (relative). Such a run shows that
    the benchmark missed the least-squares optimum, unless its change-points
    are closer than ``TRROptimizer.MIN_GAP``, the minimum gap of the benchmark
    (e.g. grid search, whose minimum gap is one grid step); these runs are
    counted separately (``beats.gap``).

    Parameters
    ----------
    rtol
        Relative SSE tolerance.
    """

    rtol: float = 1e-6

    BENCHMARK: ClassVar[str] = 'Benchmark'

    def __call__(self):
        """
        Write the counts and the largest improvements (``05.00.benchmark-check.csv``).

        Returns
        -------
        polars.DataFrame
            Per condition and optimizer: number of runs, number and share of
            runs beating the benchmark, number of those with a change-point
            gap below ``TRROptimizer.MIN_GAP`` (``beats.gap``), and the largest
            relative improvement.
        """
        models = (
            self
            ._scan('models')
            .filter(
                pl.col('converged'),
                # different model (degree days), so its SSE is not comparable
                ~pl.col('optimizer').is_in([*REFERENCES, 'Benchmark(DD)']),
            )
            .select(*_KEYS, 'optimizer', 'metric.sse', 't_h.pred', 't_c.pred')
            .collect()
        )
        bench = (
            (models)
            .filter(pl.col('optimizer') == self.BENCHMARK)
            .select(*_KEYS, pl.col('metric.sse').alias('bench.sse'))
        )
        rel = (pl.col('metric.sse') - pl.col('bench.sse')) / pl.col('bench.sse')
        beats = pl.col('rel') < -self.rtol
        narrow = (
            (pl.col('t_c.pred') - pl.col('t_h.pred'))  # fmt
            < (TRROptimizer.MIN_GAP - _EPSILON)
        )

        check = (
            models
            .filter(pl.col('optimizer') != self.BENCHMARK)
            .join(bench, on=_KEYS, how='inner', validate='m:1')
            .with_columns(rel.alias('rel'))
            .group_by(*_CONDITION, 'optimizer')
            .agg(
                pl.len().alias('n'),
                beats.sum().alias('beats'),
                beats.mean().alias('beats.share'),
                (beats & narrow).sum().alias('beats.gap'),
                pl.col('rel').min().alias('rel.min'),
                pl.col('rel').filter(narrow.not_()).min().alias('rel.min.gap_ok'),
            )
            .sort(*_CONDITION, 'optimizer', descending=[False, True, False])
        )
        check.write_csv(
            self.dirs.evaluate / '05.00.benchmark-check.csv', include_bom=True
        )

        return check


def _mean_ci(x: np.ndarray, confidence: float = 0.95):
    """
    Mean and t-based confidence interval of a sample, ignoring NaN.

    Parameters
    ----------
    x
        Sample.
    confidence
        Confidence level.

    Returns
    -------
    dict
        ``n``, ``mean``, ``ci.half`` and ``rmse``.
    """
    x = x[np.isfinite(x)]
    if (n := x.size) < 2:  # ruff: ignore[magic-value-comparison]
        return {'n': n, 'mean': np.nan, 'ci.half': np.nan, 'rmse': np.nan}

    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)

    return {
        'n': n,
        'mean': x.mean(),
        'ci.half': half,
        'rmse': np.sqrt(np.mean(x**2)),
    }


@app.command
@dc.dataclass
class MultiStartCurve(evaluate.Command):
    """
    Reconstruct multi-start TRR for every number of starts and compare it with the benchmark.

    The initial guesses of ``MultiStartTRROptimizer`` are drawn as one array,
    so the first ``k`` starts are the same for any number of starts
    ``K >= k``. The result for ``k`` starts is therefore reconstructed from
    the per-start solutions of the run with the most starts (``SOURCE``) as
    the solution with the smallest SSE among its first ``k`` starts.

    A reconstructed solution *reaches* the benchmark if its SSE exceeds the
    benchmark SSE by at most ``tol_sse`` (relative), and has the *same
    change-points* if both change-points are within ``tol_cp`` of the
    benchmark change-points. Reaching the benchmark SSE with different
    change-points indicates a flat valley of the SSE.

    Subclasses analyze other multi-start optimizers by overriding ``SOURCE``,
    ``CHECK``, ``LABEL`` and ``TAG``.

    Parameters
    ----------
    tol_sse
        Relative SSE tolerance for reaching the benchmark.
    tol_cp
        Change-point tolerance [°C] for the same solution as the benchmark.
    confidence
        Confidence level of the intervals.
    """  # ruff: ignore[line-too-long]

    tol_sse: float = 1e-6
    tol_cp: float = 0.01
    confidence: float = 0.95

    SOURCE: ClassVar[str] = 'TRR(MS)_100'
    """Optimizer name of the run with the most starts."""

    BENCHMARK: ClassVar[str] = 'Benchmark'

    LABEL: ClassVar[str] = 'TRR(MS)'
    """Optimizer name of the reconstructed rows in the summary."""

    TAG: ClassVar[str] = 'MS'
    """Tag of the output file names (``05.*.<TAG>.*``)."""

    CHECK: ClassVar[tuple[str, ...]] = (
        'TRR(MS)_010',
        'TRR(MS)_020',
        'TRR(MS)_050',
    )
    """Separately computed runs used to validate the reconstruction."""

    ROWS: ClassVar[tuple[str, ...]] = ('d', 'mo')
    """Resolutions, one per row of the figures."""

    COLUMNS: ClassVar[tuple[str, ...]] = ('50%', '10%')
    """Slope conditions, one per column of the figures."""

    @functools.cached_property
    def models(self):
        """Converged models of ``SOURCE``, ``BENCHMARK`` and ``CHECK``."""
        return (
            self
            ._scan('models')
            .filter(
                pl.col('converged'),
                pl.col('optimizer').is_in([self.SOURCE, self.BENCHMARK, *self.CHECK]),
            )
            .collect()
        )

    def _benchmark(self):
        """
        Benchmark SSE and change-points by dataset.

        Returns
        -------
        polars.DataFrame
            One row per dataset with ``bench.sse``, ``bench.t_h`` and
            ``bench.t_c``.

        Raises
        ------
        ValueError
            If a dataset has more than one benchmark result.
        """
        bench = (
            (self.models)
            .filter(pl.col('optimizer') == self.BENCHMARK)
            .select(
                *_KEYS,
                pl.col('metric.sse').alias('bench.sse'),
                pl.col('t_h.pred').alias('bench.t_h'),
                pl.col('t_c.pred').alias('bench.t_c'),
            )
        )
        if bench.select(_KEYS).is_duplicated().any():
            raise ValueError(bench.filter(bench.select(_KEYS).is_duplicated()))

        return bench

    def per_start(self):
        """
        Per-start solutions of ``SOURCE`` joined with the benchmark.

        Returns
        -------
        polars.DataFrame
            One row per dataset with ``t_h.true``, ``t_c.true``, the benchmark
            columns, and the per-start lists.
        """
        src = (
            (self.models)
            .filter(
                pl.col('optimizer') == self.SOURCE,
                pl.col('trr_ms.sse.per_start').is_not_null(),
            )
            .select(
                *_KEYS,
                't_h.true',
                't_c.true',
                'trr_ms.t_h.per_start',
                'trr_ms.t_c.per_start',
                'trr_ms.sse.per_start',
            )
        )
        return src.join(self._benchmark(), on=_KEYS, how='inner', validate='1:1')

    @staticmethod
    def _explode(data: pl.DataFrame):
        """
        Per-start solutions in long format.

        Parameters
        ----------
        data
            Output of ``per_start``.

        Returns
        -------
        polars.DataFrame
            One row per dataset and start ``k`` (1-based, in the order of the
            initial guesses) with ``start.sse``, ``start.t_h`` and
            ``start.t_c``. The SSE of a failed start is null. Sorted by dataset
            and ``k``.
        """
        columns = {
            'trr_ms.sse.per_start': 'start.sse',
            'trr_ms.t_h.per_start': 'start.t_h',
            'trr_ms.t_c.per_start': 'start.t_c',
        }
        n_starts = pl.col('trr_ms.sse.per_start').list.len()

        return (
            data
            .select(*_KEYS, *columns)
            .with_columns(pl.int_ranges(1, n_starts + 1).alias('k'))
            .explode('k', *columns, empty_as_null=False)
            .rename(columns)
            # NaN compares as larger than any value in polars; null is skipped
            .with_columns(pl.col('start.sse').fill_nan(None))
            .sort(*_KEYS, 'k')
        )

    def reconstruct(self, data: pl.DataFrame):
        """
        Solution with the smallest SSE among the first ``k`` starts, for every ``k``.

        Within each dataset, the starts are visited in order:

        1. ``sse``: running minimum of the start SSE over starts ``1..k``.
           Failed starts (null) are skipped.
        2. ``improved``: start ``k`` lowered the running minimum. A start with
           the same SSE as the current minimum does not, so ties keep the
           earliest start, as ``numpy.nanargmin``.
        3. ``t_h.pred``, ``t_c.pred``: change-points of the last start that
           lowered the minimum, i.e. of the selected start.

        ``valid`` is false while all starts so far have failed.

        Parameters
        ----------
        data
            Output of ``per_start``.

        Returns
        -------
        polars.DataFrame
            One row per dataset and ``k`` with the selected change-points,
            SSE, errors and the comparison with the benchmark.
        """
        sse = pl.col('sse')
        curve = (
            self
            ._explode(data)
            .with_columns(
                pl.col('start.sse').cum_min().forward_fill().over(_KEYS).alias('sse')
            )
            .with_columns(
                (
                    pl.col('start.sse').is_not_null()
                    # first non-null start: the previous running minimum is null
                    & (sse != sse.shift(1).over(_KEYS)).fill_null(value=True)
                ).alias('improved')
            )
            .with_columns(
                pl
                .when('improved')
                .then(pl.col(f'start.{cp}'))
                .forward_fill()
                .over(_KEYS)
                .alias(f'{cp}.pred')
                for cp in ('t_h', 't_c')
            )
            .with_columns(sse.is_not_null().alias('valid'))
            .select(*_KEYS, 'k', 'valid', 'sse', 't_h.pred', 't_c.pred')
        )
        bench = data.select(*_KEYS, 't_h.true', 't_c.true', cs.starts_with('bench.'))

        return (
            curve
            .join(bench, on=_KEYS, how='left', validate='m:1')
            .with_columns(
                (pl.col('t_h.pred') - pl.col('t_h.true')).alias('t_h.error'),
                (pl.col('t_c.pred') - pl.col('t_c.true')).alias('t_c.error'),
                (pl.col('bench.t_h') - pl.col('t_h.true')).alias('bench.t_h.error'),
                (pl.col('bench.t_c') - pl.col('t_c.true')).alias('bench.t_c.error'),
                (
                    ((pl.col('t_h.pred') - pl.col('bench.t_h')).abs() <= self.tol_cp)
                    & ((pl.col('t_c.pred') - pl.col('bench.t_c')).abs() <= self.tol_cp)
                ).alias('same_cp'),
                (sse / pl.col('bench.sse') - 1).alias('sse.rel_to_bench'),
            )
            .with_columns(
                (pl.col('sse.rel_to_bench') <= self.tol_sse).alias('reached'),
                (pl.col('sse.rel_to_bench') < -self.tol_sse).alias('beats_bench'),
            )
        )

    def validate(self, curve: pl.DataFrame):
        """
        Compare the reconstruction with the separately computed runs.

        Two starts can converge to the same optimum with SSE values that differ
        only by rounding; the reconstruction and a separate run may then select
        different starts with practically the same change-points. Agreement is
        therefore reported both for the change-points and for the SSE.

        Parameters
        ----------
        curve
            Output of ``reconstruct``.

        Returns
        -------
        polars.DataFrame or None
            Per run in ``CHECK``: number of matched datasets, the share whose
            change-points agree within ``_EPSILON`` °C (``agree.cp``), the share
            whose SSE agrees within a relative ``1e-10`` (``agree.sse``), and
            the largest change-point difference among the datasets whose SSE
            agrees (``dcp.max.same_sse``) and overall (``dcp.max``).
            None if no run in ``CHECK`` was found.
        """
        dcp = pl.max_horizontal(
            (pl.col('t_h.pred') - pl.col('run.t_h')).abs(),
            (pl.col('t_c.pred') - pl.col('run.t_c')).abs(),
        )
        equal_sse = (pl.col('sse') / pl.col('run.sse') - 1).abs() <= _EPSILON * 1e-2

        frames: list[pl.DataFrame] = []
        for name in self.CHECK:
            filtered = self.models.filter(pl.col('optimizer') == name)
            if filtered.is_empty():
                continue

            k = int(filtered['params.multi_start'].unique().item())
            run = filtered.select(
                *_KEYS,
                pl.col('metric.sse').alias('run.sse'),
                pl.col('t_h.pred').alias('run.t_h'),
                pl.col('t_c.pred').alias('run.t_c'),
            )
            frames.append(
                curve
                .filter(pl.col('k') == k, pl.col('valid'))
                .join(run, on=_KEYS, how='inner', validate='1:1')
                .select(
                    pl.lit(name).alias('optimizer'),
                    pl.len().alias('n'),
                    (dcp < _EPSILON).mean().alias('agree.cp'),
                    equal_sse.mean().alias('agree.sse'),
                    dcp.filter(equal_sse).max().alias('dcp.max.same_sse'),
                    dcp.max().alias('dcp.max'),
                )
            )

        return pl.concat(frames) if frames else None

    def _summarize(self, curve: pl.DataFrame):
        """Yield the rows of ``summarize``: multi-start rows, then benchmark rows."""
        for (resolution, beta, k), df in (
            (curve)
            .filter(pl.col('valid'))
            .group_by(*_CONDITION, 'k', maintain_order=True)
        ):
            row = {
                'dataset.resolution': resolution,
                'dataset.beta': beta,
                'optimizer': self.LABEL,
                'k': k,
                'valid': df.height,
                'reached': df['reached'].mean(),
                'same_cp': df['same_cp'].mean(),
                'beats_bench': df['beats_bench'].mean(),
                'sse.rel_to_bench.median': df['sse.rel_to_bench'].median(),
            }
            for cp in ('t_h', 't_c'):
                s = _mean_ci(df[f'{cp}.error'].to_numpy(), self.confidence)
                row |= {
                    f'{cp}.mbe': s['mean'],
                    f'{cp}.ci.half': s['ci.half'],
                    f'{cp}.rmse': s['rmse'],
                }

            yield row

        first = curve.filter(pl.col('k') == 1)
        for (resolution, beta), df in first.group_by(*_CONDITION, maintain_order=True):
            row = {
                'dataset.resolution': resolution,
                'dataset.beta': beta,
                'optimizer': self.BENCHMARK,
                'k': None,
                'valid': df.height,
            }
            for cp in ('t_h', 't_c'):
                s = _mean_ci(df[f'bench.{cp}.error'].to_numpy(), self.confidence)
                row |= {
                    f'{cp}.mbe': s['mean'],
                    f'{cp}.ci.half': s['ci.half'],
                    f'{cp}.rmse': s['rmse'],
                }

            yield row

    def summarize(self, curve: pl.DataFrame):
        """
        Bias, RMSE and benchmark attainment by condition and ``k``.

        Rows of multi-start TRR have ``optimizer = LABEL`` and the number of
        starts ``k``. The benchmark on the same datasets is appended per
        condition with ``optimizer = BENCHMARK`` and ``k = null``.

        Parameters
        ----------
        curve
            Output of ``reconstruct``.

        Returns
        -------
        polars.DataFrame
        """
        return (
            (pl)
            .from_dicts(self._summarize(curve), infer_schema_length=None)
            .sort(*_CONDITION, 'k', descending=[False, True, False], nulls_last=True)
        )

    def _conditional(self, curve: pl.DataFrame):
        """Yield the rows of ``conditional``."""
        for (resolution, beta, k, reached), df in (
            (curve)
            .filter(pl.col('valid'))
            .group_by(*_CONDITION, 'k', 'reached', maintain_order=True)
        ):
            row = {
                'dataset.resolution': resolution,
                'dataset.beta': beta,
                'k': k,
                'reached': reached,
                'n': df.height,
                'same_cp': df['same_cp'].mean(),
            }
            for cp in ('t_h', 't_c'):
                s = _mean_ci(df[f'{cp}.error'].to_numpy(), self.confidence)
                b = _mean_ci(df[f'bench.{cp}.error'].to_numpy(), self.confidence)
                row |= {
                    f'{cp}.mbe': s['mean'],
                    f'{cp}.ci.half': s['ci.half'],
                    f'bench.{cp}.mbe': b['mean'],  # benchmark on the same datasets
                }

            yield row

    def conditional(self, curve: pl.DataFrame):
        """
        Bias by whether the benchmark SSE was reached, by condition and ``k``.

        Parameters
        ----------
        curve
            Output of ``reconstruct``.

        Returns
        -------
        polars.DataFrame
            One row per condition, ``k`` and group (``reached`` true/false).
        """
        return (
            (pl)
            .from_dicts(self._conditional(curve), infer_schema_length=None)
            .sort(*_CONDITION, 'k', 'reached', descending=[False, True, False, False])
        )

    def _figure(self, ylabel: str):
        """
        Figure with one axes per resolution (rows) and slope condition (columns).

        Parameters
        ----------
        ylabel
            Label of the y axes.

        Returns
        -------
        matplotlib.figure.Figure
        numpy.ndarray
            Axes of shape (rows, columns).
        """
        fig = Figure(figsize=(18, 10, 'cm'))
        axes = fig.subplots(
            len(self.ROWS), len(self.COLUMNS), sharex=True, sharey='row', squeeze=False
        )
        ax: Axes

        for (row, resolution), (col, beta) in itertools.product(
            enumerate(self.ROWS), enumerate(self.COLUMNS)
        ):
            ax = axes[row, col]
            ax.set_xscale('log')

            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel('Number of starts $K$', labelpad=-1)

            b = r'$\beta_{0.5}$' if beta == '50%' else r'$\beta_{0.1}$'
            r = 'Daily' if resolution == 'd' else 'Monthly'
            ax.set_title(f'{r} datasets on {b} condition')

            ax.grid(visible=False)

        return fig, axes

    @staticmethod
    def _legend(ax: Axes, **kwargs):
        """Legend of the change-points plus the line styles of TRR and the benchmark."""
        lines = [
            Line2D([0], [0], color='0.6', linestyle='-', label='TRR'),
            Line2D([0], [0], color='0.6', linestyle='--', label='Benchmark'),
        ]

        handles, labels = ax.get_legend_handles_labels()
        handles.extend(lines)
        labels.extend([line.get_label() for line in lines])

        ax.legend(
            handles=handles,
            labels=labels,
            ncols=2,
            handlelength=1.5,
            fontsize='small',
            **kwargs,
        )

    def _split(self, summary: pl.DataFrame, resolution: str, beta: str):
        """Multi-start rows (sorted by ``k``) and the benchmark row of a condition."""
        d = summary.filter(
            pl.col('dataset.resolution') == resolution,
            pl.col('dataset.beta') == beta,
        )
        curve = d.filter(pl.col('optimizer') == self.LABEL).sort('k')
        bench = d.filter(pl.col('optimizer') == self.BENCHMARK)
        return curve, (bench.row(0, named=True) if bench.height else None)

    def plot_bias(self, summary: pl.DataFrame):
        """
        Plot the change-point bias against the number of starts.

        Rows: resolutions; columns: slope conditions. Lines and bands are the
        MBE of multi-start TRR and its confidence interval; the benchmark is
        drawn as a dashed line with its confidence band.

        Parameters
        ----------
        summary
            Output of ``summarize``.

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig, axes = self._figure('Change-point bias [°C]')
        ax: Axes

        for (r, resolution), (c, beta) in itertools.product(
            enumerate(self.ROWS), enumerate(self.COLUMNS)
        ):
            ax = axes[r, c]
            curve, bench = self._split(summary, resolution, beta)
            k = curve['k'].to_numpy()

            for cp, color, label in (
                ('t_h', Color.H, '$T_h$'),
                ('t_c', Color.C, '$T_c$'),
            ):
                mbe = curve[f'{cp}.mbe'].to_numpy()
                half = curve[f'{cp}.ci.half'].to_numpy()
                ax.plot(k, mbe, label=label, color=color, lw=1.2, alpha=0.8)
                ax.fill_between(k, mbe - half, mbe + half, color=color, alpha=0.2, lw=0)

                if bench is not None:
                    ax.axhline(bench[f'{cp}.mbe'], color=color, lw=0.8, ls='--')
                    ax.axhspan(
                        bench[f'{cp}.mbe'] - bench[f'{cp}.ci.half'],
                        bench[f'{cp}.mbe'] + bench[f'{cp}.ci.half'],
                        color=color,
                        alpha=0.08,
                        lw=0,
                    )

            ax.axhline(0, color='0.6', lw=0.8, zorder=0)

        self._legend(axes[0, 0], loc='lower right' if self.TAG == 'MS' else 'best')

        return fig

    def plot_rmse(self, summary: pl.DataFrame):
        """
        Plot the change-point RMSE against the number of starts.

        Rows: resolutions; columns: slope conditions. The benchmark is drawn as
        a dashed line.

        Parameters
        ----------
        summary
            Output of ``summarize``.

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig, axes = self._figure('Change-point RMSE [°C]')
        ax: Axes

        for (r, resolution), (c, beta) in itertools.product(
            enumerate(self.ROWS), enumerate(self.COLUMNS)
        ):
            ax = axes[r, c]
            curve, bench = self._split(summary, resolution, beta)
            k = curve['k'].to_numpy()

            for cp, color, label in (
                ('t_h', Color.H, '$T_h$'),
                ('t_c', Color.C, '$T_c$'),
            ):
                ax.plot(
                    k,
                    curve[f'{cp}.rmse'].to_numpy(),
                    label=label,
                    color=color,
                    lw=1.2,
                    alpha=0.8,
                )

                if bench is not None:
                    ax.axhline(bench[f'{cp}.rmse'], color=color, lw=0.8, ls='--')

        self._legend(axes[0, 0])

        for ax in axes[:, 0]:
            ax.set_ylim(0)

        return fig

    def __call__(self):
        """
        Write the curve, validation, summary, conditional bias and figures.

        Files are named ``05.<nn>.<TAG>.*``; the validation table is written
        only if ``validate`` returns a table.

        Returns
        -------
        dict or None
            ``validate``, ``summary`` and ``conditional`` tables; None if
            ``SOURCE`` has no per-start results.
        """
        output = self.dirs.evaluate
        tag = self.TAG

        if (data := self.per_start()).is_empty():
            logger.warning('No per-start results', source=self.SOURCE)
            return None

        curve = self.reconstruct(data)
        curve.write_parquet(output / f'05.01.{tag}.curve.parquet')

        validate = self.validate(curve)
        summary = self.summarize(curve)
        conditional = self.conditional(curve)

        if validate is not None:
            validate.write_csv(output / f'05.02.{tag}.validate.csv')

        summary.write_csv(output / f'05.03.{tag}.summary.csv', include_bom=True)
        conditional.write_csv(output / f'05.04.{tag}.conditional.csv', include_bom=True)

        for name, fig in (
            (f'05.05.{tag}.bias', self.plot_bias(summary)),
            (f'05.06.{tag}.rmse', self.plot_rmse(summary)),
        ):
            fig.savefig(output / f'{name}.svg')
            fig.savefig(output / f'{name}.pdf')

        return {'validate': validate, 'summary': summary, 'conditional': conditional}


@app.command
@dc.dataclass
class UniformMultiStartCurve(MultiStartCurve):
    """
    ``MultiStartCurve`` for multi-start TRR with uniform initial guesses.

    The initial guesses of ``UniformStartTRROptimizer`` are uniform over the
    feasible region of the change-points instead of the fixed ranges of
    ``MultiStartTRROptimizer``; the reconstruction is the same. No separate
    runs are available for validation, so ``CHECK`` is empty. Outputs are
    tagged ``US``.
    """

    SOURCE: ClassVar[str] = 'UniformStartTRR(Linear)_100'
    CHECK: ClassVar[tuple[str, ...]] = ()
    LABEL: ClassVar[str] = 'TRR(US)'
    TAG: ClassVar[str] = 'US'


@app.default
def run(dirs: Dirs):
    """Run commands in order."""
    console = rich.get_console()

    for cls in (BenchmarkCheck, MultiStartCurve, UniformMultiStartCurve):
        logger.info(cls.__name__)
        if (r := cls(dirs=dirs)()) is not None:
            console.print(r)


if __name__ == '__main__':
    app()
