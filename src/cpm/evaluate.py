"""Common components of the evaluation scripts (``scripts/s03evaluate``)."""

import dataclasses as dc
import enum
from typing import Literal

import polars as pl
import polars.selectors as cs
from cyclopts.config import Toml

from cpm.dirs import Dirs  # ruff: ignore[typing-only-first-party-import]
from cpm.optimizer import OPTIMIZERS
from cpm.utils import App


class Color(enum.StrEnum):
    """Colours of the heating (``H``) and cooling (``C``) change-points."""

    # Medium contrast color scheme by Paul Tol
    # https://sronpersonalpages.nl/~pault/
    H = '#994455'
    C = '#6699CC'


@dc.dataclass
class Command:
    """
    Base class of the evaluation commands.

    Parameters
    ----------
    dirs
        Directory layout of the analysis.
    """

    _: dc.KW_ONLY
    dirs: Dirs

    def _scan(self, name: Literal['models', 'error']):
        """
        Scan an aggregated result table.

        Parameters
        ----------
        name
            ``'models'`` for the per-case optimization results
            (``01.models.parquet``) or ``'error'`` for the long-format
            parameter errors (``02.error.parquet``), both written by
            ``s01aggregate``.

        Returns
        -------
        polars.LazyFrame
        """
        n = {'models': '01.models', 'error': '02.error'}[name]
        return pl.scan_parquet(self.dirs.evaluate / f'{n}.parquet')


OPTIMIZERS_ORDER = {x: i for i, x in enumerate(OPTIMIZERS)}
SORT_BY = (
    cs.by_name('dataset.resolution', require_all=False),
    cs.by_name('dataset.beta', require_all=False).replace_strict({'50%': 0, '10%': 1}),
    pl.col('optimizer').replace_strict(OPTIMIZERS_ORDER, default=float('inf')),
    'optimizer',
)


def typst_table(table: pl.DataFrame):
    """
    Format a summary table as CSV for a Typst table.

    Rows are sorted by resolution, beta (descending) and optimizer order;
    every cell is wrapped as Typst content (``[...]``), missing values are
    shown as ``--``, and an empty ``none`` column is appended.

    Parameters
    ----------
    table
        Summary table with ``dataset.resolution``, ``dataset.beta`` and
        ``optimizer`` columns.

    Returns
    -------
    str
        CSV text.
    """
    return (
        table
        .sort(SORT_BY)
        .with_columns(
            cs.by_name('dataset.beta').replace_strict({
                '10%': '$beta_0.1$',
                '50%': '$beta_0.5$',
            }),
        )
        .with_columns(pl.format('[{}]', pl.all().fill_null('--')))
        .with_columns(pl.lit(None).alias('none'))
        .write_csv()
    )


app = App(
    config=[
        Toml('env.toml', use_commands_as_keys=False),
        Toml('conf.toml', root_keys='evaluate'),
    ],
    result_action=['call_if_callable', 'print_non_int_sys_exit'],
)
