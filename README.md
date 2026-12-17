# Change-Point Optimization for Building Energy Models

Code for the paper "Quantifying Change-Point Estimation Bias in Building Energy Models:
A Monte Carlo Comparison of Optimization Methods".

The five-parameter change-point model (CPM) relates daily or monthly energy use to
outdoor temperature through a heating change-point ($T_h$) and a cooling change-point ($T_c$).
This repository compares methods for estimating the change-points by Monte Carlo simulation.
Synthetic datasets with known reference parameters are generated from measured weather data and
from CPM parameter distributions derived from 441 office buildings.
Each optimization method is evaluated by its change-point error, energy fit and computational cost,
and its heating energy error is decomposed into slope estimation error, statistical bias of the least-squares estimator
and numerical optimization error using the reference model and a best-known least-squares benchmark.

## Optimization methods

Implemented in [`src/cpm/optimizer/`](src/cpm/optimizer/).

| Name in code           | Name in the paper            | Method                                                                     |
| ---------------------- | ---------------------------- | -------------------------------------------------------------------------- |
| `Reference`            | Reference                    | Reference model fitted at the reference change-points                      |
| `DegreeDayReference`   | Reference(DD)                | `Reference` with degree-day predictors (monthly datasets)                  |
| `GridRefine`           | Benchmark                    | Grid search refined by bounded local optimization (best-known least squares) |
| `DegreeDayGridRefine`  | Benchmark(DD)                | `GridRefine` with degree-day predictors (monthly datasets)                 |
| `IMT`                  | IMT, IMT(Huber)              | Two-stage grid search of the ASHRAE Inverse Modeling Toolkit               |
| `GridSearch`           | GS                           | Single-stage grid search                                                   |
| `TRR`                  | TRR(Linear), TRR(SoftL1)     | Trust-Region Reflective least squares from a random start                  |
| `MultiStartTRR`        | TRR(MS)                      | TRR from multiple random starts                                            |
| `UniformStartTRR`      | TRR(US) (response to review) | `MultiStartTRR` with starts uniform over the feasible region               |
| `InformedStartTRR`     | TRR(IS)                      | TRR started near the mean of the reference change-point distribution       |
| `Muggeo`               | Muggeo                       | Muggeo's method (`piecewise-regression`)                                   |
| `SegmentedRegression`  | SR                           | Exhaustive search over splits of the temperature-sorted data               |

The settings of each run (grid steps, loss functions, number of starts) are listed in `conf.toml`.

## Repository structure

```text
src/cpm/              Library: synthetic datasets, optimizers, shared utilities
data/                 Inputs for generating the Monte Carlo simulation datasets
scripts/
  s01distribution.py  Parameter distributions of the measured CPMs
  s02optimize.py      Monte Carlo simulation
  s03evaluate/        Aggregation, statistics, tables and figures
conf.toml             Experiment settings (optimizers, repetitions, conditions)
env.example.toml      Template for env.toml (workspace location)
matplotlibrc          Figure style
```

## Configuration

Copy `env.example.toml` to `env.toml` and set `dirs.root` to a workspace directory where outputs are stored.
The directory layout under the workspace is defined in [`src/cpm/dirs.py`](src/cpm/dirs.py).
All scripts read `env.toml`, `conf.toml`, `matplotlibrc` and the files in `data/` from the current directory,
so run them from the repository root.

This project uses [uv](https://docs.astral.sh/uv/); run `uv sync` once before running any script.

Each script is a command-line application.
Use `--help` to list its commands and options, e.g. `uv run scripts/s02optimize.py --help`.

## Input data

The measured electricity use data contain sensitive building-level information and are not included.
The simulation does not use them directly.
It requires only the following inputs.

- Daily outdoor temperature
  - `data/daily-outdoor-temperature.parquet` with columns `station`, `year`, `date` and `temperature` [°C].
  - Obtained from the daily mean air temperature of the
    [Korea Meteorological Administration ASOS stations (2022–2025)](https://data.kma.go.kr/cmmn/main.do).
  - Station-years with fewer than 365 daily observations are excluded,
    leaving 299 station-years (weather datasets) from 96 stations.
- CPM parameter distributions
  - Derived from the measured buildings (see the paper) and provided in the `data/` directory.
  - Change-point distribution: `data/change-points-distribution.json`.
    Mean (`mean`), covariance (`cov`), standard deviation (`std`) and correlation matrix (`r`)
    of ($T_h$, $T_c$) [°C].
  - Baseline energy use distribution: `data/baseline-distribution.json`.
    Parameters of $\log(E_b) \sim (1-\epsilon) N(\mu, \sigma^2) + \epsilon N(\mu, \lambda \sigma^2)$,
    where $E_b$ is the daily baseline energy use [kWh/m²].
  - Statistics of the measured CPMs: `data/measured-cpm-statistics.csv`.
    Count, mean, standard deviation and percentiles of the baseline energy use [kWh/m²],
    slopes [kWh/m²K] and change-points [°C] of the 441 measured buildings.
    The 10% and 50% percentiles of the slopes are used as the reference slopes.

## Workflow

### 1. Parameter distributions (requires the measured data)

`scripts/s00preprocess.py` selects the target buildings and preprocesses the measured data and the temperature data,
and `scripts/s01distribution.py` derives the parameter files above from the measured CPMs.
They are included for transparency but cannot be run without the non-public data.

| Command                                      | Output                                                           |
| -------------------------------------------- | ---------------------------------------------------------------- |
| `raw-dist`                                   | `measured-cpm-statistics.csv`, `change-points-distribution.json` |
| `fit-baseline-distribution`, `baseline-dist` | Candidate mixture distributions of daily baseline energy use     |
| `baseline-params`                            | `baseline-distribution.json`                                     |
| `power-analysis`                             | Analytic power of the slope t-tests (not used in the paper)      |

### 2. Monte Carlo simulation

```sh
uv run scripts/s02optimize.py optimize
```

Runs every optimizer in `conf.toml` on all synthetic datasets
(daily and monthly resolution × two slope conditions × 20 repetitions per weather dataset)
and writes one result file per case to `<workspace>/03.optimize`.
Existing result files are skipped, so an interrupted run can be resumed.
Random seeds are fixed by weather dataset and repetition, so all methods are evaluated on identical datasets.
`s02optimize.py example` plots CPMs fitted to measured data (requires the non-public data).

### 3. Evaluation

```sh
uv run scripts/s03evaluate/s01aggregate.py preprocess
uv run scripts/s03evaluate/s02energy.py
uv run scripts/s03evaluate/s03change_point.py
uv run scripts/s03evaluate/s04multi_start.py
uv run scripts/s03evaluate/s05misc.py
```

`s01aggregate.py preprocess` must run first.
`s03change_point.py`, `s04multi_start.py` and `s05misc.py` without a command run their subcommands in order.
Outputs are written to `<workspace>/04.evaluate` (`s05misc.py`: `<workspace>/04.evaluate/misc`).

| Script / command                                                                | Result in the paper                                                       |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `s02energy.py`                                                                  | Objective minimization and computational cost tables                      |
| `s03change_point.py`                                                            | Change-point and heating/cooling energy use error tables                  |
| `s04multi_start.py benchmark-check`                                             | Solutions with a lower SSE than the benchmark                             |
| `s04multi_start.py multi-start-curve`                                           | Change-point bias and RMSE against the number of starts                  |
| `s04multi_start.py uniform-multi-start-curve`                                   | Same for uniform initial guesses (response to review)                    |
| `s05misc.py empirical-power`                                                    | Empirical statistical power of the heating slope                          |
| `s05misc.py jensen`, `monthly-params`                                           | Effect of monthly averaging and parameters of the monthly reference models |
| `s05misc.py error-decomposition`                                                | Decomposition of heating energy errors                                    |
| `s05misc.py critical-number`                                                    | Portfolio size at which the bias exceeds the random error                 |
| `s05misc.py sr-bracket`, `muggeo-failure`, `muggeo-base-slope`, `invalid-beta` | Diagnostics of SR, Muggeo and the slope signs                             |

## License

- Code and `data/` files other than the temperature data: MIT (see [`LICENSE`](LICENSE))
- `data/daily-outdoor-temperature.parquet`: Korea Meteorological Administration data,
  Korea Open Government License (KOGL) Type 1.
