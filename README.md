# Fracture Design Optimizer

This workflow helps to choose a hydraulic fracture design for a shale gas well that produces much gas and little water. It ports the [FracDesignMOO](https://github.com/adamzainuri01/FracDesignMOO) notebook by Adam Zainuri to PERD, under the MIT licence of the original.

## Method

A table of reservoir simulation runs from tNavigator gives the cumulative water production in STB and the cumulative gas production in MSCF of 385 fracture designs. A design has three parameters, namely the rotation angle of the fracture path, the fracture type (TYPE 1 to TYPE 5) and the number of fracture stages. The bundled table covers all combinations of 7 angles (30, 45, 90, 105, 120, 135 and 150 degrees), 5 types and 11 stage counts (10 to 20).

1. A one-hot encoding turns a design into a vector of 205 zeros and ones, as in the original.
2. Two CatBoost regressors learn the water total and the gas total from this vector.
3. The genetic algorithm NSGA-II with mixed variables searches the designs that minimize the predicted water and maximize the predicted gas. The result is a Pareto front, a set of designs where more gas always costs more water.
4. The augmented achievement scalarization function (AASF) picks one compromise design from the front.

The AASF of a design with normalized objectives $f_1$ (water) and $f_2$ (negative gas) is

$$s = \max_i w_i f_i + \rho \sum_i w_i f_i, \qquad \rho = \frac{1}{1 - \tan \beta} - 1$$

where:

- $f_i$ is objective $i$, scaled between its best (0) and worst (1) value on the front
- $w_i$ is the weight of objective $i$, 0.2 for water and 0.8 for gas by default
- $\rho$ is the augmentation factor, about 0.096
- $\beta$ is the augmentation angle, 5 degrees as in the original

The design with the smallest $s$ is the compromise.

## Operations

- `optimize` fits the surrogates on the table and runs the search. It streams the progress of the generations, the surrogate front, the front of the simulated runs and the compromise designs of both fronts.
- `evaluate` cross-validates the surrogates against a linear model and the mean, by random 5-fold splits over three seeds, by leaving out one rotation angle at a time and by the 80 to 20 split of the original.
- `predict` estimates the water and gas totals of one design and flags an extrapolation.

All three accept a table with the columns `rotation_deg`, `frac_type`, `stages`, `water_stb` and `gas_mscf`, or the column names of the original spreadsheet. An empty table stands for the bundled runs, so a first run needs no file.

## A file of your own

On the page, choose **My file** and press **Simulation table**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"rotation_deg": 30, "frac_type": "...", "stages": 5, "water_stb": 21000, "gas_mscf": 480000}, ...]`. `python tools/to_json.py table.csv` turns a CSV file into one. In a call from Python, pass a connected file as `data`, or CSV text as `table`.

## Results

**Reproduction.** On the original 80 to 20 split with seed 42, the rework reproduces the published test errors of the tuned CatBoost models to all printed digits, an RMSE of 3,023.5 STB and an MAE of 2,025.5 STB for water, and an RMSE of 6,441,735 MSCF and an MAE of 4,635,520 MSCF for gas. The grid search of the original chooses the same hyperparameters. NSGA-II with the original settings returns the published compromise design, 105 degrees, TYPE 4 and 19 stages, with a predicted water total of 1,180,387 STB and a predicted gas total of 272,264,738 MSCF. The simulator gave 1,180,780 STB and 272,483,306 MSCF for this design.

**Cross-validation.** The table is small, so the rework scores the surrogates by 5-fold cross-validation over the seeds 0, 1 and 2, with fixed hyperparameters (depth 6, 1,000 iterations, learning rate 0.1).

| Target | CatBoost RMSE | Linear RMSE | Mean RMSE | CatBoost $R^2$ |
| --- | --- | --- | --- | --- |
| Water (STB) | 4,067 to 6,874 | 11,760 to 12,040 | 51,980 to 52,010 | 0.982 to 0.994 |
| Gas (MSCF) | 6.96 to 8.98 million | 20.7 to 20.9 million | 59.7 to 59.8 million | 0.977 to 0.986 |

CatBoost beats both benchmarks clearly when the test designs lie between simulated ones.

**Extrapolation.** With one rotation angle left out at a time, the errors grow about tenfold. CatBoost reaches an RMSE of 39,520 STB for water ($R^2$ 0.42) and 50.7 million MSCF for gas ($R^2$ 0.27), and the linear model does slightly better for gas (48.9 million MSCF). The one-hot encoding carries no notion of the distance between angles or stage counts, so the surrogates cannot predict a design outside the simulated levels. The original search space of 0 to 179 degrees and 1 to 20 stages is therefore mostly extrapolation. With it, 48 of the 100 designs on the surrogate front lie outside the table. The rework searches only the simulated levels by default and keeps the original space as an option.

**Benchmark of the search.** The bundled table holds all combinations of the simulated levels, so the AASF choice can be made directly on the simulated runs. This choice is the same design, 105 degrees, TYPE 4 and 19 stages. The surrogate front matches 52 of the 53 designs on the front of the simulated runs. On this table the surrogates and the search add no information beyond the simulations themselves. They become useful for a table that samples the design space more sparsely.

## Data

The bundled file `data/ahm_results.csv` is a copy of the sheet `AHMResult` of `AHMVAR.xlsx` from the original repository, with the angle written as a number of degrees. The table holds tNavigator simulation results by the author of the original, published in the repository. No separate terms are stated for the data. The model of the reservoir behind the runs is not published.

## Run time

The default optimization takes about 5 seconds and the model check about 6 seconds on two cores. The workflow runs on the `small` compute class.

## Credits

Method, notebook and data by Adam Zainuri, [adamzainuri01/FracDesignMOO](https://github.com/adamzainuri01/FracDesignMOO), MIT licence, copyright 2025 Adam Zainuri. The original README is kept in `docs/UPSTREAM_README.md`. The search uses [pymoo](https://pymoo.org) and the surrogates use [CatBoost](https://catboost.ai).
