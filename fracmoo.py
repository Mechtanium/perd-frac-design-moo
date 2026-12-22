"""Surrogate models and multi-objective optimization of hydraulic fracture designs.

This module ports the method of Adam Zainuri's FracDesignMOO notebook
(https://github.com/adamzainuri01/FracDesignMOO, MIT licence). A table of
reservoir simulation runs gives the cumulative water and gas production of
fracture designs, described by the fracture rotation angle, the fracture type
and the number of fracture stages. Two CatBoost regressors learn the water and
the gas totals from a one-hot encoding of the design. The genetic algorithm
NSGA-II then searches for designs with little water and much gas, and the
augmented achievement scalarization function (AASF) picks one compromise
design from the Pareto front.

The module imports without PERD. Heavy packages load inside the functions.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "ahm_results.csv"
COLUMNS = ("rotation_deg", "frac_type", "stages", "water_stb", "gas_mscf")
ORIGINAL_COLUMNS = ("FracRotation", "FracType", "FracStages", "WaterTotal (STB)", "GasTotal (MSCF)")
WATER, GAS = "water", "gas"
TARGETS = (WATER, GAS)

# The original notebook encodes the rotation angles 0 to 179 degrees and the
# stage counts 1 to 20, although the table holds only a few of them.
UPSTREAM_ROTATIONS = tuple(range(180))
UPSTREAM_STAGES = tuple(range(1, 21))

# The hyperparameters that the grid search of the original notebook chose on
# its training split, for the water and the gas model.
UPSTREAM_SETTINGS = {
    WATER: {"depth": 4, "iterations": 1000, "learning_rate": 0.1},
    GAS: {"depth": 6, "iterations": 1000, "learning_rate": 0.1},
}
UPSTREAM_GRID = {"iterations": [100, 500, 1000], "learning_rate": [0.01, 0.1, 1], "depth": [4, 6, 8]}
UPSTREAM_FOLDS = {WATER: 20, GAS: 17}
UPSTREAM_SEED = 42
AASF_WEIGHTS = (0.2, 0.8)
AASF_BETA = 5.0

CATBOOST = "CatBoost"
LINEAR = "Linear"
MEAN = "Mean"


# ------------------------------------------------------------------ data
@dataclass(frozen=True)
class Table:
    """Simulation runs, one row per fracture design."""

    rotation: np.ndarray
    frac_type: np.ndarray
    stages: np.ndarray
    water: np.ndarray
    gas: np.ndarray

    def __len__(self) -> int:
        return len(self.water)

    def target(self, name: str) -> np.ndarray:
        return self.water if name == WATER else self.gas

    @property
    def types(self) -> list[str]:
        return sorted(set(self.frac_type.tolist()))

    @property
    def rotations(self) -> list[int]:
        return sorted(set(self.rotation.tolist()))

    @property
    def stage_counts(self) -> list[int]:
        return sorted(set(self.stages.tolist()))

    def lookup(self, rotation: int, frac_type: str, stages: int) -> tuple[float, float] | None:
        """The simulated water and gas totals of one design, or None if the table lacks it."""
        hit = (self.rotation == rotation) & (self.frac_type == frac_type) & (self.stages == stages)
        if not hit.any():
            return None
        index = int(np.flatnonzero(hit)[0])
        return float(self.water[index]), float(self.gas[index])


def _rotation_of(text: str) -> int:
    digits = "".join(ch for ch in text if ch.isdigit() or ch == ".")
    if not digits:
        raise ValueError(f"The rotation {text!r} holds no angle. Write it in degrees, as 30 or 'FracturePath 30°'.")
    value = float(digits)
    if not (0 <= value < 180 and value == int(value)):
        raise ValueError(f"The rotation {text!r} must be a whole number of degrees from 0 to 179.")
    return int(value)


def read_table(text: str) -> Table:
    """Parse a CSV text with the columns of ``COLUMNS`` or of the original spreadsheet."""
    if not text.strip():
        raise ValueError("The table is empty. Give a CSV text with a header line and one row per design.")
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    header = [name.strip() for name in next(reader)]
    for names in (COLUMNS, ORIGINAL_COLUMNS):
        if all(name in header for name in names):
            index = [header.index(name) for name in names]
            break
    else:
        raise ValueError(
            f"The table has no column set {', '.join(COLUMNS)}. Its header is {', '.join(header)}."
        )
    rows: list[tuple[int, str, int, float, float]] = []
    for number, row in enumerate(reader, start=2):
        if not any(cell.strip() for cell in row):
            continue
        try:
            cells = [row[i].strip() for i in index]
            stages = float(cells[2])
            water, gas = float(cells[3]), float(cells[4])
        except (IndexError, ValueError):
            raise ValueError(f"Line {number} of the table is incomplete or holds a value that is not a number.") from None
        if not (stages == int(stages) and 1 <= stages <= 20):
            raise ValueError(f"Line {number} has {cells[2]} stages. Stage counts must be whole numbers from 1 to 20.")
        if not (math.isfinite(water) and math.isfinite(gas) and water >= 0 and gas >= 0):
            raise ValueError(f"Line {number} has a water or gas total that is negative or not finite.")
        if not cells[1]:
            raise ValueError(f"Line {number} has no fracture type.")
        rows.append((_rotation_of(cells[0]), cells[1], int(stages), water, gas))
    if len(rows) < 20:
        raise ValueError(f"The table has {len(rows)} rows. The surrogate models need at least 20 simulation runs.")
    rotation, frac_type, stages, water, gas = zip(*rows)
    return Table(
        np.array(rotation, dtype=int),
        np.array(frac_type, dtype=object),
        np.array(stages, dtype=int),
        np.array(water, dtype=float),
        np.array(gas, dtype=float),
    )


def sample_table() -> Table:
    """The bundled table of 385 tNavigator runs by the author of the original."""
    return read_table(DATA.read_text())


def table_of(text: str) -> Table:
    return read_table(text) if text.strip() else sample_table()


# -------------------------------------------------------------- encoding
@dataclass(frozen=True)
class Encoder:
    """One-hot encoding of designs, with the column order of scikit-learn's OneHotEncoder."""

    rotations: tuple[int, ...]
    types: tuple[str, ...]
    stages: tuple[int, ...]

    @classmethod
    def for_table(cls, table: Table) -> "Encoder":
        """The encoding of the original, with all angles from 0 to 179 degrees and 1 to 20 stages."""
        stages = sorted(set(UPSTREAM_STAGES) | set(table.stage_counts))
        return cls(UPSTREAM_ROTATIONS, tuple(table.types), tuple(stages))

    def __post_init__(self) -> None:
        # scikit-learn sorts the category labels. The original labels are the
        # texts "FracturePath N°", so the angles sort as texts.
        object.__setattr__(self, "_rot", {r: i for i, r in enumerate(sorted(self.rotations, key=lambda r: f"FracturePath {r}°"))})
        object.__setattr__(self, "_typ", {t: i for i, t in enumerate(sorted(self.types))})
        object.__setattr__(self, "_stg", {s: i for i, s in enumerate(sorted(self.stages))})

    @property
    def width(self) -> int:
        return len(self._rot) + len(self._typ) + len(self._stg)

    def encode(self, rotation: Sequence[int], frac_type: Sequence[str], stages: Sequence[int]) -> np.ndarray:
        n = len(rotation)
        out = np.zeros((n, self.width))
        a, b = len(self._rot), len(self._rot) + len(self._typ)
        for i, (r, t, s) in enumerate(zip(rotation, frac_type, stages)):
            if r not in self._rot or t not in self._typ or s not in self._stg:
                raise ValueError(f"The design ({r}°, {t}, {s} stages) lies outside the encoded categories.")
            out[i, self._rot[r]] = 1.0
            out[i, a + self._typ[t]] = 1.0
            out[i, b + self._stg[s]] = 1.0
        return out

    def encode_table(self, table: Table) -> np.ndarray:
        return self.encode(table.rotation.tolist(), table.frac_type.tolist(), table.stages.tolist())


# ---------------------------------------------------------------- models
@dataclass(frozen=True)
class Settings:
    """CatBoost hyperparameters."""

    depth: int = 6
    iterations: int = 1000
    learning_rate: float = 0.1

    def check(self) -> None:
        if not 1 <= self.depth <= 10:
            raise ValueError(f"depth must lie between 1 and 10, not {self.depth}.")
        if not 10 <= self.iterations <= 5000:
            raise ValueError(f"iterations must lie between 10 and 5000, not {self.iterations}.")
        if not (math.isfinite(self.learning_rate) and 0.001 <= self.learning_rate <= 1):
            raise ValueError(f"learning_rate must lie between 0.001 and 1, not {self.learning_rate}.")


def catboost(settings: Settings, seed: int, threads: int = -1):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        depth=settings.depth,
        iterations=settings.iterations,
        learning_rate=settings.learning_rate,
        random_state=seed,
        verbose=0,
        thread_count=threads,
        allow_writing_files=False,
    )


def make_model(name: str, settings: Settings, seed: int):
    """A regressor by name, CatBoost or one of the two benchmarks."""
    if name == CATBOOST:
        return catboost(settings, seed)
    if name == LINEAR:
        from sklearn.linear_model import LinearRegression

        return LinearRegression()
    if name == MEAN:
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="mean")
    raise ValueError(f"Unknown model {name!r}.")


@dataclass(frozen=True)
class Score:
    rmse: float
    mae: float
    r2: float


def score(actual: np.ndarray, predicted: np.ndarray) -> Score:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    spread = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1 - float(np.sum(error**2)) / spread if spread > 0 else float("nan")
    return Score(float(np.sqrt(np.mean(error**2))), float(np.mean(np.abs(error))), r2)


@dataclass(frozen=True)
class CvScore:
    """A cross-validated score of one model on one target."""

    scheme: str
    target: str
    model: str
    seed: int
    score: Score


def folds(table: Table, scheme: str, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Train and test indices for random K-fold or for leave-one-rotation-out splits."""
    from sklearn.model_selection import KFold, LeaveOneGroupOut

    index = np.arange(len(table))
    if scheme == "kfold":
        return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(index))
    if scheme == "rotation":
        return list(LeaveOneGroupOut().split(index, groups=table.rotation))
    raise ValueError(f"Unknown scheme {scheme!r}.")


def cross_validate(
    table: Table,
    settings: Settings,
    n_folds: int = 5,
    seeds: Sequence[int] = (0, 1, 2),
    rotation_scheme: bool = True,
) -> Iterator[CvScore | tuple[int, int]]:
    """Cross-validated scores of CatBoost, a linear model and the mean on both targets.

    The K-fold scores repeat for all seeds, with new folds and new CatBoost
    seeds. The leave-one-rotation-out scores test the prediction for a rotation
    angle that the training data lack. The iterator yields ``(done, total)``
    progress pairs between the scores.
    """
    encoder = Encoder.for_table(table)
    x = encoder.encode_table(table)
    plans: list[tuple[str, int, list]] = [("kfold", seed, folds(table, "kfold", n_folds, seed)) for seed in seeds]
    if rotation_scheme and len(table.rotations) > 1:
        plans.append(("rotation", seeds[0], folds(table, "rotation", n_folds, seeds[0])))
    total = sum(len(split) for _, _, split in plans) * len(TARGETS)
    done = 0
    for scheme, seed, split in plans:
        for target in TARGETS:
            y = table.target(target)
            predicted = {name: np.zeros(len(y)) for name in (CATBOOST, LINEAR, MEAN)}
            for train, test in split:
                for name in predicted:
                    model = make_model(name, settings, seed).fit(x[train], y[train])
                    predicted[name][test] = model.predict(x[test])
                done += 1
                yield done, total
            for name, values in predicted.items():
                yield CvScore(scheme, target, name, seed, score(y, values))


def upstream_holdout(table: Table, tune: bool = False) -> Iterator[CvScore]:
    """The scoring of the original notebook, a random 80 to 20 split with seed 42.

    With ``tune`` the grid search of the original chooses the CatBoost
    hyperparameters on the training part, with its number of folds. Otherwise
    the hyperparameters that this search found in the original notebook serve.
    """
    from sklearn.model_selection import GridSearchCV, KFold, train_test_split

    encoder = Encoder.for_table(table)
    x = encoder.encode_table(table)
    for target in TARGETS:
        y = table.target(target)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=UPSTREAM_SEED)
        params = dict(UPSTREAM_SETTINGS[target])
        if tune:
            grid = GridSearchCV(
                catboost(Settings(), UPSTREAM_SEED, threads=1), UPSTREAM_GRID, cv=KFold(UPSTREAM_FOLDS[target]), n_jobs=-1
            )
            params = grid.fit(x_train, y_train).best_params_
        settings = Settings(**params)
        for name in (CATBOOST, LINEAR, MEAN):
            model = make_model(name, settings, UPSTREAM_SEED).fit(x_train, y_train)
            yield CvScore("upstream", target, name, UPSTREAM_SEED, score(y_test, model.predict(x_test)))


@dataclass
class Surrogates:
    """The fitted water and gas models with their encoding."""

    encoder: Encoder
    models: dict = field(default_factory=dict)

    def predict(self, rotation: Sequence[int], frac_type: Sequence[str], stages: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        x = self.encoder.encode(rotation, frac_type, stages)
        return self.models[WATER].predict(x), self.models[GAS].predict(x)


def fit_surrogates(table: Table, settings: dict[str, Settings], seed: int, upstream_split: bool = False) -> Surrogates:
    """Fit the water and gas models on the whole table, or on the training part of the original split."""
    from sklearn.model_selection import train_test_split

    encoder = Encoder.for_table(table)
    x = encoder.encode_table(table)
    surrogates = Surrogates(encoder)
    for target in TARGETS:
        y = table.target(target)
        if upstream_split:
            x_fit, _, y_fit, _ = train_test_split(x, y, test_size=0.2, random_state=UPSTREAM_SEED)
        else:
            x_fit, y_fit = x, y
        surrogates.models[target] = catboost(settings[target], seed).fit(x_fit, y_fit)
    return surrogates


# ---------------------------------------------------------- optimization
@dataclass(frozen=True)
class Design:
    rotation: int
    frac_type: str
    stages: int
    water: float
    gas: float

    @property
    def label(self) -> str:
        return f"{self.rotation}°, {self.frac_type}, {self.stages} stages"


@dataclass(frozen=True)
class Space:
    """The candidate designs of the search."""

    rotations: tuple[int, ...]
    types: tuple[str, ...]
    stage_low: int
    stage_high: int

    @classmethod
    def observed(cls, table: Table) -> "Space":
        """The angles, types and stage range of the table, so no design needs extrapolation."""
        return cls(tuple(table.rotations), tuple(table.types), min(table.stage_counts), max(table.stage_counts))

    @classmethod
    def upstream(cls, table: Table) -> "Space":
        """The space of the original notebook, all angles from 0 to 179 degrees and 1 to 20 stages."""
        return cls(UPSTREAM_ROTATIONS, tuple(table.types), 1, 20)

    def contains(self, table: Table, design: tuple[int, str, int]) -> bool:
        return design[0] in table.rotations and design[1] in table.types and design[2] in table.stage_counts


@dataclass(frozen=True)
class Generation:
    number: int
    evaluations: int
    front_size: int
    min_water: float
    max_gas: float


def pareto_mask(water: np.ndarray, gas: np.ndarray) -> np.ndarray:
    """True for the designs that no other design beats in both water (lower) and gas (higher)."""
    f = np.column_stack([water, -gas])
    keep = np.ones(len(f), dtype=bool)
    for i in range(len(f)):
        dominated = np.all(f <= f[i], axis=1) & np.any(f < f[i], axis=1)
        keep[i] = not dominated.any()
    return keep


def aasf_choice(water: np.ndarray, gas: np.ndarray, weights: Sequence[float] = AASF_WEIGHTS, beta: float = AASF_BETA) -> int:
    """The index of the compromise design under the augmented achievement scalarization function.

    The objectives are the water total and the negative gas total, normalized
    between their best and worst values on the front, as in the original.
    """
    from pymoo.decomposition.aasf import AASF

    f = np.column_stack([np.asarray(water, float), -np.asarray(gas, float)])
    low, high = f.min(axis=0), f.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    normalized = (f - low) / span
    return int(AASF(beta=beta).do(normalized, 1 / np.asarray(weights, float)).argmin())


def optimize(
    surrogates: Surrogates,
    space: Space,
    population: int = 100,
    generations: int = 100,
    seed: int = 42,
) -> Iterator[Generation | list[Design]]:
    """Run NSGA-II with mixed variables on the surrogates and yield the generations, then the front."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.callback import Callback
    from pymoo.core.mixed import MixedVariableDuplicateElimination, MixedVariableMating, MixedVariableSampling
    from pymoo.core.problem import Problem
    from pymoo.core.variable import Choice, Integer

    class FractureProblem(Problem):
        def __init__(self) -> None:
            variables = {
                "r": Choice(options=list(space.rotations)),
                "t": Choice(options=list(space.types)),
                "s": Integer(bounds=(space.stage_low, space.stage_high)),
            }
            super().__init__(vars=variables, n_obj=2)

        def _evaluate(self, x, out, *args, **kwargs):
            water, gas = surrogates.predict(
                [int(d["r"]) for d in x], [str(d["t"]) for d in x], [int(d["s"]) for d in x]
            )
            out["F"] = np.column_stack([water, -gas])

    history: list[Generation] = []

    class Record(Callback):
        def notify(self, algorithm) -> None:
            f = algorithm.opt.get("F")
            history.append(
                Generation(algorithm.n_gen, algorithm.evaluator.n_eval, len(f), float(f[:, 0].min()), float(-f[:, 1].min()))
            )

    algorithm = NSGA2(
        pop_size=population,
        sampling=MixedVariableSampling(),
        mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
        eliminate_duplicates=MixedVariableDuplicateElimination(),
    )
    algorithm.setup(FractureProblem(), termination=("n_gen", generations), seed=seed, callback=Record(), verbose=False)
    while algorithm.has_next():
        algorithm.next()
        while history:
            yield history.pop(0)
    result = algorithm.result()
    designs = {}
    for x, f in zip(result.X, result.F):
        key = (int(x["r"]), str(x["t"]), int(x["s"]))
        designs[key] = Design(*key, float(f[0]), float(-f[1]))
    yield sorted(designs.values(), key=lambda d: (d.water, -d.gas))


def table_front(table: Table) -> list[Design]:
    """The Pareto front of the simulated designs themselves, the benchmark of the search."""
    keep = pareto_mask(table.water, table.gas)
    designs = [
        Design(int(table.rotation[i]), str(table.frac_type[i]), int(table.stages[i]), float(table.water[i]), float(table.gas[i]))
        for i in np.flatnonzero(keep)
    ]
    return sorted(designs, key=lambda d: (d.water, -d.gas))
