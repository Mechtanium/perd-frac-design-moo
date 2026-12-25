"""Fracture design optimization as a PERD workflow.

Three operations serve the method of Adam Zainuri's FracDesignMOO notebook.
``optimize`` fits CatBoost surrogates of the water and gas totals and searches
the fracture designs with NSGA-II. ``evaluate`` cross-validates the surrogates
against a linear model and the mean. ``predict`` estimates the totals of one
design. The method itself lives in ``fracmoo.py``.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamOutput, workflow

import fracmoo as f
from user_files import table_of

SPACES = ("observed", "original")


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def _settings(depth: int, iterations: int, learning_rate: float) -> f.Settings:
    settings = f.Settings(int(depth), int(iterations), float(learning_rate))
    settings.check()
    return settings


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _design_row(kind: str, step: int, design: f.Design, table: f.Table) -> tuple:
    simulated = table.lookup(design.rotation, design.frac_type, design.stages)
    water, gas = simulated if simulated else (0.0, 0.0)
    return (kind, step, design.water, design.gas, design.rotation, design.frac_type, design.stages, water, gas, int(simulated is not None))


def _optimize(
    table: f.Table,
    space: f.Space,
    settings: dict[str, f.Settings],
    population: int,
    generations: int,
    seed: int,
    weights: tuple[float, float],
    upstream_split: bool,
) -> Iterator[tuple]:
    surrogates = f.fit_surrogates(table, settings, seed, upstream_split=upstream_split)
    yield ("fitted", 0, 0.0, 0.0, 0, "", 0, 0.0, 0.0, 0)
    front: list[f.Design] = []
    for item in f.optimize(surrogates, space, population=population, generations=generations, seed=seed):
        if isinstance(item, f.Generation):
            yield ("generation", item.number, item.min_water, item.max_gas, 0, "", 0, 0.0, 0.0, item.front_size)
        else:
            front = item
    for rank, design in enumerate(front, 1):
        yield _design_row("front", rank, design, table)
    simulated_front = f.table_front(table)
    for rank, design in enumerate(simulated_front, 1):
        yield _design_row("table_front", rank, design, table)
    choice = f.aasf_choice([d.water for d in front], [d.gas for d in front], weights)
    yield _design_row("choice", choice + 1, front[choice], table)
    best = f.aasf_choice([d.water for d in simulated_front], [d.gas for d in simulated_front], weights)
    yield _design_row("table_choice", best + 1, simulated_front[best], table)


@workflow.output_stream
async def optimize(
    table: str = "",
    search_space: str = "observed",
    population: int = 100,
    generations: int = 100,
    water_weight: float = 0.2,
    depth: int = 6,
    iterations: int = 1000,
    learning_rate: float = 0.1,
    seed: int = 42,
    upstream_protocol: bool = False,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, int, float, float, int, str, int, float, float, int]:
    """Fit the surrogates and search the fracture designs for little water and much gas.

    ``table`` is a CSV text with the columns rotation_deg, frac_type, stages,
    water_stb and gas_mscf, one row per simulation run. Empty, it stands for
    the bundled table of 385 tNavigator runs. ``search_space`` is
    ``"observed"`` for the angles, types and stage counts of the table, or
    ``"original"`` for all angles from 0 to 179 degrees and 1 to 20 stages, as
    in the original notebook. Designs outside the table are extrapolations,
    and the surrogates cannot be trusted there. ``water_weight`` is the weight
    of the water objective in the choice of the compromise design, and the gas
    objective gets the rest. With ``upstream_protocol`` the surrogates learn
    from the training part of the original split with the original
    hyperparameters, as in the notebook.

    The answers are rows of ten fields, and field 0 names their kind.

    - ``("fitted", 0, 0, 0, 0, "", 0, 0, 0, 0)`` after the surrogates are fitted
    - ``("generation", number, least water, most gas, 0, "", 0, 0, 0, front size)``
    - ``(kind, rank, water, gas, rotation, type, stages, simulated water, simulated gas, in table)`` for the kinds ``front`` (surrogate Pareto front), ``table_front`` (Pareto front of the simulated runs), ``choice`` and ``table_choice`` (compromise designs of the two fronts)

    Water totals are in STB and gas totals in MSCF. The simulated values are 0
    and the last field is 0 for designs that the table lacks.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    if search_space not in SPACES:
        raise ValueError(f"search_space must be 'observed' or 'original', not {search_space!r}.")
    _check("population", population, 4, 500)
    _check("generations", generations, 1, 2000)
    _check("water_weight", water_weight, 0.01, 0.99)
    _check("seed", seed, 0, 2**31 - 1)
    if population * generations > 200_000:
        raise ValueError("population times generations must stay below 200,000. Use fewer generations.")
    if upstream_protocol:
        settings = {target: f.Settings(**f.UPSTREAM_SETTINGS[target]) for target in f.TARGETS}
    else:
        settings = {target: _settings(depth, iterations, learning_rate) for target in f.TARGETS}
    data = await asyncio.to_thread(f.table_of, table)
    space = f.Space.observed(data) if search_space == "observed" else f.Space.upstream(data)
    rows = _optimize(
        data, space, settings, int(population), int(generations), int(seed), (water_weight, 1 - water_weight), upstream_protocol
    )
    async for row in _from_thread(rows):
        yield row


def _evaluate(table: f.Table, settings: f.Settings, folds: int, seeds: int, upstream_protocol: bool, tune: bool) -> Iterator[tuple]:
    for item in f.cross_validate(table, settings, n_folds=folds, seeds=tuple(range(seeds))):
        if isinstance(item, f.CvScore):
            s = item.score
            yield ("score", item.scheme, item.target, item.model, item.seed, s.rmse, s.mae, s.r2, 0, 0)
        else:
            yield ("progress", "", "", "", 0, 0.0, 0.0, 0.0, item[0], item[1])
    if upstream_protocol:
        for item in f.upstream_holdout(table, tune=tune):
            s = item.score
            yield ("score", item.scheme, item.target, item.model, item.seed, s.rmse, s.mae, s.r2, 0, 0)


@workflow.output_stream
async def evaluate(
    table: str = "",
    folds: int = 5,
    seeds: int = 3,
    depth: int = 6,
    iterations: int = 1000,
    learning_rate: float = 0.1,
    upstream_protocol: bool = True,
    tune: bool = False,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, str, str, str, int, float, float, float, int, int]:
    """Cross-validate the CatBoost surrogates against a linear model and the mean.

    ``table`` is the CSV text of ``optimize``. The random K-fold scores repeat
    for the seeds 0 to ``seeds`` minus 1. The scheme ``rotation`` leaves out
    one rotation angle at a time and so measures the error of an
    extrapolation to an unseen angle. With ``upstream_protocol`` the scores of
    the original 80 to 20 split follow, and ``tune`` reruns its grid search,
    which takes about half a minute more.

    The answers are rows of ten fields, and field 0 names their kind.

    - ``("progress", "", "", "", 0, 0, 0, 0, done, total)``
    - ``("score", scheme, target, model, seed, RMSE, MAE, R2, 0, 0)``, with the scheme ``kfold``, ``rotation`` or ``upstream``, the target ``water`` or ``gas`` and the model ``CatBoost``, ``Linear`` or ``Mean``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("folds", folds, 2, 20)
    _check("seeds", seeds, 1, 10)
    settings = _settings(depth, iterations, learning_rate)
    data = await asyncio.to_thread(f.table_of, table)
    if len(data) < 2 * folds:
        raise ValueError(f"The table has {len(data)} rows, too few for {folds} folds. Use fewer folds.")
    async for row in _from_thread(_evaluate(data, settings, int(folds), int(seeds), upstream_protocol, tune)):
        yield row


@workflow.unary
async def predict(
    rotation: int = 105,
    frac_type: str = "TYPE 4",
    stages: int = 19,
    table: str = "",
    depth: int = 6,
    iterations: int = 1000,
    learning_rate: float = 0.1,
    seed: int = 42,
    data: WorkflowData = None,
) -> str:
    """Estimate the water and gas totals of one fracture design with the surrogates.

    The answer is a JSON text with the keys ``water_stb``, ``gas_mscf``,
    ``simulated_water_stb``, ``simulated_gas_mscf`` (null for designs that
    the table lacks) and ``extrapolation``, true for a design outside the
    angles, types or stage counts of the table.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("rotation", rotation, 0, 179)
    _check("stages", stages, 1, 20)
    _check("seed", seed, 0, 2**31 - 1)
    settings = _settings(depth, iterations, learning_rate)
    data = await asyncio.to_thread(f.table_of, table)
    if frac_type not in data.types:
        raise ValueError(f"frac_type must be one of {', '.join(data.types)}, not {frac_type!r}.")
    design = (int(rotation), frac_type, int(stages))

    def work() -> dict:
        surrogates = f.fit_surrogates(data, {t: settings for t in f.TARGETS}, int(seed))
        water, gas = surrogates.predict([design[0]], [design[1]], [design[2]])
        simulated = data.lookup(*design)
        return {
            "water_stb": float(water[0]),
            "gas_mscf": float(gas[0]),
            "simulated_water_stb": simulated[0] if simulated else None,
            "simulated_gas_mscf": simulated[1] if simulated else None,
            "extrapolation": not f.Space.observed(data).contains(data, design),
        }

    return json.dumps(await asyncio.to_thread(work))
