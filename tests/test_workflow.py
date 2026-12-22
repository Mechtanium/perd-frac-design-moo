"""Tests of the operations."""

import asyncio
import json

import pytest
from perd_worker.compiler import compile_contract
from test_fracmoo import small_table

import fracmoo as f
import workflow

MODEL = dict(depth=3, iterations=40)


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


def test_the_operations_compile():
    assert compile_contract("frac_design_moo", workflow.workflow) is not None
    assert sorted(workflow.workflow.ops) == ["evaluate", "optimize", "predict"]


@pytest.mark.parametrize("space", ["observed", "original"])
def test_optimize_streams_generations_fronts_and_choices(space):
    rows = collect(workflow.optimize(table=small_table(), search_space=space, population=12, generations=4, **MODEL))
    types = workflow.workflow.ops["optimize"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    kinds = [row[0] for row in rows]
    assert kinds[0] == "fitted" and kinds.count("generation") == 4
    assert kinds[-2:] == ["choice", "table_choice"]
    table = f.read_table(small_table())
    for row in rows:
        if row[0] in ("front", "table_front", "choice", "table_choice"):
            simulated = table.lookup(row[4], row[5], row[6])
            assert row[9] == int(simulated is not None)
            if simulated:
                assert (row[7], row[8]) == pytest.approx(simulated)
    if space == "observed":
        assert all(row[9] == 1 for row in rows if row[0] == "front")
    table_choice = rows[-1]
    assert table_choice[2:4] == pytest.approx(table_choice[7:9])


def test_optimize_repeats_itself_for_one_seed():
    call = dict(table=small_table(), population=12, generations=3, **MODEL)
    assert collect(workflow.optimize(**call)) == collect(workflow.optimize(**call))


def test_evaluate_streams_progress_and_scores():
    rows = collect(workflow.evaluate(table=small_table(), folds=3, seeds=2, upstream_protocol=True, **MODEL))
    types = workflow.workflow.ops["evaluate"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    scores = [row for row in rows if row[0] == "score"]
    assert {row[1] for row in scores} == {"kfold", "rotation", "upstream"}
    assert {row[3] for row in scores} == {f.CATBOOST, f.LINEAR, f.MEAN}
    progress = [row for row in rows if row[0] == "progress"]
    assert progress[-1][8] == progress[-1][9]


def test_predict_flags_extrapolation():
    inside = json.loads(asyncio.run(workflow.predict(rotation=60, frac_type="TYPE 2", stages=11, table=small_table(), **MODEL)))
    assert inside["extrapolation"] is False and inside["simulated_water_stb"] is not None
    assert inside["water_stb"] == pytest.approx(inside["simulated_water_stb"], rel=0.02)
    outside = json.loads(asyncio.run(workflow.predict(rotation=10, frac_type="TYPE 2", stages=5, table=small_table(), **MODEL)))
    assert outside["extrapolation"] is True and outside["simulated_gas_mscf"] is None


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.optimize(search_space="all"), "search_space"),
        (lambda: workflow.optimize(population=2), "population"),
        (lambda: workflow.optimize(water_weight=1.5), "water_weight"),
        (lambda: workflow.optimize(population=500, generations=2000), "200,000"),
        (lambda: workflow.optimize(depth=20), "depth"),
        (lambda: workflow.optimize(table="a,b\n1,2"), "no column set"),
        (lambda: workflow.evaluate(folds=1), "folds"),
        (lambda: workflow.evaluate(learning_rate=float("nan")), "learning_rate"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        collect(call())


@pytest.mark.parametrize(
    "kwargs, message",
    [(dict(rotation=200), "rotation"), (dict(stages=0), "stages"), (dict(frac_type="TYPE 9"), "frac_type")],
)
def test_predict_refuses_bad_designs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        asyncio.run(workflow.predict(**kwargs))


def test_an_error_in_the_thread_reaches_the_caller():
    def failing():
        yield 1
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        collect(workflow._from_thread(failing()))


def test_the_page_has_three_buttons():
    from perdlit._script import check_page

    summary = check_page("page", "workflow")
    assert [button["label"] for button in summary["buttons"]] == ["Optimize", "Check the models", "Predict"]
