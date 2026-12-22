"""Tests of the method, including the reproduction of the original notebook."""

import numpy as np
import pytest

import fracmoo as f


def small_table(n_rot: int = 3) -> str:
    """A synthetic grid with smooth water and gas totals."""
    lines = [",".join(f.COLUMNS)]
    for r in (30, 60, 90)[:n_rot]:
        for t in range(1, 4):
            for s in range(10, 14):
                water = 1e6 + 1e4 * t + 2e3 * s + 50 * r
                gas = 5e7 * t + 4e6 * s - 1e5 * abs(r - 60)
                lines.append(f"{r},TYPE {t},{s},{water},{gas}")
    return "\n".join(lines)


def test_the_bundled_table_is_the_full_grid():
    t = f.sample_table()
    assert len(t) == 385
    assert t.rotations == [30, 45, 90, 105, 120, 135, 150]
    assert t.types == [f"TYPE {i}" for i in range(1, 6)]
    assert t.stage_counts == list(range(10, 21))
    assert t.lookup(105, "TYPE 4", 19) == pytest.approx((1180779.9584231, 272483306.5536))
    assert t.lookup(0, "TYPE 4", 19) is None


def test_the_original_column_names_are_read():
    text = "FracRotation,FracType,FracStages,WaterTotal (STB),GasTotal (MSCF)\n" + "\n".join(
        f"FracturePath {r}°,TYPE 1,{s},1000,2000" for r in (30, 45) for s in range(10, 20)
    )
    t = f.read_table(text)
    assert len(t) == 20 and t.rotations == [30, 45]


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("a,b\n1,2", "no column set"),
        ("rotation_deg,frac_type,stages,water_stb,gas_mscf\n30,TYPE 1,10,1,2", "at least 20"),
        ("rotation_deg,frac_type,stages,water_stb,gas_mscf\n30,TYPE 1,x,1,2", "Line 2"),
        ("rotation_deg,frac_type,stages,water_stb,gas_mscf\n200,TYPE 1,10,1,2", "0 to 179"),
        ("rotation_deg,frac_type,stages,water_stb,gas_mscf\n30,TYPE 1,25,1,2", "1 to 20"),
        ("rotation_deg,frac_type,stages,water_stb,gas_mscf\n30,TYPE 1,10,-1,2", "negative"),
    ],
)
def test_bad_tables_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        f.read_table(text)


def test_the_encoding_follows_the_column_order_of_scikit_learn():
    from sklearn.preprocessing import OneHotEncoder

    t = f.sample_table()
    encoder = f.Encoder.for_table(t)
    labels = [[f"FracturePath {r}°", ty, s] for r in range(180) for ty in t.types for s in range(1, 21)]
    reference = OneHotEncoder(sparse_output=False).fit(np.array(labels, dtype=object))
    rows = [[f"FracturePath {r}°", ty, int(s)] for r, ty, s in zip(t.rotation, t.frac_type, t.stages)]
    assert encoder.width == 205
    assert np.array_equal(encoder.encode_table(t), reference.transform(np.array(rows, dtype=object)))


def test_the_published_test_scores_are_reproduced():
    scores = {(s.target, s.model): s.score for s in f.upstream_holdout(f.sample_table())}
    # Notebook cells 41 and 46: test RMSE and MAE of the tuned CatBoost models.
    assert scores[(f.WATER, f.CATBOOST)].rmse == pytest.approx(3023.5070954161915, rel=1e-9)
    assert scores[(f.WATER, f.CATBOOST)].mae == pytest.approx(2025.5378087585877, rel=1e-9)
    assert scores[(f.GAS, f.CATBOOST)].rmse == pytest.approx(6441734.977861171, rel=1e-9)
    assert scores[(f.GAS, f.CATBOOST)].mae == pytest.approx(4635520.422440018, rel=1e-9)
    for target in f.TARGETS:
        assert scores[(target, f.CATBOOST)].rmse < scores[(target, f.LINEAR)].rmse < scores[(target, f.MEAN)].rmse


def test_the_published_optimum_is_reproduced():
    t = f.sample_table()
    settings = {k: f.Settings(**v) for k, v in f.UPSTREAM_SETTINGS.items()}
    surrogates = f.fit_surrogates(t, settings, 42, upstream_split=True)
    *_, front = f.optimize(surrogates, f.Space.upstream(t), population=100, generations=60, seed=42)
    best = front[f.aasf_choice([d.water for d in front], [d.gas for d in front])]
    # Notebook cell 58: F = [1.18038658e+06, -2.72264738e+08], 105°, TYPE 4, 19 stages.
    assert (best.rotation, best.frac_type, best.stages) == (105, "TYPE 4", 19)
    assert best.water == pytest.approx(1.18038658e06, rel=1e-8)
    assert best.gas == pytest.approx(2.72264738e08, rel=1e-8)


def test_pareto_mask_and_aasf():
    water = np.array([1.0, 2.0, 3.0, 2.5])
    gas = np.array([1.0, 3.0, 4.0, 2.0])
    assert pareto_list(water, gas) == [0, 1, 2]
    assert f.aasf_choice(water[:3], gas[:3], (0.5, 0.5)) == 1
    assert f.aasf_choice(water[:3], gas[:3], (0.99, 0.01)) == 0
    assert f.aasf_choice(water[:3], gas[:3], (0.01, 0.99)) == 2


def pareto_list(water, gas):
    return np.flatnonzero(f.pareto_mask(water, gas)).tolist()


def test_cross_validation_yields_all_scores():
    t = f.read_table(small_table())
    items = list(f.cross_validate(t, f.Settings(depth=3, iterations=30), n_folds=3, seeds=(0, 1)))
    scores = [i for i in items if isinstance(i, f.CvScore)]
    progress = [i for i in items if isinstance(i, tuple)]
    assert progress[-1] == ((3 * 2 + 3) * 2, (3 * 2 + 3) * 2)
    assert {(s.scheme, s.seed) for s in scores} == {("kfold", 0), ("kfold", 1), ("rotation", 0)}
    assert len(scores) == 3 * 2 * 3
    linear = [s for s in scores if s.model == f.LINEAR and s.scheme == "kfold"]
    assert all(s.score.r2 > 0.99 for s in linear)  # the synthetic totals are additive


def test_the_observed_space_needs_no_extrapolation():
    t = f.read_table(small_table())
    surrogates = f.fit_surrogates(t, {k: f.Settings(depth=3, iterations=50) for k in f.TARGETS}, 0)
    *generations, front = f.optimize(surrogates, f.Space.observed(t), population=12, generations=5, seed=1)
    assert [g.number for g in generations] == [1, 2, 3, 4, 5]
    assert front and all(t.lookup(d.rotation, d.frac_type, d.stages) for d in front)
    assert front == sorted(front, key=lambda d: (d.water, -d.gas))


def test_the_table_front_holds_only_undominated_runs():
    t = f.sample_table()
    front = f.table_front(t)
    assert len(front) == 53
    for d in front:
        assert not np.any((t.water <= d.water) & (t.gas >= d.gas) & ((t.water < d.water) | (t.gas > d.gas)))
