"""The page of the fracture design workflow, with the data and settings on the left.

The Optimize tab runs ``optimize`` and sets the compromise design of the
surrogates beside the best design of the simulated runs. The Model check tab
runs ``evaluate`` and compares the surrogates with a linear model and the
mean. The Single design tab runs ``predict``.
"""

import csv
import io
import json

import perdlit as pl

import fracmoo as f
from user_files import read_once
from workflow import evaluate, optimize, predict

FRONT_FIELDS = [4, 5, 6, 2, 3, 7, 8, 9]
FRONT_LABELS = ["Rotation (°)", "Type", "Stages", "Water (STB)", "Gas (MSCF)", "Simulated water", "Simulated gas", "In table"]


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


def rows_of(run: pl.Run, kind: str) -> list:
    return [row for row in run.outputs if isinstance(row, (list, tuple)) and row[0] == kind]


def front_csv(run: pl.Run) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["front", "rank", "rotation_deg", "frac_type", "stages", "water_stb", "gas_mscf", "simulated_water_stb", "simulated_gas_mscf", "in_table"])
    for kind in ("front", "table_front"):
        for row in rows_of(run, kind):
            writer.writerow([kind, row[1], row[4], row[5], row[6], f"{row[2]:.1f}", f"{row[3]:.1f}", f"{row[7]:.1f}", f"{row[8]:.1f}", row[9]])
    return out.getvalue().encode()


def design_text(row) -> str:
    return f"{row[4]}°, {row[5]}, {row[6]} stages"


# --------------------------------------------------------------------- sidebar
file, data, problem = None, None, None
with pl.sidebar:
    pl.header("Simulation runs")
    source = pl.radio("Source", ["Bundled tNavigator runs", "My file"], key="source")
    if source == "My file":
        file = pl.get_data(
            "Simulation table",
            type="json",
            key="data",
            help=f"A list of records with the fields {', '.join(f.COLUMNS)}, one per run. tools/to_json.py in the workflow's repository makes one from a CSV file.",
        )
        if file is not None:
            data, problem = read_once(pl.session_state, file, f.read_table)
    else:
        data = f.sample_table()

    pl.header("Search")
    search_space = pl.radio(
        "Candidate designs",
        ["observed", "original"],
        key="search_space",
        help="observed keeps to the angles and stage counts of the table. original searches 0 to 179 degrees and 1 to 20 stages, as in the notebook, and most of those designs are extrapolations.",
    )
    population = pl.number_input("Population", 4, 500, 100, 10, key="population")
    generations = pl.number_input("Generations", 1, 2000, 100, 10, key="generations")
    water_weight = pl.slider(
        "Weight of the water objective", 0.05, 0.95, 0.2, 0.05, key="water_weight", help="The gas objective gets the rest. The original used 0.2."
    )
    seed = pl.number_input("Random seed", 0, 2**31 - 1, 42, 1, key="seed")

    pl.header("Surrogates")
    depth = pl.number_input("Tree depth", 1, 10, 6, 1, key="depth")
    iterations = pl.number_input("Boosting iterations", 10, 5000, 1000, 100, key="iterations")
    learning_rate = pl.number_input("Learning rate", 0.001, 1.0, 0.1, 0.01, key="learning_rate")
    upstream_protocol = pl.checkbox(
        "Fit as in the original notebook",
        False,
        key="upstream_protocol",
        help="The surrogates then learn from the 80 % training split with the hyperparameters chosen in the notebook.",
    )

model = {"depth": depth, "iterations": iterations, "learning_rate": learning_rate}

# ------------------------------------------------------------------------ page
pl.title("Fracture design optimizer")
pl.markdown(
    "Choice of a hydraulic fracture design for a shale gas well with **little water and much gas**. "
    "Two CatBoost models learn the cumulative water and gas production of reservoir simulation runs from the fracture "
    "rotation angle, the fracture type and the number of stages. The genetic algorithm NSGA-II then searches the "
    "designs, and a weighted achievement function picks one compromise from the Pareto front."
)
pl.caption(
    "The surrogates interpolate between simulated designs well, but they cannot predict an angle or a stage count that "
    "the table lacks. Check the Model check tab before trusting a design outside the table."
)
# The file, for the operations that read it.
own = {} if file is None else {"data": file}
if problem:
    pl.markdown(f"**The file cannot be used.** {problem}")
elif data is None:
    pl.caption("Choose a file with Simulation table in the sidebar to begin.")

optimize_tab, check_tab, single_tab, data_tab = pl.tabs(["Optimize", "Model check", "Single design", "Data"], key="tabs")

with optimize_tab:
    run = pl.button(
        "Optimize",
        callable=optimize,
        kwargs={
            **own,
            "search_space": search_space,
            "population": population,
            "generations": generations,
            "water_weight": water_weight,
            "seed": seed,
            "upstream_protocol": upstream_protocol,
            **model,
        },
        key="optimize",
        disabled=data is None,
    )
    run_line(run, "The default search takes about 10 seconds. The 1,000 generations of the original take about 30 seconds.")
    pl.progress(run, total=generations, field=1, where=(0, "generation"))

    choice = rows_of(run, "choice")
    best = rows_of(run, "table_choice")
    left, right = pl.columns(2)
    with left:
        pl.subheader("Surrogate choice")
        pl.markdown(f"**{design_text(choice[-1])}**" if choice else "The compromise design of the surrogate front.")
        pl.metric("Predicted water (STB)", run, field=2, fmt=",.0f", where=(0, "choice"))
        pl.metric("Predicted gas (MSCF)", run, field=3, fmt=",.0f", where=(0, "choice"))
        if choice and choice[-1][9]:
            pl.caption(f"The simulator gave {choice[-1][7]:,.0f} STB of water and {choice[-1][8]:,.0f} MSCF of gas for this design.")
        elif choice:
            pl.caption("The table lacks this design, so its totals are an extrapolation.")
    with right:
        pl.subheader("Benchmark, best simulated run")
        pl.markdown(f"**{design_text(best[-1])}**" if best else "The same choice made directly on the simulated runs.")
        pl.metric("Simulated water (STB)", run, field=2, fmt=",.0f", where=(0, "table_choice"))
        pl.metric("Simulated gas (MSCF)", run, field=3, fmt=",.0f", where=(0, "table_choice"))
        pl.caption(
            "The bundled table covers all 385 combinations of its levels, so the choice on the simulated runs needs no model. "
            "The surrogates add value only between or beyond the simulated levels."
        )

    pl.subheader("Pareto fronts")
    a, b = pl.columns(2)
    with a:
        pl.caption("Surrogate front")
        pl.line_chart(run, x=2, y=3, where=(0, "front"), labels=["Water (STB)", "Gas (MSCF)"], key="front")
    with b:
        pl.caption("Front of the simulated runs")
        pl.line_chart(run, x=2, y=3, where=(0, "table_front"), labels=["Water (STB)", "Gas (MSCF)"], key="table_front")
    pl.subheader("Search progress")
    pl.line_chart(run, x=1, y=3, where=(0, "generation"), labels=["Generation", "Most gas on the front (MSCF)"], height=200, key="progress_gas")
    pl.feed(run, fields=FRONT_FIELDS, labels=FRONT_LABELS, where=(0, "front"), key="front_feed", empty="The front appears after the search.")
    if run.state == "done" and choice:
        pl.download("Download both fronts", lambda: front_csv(run), filename="fronts.csv", mime="text/csv", key="csv")

with check_tab:
    pl.markdown(
        "Cross-validated errors of the surrogates beside two benchmarks, a linear model on the same one-hot features and "
        "the mean of the training runs. The scheme **kfold** splits the runs at random, and the scheme **rotation** leaves "
        "out one rotation angle at a time, so it measures an extrapolation to an unseen angle. The scheme **upstream** is "
        "the 80 to 20 split of the original notebook."
    )
    tune = pl.checkbox("Rerun the grid search of the original", False, key="tune")
    checked = pl.button(
        "Check the models",
        callable=evaluate,
        kwargs={**own, "folds": 5, "seeds": 3, "upstream_protocol": True, "tune": tune, **model},
        key="evaluate",
        disabled=data is None,
    )
    run_line(checked, "The check takes about 10 seconds, or 40 seconds with the grid search.")
    fits = (5 * 3 + (len(data.rotations) if data else 0)) * 2
    pl.progress(checked, total=fits, field=8, where=(0, "progress"), key="check_progress")
    columns = pl.columns(4)
    for column, (target, model_name) in zip(columns, [(f.GAS, f.CATBOOST), (f.GAS, f.LINEAR), (f.WATER, f.CATBOOST), (f.WATER, f.LINEAR)]):
        column.metric(
            f"{target.capitalize()} R², {model_name}",
            checked,
            field=7,
            fmt=".3f",
            where=[(0, "score"), (1, "kfold"), (2, target), (3, model_name)],
        )
    pl.feed(
        checked,
        fields=[1, 2, 3, 4, 5, 6, 7],
        labels=["Scheme", "Target", "Model", "Seed", "RMSE", "MAE", "R²"],
        where=(0, "score"),
        height=360,
        key="scores",
        empty="The scores appear after the check.",
    )
    pl.caption("Water totals are in STB and gas totals in MSCF. The original notebook reports a test RMSE of 3,024 STB for water and 6.44 million MSCF for gas.")

with single_tab:
    a, b, c = pl.columns(3)
    rotation = a.number_input("Rotation (°)", 0, 179, 105, 15, key="rotation")
    frac_type = b.selectbox("Fracture type", data.types if data else ["TYPE 4"], key="frac_type")
    stages = c.number_input("Stages", 1, 20, 19, 1, key="stages")
    single = pl.button(
        "Predict",
        callable=predict,
        kwargs={"rotation": rotation, "frac_type": frac_type, "stages": stages, **own, "seed": seed, **model},
        key="predict",
        disabled=data is None,
    )
    run_line(single, "A prediction fits both surrogates and takes about 3 seconds.")
    if single.state == "done" and single.outputs:
        answer = json.loads(single.last)
        x, y = pl.columns(2)
        x.metric("Predicted water (STB)", f"{answer['water_stb']:,.0f}")
        y.metric("Predicted gas (MSCF)", f"{answer['gas_mscf']:,.0f}")
        if answer["simulated_water_stb"] is not None:
            pl.caption(f"The simulator gave {answer['simulated_water_stb']:,.0f} STB of water and {answer['simulated_gas_mscf']:,.0f} MSCF of gas for this design.")
        if answer["extrapolation"]:
            pl.markdown("**This design lies outside the simulated angles or stage counts.** The prediction is an extrapolation and may be far off.")

with data_tab:
    if data is not None:
        a, b, c, d = pl.columns(4)
        a.metric("Runs", len(data))
        b.metric("Rotation angles", len(data.rotations))
        c.metric("Fracture types", len(data.types))
        d.metric("Stage counts", f"{min(data.stage_counts)} to {max(data.stage_counts)}")
        pl.caption(f"Angles in the table: {', '.join(str(r) for r in data.rotations)} degrees.")
        for title, values in (("Mean gas total (MSCF)", data.gas), ("Mean water total (STB)", data.water)):
            pl.caption(f"{title} by stage count and fracture type")
            pl.line_chart(
                [
                    (s, *(float(values[(data.stages == s) & (data.frac_type == t)].mean()) for t in data.types))
                    for s in data.stage_counts
                ],
                x=0,
                y=list(range(1, len(data.types) + 1)),
                labels=["Stages", title],
                legend=data.types,
                height=220,
                key=f"data_{title}",
            )
    if source != "My file":
        pl.caption("Simulation results from tNavigator by Adam Zainuri, published with the original repository. No separate terms are stated for the data.")
