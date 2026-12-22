# Changelog

## 0.1.0

- First version as a PERD workflow, ported from the FracDesignMOO notebook of Adam Zainuri.
- The CatBoost surrogates, the NSGA-II search and the AASF choice follow the notebook and reproduce its test errors and its optimum exactly.
- The search keeps to the simulated angles and stage counts by default. An option restores the wider space of the notebook, where most designs are extrapolations.
- Cross-validation over three seeds, a leave-one-angle-out check, a linear benchmark and a mean benchmark stand beside the scores of the surrogates.
- The best simulated run stands beside the optimized design as a benchmark.
- The screening of ten model families and the choice of the number of folds are left out. The notebook picked CatBoost for both targets, and the rework uses it directly.
