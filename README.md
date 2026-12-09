# Boolean reservoirs on binary bit streams

Code and data for the paper *Optimal Connectivity of Random Boolean Networks for Reservoir Computing*
(ASCAT 2027): random Boolean network reservoirs with a linear readout, recalling the majority or the parity
of past input bits. CPU only.

## Setup

```bash
mamba env create -f docker/src/environment.lock.yaml   # the exact versions behind the paper (Linux)
conda activate boolean_reservoir
```

The reservoir runs on Julia: the first import downloads and compiles it (a few minutes, needs internet).
`docker/Dockerfile` builds the same environment as a container.

## Reproduce

From `code/`. Every number in the paper comes from the per-reservoir results in `out/furu/tables/`
(about a minute, 4 GB of memory):

```bash
python -m project.boolean_reservoir.test.furu.analyze_design_choices   # -> out/furu/grid_search/final/design/analysis/
```

The script's docstring maps each output table to its result. To regenerate the results instead (about 6,000 core-hours):

```bash
python -m project.boolean_reservoir.test.furu.generate_design_choices  # the run the choices were made on
python -m project.boolean_reservoir.test.furu.generate_final           # the reported run
python -m project.boolean_reservoir.test.furu.generate_replication     # Snyder et al. (2012), figure 1
```

The replication's results ship in `out/temporal/kqgr/grid_search/snyder_2012/figure1/data/`.

To check the reported run without regenerating it, rebuild three of its reservoirs from their seeds and
compare their rows with the published tables (about a minute; prints `REBUILD CHECK PASS`):

```bash
python -m project.boolean_reservoir.test.furu.rebuild_check ../out/rebuild_check
```

The first run's probe settings were re-measured by a script not included here, so the analysis always reads
that run from `out/furu/tables/pilot/`. The raw grid output (every job's parameters and fit diagnostics, about
900 MB) is not included; it is available from the authors on request.

Tests: `python -m pytest` from `code/`.

## Figures

Every data figure is a saved view of a local dashboard; the views ship in `out/dashboard/furu/`. From `code/`,
after the analysis above:

```bash
export DASHBOARD_SITE=furu DASHBOARD_FURU_VIEWS_ROOT=../out/dashboard/furu BOOLEAN_RESERVOIR_CACHE_DIR=../out/cache
python dashboard/run.py analysis        # or design, polar, figure1; then open a view below
```

| Figure | App | View |
|---|---|---|
| Fig. 3, left: design accuracy of the best design per input fan-out, final-state readout | `analysis` | http://localhost:8050/?design_acc_by_r_final_state |
| Fig. 3, right: the same, summed readout | `analysis` | http://localhost:8050/?design_acc_by_r_summed |
| Fig. 4: the optimal connectivity against input fan-out | `analysis` | http://localhost:8050/?design_k_best_by_r |
| Not in the paper: replication of Snyder et al.'s kernel-quality curve | `figure1` | http://localhost:8050/?snyder_kq_vs_k_avg_variants |
| Not in the paper: single-reservoir accuracy against connectivity | `design` | http://localhost:8050/?raw_acc_by_k_density, `?raw_acc_by_k_parity` |
| Not in the paper: Δ against design accuracy at the operating point | `analysis` | http://localhost:8050/?design_op_delta_by_acc_density_w5_d5, `?design_op_delta_by_acc_density_w5_d10` |
| Not in the paper: test against development accuracy | `design` | http://localhost:8050/?raw_test_by_dev |

One app runs at a time on port 8050 (`--port` picks another). `design` and `polar` open the whole design grid,
one row per reservoir, readout and target, for views of your own.

## Cite

Please cite the paper; `CITATION.cff` gives the reference, and GitHub's "Cite this repository" button formats it.
Each release of this repository is archived on Zenodo with its own DOI; the paper cites the release it
reports, and doi:10.5281/zenodo.25010554 resolves to the latest one.

## License

MIT (see `LICENSE`).
