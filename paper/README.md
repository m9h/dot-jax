# The dot-jax article

`paper.tex` is the manuscript. It contains no typed-in results: every number,
table and figure is produced by `generate.py` from the JSON files in `results/`.

## Build

    bash paper/build.sh

This runs `generate.py`, checks the use of the generated macros with
`check_macros.py`, and compiles `paper.tex` with
[tectonic](https://tectonic-typesetting.github.io). It needs NumPy and Matplotlib
(taken from the project virtual environment when present) and no GPU. Set
`TECTONIC` or `PYTHON` to use other binaries. The outputs (`paper.pdf`,
`generated_values.tex`, `generated_tables.tex`, `figures/`) are not committed.

## Layout

| Path | Content | Committed |
|---|---|---|
| `paper.tex`, `math_commands.tex`, `references.bib` | manuscript sources | yes |
| `generate.py` | results to macros, tables and figures | yes |
| `check_macros.py`, `build.sh` | build tooling | yes |
| `results/*.json` | the results the article reports | yes |
| `results/logs/` | logs of the runs that produced them | no |
| `experiments/` | verification, CPU and GPU timing, test inventory | yes |
| `svr_benchmark/` | replication of the SVR study and the selection experiment | yes |
| `cache/` | head mesh, sensitivities and other intermediates (several GB) | no |

## Reproducing the results

The experiments need the GPU build of JAX (`uv sync --extra cuda13`). Run one
JAX process at a time on a single GPU.

    uv run --no-sync python paper/experiments/verification.py     # results/verification.json
    uv run --no-sync python paper/experiments/gpu_benchmark.py    # results/gpu_benchmark.json
    uv run --no-sync python paper/experiments/test_inventory.py   # results/tests.json

The benchmark has its own instructions in `svr_benchmark/README.md`. Its last
step, `07_export.py`, writes `results/svr.json`.

`experiments/device_agreement.py` compares the per-source errors of two or more
runs of the selection step, for instance CPU against GPU, and writes
`results/device_agreement.json`. Copy `cache/svr/selection_*.npz` aside after
each run, because the next run overwrites them.

CPU timings depend strongly on the BLAS thread count when the machine is shared.
`gpu_benchmark.py` runs the CPU side with 1, 4, 8 and all threads and stores the
fastest; set `OPENBLAS_NUM_THREADS` yourself for any other CPU baseline.

## Rules for editing

- Do not type a result into `paper.tex`. Add it to `generate.py` and use the macro.
- Write a generated macro as `\name{}` so that the following space survives.
  `check_macros.py` enforces this.
- Numbers quoted from other publications live in the `PUBLISHED` table of
  `generate.py`, with their source.

## Older material

`dot_jax.Rnw` and `dot_jax.pdf` are the previous manuscript (April 2026). It is
superseded by `paper.tex` and kept for reference; its real-data comparison was
withdrawn, as the new article explains.
