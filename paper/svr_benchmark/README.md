# SVR benchmark: replicating Harmening et al. 2026 and fitting the regulariser by gradient

This directory replicates the spatially variant regularisation (SVR) study of
Harmening, Boas and von Lühmann, "Improving DOT reconstruction accuracy without
MRI: Practical guidelines from systematic head model evaluations", Imaging
Neuroscience 2026, doi 10.1162/imag.a.1445, with dot-jax's own forward model.
It then asks whether fitting the regularisation by gradient descent beats the
paper's sensitivity-rank rule for choosing lambda2.

Full tables are in [RESULTS.md](RESULTS.md), which `05_report.py` generates.

## Short answer

Numbers are held-out peak localisation errors in mm, mean / median over 1500
sources in 500 parcels that were not used for tuning.

| rule | needs the target's sensitivity rank | sparse | medium | high |
|---|---|---|---|---|
| paper defaults, lambda1 = 0.01, lambda2 = 0.1 | no | 46.2 / 18.8 | 47.2 / 18.7 | 48.2 / 35.3 |
| paper rank rule, lambda2 = 0.001 below the paper's crossing, 0.1 above | yes | 39.9 / 12.7 | 42.8 / 12.0 | 47.1 / 39.0 |
| rank rule with crossing and both lambda2 values tuned | yes | 35.1 / 9.6 | 37.8 / 9.5 | 42.8 / 30.7 |
| the same with lambda1 tuned on each side | yes | 33.4 / 8.3 | 29.8 / 6.6 | 28.6 / 6.4 |
| one (lambda1, lambda2) per sensitivity decile, grid search | yes | 31.9 / 6.4 | 28.4 / 4.0 | 27.0 / 3.4 |
| one (lambda1, lambda2) per sensitivity decile, gradient | yes | 33.2 / 7.3 | 29.2 / 4.8 | 28.1 / 3.4 |
| one fitted weighting curve per sensitivity decile, gradient | yes | 32.3 / 7.5 | 28.1 / 4.1 | 27.6 / 3.2 |
| one global (lambda1, lambda2), grid search | no | 37.1 / 15.2 | 33.5 / 13.7 | 32.6 / 15.9 |
| one global (lambda1, lambda2), gradient | no | 37.2 / 14.3 | 33.7 / 12.6 | 33.0 / 12.8 |
| one global fitted weighting curve, gradient | no | 37.3 / 15.4 | 33.5 / 13.1 | 32.6 / 13.3 |
| best (lambda1, lambda2) per source, chosen with the truth known (bound) | n/a | 21.7 / 3.1 | 16.7 / 2.5 | 13.5 / 2.2 |

What this shows:

1. **The paper's qualitative result reproduces.** A small lambda2 localises
   weakly sensed sources better and a large lambda2 localises strongly sensed
   sources better. The crossing sits a few percentile points above the paper's
   value on every probe (see E1 below).
2. **Gradient-fitted regularisation beats the paper's rank rule on every probe.**
   The fitted curve per sensitivity decile lowers the held-out mean error by
   7.5 mm on the sparse probe, 14.7 mm on the medium probe and
   19.5 mm on the high-density probe.
3. **The gradient is not what produces the gain.** A plain grid search over the
   same two parameters per decile is statistically indistinguishable from the
   gradient fits on all three probes. The gain comes from tuning lambda1
   together with lambda2 and from using ten sensitivity bins instead of two.
   Most of it is the lambda1 part, which is tied to this benchmark's noise
   model.
4. **The extra freedom of a fitted curve buys little.** A 41-knot weighting
   curve improves on the two-parameter SVR family by about 1 mm at most, and
   not at all when one curve has to serve all targets. The SVR family of the
   paper is already close to the best diagonal weighting we could find.
5. **A tuned global setting beats the paper's rank rule on the mean without
   knowing the target's rank.** On the median it wins only on the high-density
   probe. It is far from the paper's defaults: lambda1 between 1 and 10 with
   lambda2 near 1e-6. It rescues sources of middling sensitivity and pays for
   that with 8 to 18 mm errors on the best-sensed 30 % of sources, where the
   paper's rule reaches 1.5 to 5 mm.

So the honest differentiator is narrower than hoped. dot-jax can tune the whole
operator end to end on a task loss, which makes this kind of study a few lines
of code, and it scales to weightings with many parameters where a grid cannot
go. On this benchmark that ability did not find anything a small grid misses.

## Method

**Head model.** Colin27 segmentation shipped with MCX, five tissues, meshed
with CGAL through iso2mesh at a 2.6 mm cell size: 197,865 nodes and 1,138,834
tetrahedra. Brain nodes carry a Schaefer-2018 parcel label, 1000 parcels,
grouped into the seven Yeo networks. Reconstruction uses 106,531 brain nodes
and 50,254 scalp nodes under the cap.

**Forward model.** Continuous-wave diffusion FEM of dot-jax with Cedalion's
default tissue properties. Sensitivities come from the adjoint method with a
sparse direct factorisation (`compute_sensitivity_sparse`).

**Probes.** Three whole-head probes with the paper's optode counts.

| probe | sources | detectors | channels | channel length, min / median / max (mm) |
|---|---|---|---|---|
| sparse | 34 | 32 | 112 | 23.8 / 33.9 / 41.7 |
| medium | 58 | 144 | 592 | 12.9 / 30.5 / 39.4 |
| high | 165 | 496 | 4404 | 12.0 / 28.0 / 36.6 |

**Inverse.** The paper's SVR operator in a mesh-consistent form,
`min ||y - A x||^2 + lambda1^2 s_max ||L x||^2` with
`L^2 = V (s + lambda2 max s)`, where `s = diag(A^T A) / V^2` is the squared
sensitivity density and `V` the nodal volume. Brain and scalp nodes each use
their own maximum. The library version is `dot_jax.recon.reconstruct_svr`.

**Sources and noise.** For each of the 1000 parcels the least, the median and
the most sensitive node is a target: 3000 sources per probe. Each source is a
12 mm FWHM absorption blob. Noise is white with a standard deviation of 0.2 %
of the largest signal on the channels near 30 mm. Two noise realisations are
used, one for tuning and one for testing.

**Train and test.** Parcels are split 500 / 500 at random. Every tuned rule
sees only the training parcels and the tuning noise. All numbers above come
from the other 500 parcels with the other noise realisation.

**Sensitivity rank.** The rank of a source is the percentile of its probe
sensitivity among the 3000 sources of that probe. Deciles of that rank are the
ten bins of the per-decile rules.

**Gradient fits.** `dot_jax.regopt` writes the reconstruction as a
differentiable function of the regulariser. The prior variance is a
piecewise-linear function of log sensitivity with 41 knots per tissue group;
the SVR family is the two-parameter special case. The loss is a soft-argmax
localisation error, minimised with Adam for 120 steps from three starting
points, with fresh measurement noise at every step. The iterate kept is the
one with the lowest hard peak error on the training sources. The fits use all
channels. The gradient of the regularised solve is taken implicitly, so a step
costs one Cholesky factorisation and not a back-propagation through it. The
training loss looks at 15,000 brain nodes; every fitted regulariser is then
scored exactly on all brain nodes.

## Results

### E1. Where the small and the large lambda2 cross

![crossing](figures/crossing.png)

| probe | crossing, source distribution | paper | crossing, reached cortex | paper | gain of the small lam2 below, typical / largest (mm) | gain of the large lam2 above, largest (mm) |
|---|---|---|---|---|---|---|
| sparse | 88 | 85 | 87 | 96 | 6.7 / 23.9 | 6.3 |
| medium | 83 | 79 | 75 | 92 | 6.9 / 18.1 | 7.5 |
| high | 81 | 76 | 72 | 88 | 6.5 / 11.0 | 7.8 |

The crossing in the source distribution is 3 to 5 percentile points above the
paper's on all three probes, and it falls with probe density as in the paper.
The gain of the large lambda2 above the crossing matches the paper's "up to
7 mm". Below the crossing the typical gain of the small lambda2 is 6 to 7 mm,
in line with the paper's "up to 8 mm"; the largest binned value comes from one
transition bin where sources flip between being found and being missed.
The crossing expressed as a percentile of reached cortex is well below the
paper's. That number depends on what counts as reached; here it is every
cortical node with at least 1e-3 of the peak cortical sensitivity, and the
paper's threshold is not stated in the text I could read.

### E2. Paper defaults by coverage class

Median peak error in mm of median-sensitivity sources in well-covered networks:

| probe | this benchmark | paper |
|---|---|---|
| sparse | 12.4 | 10.3 |
| high | 10.0 | 6.6 |

For the most sensitive sources on the high-density probe the benchmark gives
2.8 mm against the paper's 2.2 to 2.4 mm. The median effective
resolution on the high-density probe is 27.2 mm against the paper's
figure near 29 mm.

One thing does not follow the paper. With the default lambda1 = 0.01, sources
in moderately covered networks get worse as the probe gets denser. With
lambda1 = 0.1 or larger the order is the expected one. Under this benchmark's
noise model the default lambda1 under-regularises the dense probes.

### E3. Choosing the regularisation

![selection](figures/selection.png)

Paired differences in held-out mean peak error, in mm with a 95 % bootstrap
interval over parcels:

| first rule minus second rule | sparse | medium | high |
|---|---|---|---|
| per decile curve, gradient minus rank rule, paper crossing (0.001 / 0.1) | -7.50 (-8.80, -6.27) | -14.72 (-16.39, -13.03) | -19.47 (-21.28, -17.60) |
| per decile curve, gradient minus rank rule, tuned with lam1 | -1.06 (-2.00, -0.13) | -1.75 (-2.48, -1.07) | -0.98 (-1.76, -0.19) |
| per decile curve, gradient minus per decile (lam1, lam2), grid | +0.44 (-0.39, +1.28) | -0.33 (-1.16, +0.47) | +0.61 (-0.11, +1.33) |
| per decile curve, gradient minus per decile (lam1, lam2), gradient | -0.86 (-1.75, +0.07) | -1.18 (-1.83, -0.57) | -0.50 (-0.99, +0.02) |
| global (lam1, lam2), gradient minus global (lam1, lam2), grid | +0.07 (-0.32, +0.47) | +0.26 (-0.24, +0.77) | +0.34 (-0.22, +0.93) |
| global curve, gradient minus global (lam1, lam2), gradient | +0.11 (-0.30, +0.51) | -0.24 (-0.75, +0.27) | -0.37 (-1.19, +0.44) |
| global (lam1, lam2), gradient minus rank rule, paper crossing (0.001 / 0.1) | -2.69 (-3.94, -1.50) | -9.05 (-10.82, -7.31) | -14.11 (-16.11, -12.03) |

Reading the figure and the table together:

- All rules fail on the lowest three deciles, with errors of 70 to 90 mm, and
  mostly on the fourth. Those sources are effectively unseen by the probe, and
  they dominate every mean in the table. Medians are the better guide to the
  usable part of the brain.
- The choice matters most in the fifth and sixth deciles, where sources go
  from missed to found. There the fitted rules gain between 5 and 78 mm over
  the paper's rule, and the gain grows with probe density. On the high-density
  probe the paper's rule with lambda1 = 0.01 misses most of both deciles, which
  is why its median error is 39 mm.
- In the top three deciles the paper's rule is within about 2 mm of the
  fitted rules.
- The rank rules tuned for the mean give up 3 to 4 mm in the top decile to
  buy larger gains lower down.

Settings the tuning arrived at:

- The best global setting is lambda1 between 1 and 10 with lambda2 near 1e-6
  on all three probes, from both the grid and the gradient.
- The tuned crossing is at percentile 50 to 65, far below the paper's 76 to 85.
- Per decile, lambda2 rises smoothly from 1e-8 at the bottom to between 0.2
  and 1 at the top. For the bottom deciles the choice sits on the edge of the grid.
  That edge is a full sensitivity normalisation, so it is a limiting case
  rather than a clipped optimum.

## Deviations from the paper

- **Probe layouts are generated.** The paper's layouts are not public. Each
  probe here is a quasi-uniform covering of the scalp above MNI z = -15 mm
  with the paper's optode counts. Channels are the shortest ones that the FEM
  models well, as many as the paper's probe has, with a 12 mm minimum.
- **One head, not fifteen.** Colin27 stands in for the paper's subjects. There
  is no head-model mismatch: the same mesh simulates and reconstructs.
- **Diffusion FEM, not Monte Carlo.** CSF scattering is raised to 0.3 /mm so
  the diffusion approximation holds, and the refractive index is 1 everywhere.
  About 0.5 % of the sensitivity mass is negative.
- **One wavelength.** Sources are absorption changes at a single wavelength,
  not haemoglobin changes at two.
- **One lambda2 for brain and scalp.**
- **Noise model.** White noise of equal amplitude on all channels. The tuned
  lambda1 depends directly on this choice, so the absolute values above should
  not be read as a recommendation for real data.
- **The paper's lookup table was not consulted.** DOTrecon.de was unreachable
  from this machine, so only numbers quoted in the paper's text are compared.

## What was added to dot-jax

- `dot_jax.recon`: `svr_penalty`, `svr_inverse_operator`, `reconstruct_svr`,
  `probe_sensitivity`, `sensitivity_rank`, `select_lambda2_rank`.
- `dot_jax.regopt`: blobs, localisation metrics, the differentiable
  reconstruction with a basis-expanded prior, and a small Adam loop.
- `dot_jax.spectral` and `dot_jax.assembly`: sparse continuous-wave assembly,
  a reusable factorisation and `compute_sensitivity_sparse` for meshes of this
  size.
- `dot_jax.atlas`: `read_shells` and `mesh_from_shells`, which turn the shell
  surfaces written by the paper's head-model individualisation code into an
  `FEMMesh`. This is tested on synthetic nested spheres only, not on real
  output of that code.
- Tests: `tests/test_svr.py` and `tests/test_shells.py`.

## Reproducing

Step 4 is the JAX step and is meant to run on a GPU. Install the CUDA build of
JAX once, from the repository root, and check that the device is visible:

```sh
uv pip install --python .venv/bin/python -e ".[cuda13]"
.venv/bin/python -c "import jax; print(jax.devices())"   # [CudaDevice(id=0)]
```

Then run from this directory. Caches go to `paper/cache/svr/`, which is gitignored.

```sh
uv run --no-sync python -u 01_build_head.py          # a few minutes
uv run --no-sync python -u 02_build_sensitivity.py   # about 11 min, 5.5 GB for the high probe
uv run --no-sync python -u 03_grid.py                # about 9, 21 and 64 min for the three probes
uv run --no-sync python -u 04_selection.py sparse    # 1.3 min on the GPU
uv run --no-sync python -u 04_selection.py medium    # 5.5 to 8.4 min on the GPU
uv run --no-sync python -u 04_selection.py high      # 85 to 92 min on the GPU, 45 GB of memory
uv run --no-sync python 05_report.py > RESULTS.md
uv run --no-sync python 06_figures.py
```

Times are for a DGX Spark: a GB10 GPU with `jax[cuda13]` 0.9.2 in float64 and
20 CPU cores, shared with other jobs. The GPU and CPU runs of step 4 give the
same per-source errors, bit for bit, on all three probes.

Set `OPENBLAS_NUM_THREADS=4` for CPU runs on a busy machine. With the default of
one BLAS thread per core the CPU run of step 4 took 3.6, 14 and 197 min, which
made the GPU look 1.7 to 2.8 times faster. With four threads the CPU needs
1.9, 5.6 and 168 min for the three probes, against 1.3, 5.5 and 85 min on the
GPU. The gain is small on the two smaller probes because the simulation and the
exact evaluation of step 4 are NumPy code; on the high probe the GPU is twice
as fast. Steps 1 to 3 are SciPy sparse solves and NumPy grids that stay on the
CPU. The article reports both settings.
Step 4 runs four fits side by side; `SVR_WORKERS` changes that.
The first step needs `colin27_v3.mat` from an MCX checkout.
