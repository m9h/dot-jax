"""CPU against GPU timings for the differentiable parts of dot-jax.

    uv run --no-sync python paper/experiments/gpu_benchmark.py

Runs the same workload once per device in a fresh process (``JAX_PLATFORMS``
selects the device) and writes paper/results/gpu_benchmark.json. Two workloads,
both in float64:

  forward    the dense continuous-wave forward solve on a homogeneous slab and
             its reverse-mode Jacobian with respect to the absorption of every
             element, at four mesh sizes
  cholesky   one Cholesky solve of a 4404 x 4404 system, the size of the
             regularised normal equations of the high-density probe

Compilation is excluded: each function is called once to compile and then
timed three times; the fastest call is reported.

The CPU workload is run once per BLAS thread count in ``THREADS`` and the
fastest setting is kept for each entry (key ``cpu``, with the thread count that
won). On a machine that other jobs share, the default of one thread per core
can be far slower than a smaller count, so a single default run would flatter
the GPU. The run with all cores is kept under ``cpu_all_cores`` and the load
average at the start under ``load_average``.

    ... gpu_benchmark.py --cpu-only     keep the stored GPU timings, redo the CPU
"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "gpu_benchmark.json")
SIZES = (5.0, 2.5, 2.0, 1.6)        # node spacing (mm) of a 40 x 40 x 30 mm slab
THREADS = (1, 4, 8, os.cpu_count())  # BLAS thread counts tried on the CPU


def best(fn, repeats=3):
    fn()                                           # compile
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def worker():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, HERE)
    from verification import MUA, MUSP, N_IN, N_OUT, optodes, slab

    from dot_jax.forward import forward_cw

    out = {"device": str(jax.devices()[0]), "forward": []}
    for dx in SIZES:
        mesh, (src, det) = slab((40.0, 40.0, 30.0), dx), optodes()
        mua0 = jnp.full((mesh.ne,), MUA)

        @jax.jit
        def detvals(mua):
            return forward_cw(mesh, mua, MUSP, src, det, N_IN, N_OUT).detval.ravel()

        jac = jax.jit(jax.jacrev(detvals))
        row = {"dx": dx, "nodes": int(mesh.nn), "elements": int(mesh.ne),
               "forward_s": best(lambda: detvals(mua0).block_until_ready()),
               "jacobian_s": best(lambda: jac(mua0).block_until_ready())}
        out["forward"].append(row)
        print(row, file=sys.stderr, flush=True)

    n = 4404
    key = jax.random.PRNGKey(0)
    X = jax.random.normal(key, (n, n))
    S = X @ X.T / n + jnp.eye(n)
    b = jax.random.normal(key, (n, 64))
    solve = jax.jit(lambda S, b: jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(S), b))
    out["cholesky"] = {"n": n, "seconds": best(lambda: solve(S, b).block_until_ready())}
    print(json.dumps(out))


def main():
    if "--worker" in sys.argv:
        return worker()
    def run(platform, threads=None):
        env = dict(os.environ, JAX_PLATFORMS=platform)
        if threads is not None:
            env.update(OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
        done = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker"], env=env,
                              capture_output=True, text=True, check=True)
        return json.loads(done.stdout.strip().splitlines()[-1])

    result = {"load_average": round(os.getloadavg()[0], 1), "cores": os.cpu_count()}
    if "--cpu-only" in sys.argv:
        with open(OUT) as f:
            result["gpu"] = json.load(f)["gpu"]
    else:
        result["gpu"] = run("cuda")
        print("gpu", result["gpu"], flush=True)

    runs = {}
    for threads in THREADS:
        runs[threads] = run("cpu", threads)
        print("cpu", threads, runs[threads], flush=True)

    def fastest(pick):
        threads = min(THREADS, key=lambda n: pick(runs[n]))
        return pick(runs[threads]), threads

    cpu = {"device": runs[THREADS[0]]["device"], "forward": []}
    for i, row in enumerate(runs[THREADS[0]]["forward"]):
        entry = {k: row[k] for k in ("dx", "nodes", "elements")}
        for key in ("forward_s", "jacobian_s"):
            entry[key], entry[key.replace("_s", "_threads")] = fastest(lambda r: r["forward"][i][key])
        cpu["forward"].append(entry)
    seconds, threads = fastest(lambda r: r["cholesky"]["seconds"])
    cpu["cholesky"] = {"n": runs[THREADS[0]]["cholesky"]["n"], "seconds": seconds, "threads": threads}
    result["cpu"] = cpu
    result["cpu_all_cores"] = runs[THREADS[-1]]
    result["cpu_by_threads"] = {str(n): r for n, r in runs.items()}
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
