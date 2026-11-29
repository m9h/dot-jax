r"""Tangle step of the manuscript: turn committed result files into LaTeX.

    python paper/generate.py

Reads paper/results/*.json and writes, from data only:

  paper/generated_values.tex   \newcommand macros for every number in the text
  paper/generated_tables.tex   every table, as a macro holding a tabular
  paper/figures/*.pdf          every figure

paper.tex \input's the first two, so ``bash paper/build.sh`` reweaves the whole
manuscript from the result files and nothing in it is typed in by hand. The
result files come from

  results/svr.json            paper/svr_benchmark/07_export.py
  results/verification.json   paper/experiments/verification.py
  results/gpu_benchmark.json  paper/experiments/gpu_benchmark.py
  results/tests.json          paper/experiments/test_inventory.py

Needs only NumPy and Matplotlib; no JAX, no GPU, no caches.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIGS = HERE / "figures"
PROBES = ("sparse", "medium", "high")

# Numbers quoted in the text of Harmening, Boas and von Luhmann (2026); the
# crossings themselves travel with svr.json.
PUBLISHED = {"median_well": {"sparse": 10.3, "high": 6.6},     # mm, median-sensitivity sources
             "most_high": (2.2, 2.4),                          # mm, most sensitive sources
             "resolution_high": 29,                            # mm, effective resolution
             "gain_small": 8, "gain_large": 7}                 # mm, "up to"

# rule key in svr.json -> (macro stem, label in tables)
RULES = {
    "default (0.01, 0.1)": ("Default", r"Published defaults, $\lamone=0.01$, $\lamtwo=0.1$"),
    "rank rule, paper crossing (0.001 / 0.1)":
        ("RankPub", r"Rank rule, published crossing"),
    "rank rule, tuned": ("RankTuned", r"Rank rule, crossing and both $\lamtwo$ tuned"),
    "rank rule, tuned with lam1": ("RankLam", r"Rank rule, $\lamone$ tuned as well"),
    "per decile (lam1, lam2), grid": ("DecileGrid", r"$(\lamone,\lamtwo)$ per decile, grid search"),
    "per decile (lam1, lam2), gradient":
        ("DecileGrad", r"$(\lamone,\lamtwo)$ per decile, gradient"),
    "per decile curve, gradient": ("DecileCurve", r"Fitted curve per decile, gradient"),
    "global (lam1, lam2), grid": ("GlobalGrid", r"One $(\lamone,\lamtwo)$, grid search"),
    "global (lam1, lam2), gradient": ("GlobalGrad", r"One $(\lamone,\lamtwo)$, gradient"),
    "global curve, gradient": ("GlobalCurve", r"One fitted curve, gradient"),
    "oracle (lam1, lam2) per source (bound)":
        ("Oracle", r"Best $(\lamone,\lamtwo)$ per source, truth known"),
}
WITH_RANK = ["rank rule, paper crossing (0.001 / 0.1)", "rank rule, tuned",
             "rank rule, tuned with lam1", "per decile (lam1, lam2), grid",
             "per decile (lam1, lam2), gradient", "per decile curve, gradient"]
WITHOUT_RANK = ["default (0.01, 0.1)", "global (lam1, lam2), grid",
                "global (lam1, lam2), gradient", "global curve, gradient"]
BOUND = ["oracle (lam1, lam2) per source (bound)"]
PAIR_STEMS = {   # (first, second) -> macro stem
    ("per decile curve, gradient", "rank rule, paper crossing (0.001 / 0.1)"): "CurveVsPub",
    ("per decile curve, gradient", "rank rule, tuned with lam1"): "CurveVsRankLam",
    ("per decile curve, gradient", "per decile (lam1, lam2), grid"): "CurveVsGrid",
    ("per decile curve, gradient", "per decile (lam1, lam2), gradient"): "CurveVsPair",
    ("global (lam1, lam2), gradient", "global (lam1, lam2), grid"): "GlobalGradVsGrid",
    ("global curve, gradient", "global (lam1, lam2), gradient"): "GlobalCurveVsPair",
    ("global (lam1, lam2), gradient", "rank rule, paper crossing (0.001 / 0.1)"): "GlobalVsPub",
}


def load(name):
    with open(RES / name) as f:
        return json.load(f)


SVR, VER, GPU, TESTS, AGREE = (load(n) for n in ("svr.json", "verification.json", "gpu_benchmark.json",
                                                 "tests.json", "device_agreement.json"))

# ---- formatting -----------------------------------------------------------------------


def integer(x):
    return f"{int(x):,}".replace(",", "{,}")


def sci(x, digits=1):
    """7.1e-16 -> \\ensuremath{7.1\\times10^{-16}}"""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return rf"\ensuremath{{{mantissa}\times10^{{{int(exponent)}}}}}"


def signed(x, digits=2):
    return rf"\ensuremath{{{'+' if x >= 0 else '-'}{abs(x):.{digits}f}}}"


def interval(mean, lo, hi, digits=2):
    return rf"{signed(mean, digits)} ({signed(lo, digits)}, {signed(hi, digits)})"


def seconds(x):
    return f"{x:.4f}" if x < 0.01 else f"{x:.3f}" if x < 0.1 else f"{x:.2f}" if x < 10 else f"{x:.1f}"


V = []


def val(name, x):
    assert name.isalpha(), name          # TeX macro names are letters only
    V.append(rf"\newcommand{{\{name}}}{{{x}}}")


# ---- values: benchmark ----------------------------------------------------------------

head = SVR["head"]
val("headNodes", integer(head["nodes"]))
val("headElements", integer(head["elements"]))
val("headBrainNodes", integer(head["brain_nodes"]))
val("headParcels", integer(head["parcels"]))
first = SVR["probes"]["sparse"]
val("simSources", integer(first["grid"]["simulated_sources"]))
val("gridLamOne", first["grid"]["lam1"])
val("gridLamTwo", first["grid"]["lam2"])
val("selTrain", integer(first["selection"]["n_train"]))
val("selTest", integer(first["selection"]["n_test"]))
val("selParcels", first["selection"]["n_parcels"])
val("pubGainSmall", PUBLISHED["gain_small"])
val("pubGainLarge", PUBLISHED["gain_large"])
val("pubMedianWellSparse", PUBLISHED["median_well"]["sparse"])
val("pubMedianWellHigh", PUBLISHED["median_well"]["high"])
val("pubMostHigh", "{}--{}".format(*PUBLISHED["most_high"]))
val("pubResolutionHigh", PUBLISHED["resolution_high"])

shifts = []
for name in PROBES:
    p = SVR["probes"][name]
    c, sel = p["crossing"], p["selection"]
    val(f"{name}Sources", p["sources"])
    val(f"{name}Detectors", p["detectors"])
    val(f"{name}Channels", integer(p["channels"]))
    val(f"{name}Cross", f"{c['source']:.0f}")
    val(f"{name}CrossPub", c["paper_source"])
    val(f"{name}CrossCortex", f"{c['cortex']:.0f}")
    val(f"{name}CrossCortexPub", c["paper_cortex"])
    val(f"{name}GainSmall", f"{c['gain_small_typical']:.1f}")
    val(f"{name}GainSmallMax", f"{c['gain_small_largest']:.1f}")
    val(f"{name}GainLarge", f"{c['gain_large_largest']:.1f}")
    shifts.append(round(c["source"]) - c["paper_source"])
    d = p["default"]
    val(f"{name}DefaultWell", f"{d['median_peak_error']['median']['well']:.1f}")
    val(f"{name}DefaultModerate", f"{d['median_peak_error']['median']['moderate']:.1f}")
    val(f"{name}DefaultMost", f"{d['median_peak_error']['most']['well']:.1f}")
    val(f"{name}Resolution", f"{d['resolution_median']:.1f}")
    for key, (stem, _) in RULES.items():
        val(f"{name}{stem}Mean", f"{sel['rules'][key]['mean']:.1f}")
        val(f"{name}{stem}Median", f"{sel['rules'][key]['median']:.1f}")
    for pair in sel["pairs"]:
        stem = PAIR_STEMS[(pair["first"], pair["second"])]
        val(f"{name}{stem}", interval(pair["mean"], pair["lo"], pair["hi"]))
        val(f"{name}{stem}Gain", f"{-pair['mean']:.1f}")
    ch = sel["chosen"]
    val(f"{name}TunedCross", f"{ch['rank rule, tuned with lam1']['crossing']:.0f}")
    val(f"{name}GlobalLamOne", f"{ch['global (lam1, lam2), grid']['lam1']:.2g}")
    val(f"{name}GlobalLamTwo", sci(ch["global (lam1, lam2), grid"]["lam2"], 0))
    low = sel["rules"]["per decile curve, gradient"]["by_decile"]
    val(f"{name}LowDecileErr", f"{np.mean(low[:3]):.0f}")
    cpu, gpu = SVR["timings"]["cpu"][name], SVR["timings"]["gpu"][name]
    val(f"{name}CpuMin", f"{cpu['total_s'] / 60:.1f}")
    val(f"{name}GpuMin", f"{gpu['total_s'] / 60:.1f}")
    val(f"{name}Speedup", f"{cpu['total_s'] / gpu['total_s']:.1f}")
    cpu, gpu = (SVR["timings"].get(k, {}).get(name) for k in ("cpu4", "gpu4"))
    if cpu and gpu:                      # rerun with four BLAS threads on both devices
        val(f"{name}CpuTunedMin", f"{cpu['total_s'] / 60:.1f}")
        val(f"{name}GpuTunedMin", f"{gpu['total_s'] / 60:.1f}")
        val(f"{name}SpeedupTuned", f"{cpu['total_s'] / gpu['total_s']:.1f}")
val("crossShiftMin", min(shifts))
val("crossShiftMax", max(shifts))


def across(keys, deciles, what="by_decile"):
    """All values of the named rules in the given deciles, over the three probes."""
    return [SVR["probes"][n]["selection"]["rules"][k][what][d]
            for n in PROBES for k in keys for d in deciles]


top = across(["global (lam1, lam2), grid", "global (lam1, lam2), gradient"], (7, 8, 9))
val("globalTopLo", f"{min(top):.0f}")
val("globalTopHi", f"{max(top):.0f}")
top = across(["rank rule, paper crossing (0.001 / 0.1)"], (7, 8, 9))
val("rankPubTopLo", f"{min(top):.1f}")
val("rankPubTopHi", f"{max(top):.1f}")
unseen = across([k for k in RULES if k not in BOUND], (0, 1, 2))
val("unseenLo", f"{min(unseen):.0f}")
val("unseenHi", f"{max(unseen):.0f}")
chosen = {n: SVR["probes"][n]["selection"]["chosen"]["per decile (lam1, lam2), grid"]
          for n in PROBES}
middle = [chosen[n][d][0] for n in PROBES for d in (3, 4)]      # fourth and fifth decile
val("midLamOneLo", f"{min(middle):.2g}")
val("midLamOneHi", f"{max(middle):.2g}")
val("topLamOne", ", ".join(f"{chosen[n][9][0]:.2g}" for n in PROBES))
val("topLamTwo", ", ".join(f"{chosen[n][9][1]:.2g}" for n in PROBES))
val("lowLamTwo", sci(max(chosen[n][d][1] for n in PROBES for d in (0, 1, 2, 3)), 0))
val("benchGpuHours", f"{sum(SVR['timings']['gpu'][n]['total_s'] for n in PROBES) / 3600:.1f}")
val("regoptLines", len((HERE.parent / "src" / "dot_jax" / "regopt.py").read_text().splitlines()))

# ---- values: verification -------------------------------------------------------------

val("jaxVersion", VER["jax"])
val("verRedbird", sci(VER["redbirdpy"]["max_rel_diff"]))
val("verRedbirdNodes", integer(VER["redbirdpy"]["nodes"]))
val("verDirect", sci(VER["solvers"]["direct_vs_dense"]))
val("verCg", sci(VER["solvers"]["cg_vs_dense"]))
jac = VER["jacobian"]
val("verFdFull", sci(max(j["fd_max_rel_err_full"] for j in jac)))
val("verFdAbs", sci(max(j["fd_max_rel_err_absorption"] for j in jac)))
val("jacElementsFine", integer(jac[-1]["elements"]))
val("jacNodesFine", integer(jac[-1]["nodes"]))
val("jacSecondsFine", f"{jac[-1]['jacrev_seconds']:.0f}")
for tag, j in zip(("Coarse", "Mid", "Fine"), jac):
    val(f"adjRow{tag}", f"{100 * j['adjoint_rel_l2_median']:.0f}")
    val(f"adjTotal{tag}", f"{100 * j['adjoint_total_rel_diff_max']:.0f}")
    val(f"dTerm{tag}", f"{100 * j['diffusion_term_rel_median']:.1f}")
td = VER["time_domain"]
ok = [t for t in td if t["finite"]]
ratios = [r for t in ok for r in t["m0_over_cw"]]
val("tdRatioLo", f"{min(ratios):.3f}")
val("tdRatioHi", f"{max(ratios):.3f}")
val("tdStepPs", f"{td[0]['step_ps']:.0f}")
for tag, t in zip(("Coarse", "Fine"), td):
    val(f"tdSpacing{tag}", f"{t['dx']:g}")
    val(f"tdNodes{tag}", integer(t["nodes"]))
    val(f"tdProduct{tag}", f"{t['step_times_rate']:.1f}")
    val(f"tdFinite{tag}", "finite" if t["finite"] else "not finite")
ana = VER["analytical"]["meshes"]
for tag, m in zip(("Coarse", "Mid", "Fine"), ana):
    err = 100 * np.abs(m["rel_err"])
    val(f"anaSpacing{tag}", f"{m['dx']:g}")
    val(f"anaNodes{tag}", integer(m["nodes"]))
    val(f"anaErrMin{tag}", f"{err.min():.0f}")
    val(f"anaErrMax{tag}", f"{err.max():.0f}")
grid = VER["delaunay_grid"]
val("gridNodes", integer(grid["nodes"]))
val("gridTrueFaces", integer(grid["true_boundary_faces"]))
val("gridDelaunayFaces", integer(grid["delaunay_boundary_faces"]))
atlas = VER["atlas_mesh"]
for tag, a in zip(("Small", "Mid", "Large"), atlas):
    val(f"atlasNodes{tag}", integer(a["nodes"]))
    val(f"atlasFaces{tag}", integer(a["boundary_faces"]))
    val(f"atlasDeep{tag}", integer(a["deeper_than_5mm"]))
    val(f"atlasDeepPct{tag}", f"{100 * a['deeper_than_5mm'] / a['boundary_faces']:.0f}")

# ---- values: performance, tests, code -------------------------------------------------

val("cholSize", integer(GPU["cpu"]["cholesky"]["n"]))
val("cholCpu", seconds(GPU["cpu"]["cholesky"]["seconds"]))
val("cholGpu", seconds(GPU["gpu"]["cholesky"]["seconds"]))
val("cholSpeedup", f"{GPU['cpu']['cholesky']['seconds'] / GPU['gpu']['cholesky']['seconds']:.1f}")
val("cholAllCores", seconds(GPU["cpu_all_cores"]["cholesky"]["seconds"]))
threads = sorted(int(n) for n in GPU["cpu_by_threads"])
val("benchThreads", ", ".join(map(str, threads[:-1])) + f" and {threads[-1]}")
best_threads = ({r[k] for r in GPU["cpu"]["forward"] for k in ("forward_threads", "jacobian_threads")}
                | {GPU["cpu"]["cholesky"]["threads"]})
assert len(best_threads) == 1, best_threads      # the text says one setting was fastest throughout
val("benchBestThreads", best_threads.pop())
val("benchCores", GPU["cores"])
val("benchLoad", f"{GPU['load_average']:.0f}")
penalty = [a[k] / c[k] for c, a in zip(GPU["cpu"]["forward"], GPU["cpu_all_cores"]["forward"])
           for k in ("forward_s", "jacobian_s")]
val("allCoresSlowLo", f"{min(penalty):.1f}")
val("allCoresSlowHi", f"{max(penalty):.0f}")
fine_c, fine_g = GPU["cpu"]["forward"][-1], GPU["gpu"]["forward"][-1]
coarse_c, coarse_g = GPU["cpu"]["forward"][0], GPU["gpu"]["forward"][0]
val("benchNodesFine", integer(fine_c["nodes"]))
val("benchElementsFine", integer(fine_c["elements"]))
val("benchNodesCoarse", integer(coarse_c["nodes"]))
val("fwdSpeedupFine", f"{fine_c['forward_s'] / fine_g['forward_s']:.1f}")
val("jacSpeedupFine", f"{fine_c['jacobian_s'] / fine_g['jacobian_s']:.1f}")
mid = [(c, g) for c, g in zip(GPU["cpu"]["forward"], GPU["gpu"]["forward"])][1:]
val("fwdSpeedupLo", f"{min(c['forward_s'] / g['forward_s'] for c, g in mid):.1f}")
val("fwdSpeedupHi", f"{max(c['forward_s'] / g['forward_s'] for c, g in mid):.1f}")
val("jacSpeedupLo", f"{min(c['jacobian_s'] / g['jacobian_s'] for c, g in mid):.1f}")
val("jacSpeedupHi", f"{max(c['jacobian_s'] / g['jacobian_s'] for c, g in mid):.1f}")
val("benchNodesSecond", integer(mid[0][0]["nodes"]))
gains = ([c[k] / g[k] for c, g in mid for k in ("forward_s", "jacobian_s")]
         + [GPU["cpu"]["cholesky"]["seconds"] / GPU["gpu"]["cholesky"]["seconds"]])
val("gpuGainLo", f"{min(gains):.1f}")
val("gpuGainHi", f"{max(gains):.1f}")
val("jacGpuFine", seconds(fine_g["jacobian_s"]))
val("jacCpuFine", seconds(fine_c["jacobian_s"]))
val("fwdRatioCoarse", f"{coarse_g['forward_s'] / coarse_c['forward_s']:.1f}")
compared = [q for pair in AGREE["pairs"].values() for q in pair.values()]
assert all(q["differing"] == 0 for q in compared)      # the text says the runs are identical
val("deviceEntries", integer(max(q["entries"] for q in compared)))
val("testsCollected", TESTS["collected"])
val("testsPassed", TESTS["passed"])
val("testsSkipped", TESTS["skipped"])
val("testsFailed", TESTS["failed"])
val("testFiles", len(TESTS["files"]))
modules = [p for p in sorted((HERE.parent / "src" / "dot_jax").glob("*.py"))
           if not p.name.startswith("_")]
val("srcModules", len(modules))
val("srcLines", integer(sum(len(p.read_text().splitlines()) for p in modules)))

(HERE / "generated_values.tex").write_text(
    "% AUTO-GENERATED by paper/generate.py -- do not edit by hand.\n" + "\n".join(V) + "\n")

# ---- tables ---------------------------------------------------------------------------


def table(name, spec, header, rows):
    body = "\n".join(rows)
    return (rf"\newcommand{{\{name}}}{{\begin{{tabular}}{{{spec}}}" "\n" r"\toprule" "\n"
            + header + "\n" r"\midrule" "\n" + body + "\n" r"\bottomrule" "\n" r"\end{tabular}}")


def verification_table():
    s, r = VER["solvers"], VER["redbirdpy"]
    rows = [
        rf"System matrix & redbirdpy \texttt{{femlhs}} & largest relative entry difference & {sci(r['max_rel_diff'])} \\",
        rf"Detector values & dense LU against sparse direct & largest relative difference & {sci(s['direct_vs_dense'])} \\",
        rf"Detector values & dense LU against conjugate gradients & largest relative difference & {sci(s['cg_vs_dense'])} \\",
        rf"Jacobian, full model & central differences & largest relative error, three meshes & {sci(max(j['fd_max_rel_err_full'] for j in jac))} \\",
        rf"Jacobian, $D$ fixed & central differences & largest relative error, three meshes & {sci(max(j['fd_max_rel_err_absorption'] for j in jac))} \\",
        rf"Time-domain zeroth moment & half the CW detector value & ratio, {td[0]['dx']:g}\,mm mesh & {min(ratios):.3f}--{max(ratios):.3f} \\",
    ]
    return table("verificationTable", "llll", r"Quantity & Reference & Measure & Result \\", rows)


def convergence_table():
    rho = VER["analytical"]["rho"]
    header = (r"Spacing (mm) & Nodes & Elements & "
              + " & ".join(rf"$\rho={r:g}$" for r in rho) + r" \\")
    rows = [rf"{m['dx']:g} & {integer(m['nodes'])} & {integer(m['elements'])} & "
            + " & ".join(f"{100 * e:.1f}" for e in m["rel_err"]) + r" \\" for m in ana]
    return table("convergenceTable", "rrr" + "r" * len(rho), header, rows)


def jacobian_table():
    header = (r" & & & AD against & \multicolumn{2}{c}{Adjoint formula against AD (\%)} & \\" "\n"
              r"\cmidrule(lr){5-6}" "\n"
              r"Spacing (mm) & Nodes & Elements & differences & row, median & total, largest & $D$ term (\%) \\")
    rows = [rf"{j['dx']:g} & {integer(j['nodes'])} & {integer(j['elements'])} & "
            rf"{sci(j['fd_max_rel_err_full'])} & {100 * j['adjoint_rel_l2_median']:.0f} & "
            rf"{100 * j['adjoint_total_rel_diff_max']:.0f} & {100 * j['diffusion_term_rel_median']:.1f} \\"
            for j in jac]
    return table("jacobianTable", "rrrcrrr", header, rows)


def probe_table():
    header = (r" & & & & \multicolumn{3}{c}{Channel length (mm)} \\" "\n" r"\cmidrule(lr){5-7}" "\n"
              r"Probe & Sources & Detectors & Channels & shortest & median & longest \\")
    rows = []
    for name in PROBES:
        p = SVR["probes"][name]
        c = p["layout"]["channel_mm"]
        rows.append(rf"{name} & {p['sources']} & {p['detectors']} & {integer(p['channels'])} & "
                    rf"{c['min']:.1f} & {c['median']:.1f} & {c['max']:.1f} \\")
    return table("probeTable", "lrrrrrr", header, rows)


def crossing_table():
    header = (r" & \multicolumn{2}{c}{Among sources} & \multicolumn{2}{c}{Reached cortex} & "
              r"\multicolumn{2}{c}{Small $\lamtwo$, below} & Large $\lamtwo$, above \\" "\n"
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}" "\n"
              r"Probe & here & published & here & published & typical & largest & largest \\")
    rows = []
    for name in PROBES:
        c = SVR["probes"][name]["crossing"]
        rows.append(rf"{name} & {c['source']:.0f} & {c['paper_source']} & {c['cortex']:.0f} & "
                    rf"{c['paper_cortex']} & {c['gain_small_typical']:.1f} & "
                    rf"{c['gain_small_largest']:.1f} & {c['gain_large_largest']:.1f} \\")
    return table("crossingTable", "lrrrrrrr", header, rows)


def selection_table():
    header = (r" & \multicolumn{2}{c}{sparse} & \multicolumn{2}{c}{medium} & "
              r"\multicolumn{2}{c}{high} \\" "\n"
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
              r"Rule & mean & median & mean & median & mean & median \\")

    def block(title, keys):
        out = [rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\"]
        for key in keys:
            cells = []
            for name in PROBES:
                r = SVR["probes"][name]["selection"]["rules"][key]
                cells += [f"{r['mean']:.1f}", f"{r['median']:.1f}"]
            out.append(rf"\quad {RULES[key][1]} & " + " & ".join(cells) + r" \\")
        return out

    rows = (block("Uses the sensitivity rank of the source", WITH_RANK) + [r"\addlinespace"]
            + block("Uses no knowledge of the source", WITHOUT_RANK) + [r"\addlinespace"]
            + block("Lower bound", BOUND))
    return table("selectionTable", "lrrrrrr", header, rows)


def pairs_table():
    short = {"per decile curve, gradient": "Fitted curve per decile",
             "rank rule, paper crossing (0.001 / 0.1)": "published rank rule",
             "rank rule, tuned with lam1": r"rank rule with $\lamone$ tuned",
             "per decile (lam1, lam2), grid": r"$(\lamone,\lamtwo)$ per decile, grid",
             "per decile (lam1, lam2), gradient": r"$(\lamone,\lamtwo)$ per decile, gradient",
             "global (lam1, lam2), gradient": r"One $(\lamone,\lamtwo)$, gradient",
             "global (lam1, lam2), grid": r"one $(\lamone,\lamtwo)$, grid",
             "global curve, gradient": "One fitted curve"}
    lower = {k: v[0].lower() + v[1:] if not v.startswith("$") else v for k, v in short.items()}
    rows = []
    for i in range(len(SVR["probes"]["sparse"]["selection"]["pairs"])):
        pair = SVR["probes"]["sparse"]["selection"]["pairs"][i]
        a, b = pair["first"], pair["second"]
        label = short[a][0].upper() + short[a][1:] if not short[a].startswith("$") else short[a]
        cells = []
        for name in PROBES:
            q = SVR["probes"][name]["selection"]["pairs"][i]
            assert (q["first"], q["second"]) == (a, b)
            cells.append(interval(q["mean"], q["lo"], q["hi"], 1))
        rows.append(rf"{label} & {lower[b]} & " + " & ".join(cells) + r" \\")
    return table("pairsTable", "llrrr", r"Rule & minus & sparse & medium & high \\", rows)


def timing_table():
    header = (rf" & & \multicolumn{{3}}{{c}}{{{GPU['cores']} BLAS threads}} & "
              r"\multicolumn{3}{c}{4 BLAS threads} \\" "\n"
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
              r"Probe & Channels & CPU & GPU & ratio & CPU & GPU & ratio \\")
    rows = []
    for name in PROBES:
        cells = []
        for c, g in (("cpu", "gpu"), ("cpu4", "gpu4")):
            cpu, gpu = (SVR["timings"].get(k, {}).get(name) for k in (c, g))
            cells += ([f"{cpu['total_s'] / 60:.1f}", f"{gpu['total_s'] / 60:.1f}",
                       f"{cpu['total_s'] / gpu['total_s']:.1f}"] if cpu and gpu else ["--"] * 3)
        rows.append(rf"{name} & {integer(SVR['probes'][name]['channels'])} & "
                    + " & ".join(cells) + r" \\")
    return table("timingTable", "lrrrrrrr", header, rows)


def gpu_table():
    header = (r" & & & \multicolumn{3}{c}{Forward solve (s)} & \multicolumn{3}{c}{Jacobian (s)} \\" "\n"
              r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}" "\n"
              r"Spacing (mm) & Nodes & Elements & CPU & GPU & ratio & CPU & GPU & ratio \\")
    rows = []
    for c, g in zip(GPU["cpu"]["forward"], GPU["gpu"]["forward"]):
        assert c["nodes"] == g["nodes"]
        rows.append(rf"{c['dx']:g} & {integer(c['nodes'])} & {integer(c['elements'])} & "
                    rf"{seconds(c['forward_s'])} & {seconds(g['forward_s'])} & "
                    rf"{c['forward_s'] / g['forward_s']:.1f} & {seconds(c['jacobian_s'])} & "
                    rf"{seconds(g['jacobian_s'])} & {c['jacobian_s'] / g['jacobian_s']:.1f} \\")
    return table("gpuTable", "rrrrrrrrr", header, rows)


def test_table():
    items = [(name.removeprefix("test_"), c.get("passed", 0), c.get("skipped", 0))
             for name, c in TESTS["files"].items()]
    half = (len(items) + 1) // 2
    rows = []
    for i in range(half):
        left = items[i]
        right = items[i + half] if i + half < len(items) else None
        cell = lambda t: rf"\texttt{{{t[0].replace('_', chr(92) + '_')}}} & {t[1]} & {t[2]}"  # noqa: E731
        rows.append(cell(left) + " & " + (cell(right) if right else " & & ") + r" \\")
    header = r"Test file & passed & skipped & Test file & passed & skipped \\"
    return table("testTable", "lrr@{\\qquad}lrr", header, rows)


(HERE / "generated_tables.tex").write_text(
    "% AUTO-GENERATED by paper/generate.py -- do not edit by hand.\n" + "\n".join(
        fn() for fn in (verification_table, convergence_table, jacobian_table, probe_table,
                        crossing_table, selection_table, pairs_table, timing_table, gpu_table,
                        test_table)) + "\n")

# ---- figures --------------------------------------------------------------------------

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]       # fixed order, validated
WIDTH = 6.5                                                 # text width in inches

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",   # ships with Matplotlib
    "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})
LINE = dict(lw=2, solid_capstyle="round", solid_joinstyle="round")
MARK = dict(ms=5.5, mec=SURFACE, mew=1.0)


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


def fig_convergence():
    a = VER["analytical"]
    rho, exact = np.array(a["rho"]), np.array(a["exact"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    left.plot(rho, exact, color=INK, lw=1.2, ls=(0, (4, 2)), label="analytical")
    for m, color, marker in zip(a["meshes"], SERIES, "os^"):
        label = f"FEM, {m['dx']:g} mm"
        left.plot(rho, exact * (1 + np.array(m["rel_err"])), color=color, marker=marker,
                  label=label, **LINE, **MARK)
        right.plot(rho, 100 * np.abs(m["rel_err"]), color=color, marker=marker, label=label,
                   **LINE, **MARK)
    left.set_yscale("log")
    left.minorticks_off()
    left.set_title("Fluence at the surface")
    left.set_ylabel("fluence (mm$^{-2}$, unit source)")
    right.set_title("Shortfall of the FEM solution")
    right.set_ylabel("relative error (%)")
    right.set_ylim(0, None)
    for ax in (left, right):
        ax.set_xlabel("distance from the source (mm)")
        ax.set_xticks(rho)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, labelcolor=INK,
               handlelength=2.2, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "convergence")


def fig_probes():
    outline = np.array(SVR["head"]["outline_top_mm"])
    outline = np.vstack([outline, outline[:1]])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    for ax, name in zip(axes, PROBES):
        p = SVR["probes"][name]
        src, det = np.array(p["layout"]["sources_mm"]), np.array(p["layout"]["detectors_mm"])
        size = {"sparse": 20, "medium": 13, "high": 7}[name]
        ax.plot(outline[:, 0], outline[:, 1], color=MUTED, lw=0.8)
        ax.scatter(det[:, 0], det[:, 1], s=size, marker="s", color=SERIES[1], lw=0,
                   label="detector")
        ax.scatter(src[:, 0], src[:, 1], s=size, marker="o", color=SERIES[0], lw=0,
                   label="source")
        ax.set_title(f"{name} probe")
        ax.set_aspect("equal")
        ax.axis("off")
    x0, y0 = outline[:, 0].min(), outline[:, 1].min() - 12
    axes[0].plot([x0, x0 + 50], [y0, y0], color=MUTED, lw=1.2)
    axes[0].text(x0 + 25, y0 - 4, "50 mm", ha="center", va="top", color=MUTED, fontsize=8)
    axes[0].text(0.5 * (outline[:, 0].min() + outline[:, 0].max()), outline[:, 1].max() + 4,
                 "anterior", ha="center", va="bottom", color=MUTED, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2, frameon=False,
               labelcolor=INK, markerscale=1.6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "probes")


def fig_crossing():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.5), sharey=True)
    for ax, name in zip(axes, PROBES):
        c = SVR["probes"][name]["crossing"]
        ax.axhline(0.0, color=MUTED, lw=0.8)
        ax.axvline(c["paper_source"], color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.plot(c["percentile"], c["difference_mm"], color=SERIES[0], **LINE)
        ax.plot([c["source"]], [0.0], marker="o", color=SERIES[0], ms=6, mec=SURFACE, mew=1.2)
        ax.set_title(f"{name}: {c['source']:.0f}, published {c['paper_source']}")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("difference in error (mm)")
    axes[1].set_xlabel("sensitivity percentile of the source")
    fig.tight_layout()
    save(fig, "crossing")


def fig_selection():
    shown = [("default (0.01, 0.1)", "published defaults", "o"),
             ("rank rule, paper crossing (0.001 / 0.1)", "published rank rule", "s"),
             ("per decile (lam1, lam2), grid", "per decile, grid search", "^"),
             ("per decile curve, gradient", "per decile, fitted curve", "D")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.9), sharey=True)
    for ax, name in zip(axes, PROBES):
        rules = SVR["probes"][name]["selection"]["rules"]
        for (key, label, marker), color in zip(shown, SERIES):
            ax.plot(np.arange(1, 11), rules[key]["by_decile"], color=color, marker=marker,
                    label=label, **LINE, **MARK)
        ax.set_yscale("log")
        ticks = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
        ax.set_yticks(ticks, labels=[f"{t:g}" for t in ticks])
        ax.set_ylim(0.15, 130)
        ax.minorticks_off()
        ax.set_xticks(range(1, 11))
        ax.set_title(f"{name} probe")
    axes[1].set_xlabel("sensitivity decile of the source")
    axes[0].set_ylabel("held-out mean error (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, labelcolor=INK,
               handlelength=1.8, columnspacing=1.2, handletextpad=0.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "selection")


for figure in (fig_convergence, fig_probes, fig_crossing, fig_selection):
    figure()
print(f"wrote {len(V)} values, 10 tables and 4 figures")
