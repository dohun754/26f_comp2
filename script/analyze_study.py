#!/usr/bin/env python3
"""Performance model and summary tables for the study runs (standard library only).

Usage: python3 -I script/analyze_study.py <study_dir> <bench_dir> <out_dir> [unpadded]
  study_dir  results of script/run_study.sh (+ prof/ from run_profile_study.sh),
             or the medians of the Step 13 repeats (analyze_step13.py)
  bench_dir  results of script/run_bench.sh on the same GPU (bench_ksweep.csv)
  out_dir    .dat files for the figures
  unpadded   the runs are from Step 5 on, where the default row stride is
             unpadded and tune 8 pads it (data/step4plus: the reverse)
Markdown tables go to stdout.

Model (TITAN RTX, column-major m = n = 8192):
  split   = (16 (mk + kn) + S (mp + np) kp) / BW        exponents + slicing
  v2 gemm = sum over GEMM calls of 2 mp np K / R(K)      R(K): cuBLAS INT8 rate
  v2 acc  = (12 + 20 (calls - 1)) mn / BW                INT32 read, FP64 read+write
  v3, v4  = a + b k fitted per variant (a: per-call cost, b: 2 mp np N / R_eff)
"""
import builtins
import csv
import math
import os
import re
import sys
from collections import defaultdict

STUDY, BENCH, OUT = sys.argv[1:4]
UNPADDED = sys.argv[4:5] == ["unpadded"]
os.makedirs(OUT, exist_ok=True)
KMAX = 133143


# Variants: the recorded data call them v1 ... v6 (oz_v1 ... in the output of
# ozgemm acc and perf); the drivers now print their names (fused-8:8 for v4:8,
# fused-8 for oz_v4). Rows are read with the identifiers; the tables printed
# here show the names.
VARIANTS = ("pairwise", "levelwise", "fused-7", "fused-8", "fused-crt", "hybrid")
SHOWN = ("Pairwise", "Levelwise", "Fused-7", "Fused-8", "Fused-CRT", "Hybrid")


def ident(m):
    """Method label of the drivers -> identifier of the recorded data."""
    x = re.fullmatch(r"(%s)(-b8)?(:.*)?" % "|".join(VARIANTS), m)
    if not x:
        return m
    v = f"v{VARIANTS.index(x[1]) + 1}{'b8' if x[2] else ''}"
    return v + x[3] if x[3] else "oz_" + v


def print(*args, **kw):
    """builtins.print with the identifiers v1 ... v6 replaced by the names."""
    named = (re.sub(r"\b(?:oz_)?v([1-6])(b8)?\b",
                    lambda x: SHOWN[int(x[1]) - 1] + ("-b8" if x[2] else ""), str(a)) for a in args)
    builtins.print(*named, **kw)


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.startswith("#")]
    out, head = [], None
    for r in csv.reader(lines):
        if head is None or r[0] in ("method", "kind"):
            head = r
            continue
        d = dict(zip(head, r))
        if "method" in d:
            d["method"] = ident(d["method"])
        out.append(d)
    return out


def write(name, cols, data):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(" ".join(cols) + "\n")
        for d in data:
            f.write(" ".join(str(x) for x in d) + "\n")


def up(x, r=64):
    return (x + r - 1) // r * r


# ---------------------------------------------------------------- inputs
ks = sorted((int(r["k"]), float(r["tflops"]) * 1e12)
            for r in rows(os.path.join(BENCH, "bench_ksweep.csv")) if r["kind"] == "igemm_tn")


def rate(K):
    """cuBLAS INT8 TN rate at m = n = 8192 and inner dimension K (log-linear)."""
    if K <= ks[0][0]:
        return ks[0][1] * K / ks[0][0]  # below the table: launch-bound, scale down
    for (k0, r0), (k1, r1) in zip(ks, ks[1:]):
        if K <= k1:
            w = math.log(K / k0) / math.log(k1 / k0)
            return r0 + w * (r1 - r0)
    return ks[-1][1]


xfer = rows(os.path.join(STUDY, "xfer.csv"))
BW = max(float(r["d2d_gbs"]) for r in xfer) * 1e9 if xfer else 557e9


def v2_model(m, n, k, S):
    mp, np_, kp = up(m), up(n), up(k)
    gmax = max(1, KMAX // kp)
    gemm, calls = 0.0, 0
    for lvl in range(S + 1, 1, -1):
        for s0 in range(1, lvl, gmax):
            g = min(gmax, lvl - s0)
            gemm += 2.0 * mp * np_ * g * kp / rate(g * kp)
            calls += 1
    acc = (12 + 20 * (calls - 1)) * m * n / BW
    split = (16.0 * (m * k + k * n) + S * (mp + np_) * kp) / BW
    return split, gemm, acc


def perf(name):
    return rows(os.path.join(STUDY, name))


# ---------------------------------------------------------------- model check
print(f"## Model inputs\n\nBW (device copy) = {BW / 1e9:.0f} GB/s; "
      f"R(K) from bench_ksweep, {ks[0][0]} <= K <= {ks[-1][0]}\n")
print("## v2 model versus measurement (m = n = 8192, ms)\n")
print("| case | split meas/model | INT8 GEMM meas/model | accumulation meas/model | total meas/model |")
print("|---|---|---|---|---|")
mod = []
for name, key in (("perf_slices.csv", "S"), ("perf_k.csv", "k")):
    for r in perf(name):
        if r["method"] != "oz_v2" or int(r["n"]) != 8192:
            continue
        m, n, k, S = int(r["m"]), int(r["n"]), int(r["k"]), int(r["S"])
        sp, gm, ac = v2_model(m, n, k, S)
        t, ts, tp, tg = (float(r[x]) for x in ("seconds", "split_s", "products_s", "gemm_s"))
        print(f"| {key}={r[key]} | {1e3*ts:.2f} / {1e3*sp:.2f} | {1e3*tg:.1f} / {1e3*gm:.1f} | "
              f"{1e3*(tp-tg):.1f} / {1e3*ac:.1f} | {1e3*t:.1f} / {1e3*(sp+gm+ac):.1f} |")
        mod.append((key, int(r[key]), 1e3 * t, 1e3 * (sp + gm + ac)))
write("model_v2_S.dat", ["S", "meas", "model"], sorted((x, a, b) for kk, x, a, b in mod if kk == "S"))
write("model_v2_k.dat", ["k", "meas", "model"], sorted((x, a, b) for kk, x, a, b in mod if kk == "k"))

# ---------------------------------------------------------------- fused fit
print("\n## Fused kernels: products time = a + b k (m = n = 8192, S = 8)\n")
print("| variant | a (ms per call) | effective INT8 rate (TOPS) | share of a at k = 8192 |")
print("|---|---|---|---|")
fits = {}
pk = defaultdict(list)
for r in perf("perf_k.csv"):
    if r["method"] in ("oz_v3", "oz_v4"):
        pk[r["method"]].append((int(r["k"]), float(r["products_s"])))
for meth, pts in sorted(pk.items()):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - xm) * (y - ym) for x, y in pts) / sum((x - xm) ** 2 for x in xs)
    a = ym - b * xm
    reff = 2.0 * 8192 * 8192 * 36 / b
    fits[meth] = (a, b)
    print(f"| {meth[3:]} | {1e3*a:.2f} | {reff/1e12:.0f} | {a/(a+b*8192)*100:.1f}% |")
grid = [256 * 2 ** (i / 4) for i in range(0, 21)]
write("model_k.dat", ["k", "v2", "v3", "v4"],
      [(round(k), 2.0 * 8192 * 8192 * k / sum(v2_model(8192, 8192, round(k), 8)) / 1e12,
        *(2.0 * 8192 * 8192 * k / (fits[m][0] + fits[m][1] * k) / 1e12 if m in fits else 0
          for m in ("oz_v3", "oz_v4"))) for k in grid])
print("\nFP64 epilogue estimate per call (8192^2 outputs, 2 FP64 ops/clk/SM, 72 SMs, 1.77 GHz):")
for meth, ops in (("v3", 2 * 8 + 6), ("v4", 6)):
    t = 8192 * 8192 * ops / (2 * 72 * 1.77e9)
    print(f"- {meth}: about {ops} FP64 instructions per output -> {1e3*t:.1f} ms")

# ---------------------------------------------------------------- throughput tables
def table(name, key, title):
    by = defaultdict(dict)
    for r in perf(name):
        by[int(r[key])][(r["method"], int(r["S"]))] = float(r["tflops"])
    if not by:
        return
    cols = sorted({c for d in by.values() for c in d if c[0] != "dgemm"}, key=lambda c: (c[1], c[0]))
    print(f"\n## {title}\n")
    print(f"| {key} | DGEMM | " + " | ".join(f"{c[0][3:]} S={c[1]}" for c in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for x in sorted(by):
        dg = by[x].get(("dgemm", 0), float("nan"))
        print(f"| {x} | {dg:.3f} | " + " | ".join(f"{by[x].get(c, float('nan')):.2f}" for c in cols) + " |")
    for c in cols:
        write(f"st_{name[:-4]}_{c[0][3:]}_S{c[1]}.dat", [key, "tflops"],
              sorted((x, by[x][c]) for x in by if c in by[x]))


table("perf_sizes.csv", "n", "Throughput versus n (TFLOPS, FP64-equivalent)")
table("perf_k.csv", "k", "Throughput versus k (m = n = 8192)")

print("\n## Throughput versus S (n = 8192) with the ideal R_INT8 / (S(S+1)/2)\n")
by = defaultdict(dict)
for r in perf("perf_slices.csv"):
    by[int(r["S"])][r["method"]] = float(r["tflops"])
peak = max(r for _, r in ks)
print("| S | pairs | ideal | v2 | v3 | v4 |")
print("|---|---|---|---|---|---|")
for S in sorted(by):
    if S == 0:
        continue
    N = S * (S + 1) // 2
    print(f"| {S} | {N} | {peak/1e12/N:.2f} | " +
          " | ".join(f"{by[S].get(m, float('nan')):.2f}" for m in ("oz_v2", "oz_v3", "oz_v4")) + " |")
for m in ("oz_v2", "oz_v3", "oz_v4"):
    write(f"st_S_{m[3:]}.dat", ["S", "tflops"], sorted((S, by[S][m]) for S in by if m in by[S]))
write("st_S_ideal.dat", ["S", "tflops"], [(S, peak / 1e12 / (S * (S + 1) // 2)) for S in range(4, 11)])

shapes = perf("perf_shapes.csv")
shp = defaultdict(dict)
for r in shapes + [r for r in perf("perf_slices.csv") if int(r["S"]) >= 9]:
    shp[(r["method"], int(r["S"]))][int(r.get("tune", 0) or 0)] = float(r["tflops"])
if shapes:
    print("\n## Kernel shapes for S >= 9 (n = 8192, TFLOPS)\n")
    print("| variant, S | 8 warps, BK 32, 1 stage (default) | 8 warps, BK 16, 2 stages | 16 warps, BK 32, 1 stage | 16 warps, BK 16, 2 stages |")
    print("|---|---|---|---|---|")
    for key in sorted(shp):
        if not key[0].startswith("oz_v3") and not key[0].startswith("oz_v4"):
            continue
        d = shp[key]
        print(f"| {key[0][3:]}, {key[1]} | " + " | ".join(f"{d.get(t, float('nan')):.2f}" for t in (0, 16, 128, 144)) + " |")

wp = defaultdict(dict)
for r in perf("perf_slices.csv") + perf("perf_warps.csv"):
    if r["method"] in ("oz_v3", "oz_v4") and 6 <= int(r["S"]) <= 8:
        wp[(r["method"], int(r["S"]))][(int(r["n"]), int(r["tune"]))] = float(r["tflops"])
if any((8192, 256) in d for d in wp.values()):
    print("\n## 16 versus 8 warps for S <= 8 (n = 8192, TFLOPS)\n")
    print("| variant, S | 16 warps (default) | 8 warps |")
    print("|---|---|---|")
    for key in sorted(wp):
        d = wp[key]
        print(f"| {key[0][3:]}, {key[1]} | {d.get((8192, 0), float('nan')):.2f} | {d.get((8192, 256), float('nan')):.2f} |")

abl = defaultdict(dict)
for r in perf("ablation.csv"):
    abl[int(r["tune"])][int(r["n"])] = float(r["tflops"])
# data/step4plus predates the switch of the default row stride: there tune 0
# padded the stride by 64 B and tune 8 removed the padding. Since then the
# default is unpadded and tune 8 pads (argument "unpadded").
st = "padded stride (+64 B)" if UNPADDED else "unpadded stride"
names = {0: "v3 (all optimizations)", 1: "no swizzle", 2: "one stage", 4: "plain layout",
         8: st, 12: "plain layout + " + st}
print("\n## v3 ablation (S = 8, TFLOPS)\n")
print("| kernel | n = 4096 | n = 8192 |")
print("|---|---|---|")
for t in sorted(abl):
    print(f"| {names.get(t, t)} | {abl[t].get(4096, float('nan')):.2f} | {abl[t].get(8192, float('nan')):.2f} |")
write("ablation.dat", ["case", "n4096", "n8192"],
      [(f"t{t}", abl[t].get(4096, 0), abl[t].get(8192, 0)) for t in sorted(abl)])

# ---------------------------------------------------------------- accuracy
acc = defaultdict(dict)
dg = {}
for name, tag in (("acc_v2.csv", "s7"), ("acc_v4.csv", "b8"), ("acc_v4u8.csv", "u8")):
    for r in perf(name):
        phi = float(r["phi"])
        if r["method"] == "dgemm":
            dg[phi] = float(r["max_ab"])
        else:
            acc[(tag, phi)][int(r["S"])] = float(r["max_ab"])
if dg:
    print("\n## Accuracy (n = 4096, normwise max |c - ref| / (|A||B|))\n")
for phi in sorted(dg):
    print(f"phi = {phi:g} (DGEMM {dg[phi]:.2e})\n")
    Ss = sorted({S for (t, p), d in acc.items() if p == phi for S in d})
    print("| encoding | " + " | ".join(f"S={S}" for S in Ss) + " | smallest S at DGEMM level |")
    print("|---|" + "---|" * (len(Ss) + 1))
    for tag in ("s7", "b8", "u8"):
        d = acc.get((tag, phi), {})
        ok = [S for S in sorted(d) if d[S] <= dg[phi]]
        print(f"| {tag} | " + " | ".join(f"{d[S]:.1e}" if S in d else "" for S in Ss) +
              f" | {ok[0] if ok else '-'} |")
        write(f"acc_{tag}_phi{phi:g}.dat", ["S", "max_ab"], sorted(d.items()))
    print()
if dg:
    write("acc_dgemm_level.dat", ["phi", "max_ab"], sorted(dg.items()))

bias = defaultdict(dict)
for r in perf("bias_k.csv"):
    bias[(r["method"], int(r["S"]))][int(r["k"])] = float(r["max_ab"])
if bias:
    ks_b = sorted({k for d in bias.values() for k in d})
    print("## Error versus k (m = n = 1024, phi = 0.5), slope of log2(error) per doubling of k\n")
    print("| encoding, S | " + " | ".join(f"k={k}" for k in ks_b) + " | slope |")
    print("|---|" + "---|" * (len(ks_b) + 1))
    for key in sorted(bias):
        d = bias[key]
        pts = [(math.log2(k), math.log2(d[k])) for k in sorted(d)]
        xm = sum(p[0] for p in pts) / len(pts)
        ym = sum(p[1] for p in pts) / len(pts)
        sl = sum((x - xm) * (y - ym) for x, y in pts) / sum((x - xm) ** 2 for x, _ in pts)
        print(f"| {key[0]}, {key[1]} | " + " | ".join(f"{d[k]:.2e}" for k in ks_b) + f" | {sl:+.2f} |")
        write(f"bias_{key[0]}_S{key[1]}.dat", ["k", "max_ab"], sorted(d.items()))
    print()

# ---------------------------------------------------------------- slice choice
for name in ("auto_n4096.csv", "auto_lead_n4096.csv", "auto_u8_n4096.csv"):
    rs = perf(name)
    if not rs:
        continue
    print(f"\n## Slice choice: {name}\n")
    print("| phi | method | S | probe ms | emulation ms | TFLOPS incl. probe | max_ab | DGEMM max_ab |")
    print("|---|---|---|---|---|---|---|---|")
    d0 = {r["phi"]: r for r in rs if r["method"] == "dgemm"}
    for r in rs:
        if r["method"] == "dgemm":
            continue
        dgr = d0[r["phi"]]
        if r["S"] == "0":
            print(f"| {r['phi']} | {r['method']} | fallback | {1e3*float(r['probe_s']):.2f} | DGEMM | "
                  f"{dgr['tflops']} | {dgr['max_ab']} | {dgr['max_ab']} |")
        else:
            print(f"| {r['phi']} | {r['method']} | {r['S']} | {1e3*float(r['probe_s']):.2f} | "
                  f"{1e3*float(r['seconds']):.1f} | {float(r['tflops']):.2f} | {r['max_ab']} | {dgr['max_ab']} |")

# ---------------------------------------------------------------- copies
if xfer:
    print("\n## Host-device copies (pinned)\n")
    print("| n | A, B to GPU (ms) | C to host (ms) | H2D GB/s | D2H GB/s | device copy GB/s |")
    print("|---|---|---|---|---|---|")
    for r in xfer:
        print(f"| {r['n']} | {1e3*float(r['h2d_s']):.1f} | {1e3*float(r['d2h_s']):.1f} | "
              f"{r['h2d_gbs']} | {r['d2h_gbs']} | {r['d2d_gbs']} |")

# ---------------------------------------------------------------- host baselines
cpu = perf("cpu_sizes.csv")
if cpu:
    print("\n## Host DGEMM (OpenBLAS, 32 threads) versus the GPU (TFLOPS, FP64-equivalent)\n")
    print("GPU columns with '+ PCIe' include copying A and B to the GPU and C back (pinned).\n")
    xf = {int(r["n"]): float(r["h2d_s"]) + float(r["d2h_s"]) for r in xfer}
    gp = defaultdict(dict)
    for r in perf("perf_sizes.csv"):
        gp[int(r["n"])][(r["method"], int(r["S"]))] = float(r["seconds"])
    print("| n | CPU OpenBLAS | cuBLAS DGEMM | DGEMM + PCIe | v4 S=8 | v4 S=8 + PCIe | v4 S=8 / CPU | v4 S=8 + PCIe / CPU |")
    print("|---|---|---|---|---|---|---|---|")
    cdat = []
    for r in cpu:
        if r["method"] != "cpu_openblas":
            continue
        n = int(r["n"])
        f = 2.0 * n ** 3 / 1e12
        tc = float(r["seconds"])
        td = gp[n].get(("dgemm", 0), float("nan"))
        te = gp[n].get(("oz_v4", 8), float("nan"))
        tx = xf.get(n, float("nan"))
        print(f"| {n} | {f/tc:.3f} | {f/td:.3f} | {f/(td+tx):.3f} | {f/te:.2f} | {f/(te+tx):.2f} | "
              f"{tc/te:.1f} | {tc/(te+tx):.1f} |")
        cdat.append((n, f / tc, f / td, f / (td + tx), f / te, f / (te + tx)))
    write("cpu_gpu.dat", ["n", "cpu", "dgemm", "dgemm_pcie", "v4", "v4_pcie"], cdat)
    acc_c = [r for r in cpu if r["max_ab"] not in ("nan", "")]
    for r in acc_c:
        print(f"\nOpenBLAS accuracy at n = {r['n']}: max_ab = {r['max_ab']}, max_rel = {r['max_rel']}")
thr = perf("cpu_threads.csv") + perf("cpu_omp.csv")
if thr:
    print("\n## Host thread scaling (n = 4096, GFLOPS)\n")
    print("| threads | OpenBLAS | own OpenMP loop |")
    print("|---|---|---|")
    by = defaultdict(dict)
    for r in thr:
        by[int(r["threads"])][r["method"]] = float(r["gflops"])
    for t in sorted(by):
        print(f"| {t} | {by[t].get('cpu_openblas', float('nan')):.1f} | {by[t].get('cpu_omp', float('nan')):.1f} |")
    write("cpu_threads.dat", ["threads", "gflops"],
          sorted((t, by[t]["cpu_openblas"]) for t in by if "cpu_openblas" in by[t]))

# ---------------------------------------------------------------- profiles
UNIT = {"ns": 1e-6, "nsecond": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0,
        "byte": 1e-9, "Kbyte": 1e-6, "Mbyte": 1e-3, "Gbyte": 1.0}
MET = [("gpu__time_duration.sum", "ms"),
       ("sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active", "IMMA pipe %"),
       ("launch__registers_per_thread", "regs"),
       ("l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum", "local GB"),
       ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "LDS conflicts (M)"),
       ("dram__bytes_read.sum", "DRAM read GB"),
       ("smsp__average_warp_latency_per_inst_issued.ratio", "cycles/inst"),
       ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio", "long sb"),
       ("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio", "barrier"),
       ("smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio", "math pipe"),
       ("smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio", "MIO")]
pdir = os.path.join(STUDY, "prof")
if os.path.isdir(pdir):
    print("\n## Nsight Compute (n = 4096, first launch, clocks locked by ncu)\n")
    print("| kernel | " + " | ".join(m[1] for m in MET) + " |")
    print("|---|" + "---|" * len(MET))
    for f in sorted(os.listdir(pdir)):
        if not f.endswith(".csv"):
            continue
        with open(os.path.join(pdir, f)) as fh:
            rr = list(csv.reader(l for l in fh if l.strip()))
        if len(rr) < 3:
            continue
        head, units, vals = rr[0], dict(zip(rr[0], rr[1])), dict(zip(rr[0], rr[2]))
        cells = []
        for key, label in MET:
            v = float(vals.get(key, "nan").replace(",", "") or "nan")
            if label in ("ms", "local GB", "DRAM read GB"):
                v *= UNIT.get(units.get(key, ""), float("nan"))
            if label.startswith("LDS"):
                v /= 1e6
            cells.append(f"{v:.3g}")
        print(f"| {f[:-4]} | " + " | ".join(cells) + " |")
