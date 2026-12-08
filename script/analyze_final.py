#!/usr/bin/env python3
"""Tables and figure data for the final runs (standard library only).

Usage: python3 -I script/analyze_final.py <final_dir> <v100_dir> <out_dir> [host_dir]
  final_dir  results of run_padding.sh, run_final.sh, run_chol.sh, run_cpu.sh
             (TITAN RTX and the host CPUs of the class server)
  v100_dir   results of run_v100.sh
  out_dir    .dat files for the figures
  host_dir   optional: read the host DGEMM (cpu_sizes.csv, cpu_one.csv) and
             the host-device copies (xfer.csv) from here instead of final_dir
             (data/step13: five runs each)
Markdown tables go to stdout. Repeated runs are summarized by the median;
spread = (max - min) / median.
"""
import builtins
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict

FINAL, V100, OUT = sys.argv[1:4]
HOST = sys.argv[4] if len(sys.argv) > 4 else FINAL
os.makedirs(OUT, exist_ok=True)
NAN = float("nan")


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
        if head is None or r[0] == "method":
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
            f.write(" ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in d) + "\n")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


class Runs:
    """Values of repeated runs: median, min, max, spread."""

    def __init__(self, xs):
        self.xs = sorted(x for x in xs if not math.isnan(x))
        self.med = statistics.median(self.xs) if self.xs else NAN
        self.lo = self.xs[0] if self.xs else NAN
        self.hi = self.xs[-1] if self.xs else NAN
        self.spread = (self.hi - self.lo) / self.med if self.xs else NAN


def group(rs, keys, val):
    g = defaultdict(list)
    for r in rs:
        g[tuple(r[k] for k in keys)].append(num(r[val]))
    return {k: Runs(v) for k, v in g.items()}


def name(m):
    return m[3:] if m.startswith("oz_") else m


def fname(m):
    """Method name usable in file names and pgfplots coordinates."""
    return m.replace(":", "_").replace("+", "_")


# ---------------------------------------------------------------- padding
pad = rows(os.path.join(FINAL, "padding.csv"))
if pad:
    g = group(pad, ("method", "n", "S", "tune"), "tflops")
    # Measured while tune 8 meant unpadded (the default is unpadded since).
    print("## Row stride of the slice buffers (median of 5 runs, TFLOPS)\n")
    print("| variant, S | n | padded (+64 B) | unpadded | unpadded / padded | spread padded / unpadded |")
    print("|---|---|---|---|---|---|")
    ratios = []
    for (m, n, S, t) in sorted(g, key=lambda k: (k[0], int(k[2]), int(k[1]))):
        if t != "0" or (m, n, S, "8") not in g:
            continue
        a, b = g[(m, n, S, "0")], g[(m, n, S, "8")]
        ratios.append(b.med / a.med)
        print(f"| {name(m)}, {S} | {n} | {a.med:.3f} | {b.med:.3f} | {b.med/a.med:.3f} | "
              f"{100*a.spread:.1f}% / {100*b.spread:.1f}% |")
    print(f"\nGeometric mean of unpadded / padded: "
          f"{math.exp(sum(map(math.log, ratios)) / len(ratios)):.3f}\n")

# ---------------------------------------------------------------- throughput
perf = {f: rows(os.path.join(FINAL, f"perf_{f}.csv")) for f in ("sizes", "slices", "k")}
perf["slices"] += rows(os.path.join(FINAL, "perf_slices_extra.csv"))


def spread_table(rs, title):
    g = group(rs, ("method", "n", "k", "S"), "tflops")
    if not g:
        return g
    print(f"## {title}\n")
    print("| method | n | k | S | median TFLOPS | min | max | spread |")
    print("|---|---|---|---|---|---|---|---|")
    for key in sorted(g, key=lambda k: (k[0], int(k[1]), int(k[2]), int(k[3]))):
        r = g[key]
        print(f"| {name(key[0])} | {key[1]} | {key[2]} | {key[3]} | {r.med:.3f} | {r.lo:.3f} | "
              f"{r.hi:.3f} | {100*r.spread:.1f}% |")
    print()
    return g


gs = spread_table(perf["sizes"], "Throughput versus n (5 runs)")
series = defaultdict(list)
for (m, n, k, S), r in gs.items():
    series[(m, S)].append((int(n), r.med, r.lo, r.hi))
for (m, S), pts in series.items():
    write(f"fin_sizes_{name(m)}_S{S}.dat", ["n", "med", "lo", "hi"], sorted(pts))
if gs:
    small = [r.spread for (m, n, k, S), r in gs.items() if int(n) <= 2048 and m != "dgemm"]
    large = [r.spread for (m, n, k, S), r in gs.items() if int(n) >= 4096 and m != "dgemm"]
    print(f"Median spread of the emulated runs: n <= 2048 {100*statistics.median(small):.1f}%, "
          f"n >= 4096 {100*statistics.median(large):.1f}%; largest "
          f"{100*max(small + large):.1f}%\n")

gS = spread_table(perf["slices"], "Throughput versus S at n = 8192 (5 runs)")
series = defaultdict(list)
for (m, n, k, S), r in gS.items():
    series[m].append((int(S), r.med, r.lo, r.hi))
for m, pts in series.items():
    write(f"fin_S_{name(m)}.dat", ["S", "med", "lo", "hi"], sorted(pts))
gk = spread_table(perf["k"], "Throughput versus k at m = n = 8192 (5 runs)")
series = defaultdict(list)
for (m, n, k, S), r in gk.items():
    series[m].append((int(k), r.med, r.lo, r.hi))
for m, pts in series.items():
    write(f"fin_k_{name(m)}.dat", ["k", "med", "lo", "hi"], sorted(pts))

# Time breakdown (first run).
br = [r for r in perf["sizes"] if r.get("run") == "1" and r["method"] != "dgemm"]
if br:
    print("## Time breakdown (first run, ms)\n")
    print("| method | n | S | total | split | products | INT8 GEMM | accumulation |")
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(br, key=lambda r: (r["method"], int(r["S"]), int(r["n"]))):
        t, ts, tp, tg = (1e3 * num(r[x]) for x in ("seconds", "split_s", "products_s", "gemm_s"))
        print(f"| {name(r['method'])} | {r['n']} | {r['S']} | {t:.2f} | {ts:.2f} | {tp:.2f} | "
              f"{tg:.2f} | {tp - tg:.2f} |")
    print()

# ---------------------------------------------------------------- clocks
for f, what in (("gpu_clocks.csv", "run_final.sh (GEMM)"), ("gpu_clocks_chol.csv", "run_chol.sh")):
    clk = os.path.join(FINAL, f)
    if not os.path.exists(clk):
        continue
    with open(clk) as fh:
        rr = [l.strip().split(", ") for l in fh if l[0].isdigit()]
    busy = [r for r in rr if num(r[4].split()[0]) > 100]  # samples with the GPU at work
    if not busy:
        continue
    sm = sorted(num(r[1].split()[0]) for r in busy)
    cap = sum(1 for r in busy if int(r[5], 16) & 0x4)
    print(f"## GPU during {what} (1 s samples with power > 100 W)\n")
    print(f"SM clock MHz: min {sm[0]:.0f}, 5% {sm[len(sm)//20]:.0f}, median {statistics.median(sm):.0f}, "
          f"max {sm[-1]:.0f}; temperature max {max(num(r[3]) for r in busy):.0f} C; power max "
          f"{max(num(r[4].split()[0]) for r in busy):.0f} W; software power cap active in "
          f"{100*cap/len(busy):.0f}% of {len(busy)} samples\n")

# ---------------------------------------------------------------- CPU and copies
xs = defaultdict(list)
for r in rows(os.path.join(HOST, "xfer.csv")):
    xs[int(r["n"])].append(num(r["h2d_s"]) + num(r["d2h_s"]))
xfer = {n: statistics.median(v) for n, v in xs.items()}
cpu = group(rows(os.path.join(HOST, "cpu_sizes.csv")), ("method", "n"), "seconds")
if cpu and gs:
    gt = group(perf["sizes"], ("method", "n", "S"), "seconds")
    print(f"## Host DGEMM (OpenBLAS, 32 cores, {max(len(v.xs) for v in cpu.values())} runs; "
          f"copies: {max(map(len, xs.values()), default=0)} runs) versus the GPU (median, TFLOPS)\n")
    print("| n | CPU | CPU spread | cuBLAS DGEMM | v4 S=8 | v4 S=8 + PCIe | v4 / CPU | v4 + PCIe / CPU | v4 / DGEMM |")
    print("|---|---|---|---|---|---|---|---|---|")
    cdat = []
    for (m, n), rc in sorted(cpu.items(), key=lambda x: int(x[0][1])):
        if m != "cpu_openblas":
            continue
        N = int(n)
        f = 2.0 * N ** 3 / 1e12
        tc = rc.med
        td = gt.get(("dgemm", n, "0"), Runs([])).med
        te = gt.get(("oz_v4", n, "8"), Runs([])).med
        tx = xfer.get(N, NAN)
        print(f"| {N} | {f/tc:.3f} | {100*rc.spread:.1f}% | {f/td:.3f} | {f/te:.2f} | {f/(te+tx):.2f} | "
              f"{tc/te:.1f} | {tc/(te+tx):.1f} | {td/te:.1f} |")
        cdat.append((N, f / tc, f / td, f / (td + tx), f / te, f / (te + tx)))
    write("fin_cpu_gpu.dat", ["n", "cpu", "dgemm", "dgemm_pcie", "v4", "v4_pcie"], cdat)
    print()
    one = group([r for f in ("cpu_one.csv", "cpu_threads.csv") for r in rows(os.path.join(HOST, f))
                 if r["threads"] == "1"], ("n",), "seconds")
    for (n,), rc in sorted(one.items()):
        te = gt.get(("oz_v4", n, "8"), Runs([])).med
        print(f"One core (OpenBLAS, n = {n}, {len(rc.xs)} runs): {2.0 * int(n) ** 3 / rc.med / 1e9:.1f} "
              f"GFLOPS; v4 S=8 is {rc.med / te:.0f} times faster\n")

# ---------------------------------------------------------------- accuracy
acc = defaultdict(dict)
dg = {}
for f, tag in (("acc_v2.csv", "s7"), ("acc_v2b8.csv", "b8 (v2)"), ("acc_v4.csv", "b8 (v4)")):
    for r in rows(os.path.join(FINAL, f)):
        phi = float(r["phi"])
        if r["method"] == "dgemm":
            dg[phi] = num(r["max_ab"])
        else:
            acc[(tag, phi)][int(r["S"])] = num(r["max_ab"])
need = {}
if dg:
    print("## Accuracy (n = 4096, max |c - ref| / (|A||B|))\n")
    for phi in sorted(dg):
        Ss = sorted({S for (t, p), d in acc.items() if p == phi for S in d})
        print(f"phi = {phi:g}, cuBLAS DGEMM {dg[phi]:.2e}\n")
        print("| encoding | " + " | ".join(f"S={S}" for S in Ss) + " | smallest S at DGEMM level |")
        print("|---|" + "---|" * (len(Ss) + 1))
        for tag in ("s7", "b8 (v2)", "b8 (v4)"):
            d = acc.get((tag, phi), {})
            ok = [S for S in sorted(d) if d[S] <= dg[phi]]
            need[(tag, phi)] = ok[0] if ok else None
            print(f"| {tag} | " + " | ".join(f"{d[S]:.1e}" if S in d else "" for S in Ss) +
                  f" | {ok[0] if ok else '-'} |")
            write(f"fin_acc_{tag.split()[0]}{'_v4' if 'v4' in tag else ''}_phi{phi:g}.dat",
                  ["S", "max_ab"], sorted(d.items()))
        print()
    write("fin_acc_dgemm.dat", ["phi", "max_ab"], sorted(dg.items()))
    for phi, v in dg.items():  # horizontal line at the cuBLAS DGEMM error
        write(f"fin_acc_dg_phi{phi:g}.dat", ["S", "max_ab"], [(3, v), (16, v)])
    # Speed at the accuracy of DGEMM (n = 8192 medians): signed 7-bit on the
    # fastest of v2 and v3, balanced 8-bit on v4 up to S = 10, else v2.
    if gS:
        def best(cands):
            v = [(gS[c].med, c[0]) for c in cands if c in gS]
            return max(v) if v else (NAN, "-")
        print("## Speed at the accuracy of DGEMM (n = 8192, median TFLOPS)\n")
        print("| phi | S (7-bit) | TFLOPS (kernel) | S (8-bit) | TFLOPS (kernel) | gain |")
        print("|---|---|---|---|---|---|")
        for phi in sorted(dg):
            s7, s8 = need.get(("s7", phi)), need.get(("b8 (v2)", phi))
            t7 = best([(m, "8192", "8192", str(s7)) for m in ("oz_v2", "oz_v3")]) if s7 else (NAN, "-")
            t8 = best([(m, "8192", "8192", str(s8)) for m in ("oz_v4", "oz_v2b8")]) if s8 else (NAN, "-")
            print(f"| {phi:g} | {s7 or '-'} | {t7[0]:.2f} ({name(t7[1])}) | {s8 or '-'} | "
                  f"{t8[0]:.2f} ({name(t8[1])}) | {t8[0]/t7[0]:.2f} |")
        print()

au = rows(os.path.join(FINAL, "auto_n4096.csv"))
if au:
    print("## Automatic slice choice (n = 4096)\n")
    print("| phi | encoding | S | probe ms | emulation ms | TFLOPS incl. probe | max_ab | DGEMM max_ab |")
    print("|---|---|---|---|---|---|---|---|")
    d0 = {r["phi"]: r for r in au if r["method"] == "dgemm"}
    for r in au:
        if r["method"] == "dgemm":
            continue
        dgr = d0[r["phi"]]
        if r["S"] == "0":
            print(f"| {r['phi']} | {r['method'][5:]} | DGEMM | {1e3*num(r['probe_s']):.2f} | - | "
                  f"{dgr['tflops']} | {dgr['max_ab']} | {dgr['max_ab']} |")
        else:
            print(f"| {r['phi']} | {r['method'][5:]} | {r['S']} | {1e3*num(r['probe_s']):.2f} | "
                  f"{1e3*num(r['seconds']):.1f} | {num(r['tflops']):.2f} | {r['max_ab']} | {dgr['max_ab']} |")
    print()

# ---------------------------------------------------------------- Cholesky
def chol_tables(d, tag, ref="cusolver"):
    cs = rows(os.path.join(d, "chol_sizes.csv"))
    cnb = rows(os.path.join(d, "chol_nb.csv"))
    ccpu = rows(os.path.join(d, "chol_cpu.csv"))
    if not cs:
        return
    g = group(cs, ("method", "n", "nb"), "seconds")
    cpu_t = {r["n"]: num(r["seconds"]) for r in ccpu}
    print(f"## Blocked Cholesky, {tag}: time (median of runs) and speedup\n")
    print(f"| method | n | nb | seconds | spread | TFLOPS (n^3/3) | vs {ref} | vs CPU (LAPACK) |")
    print("|---|---|---|---|---|---|---|---|")
    meth = []
    for r in cs:
        if r["method"] not in meth:
            meth.append(r["method"])
    sizes = sorted({int(n) for (_, n, _) in g})
    dat = defaultdict(list)
    for N in sizes:
        n = str(N)
        base = [v.med for (m, nn, _), v in g.items() if m == ref and nn == n]
        for m in meth:
            for (mm, nn, nb), v in g.items():
                if mm != m or nn != n:
                    continue
                f = N ** 3 / 3.0 / 1e12
                c = cpu_t.get(n, NAN)
                print(f"| {m} | {N} | {nb} | {v.med:.4f} | {100*v.spread:.1f}% | {f/v.med:.3f} | "
                      f"{base[0]/v.med if base else NAN:.2f} | {c/v.med:.2f} |")
                dat[m].append((N, f / v.med))
        if n in cpu_t:
            f = N ** 3 / 3.0 / 1e12
            print(f"| cpu (LAPACK, 32 cores) | {N} | - | {cpu_t[n]:.4f} | - | {f/cpu_t[n]:.3f} | "
                  f"{base[0]/cpu_t[n] if base else NAN:.2f} | 1.00 |")
            dat["cpu"].append((N, f / cpu_t[n]))
    for m, pts in dat.items():
        write(f"chol_{tag}_{fname(m)}.dat", ["n", "tflops"], sorted(pts))
    print()
    # Breakdown, slices and backward errors from the first run.
    first = [r for r in cs if r.get("run", "1") == "1"]
    print(f"## Blocked Cholesky, {tag}: phases (first run, ms), slices, backward error\n")
    print("| method | n | potrf | trsm | slice choice | update | S | fallbacks | max comp | mean comp | normwise |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    bars = []
    for r in sorted(first, key=lambda r: (int(r["n"]), meth.index(r["method"]))):
        ph = [1e3 * num(r[x]) for x in ("potrf_s", "trsm_s", "probe_s", "update_s")]
        s = f"{r['smin']}-{r['smax']}" if r["smin"] not in ("", "0") else "-"
        print(f"| {r['method']} | {r['n']} | " + " | ".join("-" if math.isnan(x) else f"{x:.1f}" for x in ph) +
              f" | {s} | {r['fallbacks'] or '-'} | {r['berr_comp']} | {r['berr_comp_mean']} | {r['berr_norm']} |")
        if r["potrf_s"]:
            bars.append((f"{r['method']}@{r['n']}", *ph))
    write(f"chol_{tag}_phases.dat", ["case", "potrf", "trsm", "probe", "update"],
          [(fname(c).replace("@", "_n"), *p) for c, *p in bars])
    # Stacked bars (seconds) at the largest n: native and the emulated updates.
    nmax = max(int(r["n"]) for r in first)
    write(f"chol_{tag}_bars.dat", ["case", "potrf", "trsm", "probe", "update"],
          [(fname(c.split("@")[0]).replace("_", ""), *(x / 1e3 for x in p)) for c, *p in bars
           if c.endswith(f"@{nmax}") and c.split("@")[0] in
           (("native", "v4:auto", "v4:auto+inv") if tag == "titan" else
            ("native", "v2b8:auto", "v2b8:auto+inv"))])
    print()
    if cnb:
        g = group(cnb, ("method", "nb"), "seconds")
        print(f"## Blocked Cholesky, {tag}: block size (n = 8192, median seconds)\n")
        nbs = sorted({int(nb) for (_, nb) in g})
        ms = []
        for r in cnb:
            if r["method"] not in ms:
                ms.append(r["method"])
        print("| method | " + " | ".join(f"nb={b}" for b in nbs) + " |")
        print("|---|" + "---|" * len(nbs))
        for m in ms:
            print(f"| {m} | " + " | ".join(f"{g[(m, str(b))].med:.4f}" if (m, str(b)) in g else ""
                                           for b in nbs) + " |")
            write(f"chol_{tag}_nb_{fname(m)}.dat", ["nb", "seconds"],
                  [(b, g[(m, str(b))].med) for b in nbs if (m, str(b)) in g])
        print()


chol_tables(FINAL, "titan")
p2 = rows(os.path.join(FINAL, "chol_phi2.csv"))
if p2:
    print("## Blocked Cholesky, TITAN RTX, phi = 2 (n = 8192, one run)\n")
    print("| method | seconds | S | fallbacks | max comp | mean comp | normwise |")
    print("|---|---|---|---|---|---|---|")
    for r in p2:
        s = f"{r['smin']}-{r['smax']}" if r["smin"] not in ("", "0") else "-"
        print(f"| {r['method']} | {num(r['seconds']):.4f} | {s} | {r['fallbacks'] or '-'} | "
              f"{r['berr_comp']} | {r['berr_comp_mean']} | {r['berr_norm']} |")
    print()

# ---------------------------------------------------------------- V100
vp = rows(os.path.join(V100, "perf_sizes.csv"))
if vp:
    spread_table(vp, "V100: throughput versus n (5 runs)")
    chol_tables(V100, "v100")
