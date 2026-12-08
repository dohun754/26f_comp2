#!/usr/bin/env python3
"""Step 13: the timings of the report with five interleaved runs
(script/run_timings.sh on the TITAN RTX, script/run_v100.sh on the V100),
compared with the earlier measurements; accuracy repeated once as a check
(standard library only).

Usage: python3 -I script/analyze_step13.py <data_dir> <out_dir>
  data_dir  the project data/ directory (reads step13/, step13/v100/ and the
            earlier step directories for the comparison)
  out_dir   median/: the runs collapsed to medians in the file names of
            script/analyze_study.py (perf_k.csv, perf_slices.csv, ablation.csv,
            xfer.csv, bench_ksweep.csv), plus .dat files of the figures
Markdown tables go to stdout.
"""
import builtins
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict

DATA, OUT = sys.argv[1:3]
S13 = os.path.join(DATA, "step13")
V13 = os.path.join(S13, "v100")
MED = os.path.join(OUT, "median")
os.makedirs(MED, exist_ok=True)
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
        if head is None or r[0] in ("method", "kind"):
            head = r
            continue
        d = dict(zip(head, r))
        if "method" in d:
            d["method"] = ident(d["method"])
        out.append(d)
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


class Runs:
    def __init__(self, xs):
        self.xs = sorted(x for x in xs if not math.isnan(x))
        self.n = len(self.xs)
        self.med = statistics.median(self.xs) if self.xs else NAN
        self.lo = self.xs[0] if self.xs else NAN
        self.hi = self.xs[-1] if self.xs else NAN
        self.spread = (self.hi - self.lo) / self.med if self.xs else NAN

    def fmt(self, f="{:.3f}"):
        return f"{f.format(self.med)} [{f.format(self.lo)}, {f.format(self.hi)}]"


def group(rs, keys, field):
    g = defaultdict(list)
    for r in rs:
        g[tuple(r[k] for k in keys)].append(num(r[field]))
    return {k: Runs(v) for k, v in g.items()}


def change(a, b):
    return f"{100 * (b / a - 1):+.1f}%" if a == a and b == b and a else "-"


def collapse(src, dst, keys):
    """One row per configuration with the median of every numeric column that
    differs between the runs (columns equal in all runs are copied as is)."""
    rs = rows(src)
    if not rs:
        return 0
    head = [h for h in rs[0] if h != "run"]
    g = defaultdict(list)
    for r in rs:
        g[tuple(r[k] for k in keys)].append(r)
    with open(dst, "w") as f:
        w = csv.writer(f)
        w.writerow(head)
        for _, grp in g.items():
            out = []
            for h in head:
                vals = [num(r[h]) for r in grp]
                vals = [v for v in vals if not math.isnan(v)]
                if h in keys or not vals or len({r[h] for r in grp}) == 1:
                    out.append(grp[0][h])
                else:
                    out.append(f"{statistics.median(vals):.7g}")
            w.writerow(out)
    return len(g)


spreads = []

# ---------------------------------------------------------------- rates
print("## Raw cuBLAS rates, m = n = k = 8192 (TFLOPS or TOPS, median [min, max] of runs)\n")
print("| GPU | kind | runs | rate | spread | earlier (one run) | change |")
print("|---|---|---|---|---|---|---|")
for gpu, d, old in (("TITAN RTX", S13, "step1_titanrtx"), ("V100", V13, "step1_v100")):
    g = group(rows(os.path.join(d, "bench_square.csv")), ("kind", "m"), "tflops")
    o = {(r["kind"], r["m"]): num(r["tflops"]) for r in rows(os.path.join(DATA, old, "bench_square.csv"))}
    for (kind, m), v in sorted(g.items()):
        if m != "8192":
            continue
        spreads.append(("rates", v.spread))
        print(f"| {gpu} | {kind} | {v.n} | {v.fmt()} | {100 * v.spread:.1f}% | "
              f"{o.get((kind, m), NAN):.3f} | {change(o.get((kind, m), NAN), v.med)} |")
    collapse(os.path.join(d, "bench_ksweep.csv"),
             os.path.join(MED, "bench_ksweep.csv" if gpu == "TITAN RTX" else "bench_ksweep_v100.csv"),
             ("kind", "m", "n", "k"))
print()

# ---------------------------------------------------------------- automatic choice
oz = rows(os.path.join(S13, "ozauto.csv"))
if oz:
    print("## Automatic choice, n = 4096 (ozgemm auto: choice and probe ms; median [min, max])\n")
    print("| phi | method | S or N (all runs) | probe ms | earlier probe ms (one run) |")
    print("|---|---|---|---|---|")
    old = {(r["method"], r["phi"]): r for r in rows(os.path.join(DATA, "step10", "c1", "ozauto.csv"))}
    g = defaultdict(list)
    for r in oz:
        g[(r["method"], r["phi"])].append(r)
    for (m, phi), grp in sorted(g.items(), key=lambda kv: (float(kv[0][1]), kv[0][0])):
        if m == "dgemm":
            continue
        ch = sorted({r["S"] for r in grp})
        p = Runs([1e3 * num(r["probe_s"]) for r in grp])
        spreads.append(("probe", p.spread))
        print(f"| {float(phi):g} | {m} | {','.join(ch)} | {p.fmt('{:.2f}')} | "
              f"{1e3 * num(old.get((m, phi), {}).get('probe_s')):.2f} |")
    print()
# Ours (auto.csv) and the automatic mode of ozIMMU (libauto.csv); the earlier
# runs (one each, extcmp perf with its default seed 42) are step10/c1 and step9.
au = rows(os.path.join(S13, "auto.csv")) + rows(os.path.join(S13, "libauto.csv"))
if au:
    print("## Time per call with the automatic choice, n = 4096, inputs of acc "
          "(extcmp perf, seed 1234; TFLOPS median [min, max])\n")
    print("| phi | method | S (v6: -N for v5) | TFLOPS | spread | earlier S, TFLOPS (one run, seed 42) |")
    print("|---|---|---|---|---|---|")
    old = {(r["phi"], r["method"]): r for d in (("step9",), ("step10", "c1"))
           for r in rows(os.path.join(DATA, *d, "auto.csv"))}
    g = defaultdict(list)
    for r in au:
        g[(r["phi"], r["method"])].append(r)
    for (phi, m), grp in sorted(g.items(), key=lambda kv: (float(kv[0][0]), kv[0][1])):
        v = Runs([num(r["tflops"]) for r in grp])
        spreads.append(("auto", v.spread))
        o = old.get((phi, m))
        print(f"| {float(phi):g} | {m} | {','.join(sorted({r['S'] for r in grp}))} | "
              f"{v.fmt('{:.2f}')} | {100 * v.spread:.1f}% | "
              f"{o['S'] + ', ' + format(num(o['tflops']), '.2f') if o else '-'} |")
    print()

# ---------------------------------------------------------------- accuracy check
print("## Accuracy repeated once: identical to the earlier runs?\n")


def errs(rs, cols=("max_rel", "mean_rel", "max_ab")):
    return {(r["method"], r.get("phi", ""), r.get("S", "")): tuple(r[c] for c in cols) for r in rs}


for new, olds in (("acc_orig.csv", [("step10", "acc.csv"), ("step9", "acc.csv")]),
                  ("acc_h.csv", [("step9", "acc.csv")]),
                  ("acc_v4.csv", [("step5", "acc_v4.csv")])):
    n = errs(rows(os.path.join(S13, new)))
    if not n:
        continue
    same = diff = 0
    for d, f in olds:
        o = errs(rows(os.path.join(DATA, d, f)))
        for key, v in n.items():
            k2 = key
            if key not in o and key[0].startswith("ozimmu"):
                k2 = ("ozimmu_h" + key[0][6:],) + key[1:]
            if k2 in o:
                if o[k2] == v:
                    same += 1
                else:
                    diff += 1
                    print(f"- differs: {new} {key}: {v} vs {d}/{f} {o[k2]}")
    print(f"- {new}: {same} rows identical, {diff} differ")
print()

# ---------------------------------------------------------------- Cholesky
ch = rows(os.path.join(S13, "chol.csv")) + rows(os.path.join(S13, "chol_cusolver.csv")) + \
    rows(os.path.join(S13, "ozchol.csv")) + rows(os.path.join(S13, "chol_cpu.csv"))
if ch:
    print("## Blocked Cholesky (nb = 512; seconds median [min, max] of runs)\n")
    print("| n | method | runs | seconds | spread | x cuSOLVER | probe s | update s | potrf + trsm s "
          "| S max | backward error | earlier median | change |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    old = defaultdict(list)
    for d, f in (("step10/c1", "chol.csv"), ("step10/c1", "chol_cusolver.csv"),
                 ("step9", "chol.csv"), ("step5", "chol_cpu.csv")):
        for r in rows(os.path.join(DATA, d, f)):
            old[(r["method"], r["n"])].append(num(r["seconds"]))
    t = group(ch, ("method", "n"), "seconds")
    ph = {c: group(ch, ("method", "n"), c) for c in ("probe_s", "update_s", "potrf_s", "trsm_s")}
    berr = {(r["method"], r["n"]): r.get("berr_norm", "") for r in ch if r.get("run") == "1"}
    smax = defaultdict(set)
    for r in ch:
        smax[(r["method"], r["n"])].add(r.get("S") or r.get("smax") or "")
    dat = []
    for n in sorted({k[1] for k in t}, key=int):
        base = t.get(("cusolver", n))
        for key in sorted((k for k in t if k[1] == n), key=lambda k: t[k].med):
            v = t[key]
            spreads.append(("chol", v.spread))
            o = Runs(old.get(key, []))
            pf = ph["potrf_s"].get(key)
            tr = ph["trsm_s"].get(key)
            fp = pf.med + tr.med if pf and tr else NAN
            print(f"| {n} | {key[0]} | {v.n} | {v.fmt()} | {100 * v.spread:.1f}% | "
                  f"{base.med / v.med if base else NAN:.2f} | "
                  f"{ph['probe_s'][key].med if key in ph['probe_s'] else NAN:.3f} | "
                  f"{ph['update_s'][key].med if key in ph['update_s'] else NAN:.3f} | {fp:.3f} | "
                  f"{','.join(sorted(smax[key]))} | {berr.get(key, '')} | {o.med:.3f} ({o.n}) | "
                  f"{change(o.med, v.med)} |")
            dat.append((key[0].replace(":", "_").replace("+", "_").replace("/", "_"), n, v.med))
    print()
    with open(os.path.join(OUT, "step13_chol.dat"), "w") as f:
        f.write("method n seconds\n")
        for d in dat:
            f.write(f"{d[0]} {d[1]} {d[2]:.6g}\n")

# ---------------------------------------------------------------- CPU DGEMM
cs = rows(os.path.join(S13, "cpu_sizes.csv"))
if cs:
    print("## OpenBLAS DGEMM (GFLOPS median [min, max])\n")
    print("| n | threads | runs | GFLOPS | spread | earlier median | change |")
    print("|---|---|---|---|---|---|---|")
    old = group(rows(os.path.join(DATA, "step5", "cpu_sizes.csv")), ("n", "threads"), "gflops")
    old1 = {(r["n"], r["threads"]): num(r["gflops"]) for r in rows(os.path.join(DATA, "step5", "cpu_threads.csv"))}
    for f in ("cpu_sizes.csv", "cpu_one.csv"):
        g = group(rows(os.path.join(S13, f)), ("n", "threads"), "gflops")
        for key, v in sorted(g.items(), key=lambda kv: (int(kv[0][1]), int(kv[0][0]))):
            spreads.append(("cpu", v.spread))
            o = old[key].med if key in old else old1.get(key, NAN)
            print(f"| {key[0]} | {key[1]} | {v.n} | {v.fmt('{:.1f}')} | {100 * v.spread:.1f}% | "
                  f"{o:.1f} | {change(o, v.med)} |")
    print()

# ---------------------------------------------------------------- study inputs
n1 = collapse(os.path.join(S13, "study_k.csv"), os.path.join(MED, "perf_k.csv"), ("method", "k", "S"))
n2 = collapse(os.path.join(S13, "study_slices.csv"), os.path.join(MED, "perf_slices.csv"), ("method", "S"))
n3 = collapse(os.path.join(S13, "ablation.csv"), os.path.join(MED, "ablation.csv"), ("method", "n", "tune"))
n4 = collapse(os.path.join(S13, "xfer.csv"), os.path.join(MED, "xfer.csv"), ("method", "n"))
if n1 or n3:
    print("## Study runs (spread over five runs; medians in median/ for analyze_study.py)\n")
    for f, keys in (("study_k.csv", ("method", "k")), ("study_slices.csv", ("method", "S")),
                    ("ablation.csv", ("method", "n", "tune")), ("xfer.csv", ("method", "n"))):
        col = "h2d_s" if f == "xfer.csv" else "seconds"
        g = group(rows(os.path.join(S13, f)), keys, col)
        sp = [v.spread for v in g.values() if v.n > 1]
        spreads.extend(("study", s) for s in sp)
        if sp:
            print(f"- {f}: {len(g)} configurations, runs {max(v.n for v in g.values())}, "
                  f"spread median {100 * statistics.median(sp):.1f}%, max {100 * max(sp):.1f}%")
    print()

# ---------------------------------------------------------------- clocks
# nvidia-smi samples (1 s) of each job; busy: power above 100 W; bit 0x4 of
# the throttle reasons is the software power cap (as in analyze_final.py).
logs = sorted(f for f in os.listdir(S13) if f.startswith("gpu_clocks_"))
busy_logs = []
for f in logs:
    with open(os.path.join(S13, f)) as fh:
        rr = [l.strip().split(", ") for l in fh if l[0].isdigit()]
    busy = [r for r in rr if num(r[4].split()[0]) > 100]
    if busy:
        busy_logs.append((f[11:-4], busy))
if busy_logs:
    print("## GPU during the jobs (1 s samples with power > 100 W)\n")
    print("| job (parts, runs) | samples | SM clock MHz median [min, max] | power cap active | max C |")
    print("|---|---|---|---|---|")
    for tag, busy in busy_logs:
        sm = Runs([num(r[1].split()[0]) for r in busy])
        cap = sum(1 for r in busy if int(r[5], 16) & 0x4)
        print(f"| {tag} | {len(busy)} | {sm.fmt('{:.0f}')} | {100 * cap / len(busy):.0f}% | "
              f"{max(num(r[3]) for r in busy):.0f} |")
    print()

# ---------------------------------------------------------------- V100
vp = rows(os.path.join(V13, "perf_sizes.csv"))
if vp:
    print("## V100 (five runs)\n")
    g = group(vp, ("method", "n", "S"), "tflops")
    for key, v in sorted(g.items()):
        if key[1] == "8192":
            print(f"- {key[0]} S={key[2]} n=8192: {v.fmt('{:.2f}')} TFLOPS")
    vc = rows(os.path.join(V13, "chol_sizes.csv"))
    t = group(vc, ("method", "n"), "seconds")
    for n in sorted({k[1] for k in t}, key=int):
        base = t.get(("cusolver", n))
        for key in sorted((k for k in t if k[1] == n), key=lambda k: t[k].med):
            print(f"- chol n={n} {key[0]}: {t[key].fmt()} s, {t[key].n} runs, "
                  f"{base.med / t[key].med if base else NAN:.2f} x cuSOLVER")
    print()

# ---------------------------------------------------------------- spreads
if spreads:
    by = defaultdict(list)
    for kind, s in spreads:
        if not math.isnan(s):
            by[kind].append(s)
    print("## Spread (max - min) / median over the runs\n")
    for kind, v in sorted(by.items()):
        print(f"- {kind}: {len(v)} configurations, median {100 * statistics.median(v):.1f}%, "
              f"max {100 * max(v):.1f}%")


# ------------------------------------------- spread of all GEMM timings
# Every GEMM timing file with five runs per configuration, by matrix size:
# the spread quoted in the methodology of the report.
GEMM_FILES = [("step5", ("perf_sizes.csv", "perf_k.csv", "perf_slices.csv")),
              ("step9", ("sizes.csv", "k.csv", "grid.csv")),
              ("step10", ("sizes.csv", "k.csv", "grid.csv")),
              ("step10/c1", ("sizes.csv", "k.csv")),
              ("step13", ("auto.csv", "libauto.csv", "study_k.csv", "study_slices.csv",
                          "ablation.csv"))]


def size_spreads(files):
    small, large = [], []
    for d, names in files:
        for name in names:
            rs = [r for r in rows(os.path.join(DATA, d, name)) if "tflops" in r]
            keys = [k for k in ("method", "m", "n", "k", "phi", "S", "tune") if rs and k in rs[0]]
            for key, g in group(rs, keys, "tflops").items():
                if g.n >= 5:
                    (small if int(key[keys.index("n")]) <= 2048 else large).append(g.spread)
    return small, large


def spread_cell(v):
    if not v:
        return "-"
    return f"{len(v)}, {100 * statistics.median(v):.1f}%, {100 * max(v):.1f}%"


print("\n## Spread of the five-run GEMM timings by size ((max - min) / median)\n")
print("| files | n <= 2048: configurations, median, max | n >= 4096: configurations, median, max |")
print("|---|---|---|")
for label, files in (("all (step5, step9, step10, step10/c1, step13)", GEMM_FILES),
                     ("step5/perf_sizes.csv (Figure 1)", [("step5", ("perf_sizes.csv",))])):
    sm, lg = size_spreads(files)
    print(f"| {label} | {spread_cell(sm)} | {spread_cell(lg)} |")
