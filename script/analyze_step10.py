#!/usr/bin/env python3
"""Tables and figure data for Step 10: v5 (Ozaki-II with the CRT in the
epilogue) and v6 (v4 or v5 per call) next to v4, ozIMMU-H and GEMMul8
(script/run_crt.sh; standard library only).

Usage: python3 -I script/analyze_step10.py <final_dir> <out_dir>
Markdown tables go to stdout, .dat files for the figures to out_dir.
Repeated runs are summarized by the median; spread = (max - min) / median.
"""
import builtins
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict

FINAL, OUT = sys.argv[1:3]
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


def write(name, cols, data):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(" ".join(cols) + "\n")
        for d in data:
            f.write(" ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in d) + "\n")


# ---------------------------------------------------------------- accuracy
acc = rows(os.path.join(FINAL, "acc.csv"))
if acc:
    dg = {float(r["phi"]): num(r["max_ab"]) for r in acc if r["method"] == "dgemm"}
    print("## Accuracy (n = 4096, max |c - ref| / (|A||B|))\n")
    print("| phi | DGEMM | v5: smallest N at DGEMM level (error) | GEMMul8 fast N = 14 | "
          "auto (v4/v2): S, error | v5:auto: N, error | v6:auto: choice, error |")
    print("|---|---|---|---|---|---|---|")
    for phi in sorted(dg):
        rs = [r for r in acc if float(r["phi"]) == phi]
        v5 = sorted((int(r["S"]), num(r["max_ab"])) for r in rs
                    if r["method"].startswith("v5:") and r["method"][3:].isdigit())
        ok = [(n, e) for n, e in v5 if e <= dg[phi]]
        write(f"step10_acc_v5_phi{phi:g}.dat", ["N", "max_ab"], v5)
        cell = {r["method"]: r for r in rs}

        def ch(m):
            r = cell.get(m)
            if not r:
                return "-"
            s = int(r["S"])
            what = "DGEMM" if s == 0 else (f"v5 N={-s}" if s < 0 else f"S={s}")
            if m == "v5:auto" and s > 0:
                what = f"N={s}"
            return f"{what}, {num(r['max_ab']):.2e}"

        g8 = cell.get("gemmul8f:14")
        print(f"| {phi:g} | {dg[phi]:.2e} | "
              f"{f'{ok[0][0]} ({ok[0][1]:.2e})' if ok else '-'} | "
              f"{num(g8['max_ab']) if g8 else NAN:.2e} | {ch('auto')} | {ch('v5:auto')} | "
              f"{ch('v6:auto')} |")
    print()

# ---------------------------------------------------------------- automatic
au = rows(os.path.join(FINAL, "auto.csv"))
if au:
    print("## Automatic choices with their cost (n = 4096; TFLOPS include the choice)\n")
    print("| phi | method | S (v6: -N for v5) | TFLOPS | max_ab | / DGEMM max_ab |")
    print("|---|---|---|---|---|---|")
    d0 = {r["phi"]: num(r["max_ab"]) for r in au if r["method"] == "dgemm"}
    for r in sorted(au, key=lambda r: (float(r["phi"]), r["method"])):
        e = num(r["max_ab"])
        print(f"| {float(r['phi']):g} | {r['method']} | {r['S']} | {num(r['tflops']):.2f} | "
              f"{e:.2e} | {e / d0[r['phi']]:.2f} |")
    print()

# ---------------------------------------------------------------- n and k
LABEL = {"dgemm": "cuBLAS DGEMM", "v4:8": "v4 (S = 8)", "v5:14": "v5 (N = 14)",
         "v6:auto": "v6 (auto)", "ozimmu_h:8": "ozIMMU-H (S = 8)",
         "gemmul8f:14": "GEMMul8 fast (N = 14)"}
for part, col in (("sizes", "n"), ("k", "k")):
    rs = rows(os.path.join(FINAL, f"{part}.csv"))
    if not rs:
        continue
    g = defaultdict(list)
    for r in rs:
        g[(r["method"], int(r[col]))].append(num(r["tflops"]))
    g = {key: Runs(v) for key, v in g.items()}
    xs = sorted({x for _, x in g})
    ms = [m for m in LABEL if any((m, x) in g for x in xs)]
    nruns = max(len(v.xs) for v in g.values())
    print(f"## Throughput versus {col} (phi = 0.5, DGEMM accuracy, median TFLOPS of {nruns})\n")
    print(f"| {col} | " + " | ".join(LABEL[m] for m in ms) +
          " | v5 / v4 | v5 / GEMMul8 | max spread |")
    print("|---|" + "---|" * (len(ms) + 3))
    for x in xs:
        cells = [f"{g[(m, x)].med:.2f}" if (m, x) in g else "" for m in ms]

        def ratio(a, b):
            return g[(a, x)].med / g[(b, x)].med if (a, x) in g and (b, x) in g else NAN

        sp = max(g[(m, x)].spread for m in ms if (m, x) in g)
        print(f"| {x} | " + " | ".join(cells) +
              f" | {ratio('v5:14', 'v4:8'):.2f} | {ratio('v5:14', 'gemmul8f:14'):.2f} | "
              f"{100 * sp:.1f}% |")
    print()
    for m in ms:
        write(f"step10_{part}_{m.replace(':', '_')}.dat", [col, "med", "lo", "hi"],
              [(x, g[(m, x)].med, g[(m, x)].lo, g[(m, x)].hi) for x in xs if (m, x) in g])

# ---------------------------------------------------------------- Cholesky
ch = rows(os.path.join(FINAL, "chol.csv")) + rows(os.path.join(FINAL, "chol_cusolver.csv"))
if ch:
    t, upd, berr, S, mod = defaultdict(list), defaultdict(list), {}, {}, {}
    for r in ch:
        key = (r["method"], int(r["n"]))
        t[key].append(num(r["seconds"]))
        upd[key].append(num(r["update_s"]) + num(r["probe_s"] or "0"))
        if not math.isnan(num(r["berr_norm"])):
            berr[key] = num(r["berr_norm"])
        S[key], mod[key] = r.get("S", ""), r.get("mod_calls", "")
    t = {key: Runs(v) for key, v in t.items()}
    print("## Blocked Cholesky (nb = 512, phi = 0.5, median of up to 3 runs)\n")
    print("| n | method | runs | seconds | spread | x cuSOLVER | update + choice s | S | "
          "v5 calls | backward error |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in sorted({n for _, n in t}):
        base = t.get(("cusolver", n))
        for (m, nn), v in sorted(t.items(), key=lambda kv: kv[1].med):
            if nn != n:
                continue
            u = Runs(upd[(m, n)]).med if m != "cusolver" else NAN
            print(f"| {n} | {m} | {len(v.xs)} | {v.med:.3f} | {100 * v.spread:.1f}% | "
                  f"{base.med / v.med if base else NAN:.2f} | {u:.3f} | {S[(m, n)]} | "
                  f"{mod[(m, n)]} | {berr.get((m, n), NAN):.1e} |")
    print()
    write("step10_chol.dat", ["method", "n", "seconds", "update_s"],
          [(m.replace(":", "_").replace("+", "_"), n, v.med, Runs(upd[(m, n)]).med)
           for (m, n), v in sorted(t.items())])

# ---------------------------------------------------------------- kernels
KINDS = [("fused products and CRT", ("mod_kernel",)),
         ("scaling and residues", ("row_stats", "col_stats", "res_rows", "res_cols"))]
for fn in sorted(os.listdir(FINAL)):
    if not (fn.startswith("prof_") and fn.endswith(".csv")):
        continue
    ms = defaultdict(float)
    with open(os.path.join(FINAL, fn)) as f:
        for r in csv.DictReader(f):
            kind = next((kd for kd, keys in KINDS if any(x in r["Name"] for x in keys)), "other")
            ms[kind] += num(r["Total Time (ns)"]) / 1e6
    tot = sum(ms.values())
    print(f"## Kernel time of one call, {fn[5:-4]} (nsys)\n")
    for kd, v in ms.items():
        print(f"- {kd}: {v:.1f} ms ({100 * v / tot:.0f}%)")
    print()
