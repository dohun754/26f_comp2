#!/usr/bin/env python3
"""Tables and figure data for the comparison with ozIMMU and GEMMul8
(script/run_extcmp.sh; standard library only).

Usage: python3 -I script/analyze_extcmp.py <step9_dir> <out_dir>
Markdown tables go to stdout, .dat files for the figures to out_dir.
Repeated runs are summarized by the median; spread = (max - min) / median.
A configuration is at DGEMM level when its max |c - ref| / (|A||B|) at
n = 4096 is at most that of cuBLAS DGEMM on the same inputs.
"""
import builtins
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict

STEP9, OUT = sys.argv[1:3]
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


# Families: key, label, Ozaki scheme (1: S slices, S(S+1)/2 products;
# 2: N moduli, N products), method name of a configuration.
FAMILIES = [
    ("ours8", "this work, 8-bit slices", 1, lambda S: f"v4:{S}" if S <= 10 else f"v2b8:{S}"),
    ("ours7", "this work, 7-bit slices", 1, lambda S: f"v3:{S}" if S <= 10 else f"v2:{S}"),
    ("oz_orig", "ozIMMU", 1, lambda S: f"ozimmu_orig:{S}"),
    ("oz_ef", "ozIMMU-EF", 1, lambda S: f"ozimmu_ef:{S}"),
    ("oz_h", "ozIMMU-H", 1, lambda S: f"ozimmu_h:{S}"),
    ("g8f", "GEMMul8 fast", 2, lambda N: f"gemmul8f:{N}"),
    ("g8a", "GEMMul8 accurate", 2, lambda N: f"gemmul8a:{N}"),
]


def products(scheme, S):
    return S * (S + 1) // 2 if scheme == 1 else S


def family_of(method):
    """(family key, S) of a method name, or None."""
    if ":" not in method:
        return None
    head, s = method.split(":", 1)
    if not s.isdigit():
        return None
    S = int(s)
    for key, _, _, cfg in FAMILIES:
        if cfg(S) == method:
            return key, S
    return None


# ---------------------------------------------------------------- accuracy
acc = rows(os.path.join(STEP9, "acc.csv"))
dg, err = {}, defaultdict(dict)  # err[(family, phi)][S] = max_ab
autos = []
for r in acc:
    phi = float(r["phi"])
    if r["method"] == "dgemm":
        dg[phi] = num(r["max_ab"])
        continue
    fs = family_of(r["method"])
    if fs:
        err[(fs[0], phi)][fs[1]] = num(r["max_ab"])
    elif "auto" in r["method"]:
        autos.append(r)

need = {}
if dg:
    print("## Accuracy (n = 4096, max |c - ref| / (|A||B|))\n")
    for phi in sorted(dg):
        print(f"phi = {phi:g}, cuBLAS DGEMM {dg[phi]:.2e}\n")
        print("| method | smallest S or N at DGEMM level | INT8 products | error there |")
        print("|---|---|---|---|")
        for key, label, scheme, _ in FAMILIES:
            d = err.get((key, phi), {})
            ok = [S for S in sorted(d) if d[S] <= dg[phi]]
            need[(key, phi)] = ok[0] if ok else None
            if d:
                write(f"ext_acc_{key}_phi{phi:g}.dat", ["S", "products", "max_ab"],
                      [(S, products(scheme, S), d[S]) for S in sorted(d)])
            if ok:
                print(f"| {label} | {ok[0]} | {products(scheme, ok[0])} | {d[ok[0]]:.2e} |")
            else:
                print(f"| {label} | - | - | - |")
        print()
    write("ext_acc_dgemm.dat", ["phi", "max_ab"], sorted(dg.items()))
    print("## Automatic choices (n = 4096)\n")
    print("| phi | method | S | max_ab | DGEMM max_ab | ratio |")
    print("|---|---|---|---|---|---|")
    for r in sorted(autos, key=lambda r: (float(r["phi"]), r["method"])):
        phi = float(r["phi"])
        e = num(r["max_ab"])
        print(f"| {phi:g} | {r['method']} | {r['S']} | {e:.2e} | {dg[phi]:.2e} | "
              f"{e / dg[phi]:.2f} |")
    print()

# ---------------------------------------------------------------- grid
grid = rows(os.path.join(STEP9, "grid.csv"))
if grid:
    tf = defaultdict(list)
    gerr = {}
    for r in grid:
        tf[r["method"]].append(num(r["tflops"]))
        if r["run"] == "1" and not math.isnan(num(r["max_ab"])):
            gerr[r["method"]] = num(r["max_ab"])
    g = {m: Runs(v) for m, v in tf.items()}
    dgt = g["dgemm"].med if "dgemm" in g else NAN
    print(f"## Throughput, m = n = k = 8192, phi = 0.5 ({len(g['dgemm'].xs) if 'dgemm' in g else 0} runs)\n")
    print(f"cuBLAS DGEMM {dgt:.3f} TFLOPS, error {gerr.get('dgemm', NAN):.2e}\n")
    print("| method | S or N | INT8 products | TFLOPS (median) | spread | x DGEMM | error (n = 8192) |")
    print("|---|---|---|---|---|---|---|")
    for key, label, scheme, cfg in FAMILIES:
        pts = []
        for S in range(1, 21):
            m = cfg(S)
            if m not in g:
                continue
            e = gerr.get(m, NAN)
            pts.append((g[m].med, e, S, products(scheme, S), g[m].lo, g[m].hi))
            print(f"| {label} | {S} | {products(scheme, S)} | {g[m].med:.3f} | "
                  f"{100 * g[m].spread:.1f}% | {g[m].med / dgt:.2f} | {e:.2e} |")
        if pts:
            write(f"ext_grid_{key}.dat", ["tflops", "max_ab", "S", "products", "lo", "hi"], pts)
    print()
    write("ext_grid_dgemm.dat", ["tflops", "max_ab"], [(dgt, gerr.get("dgemm", NAN))])

    # Speed at the accuracy of DGEMM (configuration from n = 4096).
    if need:
        print("## Speed at DGEMM accuracy (configuration from n = 4096, TFLOPS at n = 8192)\n")
        keys = [k for k, *_ in FAMILIES]
        print("| phi | " + " | ".join(l for _, l, _, _ in FAMILIES) + " |")
        print("|---|" + "---|" * len(FAMILIES))
        for phi in sorted(dg):
            cells = []
            for key, _, _, cfg in FAMILIES:
                S = need.get((key, phi))
                if not S:
                    cells.append("-")
                elif cfg(S) in g:
                    cells.append(f"{g[cfg(S)].med:.2f} ({S})")
                else:
                    cells.append(f"not run ({S})")
            print(f"| {phi:g} | " + " | ".join(cells) + " |")
        print()

# ---------------------------------------------------------------- n and k
LABEL = {"dgemm": "cuBLAS DGEMM", "v4:8": "this work (v4, S = 8)",
         "ozimmu_orig:9": "ozIMMU (S = 9)", "ozimmu_ef:9": "ozIMMU-EF (S = 9)",
         "ozimmu_h:8": "ozIMMU-H (S = 8)", "gemmul8f:14": "GEMMul8 fast (N = 14)",
         "gemmul8a:14": "GEMMul8 accurate (N = 14)"}
for part, col in (("sizes", "n"), ("k", "k")):
    rs = rows(os.path.join(STEP9, f"{part}.csv"))
    if not rs:
        continue
    g = defaultdict(list)
    for r in rs:
        g[(r["method"], int(r[col]))].append(num(r["tflops"]))
    g = {key: Runs(v) for key, v in g.items()}
    xs = sorted({x for _, x in g})
    ms = [m for m in LABEL if any((m, x) in g for x in xs)]
    print(f"## Throughput versus {col} (phi = 0.5, DGEMM accuracy, median TFLOPS)\n")
    print(f"| {col} | " + " | ".join(LABEL[m] for m in ms) + " | v4 / best other |")
    print("|---|" + "---|" * (len(ms) + 1))
    for x in xs:
        cells = [f"{g[(m, x)].med:.2f}" if (m, x) in g else "" for m in ms]
        others = [g[(m, x)].med for m in ms if m not in ("v4:8", "dgemm") and (m, x) in g]
        ratio = g[("v4:8", x)].med / max(others) if others and ("v4:8", x) in g else NAN
        print(f"| {x} | " + " | ".join(cells) + f" | {ratio:.2f} |")
    print()
    for m in ms:
        write(f"ext_{part}_{m.replace(':', '_')}.dat", [col, "med", "lo", "hi"],
              [(x, g[(m, x)].med, g[(m, x)].lo, g[(m, x)].hi) for x in xs if (m, x) in g])

# ---------------------------------------------------------------- automatic
au = rows(os.path.join(STEP9, "auto.csv"))
if au:
    print("## Automatic choices with their cost (n = 4096; TFLOPS include the choice)\n")
    print("| phi | method | S | TFLOPS | max_ab | / DGEMM max_ab |")
    print("|---|---|---|---|---|---|")
    d0 = {r["phi"]: num(r["max_ab"]) for r in au if r["method"] == "dgemm"}
    for r in sorted(au, key=lambda r: (float(r["phi"]), r["method"])):
        e = num(r["max_ab"])
        print(f"| {float(r['phi']):g} | {r['method']} | {r['S']} | {num(r['tflops']):.2f} | "
              f"{e:.2e} | {e / d0[r['phi']]:.2f} |")
    print()

# ---------------------------------------------------------------- Cholesky
ch = rows(os.path.join(STEP9, "chol.csv")) + rows(os.path.join(STEP9, "chol_cusolver.csv"))
if ch:
    t = defaultdict(list)
    upd, berr = defaultdict(list), {}
    for r in ch:
        key = (r["method"], int(r["n"]))
        t[key].append(num(r["seconds"]))
        upd[key].append(num(r["update_s"]) + num(r["probe_s"] or "0"))
        if not math.isnan(num(r["berr_norm"])):
            berr[key] = num(r["berr_norm"])
    t = {key: Runs(v) for key, v in t.items()}
    print("## Blocked Cholesky (nb = 512, phi = 0.5, median of up to 3 runs)\n")
    print("| n | method | runs | seconds | spread | x cuSOLVER | update + choice s | backward error |")
    print("|---|---|---|---|---|---|---|---|")
    for n in sorted({n for _, n in t}):
        base = t.get(("cusolver", n))
        for (m, nn), v in sorted(t.items(), key=lambda kv: kv[1].med):
            if nn != n:
                continue
            u = Runs(upd[(m, n)]).med if m != "cusolver" else NAN
            print(f"| {n} | {m} | {len(v.xs)} | {v.med:.3f} | {100 * v.spread:.1f}% | "
                  f"{base.med / v.med if base else NAN:.2f} | {u:.3f} | "
                  f"{berr.get((m, n), NAN):.1e} |")
    print()
    write("ext_chol.dat", ["method", "n", "seconds", "update_s"],
          [(m.replace(":", "_").replace("+", "_").replace("/", "_"), n, v.med,
            Runs(upd[(m, n)]).med) for (m, n), v in sorted(t.items())])

# ---------------------------------------------------------------- kernels
# nsys cuda_gpu_kern_sum of one call (m = n = 8192, after one warm-up call),
# files prof_<binary>_<method>_k<k>.csv. Single calls of short products run
# at lower clocks than the timed medians, so shares are compared, not times.
KINDS = [("INT8 products", ("i8816gemm", "imma", "igemm", "fused_kernel")),
         ("accumulation", ("accumulate", "axby", "init_accumulator", "undo_scaling", "mod_")),
         ("splitting", ("split", "extract_int8", "row_exp", "col_exp", "fill_int",
                        "scaling", "calc_sft"))]
prof = []
for fn in sorted(os.listdir(STEP9)):
    if not (fn.startswith("prof_") and fn.endswith(".csv")):
        continue
    stem, k = fn[5:-4].rsplit("_k", 1)
    flavor, rest = stem.split("_", 1)
    head, s = rest.rsplit("_", 1)
    m = f"ozimmu_{flavor}:{s}" if head == "ozimmu" else f"{head}:{s}"
    fs = family_of(m)
    if not fs:
        continue
    scheme = next(sc for key, _, sc, _ in FAMILIES if key == fs[0])
    ms = defaultdict(float)
    with open(os.path.join(STEP9, fn)) as f:
        for r in csv.DictReader(f):
            kind = next((kd for kd, keys in KINDS if any(x in r["Name"] for x in keys)), "other")
            ms[kind] += num(r["Total Time (ns)"]) / 1e6
    prof.append((m, int(k), products(scheme, fs[1]), ms))
if prof:
    print("## Kernel time of one call by kind (nsys, m = n = 8192)\n")
    print("| k | method | INT8 products | total ms | INT8 ms | ms per product | "
          "accumulation ms | splitting ms | other ms | outside INT8 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m, k, P, ms in sorted(prof, key=lambda x: (-x[1], x[0])):
        tot = sum(ms.values())
        i8 = ms["INT8 products"]
        print(f"| {k} | {m} | {P} | {tot:.1f} | {i8:.1f} | {i8 / P:.2f} | "
              f"{ms['accumulation']:.1f} | {ms['splitting']:.1f} | {ms['other']:.1f} | "
              f"{100 * (tot - i8) / tot:.0f}% |")
    print()
    write("ext_prof.dat", ["method", "k", "products", "int8", "accumulation", "splitting", "other"],
          [(m.replace(":", "_"), k, P, ms["INT8 products"], ms["accumulation"],
            ms["splitting"], ms["other"]) for m, k, P, ms in sorted(prof, key=lambda x: (-x[1], x[0]))])
