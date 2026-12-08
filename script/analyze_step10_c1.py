#!/usr/bin/env python3
"""Step 10 follow-up (c1): the automatic choices before and after the faster
probe (script/run_choice.sh against script/run_crt.sh and, for
ozgemm auto, Step 5; standard library only).

Usage: python3 -I script/analyze_step10_c1.py <final_dir> <c1_dir> <step5_dir> [<out_dir>]
Markdown tables go to stdout, .dat files of the c1 runs (c1_k_*, c1_sizes_*:
median, min, max) to out_dir if given. Repeated runs are summarized by the
median.
"""
import builtins
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict

FINAL, C1, STEP5 = sys.argv[1:4]
OUT = sys.argv[4] if len(sys.argv) > 4 else None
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


def med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.median(xs) if xs else NAN


def change(a, b):
    return f"{100 * (b / a - 1):+.1f}%" if a == a and b == b and a else "-"


# ------------------------------------------------------------ ozgemm auto
old = {(r["method"], float(r["phi"])): r for r in rows(os.path.join(STEP5, "auto_n4096.csv"))}
new = {(r["method"], float(r["phi"])): r for r in rows(os.path.join(C1, "ozauto.csv"))}
if new:
    print("## ozgemm auto (n = 4096; TFLOPS include the choice): Step 5 -> c1\n")
    print("| phi | method | S | probe ms | TFLOPS | max_ab |")
    print("|---|---|---|---|---|---|")
    for key in sorted(new, key=lambda k: (k[1], k[0])):
        b, a = new[key], old.get(key, {})
        if key[0] == "dgemm":
            continue
        print(f"| {key[1]:g} | {key[0]} | {a.get('S', '-')} -> {b['S']} | "
              f"{1e3 * num(a.get('probe_s')):.2f} -> {1e3 * num(b['probe_s']):.2f} | "
              f"{num(a.get('tflops')):.2f} -> {num(b['tflops']):.2f} | "
              f"{num(a.get('max_ab')):.2e} -> {num(b['max_ab']):.2e} |")
    print()

# ------------------------------------------------------------ extcmp auto
old = {(r["method"], float(r["phi"])): r for r in rows(os.path.join(FINAL, "auto.csv"))}
new = {(r["method"], float(r["phi"])): r for r in rows(os.path.join(C1, "auto.csv"))}
if new:
    print("## extcmp automatic choices (n = 4096; TFLOPS include the choice): final -> c1\n")
    print("| phi | method | S | TFLOPS | change | max_ab | / DGEMM max_ab |")
    print("|---|---|---|---|---|---|---|")
    for key in sorted(new, key=lambda k: (k[1], k[0])):
        b, a = new[key], old.get(key, {})
        dg = num(new[("dgemm", key[1])]["max_ab"])
        print(f"| {key[1]:g} | {key[0]} | {a.get('S', '-')} -> {b['S']} | "
              f"{num(a.get('tflops')):.2f} -> {num(b['tflops']):.2f} | "
              f"{change(num(a.get('tflops')), num(b['tflops']))} | "
              f"{num(a.get('max_ab')):.2e} -> {num(b['max_ab']):.2e} | {num(b['max_ab']) / dg:.2f} |")
    print()

# ------------------------------------------------------------ n and k
for part, col in (("k", "k"), ("sizes", "n")):
    g, runs = {}, {}
    for d in (FINAL, C1):
        acc = defaultdict(list)
        for r in rows(os.path.join(d, f"{part}.csv")):
            acc[(r["method"], int(r[col]))].append(num(r["tflops"]))
        g[d] = {key: med(v) for key, v in acc.items()}
        runs[d] = acc
    if not g[C1]:
        continue
    ms = sorted({m for m, _ in g[C1]})
    xs = sorted({x for _, x in g[C1]})
    print(f"## Throughput versus {col} (median TFLOPS): final -> c1\n")
    print(f"| {col} | " + " | ".join(ms) + " | v6 auto / v5 N = 14 (c1) |")
    print("|---|" + "---|" * (len(ms) + 1))
    for x in xs:
        cells = [f"{g[FINAL].get((m, x), NAN):.2f} -> {g[C1].get((m, x), NAN):.2f} "
                 f"({change(g[FINAL].get((m, x), NAN), g[C1].get((m, x), NAN))})" for m in ms]
        r = g[C1].get(("v6:auto", x), NAN) / g[C1].get(("v5:14", x), NAN)
        print(f"| {x} | " + " | ".join(cells) + f" | {r:.3f} |")
    print()
    if OUT:
        os.makedirs(OUT, exist_ok=True)
        for m in ms:
            with open(os.path.join(OUT, f"c1_{part}_{m.replace(':', '_')}.dat"), "w") as f:
                f.write(f"{col} med lo hi\n")
                for x in xs:
                    v = runs[C1].get((m, x))
                    if v:
                        f.write(f"{x} {med(v):.6g} {min(v):.6g} {max(v):.6g}\n")

# ------------------------------------------------------------ Cholesky
st = {}
for d in (FINAL, C1):
    acc = defaultdict(lambda: defaultdict(list))
    for f in ("chol.csv", "chol_cusolver.csv"):
        for r in rows(os.path.join(d, f)):
            key = (r["method"], int(r["n"]))
            for c in ("seconds", "probe_s", "update_s"):
                acc[key][c].append(num(r.get(c) or "nan"))
            acc[key]["berr"].append(num(r["berr_norm"]))
            acc[key]["S"].append(r.get("S", ""))
    st[d] = acc
if st[C1]:
    print("## Blocked Cholesky (nb = 512, median of runs): final -> c1\n")
    print("| n | method | seconds | change | x cuSOLVER (c1) | choice s | update s | S | "
          "backward error |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in sorted({n for _, n in st[C1]}):
        base = med(st[C1][("cusolver", n)]["seconds"])
        keys = sorted((k for k in st[C1] if k[1] == n),
                      key=lambda k: med(st[C1][k]["seconds"]))
        for key in keys:
            a, b = st[FINAL].get(key, {}), st[C1][key]
            s0, s1 = med(a.get("seconds", [])), med(b["seconds"])
            p0, p1 = med(a.get("probe_s", [])), med(b["probe_s"])
            u0, u1 = med(a.get("update_s", [])), med(b["update_s"])
            print(f"| {n} | {key[0]} | {s0:.3f} -> {s1:.3f} | {change(s0, s1)} | "
                  f"{base / s1:.2f} | {p0:.3f} -> {p1:.3f} | {u0:.3f} -> {u1:.3f} | "
                  f"{b['S'][0]} | {med(b['berr']):.1e} |")
    print()
