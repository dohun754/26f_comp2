#!/usr/bin/env python3
"""Turn the measurement CSVs into whitespace-separated .dat files for pgfplots.

Usage: python3 -I script/prepare_plots.py <results_dir> <out_dir> [<bench_dir> <label> ...]
The optional (bench_dir, label) pairs add raw cuBLAS throughput at n = 8192
from bench_square.csv as raw_<label>.dat. Only the standard library is used.
"""
import csv
import os
import re
import sys
from collections import defaultdict

RES, OUT = sys.argv[1:3]
EXTRA = list(zip(sys.argv[3::2], sys.argv[4::2]))
os.makedirs(OUT, exist_ok=True)

# The drivers print the implementation names; the recorded data and the file
# names of the figures use the earlier identifiers oz_v1 ... oz_v6.
VARIANTS = ("pairwise", "levelwise", "fused-7", "fused-8", "fused-crt", "hybrid")


def ident(m):
    """Method label of the drivers -> identifier of the recorded data."""
    x = re.fullmatch(r"(%s)(-b8)?" % "|".join(VARIANTS), m)
    return f"oz_v{VARIANTS.index(x[1]) + 1}{'b8' if x[2] else ''}" if x else m


def rows(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.startswith("#")]
    header = None
    out = []
    for r in csv.reader(lines):
        if header is None or r[0] in ("method", "kind"):
            header = r
            continue
        d = dict(zip(header, r))
        if "method" in d:
            d["method"] = ident(d["method"])
        out.append(d)
    return out


def write(name, cols, data):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(" ".join(cols) + "\n")
        for d in data:
            f.write(" ".join(str(x) for x in d) + "\n")


# Raw cuBLAS throughput (bench_gemm): one file per kind.
for r_name, tag in (("bench_square.csv", "sq"), ("bench_ksweep.csv", "k")):
    by = defaultdict(list)
    for r in rows(r_name):
        by[r["kind"]].append((int(r["n"]) if tag == "sq" else int(r["k"]), float(r["tflops"])))
    for kind, d in by.items():
        write(f"bench_{tag}_{kind}.dat", ["x", "tflops"], sorted(d))

# Emulation throughput versus n (S = 8) and versus k.
for r_name, key, tag in (("perf_sizes.csv", "n", "n"), ("perf_k.csv", "k", "k")):
    by = defaultdict(list)
    for r in rows(r_name):
        by[r["method"]].append((int(r[key]), float(r["tflops"]), float(r["seconds"])))
    for meth, d in by.items():
        write(f"perf_{tag}_{meth}.dat", ["x", "tflops", "seconds"], sorted(d))

# Throughput versus S (n = 8192).
by = defaultdict(list)
for r in rows("perf_slices.csv") + rows("perf_sizes.csv"):
    if int(r["n"]) == 8192 and r["method"].startswith("oz"):
        by[r["method"]].append((int(r["S"]), float(r["tflops"])))
for meth, d in by.items():
    write(f"perf_S_{meth}.dat", ["S", "tflops"], sorted(set(d)))

# Time breakdown at n = 8192, S = 8 (milliseconds).
bd = []
for r in rows("perf_sizes.csv"):
    if int(r["n"]) == 8192 and r["method"].startswith("oz"):
        t, ts = float(r["seconds"]), float(r["split_s"])
        tp, tg = float(r["products_s"]), float(r["gemm_s"])
        bd.append((r["method"].replace("oz_", ""), 1e3 * ts, 1e3 * tg, 1e3 * max(tp - tg, 0.0),
                   1e3 * max(t - ts - tp, 0.0)))
write("breakdown_8192.dat", ["method", "split", "gemm", "accum", "other"], bd)

# Accuracy versus S, one file per phi, plus the DGEMM level.
by = defaultdict(list)
dg = []
for r in rows("acc_n4096.csv"):
    phi = float(r["phi"])
    if r["method"] == "dgemm":
        dg.append((phi, float(r["max_rel"]), float(r["max_ab"])))
    else:
        by[phi].append((int(r["S"]), float(r["max_rel"]), float(r["mean_rel"]),
                        float(r["max_ab"])))
for phi, d in by.items():
    write(f"acc_phi{phi:g}.dat", ["S", "max_rel", "mean_rel", "max_ab"], sorted(d))
write("acc_dgemm.dat", ["phi", "max_rel", "max_ab"], sorted(dg))
# Raw cuBLAS throughput at n = 8192 per GPU.
for bdir, label in EXTRA:
    d = []
    for r in rows(os.path.relpath(os.path.join(bdir, "bench_square.csv"), RES)):
        if int(r["n"]) == 8192 and r["kind"] in ("dgemm", "sgemm", "hgemm", "igemm_tn"):
            d.append((r["kind"], float(r["tflops"])))
    write(f"raw_{label}.dat", ["kind", "tflops"], d)

print("wrote", len(os.listdir(OUT)), "files to", OUT)
