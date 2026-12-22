#!/usr/bin/env python3
"""summarize_clones.py: which cells form the clones in a structured LBD run.

Needs the three files of one run made from an XML prepared with add_clone_log.py:
  --clones  <stem>_clones.log   cell-to-clone assignment per sample
  --trace   <stem>.log          activeKParam, deltaParams, TParams, xParams
  --trees   <stem>.trees        only for the cell names (Translate block)

For the samples with K = 2 it reports
  * the size of the smaller ("extra") clone,
  * for every cell, the posterior probability that it is in the extra clone,
  * the most frequent extra-clone memberships, with that clone's Delta and x.
The extra clone is the SMALLER of the two (label-free; ties: the one with the
larger Delta). --csv writes the per-cell table and the cell-by-cell
co-clustering matrix (P(two cells in the same clone), over all K).
"""
import argparse
import collections
import re
import sys

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--clones", required=True)
ap.add_argument("--trace", required=True)
ap.add_argument("--trees", required=True)
ap.add_argument("--burnin", type=float, default=0.2)
ap.add_argument("--top", type=int, default=8)
ap.add_argument("--csv", default=None, help="prefix for <prefix>_cells.csv and <prefix>_coclustering.csv")
a = ap.parse_args()


def translate_names(path):
    names, on = {}, False
    with open(path) as fh:
        for line in fh:
            t = line.strip()
            if t.lower().startswith("translate"):
                on = True
                continue
            if on:
                end = t.endswith(";")
                t = t.rstrip(",;").strip()
                if t:
                    k, v = t.split(None, 1)
                    names[int(k)] = v.strip().strip("'\"")
                if end:
                    break
            if t.lower().startswith("tree "):
                break
    if not names:
        sys.exit(f"no Translate block in {path}")
    return [names[i] for i in sorted(names)]


def read_clones(path):
    rows = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#") or line.startswith("Sample"):
                continue
            parts = line.rstrip("\n").split("\t")
            rows[int(parts[0])] = [int(x) for x in " ".join(parts[1:]).split()]
    return rows


def read_trace(path):
    with open(path) as fh:
        lines = [l.rstrip("\n").split("\t") for l in fh if l.strip() and not l.startswith("#")]
    head = lines[0]
    col = {h: i for i, h in enumerate(head)}
    out = {}
    for r in lines[1:]:
        out[int(float(r[0]))] = r
    return col, out


names = translate_names(a.trees)
clones = read_clones(a.clones)
col, trace = read_trace(a.trace)
for need in ("activeKParam", "deltaParams.1", "TParams.1", "xParams.1"):
    if need not in col:
        sys.exit(f"trace log has no column {need}")

samples = sorted(set(clones) & set(trace))
if not samples:
    sys.exit("no common sample numbers between the clone log and the trace log")
samples = samples[int(len(samples) * a.burnin):]
n = len(names)
bad = [s for s in samples if len(clones[s]) != n]
if bad:
    sys.exit(f"{len(bad)} samples have {len(clones[bad[0]])} assignments but the tree has {n} cells")

print(f"{len(samples)} samples after {a.burnin:.0%} burn-in, {n} cells")
Ks = collections.Counter(int(float(trace[s][col["activeKParam"]])) for s in samples)
print("posterior on K: " + "  ".join(f"K={k}: {Ks[k]/len(samples):.2f}" for k in sorted(Ks)))

# co-clustering over all samples
co = np.zeros((n, n))
for s in samples:
    z = np.array(clones[s])
    co += (z[:, None] == z[None, :])
co /= len(samples)

k2 = [s for s in samples if int(float(trace[s][col["activeKParam"]])) == 2]
if not k2:
    print("no K = 2 samples")
else:
    in_extra = np.zeros(n)
    sizes = collections.Counter()
    sets = collections.Counter()
    set_delta = collections.defaultdict(list)
    set_x = collections.defaultdict(list)
    for s in k2:
        z = clones[s]
        labs = sorted(set(z))
        if len(labs) != 2:
            continue
        cnt = {l: z.count(l) for l in labs}
        d = {l: float(trace[s][col[f"deltaParams.{l + 1}"]]) for l in labs}
        x = {l: float(trace[s][col[f"xParams.{l + 1}"]]) for l in labs}
        extra = min(labs, key=lambda l: (cnt[l], -d[l]))
        members = tuple(i for i in range(n) if z[i] == extra)
        for i in members:
            in_extra[i] += 1
        sizes[len(members)] += 1
        sets[members] += 1
        set_delta[members].append(d[extra])
        set_x[members].append(x[extra])
    m = sum(sizes.values())
    in_extra /= m
    print(f"\nK = 2 samples: {m}")
    print("size of the extra (smaller) clone:  " +
          "  ".join(f"{k} cells: {v/m:.0%}" for k, v in sorted(sizes.items())))
    print("\nP(cell in the extra clone | K = 2):")
    for i in np.argsort(-in_extra):
        bar = "#" * int(round(40 * in_extra[i]))
        print(f"  {names[i]:16s} {in_extra[i]:5.2f}  {bar}")
    print(f"\nmost frequent extra-clone memberships (of {m} K = 2 samples):")
    for mem, v in sets.most_common(a.top):
        dl = np.median(set_delta[mem]); xl = np.median(set_x[mem])
        print(f"  {v/m:5.1%}  Delta {dl:7.2f}  x {xl:4.2f}  " + ", ".join(names[i] for i in mem))
    if a.csv:
        with open(a.csv + "_cells.csv", "w") as fh:
            fh.write("cell,p_extra_clone_given_K2\n")
            for i in range(n):
                fh.write(f"{names[i]},{in_extra[i]:.4f}\n")

if a.csv:
    with open(a.csv + "_coclustering.csv", "w") as fh:
        fh.write("cell," + ",".join(names) + "\n")
        for i in range(n):
            fh.write(names[i] + "," + ",".join(f"{v:.3f}" for v in co[i]) + "\n")
    print(f"\nCSV -> {a.csv}_cells.csv, {a.csv}_coclustering.csv")
