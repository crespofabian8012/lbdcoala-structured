#!/usr/bin/env python3
"""
summarize_lbd1pop.py: posterior summaries of one-population LBD runs (lbdcoala,
XMLs from make_lbd1pop_xml.py): Delta, T_origin, Delta*T, tree height, clock
rate and the GT16 error model, with median, 95% HPD and ESS.

  python3 summarize_lbd1pop.py --log-dir DIR [--pattern '*_lbd1pop*.log']
                               [--burnin 0.2] [--csv out.csv]

Runs are labelled by seed prefix (seed1_, seed2_), the cell set (tumour /
normal) and nInvobs, so 10M and 30M runs or two seeds appear side by side.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

COLS = [("Delta", "Delta", 2), ("T_origin", "T", 3), ("deltaTimesT", "Delta*T", 2),
        ("treeHeight", "tree height", 3), ("clockRate", "clock rate", 3),
        ("error.delta", "delta (ADO)", 3), ("error.epsilon", "epsilon", 3),
        ("likelihood", "likelihood", 6)]


def hpd(x, mass=0.95):
    x = np.sort(x[~np.isnan(x)])
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    k = max(1, int(np.floor(mass * n)))
    w = x[k:] - x[:n - k]
    i = int(np.argmin(w))
    return float(x[i]), float(x[i + k])


def ess(x):
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10 or np.var(x) == 0:
        return float("nan")
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[n - 1:] / (np.var(x) * n)
    s = 0.0
    for k in range(1, n):
        if ac[k] < 0.05:
            break
        s += ac[k]
    return n / (1 + 2 * s)


def read_log(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.strip() and not l.startswith("#")]
    h = rows[0]
    D = np.array([[float(c) if c not in ("N", "NaN", "") else np.nan for c in r]
                  for r in rows[1:] if len(r) == len(h)])
    return h, D


def label(fname):
    sd = re.match(r"(seed\d+)_", fname)
    cells = "normal" if "normal" in fname.lower() else ("tumour" if "tumour" in fname.lower() else "")
    n = re.search(r"_n=(\d+)", fname)
    ni = re.search(r"nInvobs=(\d+)", fname)
    parts = [sd.group(1) if sd else "",
             (cells + (f"({n.group(1)})" if n else "")) if cells or n else "",
             ("nInv=%.3gM" % (int(ni.group(1)) / 1e6)) if ni else ""]
    s = " ".join(p for p in parts if p)
    return s or fname[:30]


def fmt(v, p):
    if abs(v) != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return "%.3g" % v
    return "%.*f" % (p, v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--pattern", default="*_lbd1pop*.log")
    ap.add_argument("--burnin", type=float, default=0.2)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.log_dir, a.pattern)))
    if not files:
        sys.exit("no logs match %s in %s" % (a.pattern, a.log_dir))
    out = []
    for f in files:
        h, D = read_log(f)
        D = D[int(a.burnin * len(D)):]
        r = {"file": os.path.basename(f), "run": label(os.path.basename(f)), "n_samples": len(D)}
        print("\n== %s   [%s]   %d samples after %.0f%% burn-in"
              % (r["run"], r["file"], len(D), 100 * a.burnin))
        print("  %-13s %12s   %-28s %7s" % ("parameter", "median", "95% HPD", "ESS"))
        for col, name, p in COLS:
            if col not in h:
                continue
            v = D[:, h.index(col)]
            lo, hi = hpd(v)
            e = ess(v)
            med = float(np.nanmedian(v))
            r.update({f"{col}_median": med, f"{col}_lo": lo, f"{col}_hi": hi, f"{col}_ess": e})
            flag = "  <-- ESS < 200" if (e == e and e < 200 and col != "likelihood") else ""
            print("  %-13s %12s   [%s, %s]%s %7.0f%s"
                  % (name, fmt(med, p), fmt(lo, p), fmt(hi, p),
                     " " * max(0, 24 - len(fmt(lo, p)) - len(fmt(hi, p))), e, flag))
        out.append(r)
    if len(out) > 1:
        print("\nSide by side (median [95% HPD]):")
        print("  %-24s %-24s %-26s %-24s %-14s" % ("run", "Delta", "T", "clock rate", "delta (ADO)"))
        for r in out:
            def c(col, p):
                if f"{col}_median" not in r:
                    return "-"
                return "%s [%s, %s]" % (fmt(r[f"{col}_median"], p), fmt(r[f"{col}_lo"], p), fmt(r[f"{col}_hi"], p))
            print("  %-24s %-24s %-26s %-24s %-14s" % (r["run"], c("Delta", 1), c("T_origin", 3),
                                                     c("clockRate", 2), c("error.delta", 3)))
    if a.csv:
        keys = sorted({k for r in out for k in r})
        with open(a.csv, "w") as f:
            f.write(",".join(keys) + "\n")
            for r in out:
                f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
        print("\nCSV -> %s" % a.csv)


if __name__ == "__main__":
    main()
