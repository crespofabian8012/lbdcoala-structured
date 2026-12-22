#!/usr/bin/env python3
"""add_missing.py: give simulated cells real-data-like missing genotypes.

The simulator has no missing data and the same dropout for every cell. In the
TNBC data each cell has its own missing fraction (21-42%). This script copies
every .phy in --in-dir to --out-dir and, for each cell (not 'healthycell'),
sets a fraction f_cell ~ Uniform(--min, --max) of its genotypes to '?'.

Columns that no longer show any non-reference genotype become observed
invariant sites: nSobs and nInvobs in the file name are updated (both the
'nSobs=12' and 'nSobs_12' spellings), so the XML generators pick up the right
counts.

    python3 add_missing.py --in-dir Results_ctrl_ADO08 --out-dir Results_ctrl_ADO08_miss
"""
import argparse
import random
import re
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--in-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--pattern", default="*.phy")
ap.add_argument("--min", type=float, default=0.20)
ap.add_argument("--max", type=float, default=0.45)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--ref", default="healthycell", help="all-reference root row (kept intact)")
a = ap.parse_args()

rng = random.Random(a.seed)
out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
MISSING = set("?N-")

files = sorted(Path(a.in_dir).glob(a.pattern))
if not files:
    raise SystemExit(f"no {a.pattern} in {a.in_dir}")
for f in files:
    lines = [l for l in f.read_text().splitlines() if l.strip()]
    rows = [l.split() for l in lines[1:]]
    names = [r[0] for r in rows]
    seqs = [list("".join(r[1:])) for r in rows]
    m = len(seqs[0])
    ref = seqs[names.index(a.ref)] if a.ref in names else None
    fr = {}
    for i, n in enumerate(names):
        if n == a.ref:
            continue
        f_i = rng.uniform(a.min, a.max)
        fr[n] = f_i
        for j in range(m):
            if rng.random() < f_i:
                seqs[i][j] = "?"
    # columns still variable among the cells
    cells = [i for i, n in enumerate(names) if n != a.ref]
    def is_var(j):
        obs = [seqs[i][j] for i in cells if seqs[i][j] not in MISSING]
        if ref is not None:
            return any(g != ref[j] for g in obs)
        return len(set(obs)) > 1
    keep = [j for j in range(m) if is_var(j)]
    lost = m - len(keep)
    name = f.name
    mm = re.search(r"nSobs([=_])(\d+)", name)
    mi = re.search(r"nInvobs([=_])(\d+)", name)
    if mm:
        name = name[:mm.start()] + f"nSobs{mm.group(1)}{len(keep)}" + name[mm.end():]
    if mi:
        mi = re.search(r"nInvobs([=_])(\d+)", name)
        name = name[:mi.start()] + f"nInvobs{mi.group(1)}{int(mi.group(2)) + lost}" + name[mi.end():]
    w = max(len(n) for n in names) + 2
    with open(out_dir / name, "w") as fh:
        fh.write(f"{len(names)} {len(keep)}\n")
        for n, s in zip(names, seqs):
            fh.write(n.ljust(w) + "".join(s[j] for j in keep) + "\n")
    print(f"{f.name}\n  -> {name}   ({lost} columns became invariant; "
          f"missing per cell {min(fr.values()):.0%}-{max(fr.values()):.0%})")
