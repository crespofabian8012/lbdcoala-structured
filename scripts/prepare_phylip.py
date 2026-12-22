#!/usr/bin/env python3
"""
prepare_phylip.py: make a CellPhy-style GT16 PHYLIP ready for the BEAST
generators.

  * keeps or drops cells by a regular expression (e.g. drop the normal cells),
  * strips suffixes such as '.bam' from the names,
  * maps 'N' to '?' (missing genotype),
  * drops columns that became invariant or all-missing after removing cells
    (they are counted as invariant sites),
  * writes nSobs= / nInvobs= into the file name, so that the generators use the
    observed counts and switch the error model on.

nInvobs must come from the variant-calling step: the number of callable sites
that are not in the alignment. If it is unknown, give an estimate of the
callable exome (see the README): with the clock estimated, Delta and T do not
depend on it as long as it is large, only the clock rate does.

  python3 prepare_phylip.py in.phy --drop '^N' --strip .bam --n-inv 30000000 \
      --prefix W55_tumour
"""
import argparse
import re
import sys
from pathlib import Path


def read_phylip(path):
    lines = [l.rstrip("\n") for l in open(path) if l.strip()]
    n, m = map(int, lines[0].split()[:2])
    names, seqs = [], []
    for l in lines[1:n + 1]:
        name, seq = l.split(None, 1)
        names.append(name); seqs.append(seq.replace(" ", ""))
    if any(len(s) != m for s in seqs):
        sys.exit("sequence lengths differ from the header")
    return names, seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phy")
    ap.add_argument("--drop", default=None, help="regex of cell names to remove (e.g. '^N')")
    ap.add_argument("--keep", default=None, help="regex of cell names to keep")
    ap.add_argument("--strip", default=".bam", help="suffix to remove from names")
    ap.add_argument("--n-inv", type=int, required=True,
                    help="callable invariant sites NOT in the alignment")
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    names, seqs = read_phylip(a.phy)
    sel = [i for i, n in enumerate(names)
           if (a.keep is None or re.search(a.keep, n)) and
              (a.drop is None or not re.search(a.drop, n))]
    names = [names[i].removesuffix(a.strip) if a.strip else names[i] for i in sel]
    seqs = [seqs[i].upper().replace("N", "?") for i in sel]
    m = len(seqs[0])
    keep_cols, n_const = [], 0
    for j in range(m):
        states = {s[j] for s in seqs} - {"?", "-"}
        if len(states) <= 1:
            n_const += 1          # invariant (or all missing) among the kept cells
        else:
            keep_cols.append(j)
    seqs = ["".join(s[j] for j in keep_cols) for s in seqs]
    n_s, n_inv = len(keep_cols), a.n_inv + n_const
    prefix = a.prefix or Path(a.phy).stem.split(".")[0]
    out = Path(a.out_dir) / f"{prefix}_n={len(names)}_nSobs={n_s}_nInvobs={n_inv}.phy"
    w = max(len(n) for n in names) + 2
    with open(out, "w") as f:
        f.write(f"{len(names)} {n_s}\n")
        for n, s in zip(names, seqs):
            f.write(n.ljust(w) + s + "\n")
    miss = sum(s.count("?") for s in seqs) / (len(names) * max(n_s, 1))
    print(f"cells kept: {len(names)}  ({names[0]} .. {names[-1]})")
    print(f"columns: {m} -> variable {n_s}; {n_const} invariant/all-missing among the kept "
          f"cells moved to the invariant count")
    print(f"nInvobs = {a.n_inv} + {n_const} = {n_inv}   missing genotypes: {100 * miss:.1f}%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
