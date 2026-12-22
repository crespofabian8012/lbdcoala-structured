#!/usr/bin/env python3
"""trunk_check.py: clonal ("trunk") mutations and the root split.

1. --phy: counts sites where (almost) every observed cell carries the mutation
   (trunk/clonal). In the BEAST tree the root is the tumour MRCA with genotype
   AA, so there is no branch above the MRCA to carry such mutations. They can
   only be explained by a lopsided root or by dropout. Writes
   <stem>_notrunk.phy without them (same nInvobs, nSobs updated in the name).
2. --trees: size of the smaller side of the root split in the posterior trees
   (1 = a single cell split off at the root).
"""
import argparse, re, collections
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--phy")
ap.add_argument("--trees", nargs="*", default=[])
ap.add_argument("--frac", type=float, default=0.9, help="trunk: non-ref in >= frac of observed cells")
ap.add_argument("--min-obs", type=int, default=4, help="trunk: at least this many observed cells")
ap.add_argument("--burnin", type=float, default=0.2)
ap.add_argument("--drop", default="", help="comma-separated cells to remove; writes <stem>_drop-<cells>.phy "
                "(columns left without any non-ref call move into nInvobs)")
a = ap.parse_args()

if a.phy:
    lines = [l for l in open(a.phy).read().splitlines() if l.strip()]
    rows = [l.split() for l in lines[1:]]
    names = [r[0] for r in rows]; seqs = [r[1] for r in rows]
    if "healthycell" in names:
        ref = seqs[names.index("healthycell")]
    else:
        ref = "A" * len(seqs[0])
    cells = [i for i, n in enumerate(names) if n != "healthycell"]
    keep, trunk, hist = [], 0, collections.Counter()
    for j in range(len(ref)):
        obs = [seqs[i][j] for i in cells if seqs[i][j] not in "?N-"]
        nonref = sum(g != ref[j] for g in obs)
        f = nonref / len(obs) if obs else 0
        hist[min(int(f * 10), 9)] += 1
        if len(obs) >= a.min_obs and f >= a.frac:
            trunk += 1
        else:
            keep.append(j)
    m = len(ref)
    print(f"{Path(a.phy).name}: {len(cells)} cells, {m} SNVs")
    print("fraction of observed cells carrying the mutation:")
    for b in range(10):
        print(f"  {b/10:.1f}-{(b+1)/10:.1f}  {hist[b]:5d}  " + "#" * (60 * hist[b] // m))
    print(f"trunk (>= {a.frac:.0%} of >= {a.min_obs} observed cells): {trunk} ({trunk/m:.0%})")
    print("\nper cell:  observed  missing  non-ref   het  alt-hom  private(only this cell non-ref)")
    nonref_cells = [[i for i in cells if seqs[i][j] not in "?N-" and seqs[i][j] != ref[j]] for j in range(m)]
    for i in cells:
        s_ = seqs[i]
        obs = sum(c not in "?N-" for c in s_)
        nr = [j for j in range(m) if s_[j] not in "?N-" and s_[j] != ref[j]]
        het = sum(s_[j] not in "ACGT" for j in nr)
        priv = sum(nonref_cells[j] == [i] for j in nr)
        print(f"  {names[i]:12s} {obs:6d}  {1-obs/m:6.0%}  {len(nr):6d}  {het:5d}  {len(nr)-het:6d}   {priv:5d}")
    stem = Path(a.phy).stem
    if re.search(r"nSobs=\d+", stem):
        new = re.sub(r"nSobs=\d+", f"notrunk_nSobs={len(keep)}", stem)
    else:
        new = stem + "_notrunk"
    out = Path(a.phy).with_name(new + ".phy")
    w = max(len(n) for n in names) + 2
    with open(out, "w") as fh:
        fh.write(f"{len(names)} {len(keep)}\n")
        for n, s in zip(names, seqs):
            fh.write(n.ljust(w) + "".join(s[j] for j in keep) + "\n")
    print(f"wrote {out}")
    if a.drop:
        dropset = set(x.strip() for x in a.drop.split(",") if x.strip())
        miss = dropset - set(names)
        if miss:
            raise SystemExit(f"--drop: unknown cell(s) {sorted(miss)}")
        rest = [i for i in cells if names[i] not in dropset]
        keepc, to_inv = [], 0
        for j in range(m):
            obs = [seqs[i][j] for i in rest if seqs[i][j] not in "?N-"]
            if any(g != ref[j] for g in obs):
                keepc.append(j)
            elif obs:
                to_inv += 1
        mm = re.search(r"nInvobs=(\d+)", stem)
        ninv = int(mm.group(1)) + to_inv if mm else None
        tag = "drop-" + "-".join(sorted(dropset))
        new = re.sub(r"(\d+)cells", f"{len(rest)}cells", stem)
        new = re.sub(r"nSobs=\d+", f"{tag}_nSobs={len(keepc)}", new) if "nSobs=" in new else new + "_" + tag
        if ninv is not None:
            new = re.sub(r"nInvobs=\d+", f"nInvobs={ninv}", new)
        out2 = Path(a.phy).with_name(new + ".phy")
        rows_out = [i for i in range(len(names)) if names[i] not in dropset]
        with open(out2, "w") as fh:
            fh.write(f"{len(rows_out)} {len(keepc)}\n")
            for i in rows_out:
                fh.write(names[i].ljust(w) + "".join(seqs[i][j] for j in keepc) + "\n")
        print(f"\ndropped {sorted(dropset)}: {m - len(keepc)} columns lost their variation "
              f"({to_inv} -> invariant, {m - len(keepc) - to_inv} all-missing removed)")
        print(f"wrote {out2}")

def leaves_split(nw):
    """sizes of the two root subtrees of a newick string (metadata removed)."""
    nw = re.sub(r"\[[^\]]*\]", "", nw).strip().rstrip(";")
    nw = re.sub(r":[0-9.eE+\-]+", "", nw)
    assert nw[0] == "(" and nw[-1] == ")"
    body, depth, parts, cur = nw[1:-1], 0, [], ""
    for c in body:
        if c == "(": depth += 1
        elif c == ")": depth -= 1
        if c == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += c
    parts.append(cur)
    return sorted(p.count(",") + 1 for p in parts)

def translate_map(path):
    tm, on = {}, False
    for l in open(path):
        t = l.strip().rstrip(",;")
        if t.lower().startswith("translate"):
            on = True; continue
        if on:
            if not t: continue
            parts = t.split()
            if len(parts) == 2:
                tm[parts[0]] = parts[1]
            if l.strip().endswith(";"):
                break
    return tm

def small_side_names(nw, tm):
    nw = re.sub(r"\[[^\]]*\]", "", nw).strip().rstrip(";")
    nw = re.sub(r":[0-9.eE+\-]+", "", nw)
    body, depth, parts, cur = nw[1:-1], 0, [], ""
    for c in body:
        if c == "(": depth += 1
        elif c == ")": depth -= 1
        if c == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += c
    parts.append(cur)
    small = min(parts, key=lambda p: p.count(","))
    labs = re.findall(r"[^(),\s]+", small)
    return tuple(sorted(tm.get(x, x) for x in labs))

for tf in a.trees:
    tm = translate_map(tf)
    trees = [l.split("=", 1)[1] for l in open(tf) if l.strip().lower().startswith("tree ")]
    trees = trees[int(len(trees) * a.burnin):]
    c = collections.Counter(leaves_split(t)[0] for t in trees)
    n = sum(c.values())
    print(f"\n{Path(tf).name}: smaller side of the root split ({n} trees)")
    for k in sorted(c):
        print(f"  {k:3d} cell(s): {c[k]/n:6.1%}")
    who = collections.Counter(small_side_names(t, tm) for t in trees)
    print("  cells on the smaller side:")
    for k, v in who.most_common(5):
        print(f"    {', '.join(k):40s} {v/n:6.1%}")
