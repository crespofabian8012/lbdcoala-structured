#!/usr/bin/env python3
"""
03_make_phylip.py: GT16 PHYLIP alignment of the single nuclei from the
candidate SNVs of 02_call.sh, with the observed variable/invariant counts in the
file name (nSobs=, nInvobs=) for the structured / one-population BEAST XMLs.

Per cell and site (REF r, ALT a, read counts ref/alt, depth d = ref + alt):
    d < MIN_DP_CELL                              -> '?'   (missing)
    alt <= 1                                     -> r r   (homozygous reference)
    alt >= MIN_ALT_CELL and alt/d >= 0.9         -> a a   (homozygous alternative)
    alt >= MIN_ALT_CELL and 0.2 <= alt/d < 0.9   -> r a   (heterozygous, IUPAC code)
    otherwise                                    -> '?'
Allelic dropout and MDA errors are NOT corrected here: they are what the GT16
error model (error.delta, error.epsilon) is for.

A site is kept when
    * the bulk normal has depth >= MIN_DP_NORMAL and at most 1 alt read with
      VAF < 0.02 (not germline),
    * at least MIN_CELLS_ALT cells are non-reference (het or hom-alt),
    * at most half the cells are missing.

Invariant sites. callable_count.txt (02_call.sh) is the number of callable sites
(bulk normal depth >= MIN_DP_NORMAL and enough cells covered). Every candidate
SNV that is not kept (germline, one cell only, too much missing data) is
removed from the callable set too, so
    nInvobs = callable sites - all candidate SNVs
    nSobs   = kept SNVs (the alignment columns).
The invariant sites carry different reference bases, but GT16 (Jukes-Cantor
type, equal frequencies) and the GT16 error model are symmetric in the four
bases, so all of them can be placed in state AA (constantSiteWeights).

A 'healthycell' row (homozygous reference everywhere, the bulk normal) roots
the tree; the XML generator removes it from the BEAST alignment.

Usage (after 02_call.sh, in the pipeline folder):
    python3 03_make_phylip.py            # reads config.sh for paths and thresholds
    python3 03_make_phylip.py --work /path/to/work --min-cells-alt 2
"""
import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HET = {frozenset('AC'): 'M', frozenset('AG'): 'R', frozenset('AT'): 'W',
       frozenset('CG'): 'S', frozenset('CT'): 'Y', frozenset('GT'): 'K'}


def read_config(path: Path) -> dict:
    """Variables of config.sh, expanded by the shell."""
    if not path.exists():
        return {}
    keys = ["WORK", "MIN_DP_NORMAL", "MIN_DP_CELL", "MIN_ALT_CELL", "MIN_CELLS_ALT"]
    cmd = f'source "{path}"; ' + "; ".join(f'echo "{k}=${{{k}}}"' for k in keys)
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout
    return dict(l.split("=", 1) for l in out.splitlines() if "=" in l)


def genotype(r, a, ref_n, alt_n, min_dp, min_alt):
    d = ref_n + alt_n
    if d < min_dp:
        return "?"
    if alt_n <= 1:
        return r
    f = alt_n / d
    if alt_n >= min_alt and f >= 0.9:
        return a
    if alt_n >= min_alt and f >= 0.2:
        return HET[frozenset((r, a))]
    return "?"


def parse_ad(field):
    if field in (".", "") or "," not in field:
        return 0, 0
    p = field.split(",")
    try:
        return int(p[0]), int(p[1])
    except ValueError:
        return 0, 0


def main():
    here = Path(__file__).resolve().parent
    cfg = read_config(here / "config.sh")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", default=cfg.get("WORK"))
    ap.add_argument("--min-dp-normal", type=int, default=int(cfg.get("MIN_DP_NORMAL", 10)))
    ap.add_argument("--min-dp-cell", type=int, default=int(cfg.get("MIN_DP_CELL", 5)))
    ap.add_argument("--min-alt-cell", type=int, default=int(cfg.get("MIN_ALT_CELL", 3)))
    ap.add_argument("--min-cells-alt", type=int, default=int(cfg.get("MIN_CELLS_ALT", 1)))
    ap.add_argument("--min-bulk-alt", type=int, default=0,
                    help="require at least this many alt reads in the bulk TUMOUR "
                         "(0 = no requirement). Removes single-cell amplification "
                         "artefacts but also subclonal mutations absent from the bulk")
    ap.add_argument("--max-missing", type=float, default=0.5,
                    help="drop sites with more than this fraction of cells missing")
    ap.add_argument("--prefix", default="wang2014_TNBC")
    a = ap.parse_args()
    if not a.work:
        sys.exit("set WORK in config.sh or pass --work")
    work = Path(os.path.expanduser(a.work))

    samples = (work / "candidates_samples.txt").read_text().split()
    if "normal" not in samples:
        sys.exit("no 'normal' sample in candidates_samples.txt")
    i_norm = samples.index("normal")
    cells = [s for s in samples if s not in ("normal", "tumour")]
    i_cells = [samples.index(c) for c in cells]
    i_tum = samples.index("tumour") if "tumour" in samples else None
    callable_n = int((work / "callable_count.txt").read_text().split()[0])

    cols = {c: [] for c in cells}
    kept_sites, why = [], Counter()
    n_cand = 0
    with open(work / "candidates_AD.tsv") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            chrom, pos, r, alt = p[0], p[1], p[2].upper(), p[3].upper()
            n_cand += 1
            if len(r) != 1 or len(alt) != 1 or r not in "ACGT" or alt not in "ACGT":
                why["not a biallelic SNV"] += 1; continue
            ad = [parse_ad(x) for x in p[4:]]
            nr, na = ad[i_norm]
            if nr + na < a.min_dp_normal:
                why["normal depth"] += 1; continue
            if na > 1 or (na / (nr + na)) >= 0.02:
                why["germline (alt in normal)"] += 1; continue
            gts = [genotype(r, alt, *ad[i], a.min_dp_cell, a.min_alt_cell) for i in i_cells]
            n_alt = sum(g not in (r, "?") for g in gts)
            n_mis = sum(g == "?" for g in gts)
            if n_alt < a.min_cells_alt:
                why[f"non-reference in < {a.min_cells_alt} cells"] += 1; continue
            if n_mis > a.max_missing * len(cells):
                why["too much missing data"] += 1; continue
            if a.min_bulk_alt > 0:
                ta = ad[i_tum][1] if i_tum is not None else 0
                if ta < a.min_bulk_alt:
                    why[f"< {a.min_bulk_alt} alt reads in bulk tumour"] += 1; continue
            for c, g in zip(cells, gts):
                cols[c].append(g)
            tum = ad[i_tum] if i_tum is not None else (0, 0)
            kept_sites.append((chrom, pos, r, alt, n_alt, n_mis, tum[0], tum[1]))

    n_s = len(kept_sites)
    n_inv = callable_n - n_cand
    if n_s == 0:
        sys.exit("no site passed the filters; relax the thresholds")

    name = f"{a.prefix}_{len(cells)}cells_nSobs={n_s}_nInvobs={n_inv}.phy"
    out = work / name
    w = max(len(c) for c in cells + ["healthycell"]) + 2
    with open(out, "w") as f:
        f.write(f"{len(cells) + 1} {n_s}\n")
        f.write("healthycell".ljust(w) + "".join(s[2] for s in kept_sites) + "\n")
        for c in cells:
            f.write(c.ljust(w) + "".join(cols[c]) + "\n")
    with open(work / f"{a.prefix}_sites.tsv", "w") as f:
        f.write("chrom\tpos\tref\talt\tn_cells_nonref\tn_cells_missing\ttumour_ref\ttumour_alt\n")
        for s in kept_sites:
            f.write("\t".join(map(str, s)) + "\n")

    print(f"filters: min-cells-alt {a.min_cells_alt}, min-alt-cell {a.min_alt_cell}, "
          f"min-dp-cell {a.min_dp_cell}, min-bulk-alt {a.min_bulk_alt}")
    print(f"cells: {len(cells)}  ({', '.join(cells)})")
    print(f"callable sites: {callable_n:,}   candidate SNVs: {n_cand:,}")
    for k, v in why.most_common():
        print(f"  dropped  {k:<32s} {v:,}")
    print(f"kept SNVs (nSobs): {n_s:,}   observed invariant sites (nInvobs): {n_inv:,}")
    miss = sum(g == "?" for c in cells for g in cols[c]) / (n_s * len(cells))
    print(f"missing genotypes: {100 * miss:.1f}%")
    in_bulk = sum(s[7] >= 2 for s in kept_sites)
    print(f"kept SNVs with >= 2 alt reads in the bulk tumour: {in_bulk}/{n_s}")
    print(f"\nwrote {out}\n      {work / (a.prefix + '_sites.tsv')}")


if __name__ == "__main__":
    main()
