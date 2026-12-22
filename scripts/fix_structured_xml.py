#!/usr/bin/env python3
"""
fix_structured_xml.py — apply the v2 fixes to existing structured-LBD BEAST2 XMLs
(made by generate_structured_beast2_xml.py v1), without regenerating them.

  python3 fix_structured_xml.py in1.xml [in2.xml ...] [--out-dir DIR] [--cold-start]

Changes (see generate_structured_beast2_xml.py, FIXES v2):
  1. strict clock fixed at 1.0; theta (LBD scale) fixed at 0.5;
     UpDown tree/theta operator and theta scaler removed; theta prior removed
  2. Exponential priors on the whole Delta / T vectors replaced by
     ActiveClonePrior (active clones only; T ~ LBD marginal; x ~ Dirichlet(1))
  3. DeltaExchange operator on x removed
  4. constantSiteWeights: all n_inv invariant sites in state AA
  5. --cold-start: K = 1, all cells in clone 0, Delta = 10, x = 1
  7. UpDown operator scaling tree and T together (Delta down); treeScaler
     scaleFactor 0.98; CloneCladeRelocate weight 2 (was 15, acceptance < 1%)
  8. adjustTipHeights="true": all cells sampled at time 0
  6. sequences: cells left in IUPAC encoding by the v1 converter (no hex
     digits, so AA was read as GG) are translated to the hex encoding
Output files get the suffix _v2.xml (log and tree file names are updated too).

  --add-error: add the lbdcoala GT16 genotype error model to XMLs already fixed
               (see error_model_xml.py); output <stem>_err.xml
"""
import argparse, re, sys
from pathlib import Path


def sub1(pattern, repl, s, flags=re.S, required=True, label=""):
    new, n = re.subn(pattern, repl, s, count=1, flags=flags)
    if required and n == 0:
        sys.exit(f"pattern not found: {label or pattern[:60]}")
    return new


IUPAC2HEX = str.maketrans({"A": "0", "C": "5", "G": "A", "T": "F"})


def fix_sequences(xml):
    n_fixed = 0
    def repl(m):
        nonlocal n_fixed
        seq = m.group(2)
        if any(c.isdigit() for c in seq):
            return m.group(0)
        n_fixed += 1
        return m.group(1) + seq.translate(IUPAC2HEX) + m.group(3)
    xml = re.sub(r'(<sequence [^>]*value=")([^"]*)(")', repl, xml)
    return xml, n_fixed


SWAP_OP = (
    '<operator id="swapCloneLabels" spec="lbdcoala.beast.structured.SwapCloneLabelsOperator"\n'
    '          activeK="@activeKParam" cloneAssignment="@cloneAssignment"\n'
    '          scaledGrowthRates="@deltaParams" timeOrigins="@TParams"\n'
    '          popSizeProportions="@xParams" parentClone="@parentClone" weight="1.0"/>\n')


def add_swap(xml):
    """v3.3: label-swap move (log HR = 0). Needed because split always creates
    the last slot and merge only removes it; without it half of the K = 2 mass
    is never visited."""
    if 'id="swapCloneLabels"' in xml:
        return xml
    m = re.search(r'\n[ \t]*<operator id="splitClone"', xml)
    if not m:
        raise SystemExit("splitClone operator not found")
    xml = xml[:m.start() + 1] + SWAP_OP + xml[m.start() + 1:]
    xml, n = re.subn(r'(\n[ \t]*)(<operator idref=["\']splitClone["\']/>)',
                     r'\1<operator idref="swapCloneLabels"/>\1\2', xml, count=1)
    if n != 1:
        raise SystemExit("splitClone idref not found")
    return xml


def make_prior_check(xml, chain_length):
    """sampleFromPrior copy: the K trace must match the CloneCountPrior."""
    xml, n = re.subn(r'<run id="mcmc"(?![^>]*sampleFromPrior)', '<run id="mcmc" sampleFromPrior="true"', xml, count=1)
    if n != 1 and 'sampleFromPrior="true"' not in xml:
        raise SystemExit('<run id="mcmc" not found')
    xml = re.sub(r'chainLength="\d+"', 'chainLength="%d"' % chain_length, xml, count=1)
    xml = re.sub(r'(fileName="[^"]*?)(\.(?:log|trees)")', r'\g<1>_prior\2', xml)
    return xml



def _rh(nwk):
    i = 0
    def parse():
        nonlocal i
        kids = []
        if nwk[i] == '(':
            i += 1
            while True:
                kids.append(parse())
                if nwk[i] == ',': i += 1; continue
                if nwk[i] == ')': i += 1; break
        while i < len(nwk) and nwk[i] not in ':,)': i += 1      # label
        bl = 0.0
        if i < len(nwk) and nwk[i] == ':':
            i += 1; j = i
            while i < len(nwk) and nwk[i] not in ',)': i += 1
            bl = float(nwk[j:i])
        sub = max(kids) if kids else 0.0
        return sub + bl
    root = parse()
    # parse() adds the root's own branch length if any; remove it
    m = re.search(r'\):([0-9.eE+\-]+)$', nwk)
    return root - (float(m.group(1)) if m else 0.0)


def safe_start(xml, delta0=10.0, factor=1.5):
    """K = 1 initial state that always satisfies the tree prior:
    all cells in clone 0, x = 1, Delta = 10 and T = factor * root height
    (the founder origin must be above the root; T_phys = T * x)."""
    m = re.search(r'<tree id="tree"[^>]*?newick="([^"]+)"', xml, re.S)
    if not m: raise SystemExit("newick of the starting tree not found")
    rh = _rh(re.sub(r'\s+', '', m.group(1)).rstrip(';'))
    T0 = factor * rh
    kmax = int(re.search(r'<parameter id="deltaParams"[^>]*?dimension="(\d+)"', xml, re.S).group(1))
    n = int(re.search(r'<stateNode id="cloneAssignment"[^>]*?dimension="(\d+)"', xml, re.S).group(1))
    def setv(pid, val):
        nonlocal xml
        xml, k = re.subn(r'(<(?:parameter|stateNode)[^>]*?id="%s"[^>]*?value=")[^"]*"' % pid,
                         r'\g<1>%s"' % val, xml, count=1, flags=re.S)
        if k != 1: raise SystemExit("could not set " + pid)
    setv("cloneAssignment", " ".join(["0"] * n))
    setv("deltaParams", " ".join(["%g" % delta0] + ["0.0"] * (kmax - 1)))
    setv("TParams", " ".join(["%.6f" % T0] + ["0.0"] * (kmax - 1)))
    setv("xParams", " ".join(["1.0"] + ["0.0"] * (kmax - 1)))
    setv("parentClone", " ".join(["-1"] * kmax))
    setv("activeKParam", "1")
    xml = re.sub(r'nClones="\d+"', 'nClones="1"', xml, count=1)
    print("  safe start: root height %.4f -> T = %.4f, Delta = %g, K = 1 (K_max %d, %d cells)"
          % (rh, T0, delta0, kmax, n))
    return xml


def fix(xml, cold):
    xml, nf = fix_sequences(xml)
    print(f"  re-encoded {nf} sequence(s) that were still in IUPAC")
    # 1. clock / theta
    xml = sub1(r'clock\.rate="@theta"', 'clock.rate="1.0"', xml, label="clock")
    xml = re.sub(r'(<parameter id="theta"[^>]*value=")[^"]*"', r'\g<1>0.5"', xml, count=1)
    xml = sub1(r'\s*<operator id="treeTheta".*?</operator>', '', xml, label="treeTheta")
    xml = sub1(r'\s*<operator id="thetaScaler"[^>]*/>', '', xml, label="thetaScaler")
    xml = sub1(r'\s*<prior id="thetaPrior".*?</prior>', '', xml, label="thetaPrior")
    # 2. priors
    acp = ('\n                <distribution id="activeClonePrior"\n'
           '                              spec="lbdcoala.beast.structured.ActiveClonePrior"\n'
           '                              activeK="@activeKParam" scaledGrowthRates="@deltaParams"\n'
           '                              timeOrigins="@TParams" popSizeProportions="@xParams"\n'
           '                              deltaRate="0.05" originPrior="lbd" dirichletAlpha="1.0"/>')
    xml = sub1(r'\s*<prior id="deltaPrior".*?</prior>', acp, xml, label="deltaPrior")
    xml = sub1(r'\s*<prior id="ToriginPrior".*?</prior>', '', xml, label="ToriginPrior")
    # 3c. tips at height 0: the CellPhy tree is not ultrametric and with
    #     adjustTipHeights="false" BEAST kept the tips at their (non-zero)
    #     heights as if they were sampled at different times
    xml = re.sub(r'adjustTipHeights="false"', 'adjustTipHeights="true"', xml)
    # 3b. joint tree/T/Delta scaling (replaces the tree/theta UpDown) and weights
    upd = ('\n    <operator id="treeTDeltaScale" spec="beast.base.inference.operator.UpDownOperator"\n'
           '              scaleFactor="0.95" weight="3.0">\n'
           '        <up idref="tree"/>\n        <up idref="TParams"/>\n'
           '        <down idref="deltaParams"/>\n    </operator>')
    xml = sub1(r'(\s*<operator id="treeScaler"[^>]*/>)', r'\1' + upd.replace('\\', '\\\\'), xml, label="treeScaler")
    xml = sub1(r'(<operator idref="treeScaler"/>)', r'\1\n        <operator idref="treeTDeltaScale"/>', xml, label="treeScaler idref")
    xml = re.sub(r'(<operator id="treeScaler"[^>]*?)scaleFactor="[^"]*"', r'\1scaleFactor="0.98"', xml, count=1, flags=re.S)
    xml = re.sub(r'(<operator id="cloneCladeRelocate".*?weight=")[^"]*"', r'\g<1>2.0"', xml, count=1, flags=re.S)
    # 3. x DeltaExchange
    xml = sub1(r'\s*<operator id="xDeltaExch".*?</operator>', '', xml, label="xDeltaExch")
    for op in ("treeTheta", "thetaScaler", "xDeltaExch"):
        xml = re.sub(r'\s*<operator idref=["\']%s["\']/>' % op, '', xml)
    # 4. constant sites
    m = re.search(r'<!-- n_inv=(\d+)', xml)
    if m:
        n_inv = int(m.group(1))
        xml = re.sub(r'constantSiteWeights="[^"]*"',
                     'constantSiteWeights="%d%s"' % (n_inv, " 0" * 15), xml, count=1)
    # 5. cold start
    if cold:
        def setv(pid, val):
            nonlocal xml
            xml = re.sub(r'(<(?:parameter|stateNode)[^>]*id="%s"[^>]*?value=")[^"]*"' % pid,
                         r'\g<1>%s"' % val, xml, count=1, flags=re.S)
        n = int(re.search(r'nCells="(\d+)"', xml).group(1))
        kmax = int(re.search(r'<parameter id="deltaParams"[^>]*dimension="(\d+)"', xml, re.S).group(1))
        T0 = re.search(r'<parameter id="TParams"[^>]*?value="([^"]*)"', xml, re.S).group(1).split()
        Tmax = max(float(t) for t in T0)
        setv("cloneAssignment", " ".join(["0"] * n))
        setv("deltaParams", " ".join(["10.0"] + ["0.0"] * (kmax - 1)))
        setv("TParams", " ".join([f"{Tmax:.4f}"] + ["0.0"] * (kmax - 1)))
        setv("xParams", " ".join(["1.0"] + ["0.0"] * (kmax - 1)))
        setv("parentClone", " ".join(["-1"] * kmax))
        setv("activeKParam", "1")
        xml = re.sub(r'nClones="\d+"', 'nClones="1"', xml, count=1)
    xml = add_swap(xml)
    return xml


def main():
    ap = argparse.ArgumentParser(
        description="Fix structured-LBD BEAST2 XMLs (pass files, e.g. DIR/*_structured.xml).")
    ap.add_argument("xml", nargs="+")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cold-start", action="store_true")
    ap.add_argument("--add-swap-only", action="store_true",
                    help="v3.3 update of XMLs already fixed (*_v2.xml): only add the "
                         "swapCloneLabels operator, in place")
    ap.add_argument("--safe-start", action="store_true",
                    help="in place: valid K = 1 initial state (T = 1.5 x root height, "
                         "Delta = 10, all cells in clone 0); also adds the swap operator")
    ap.add_argument("--prior-check", type=int, default=0, metavar="CHAIN_LENGTH",
                    help="write a sampleFromPrior copy (<stem>_prior.xml) of each input instead")
    ap.add_argument("--add-error", action="store_true",
                    help="add the lbdcoala GT16 error model (TreeLikelihoodWithError, "
                         "error.delta / error.epsilon) and set the ASC weight to "
                         "nInvobs= from the file name; writes <stem>_err.xml")
    ap.add_argument("--n-inv-obs", type=int, default=None,
                    help="with --add-error: observed invariant sites (default: nInvobs= "
                         "in the file name; real data: count them)")
    a = ap.parse_args()
    for f in a.xml:
        p = Path(f)
        src = p.read_text()
        outdir = Path(a.out_dir) if a.out_dir else p.parent
        outdir.mkdir(parents=True, exist_ok=True)
        if a.add_error:
            sys.path.insert(0, str(Path(__file__).parent))
            from error_model_xml import add_error_model, n_inv_obs_from_name
            nio = a.n_inv_obs if a.n_inv_obs is not None else n_inv_obs_from_name(p.name)
            if nio is None:
                print(f"WARNING {p.name}: no nInvobs= in the name and no --n-inv-obs; "
                      "ASC weights left unchanged")
            xml = add_error_model(add_swap(src), n_inv_obs=nio)
            xml = re.sub(r'(fileName="[^"]*?)(\.(?:log|trees)")', r'\g<1>_err\2', xml)
            out = outdir / (p.stem + "_err.xml")
            out.write_text(xml)
            print("wrote", out)
            continue
        if a.prior_check:
            out = outdir / (p.stem + "_prior.xml")
            out.write_text(make_prior_check(add_swap(src), a.prior_check))
        elif a.safe_start:
            out = outdir / p.name
            out.write_text(safe_start(add_swap(src)))
        elif a.add_swap_only:
            out = outdir / p.name
            out.write_text(add_swap(src))
        else:
            xml = fix(src, a.cold_start)
            tag = "_v2cold" if a.cold_start else "_v2"
            xml = re.sub(r'(fileName="[^"]*?)(\.(?:log|trees)")', r'\g<1>%s\2' % tag, xml)
            out = outdir / (p.stem + tag + ".xml")
            out.write_text(xml)
        print("wrote", out)


if __name__ == "__main__":
    main()
