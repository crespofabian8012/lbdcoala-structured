
r"""
generate_structured_beast2_xml.py
==================================
Generate BEAST2 XML files for the structured LBD coalescent package.
Optionally runs CellPhy first to build the ML tree, then writes the XML.

CellPhy ML tree in BEAST2 RJMCMC — two roles
----------------------------------------------
The CellPhy tree is used as:

  1. FIXED TOPOLOGY throughout the MCMC.
     No topology operators (subtree-slide, narrow-exchange) are added.
     Only branch lengths are sampled via ScaleOperator on the tree.
     The clade structure never changes — identical to the Stan N-population
     approach which also fixes the ML tree topology.

  2. INITIAL BRANCH LENGTHS.
     CellPhy outputs branch lengths in GT16+FO+E substitution units (s/s).
     These are the starting values for the physical time axis.
     The RJMCMC ScaleOperator adjusts their magnitude during sampling.

The RJMCMC samples: K, clone assignments z_i, Δ_k, T_k, x_k, θ.
It does NOT sample the tree topology.

Usage
-----
  # Run CellPhy first, then generate XML (recommended)
  python3 generate_structured_beast2_xml.py \\
      --phy sample.phy --n-inv 300 \\
      --run-cellphy --cellphy-dir /path/to/cellphy/ \\
      --K 2 --delta-init "25.0 10.0" --T-init "0.05 0.15" \\
      --theta-init 0.5 --output sample_structured.xml

  # Provide an existing tree (skip CellPhy)
  python3 generate_structured_beast2_xml.py \\
      --phy sample.phy --tree sample.raxml.bestTree --n-inv 300 \\
      --rjmcmc --K-max 6 --output sample_rjmcmc.xml

  # Batch: run CellPhy + generate XML for all .phy files in a directory
  python3 generate_structured_beast2_xml.py \\
      --phy-dir /path/to/data/ --run-cellphy \\
      --rjmcmc --output-dir structured_xml/

Data with genotype errors
-------------------------
  python3 generate_structured_beast2_xml.py --phy data_with_errors.phy \
      --tree data.raxml.bestTree --rjmcmc --cold-start --error-model on

  adds the lbdcoala GT16 error model (TreeLikelihoodWithError + GT16ErrorModel,
  parameters error.delta = allelic dropout and error.epsilon = genotype error,
  Beta(1, 2) priors) and uses the OBSERVED invariant count nInvobs for the
  ascertainment weights. With the default --error-model auto it is added for
  every file whose name contains nInvobs=, nSobs=, fADO= or mSeqE=.
  For real data pass --error-model on and --n-inv <observed invariant sites>.

Theta initialisation
--------------------
Set --theta-init = theta_Snyder / 2  (BEAST2 convention: theta_BEAST2 = theta_Snyder/2).
If the Snyder K=2 filter reports theta ≈ 1.0, use --theta-init 0.5.

Running BEAST2 (BEAST 2.7.x)
----------------------------
  Install lbdcoala and lbdcoala-structured (ant install in each folder, or the
  BEAST package manager), then
    "/Applications/BEAST 2.7.7/bin/beast" -threads 2 sample_structured.xml
"""

import argparse
import os
import re
import sys
from pathlib import Path
from textwrap import dedent

ROOT_REF = 'auto'   # set from --root-ref in main()
DELTA_MIN = None    # set from --delta-min in main(); None = Java default (0.5)


def apply_delta_min(xml: str, delta_min: float) -> str:
    """Set the same lower bound on Delta_k in the tree prior, the clone prior
    and the joint x/T/Delta operator (all three must agree)."""
    import re as _re
    for elem_id in ("treePrior", "activeClonePrior", "xkJoint"):
        pat = _re.compile(r'(<(?:distribution|operator) id="' + elem_id + r'"[^>]*?)(\s*/?>)', _re.S)
        m = pat.search(xml)
        if not m:
            raise ValueError(f"apply_delta_min: element id={elem_id} not found")
        head = _re.sub(r'\s+deltaMin="[^"]*"', '', m.group(1))
        xml = xml[:m.start()] + head + f' deltaMin="{delta_min:g}"' + m.group(2) + xml[m.end():]
    return xml

# error_model_xml.py and structured_helpers.py live alongside this script
sys.path.insert(0, str(Path(__file__).parent))
try:
    from structured_helpers import find_cellphy, run_cellphy
    _CELLPHY_AVAILABLE = True
except ImportError:
    _CELLPHY_AVAILABLE = False

# ── CellPhy helper ─────────────────────────────────────────────────────────────

def _build_k2_compatible_tree(phy_path: str, strip_outgroup: str,
                               output_path: str, n0_tag: str = '_C1_') -> str:
    """
    Build a K=2-compatible starting tree where C1 and C2 cells form SEPARATE
    monophyletic subtrees joined at the root.

    Background: in any tree built from the raw sequence distances (UPGMA or
    CellPhy), C1 cells appear NESTED WITHIN the C2 phylogeny because C1 is a
    recently derived clone (T0 << T1).  The StructuredLBDCoalescentTreePrior
    requires BOTH clones to be monophyletic (collectCloneCoalTimes returns
    -Infinity for paraphyletic clones).  With a nested topology, C2 is always
    paraphyletic → K=2 split ALWAYS returns -Infinity → 0% acceptance.

    Solution: build separate UPGMA subtrees for C1 and C2, then join them at a
    root height slightly above max(TMRCA_C1, TMRCA_C2).  The topology operators
    (NarrowExchange, WilsonBalding) explore departures from this artificial root
    during the MCMC, guided by the GT16 likelihood + StructuredLBD prior.

    Cell label convention: cells whose name contains `n0_tag` (default '_C1_')
    go into the C1 subtree; all others go to C2.

    Returns path to the .nwk file.
    """
    try:
        from structured_helpers import (read_phylip, jc16_distance_matrix,
                                        upgma_coalescent_times)
    except ImportError:
        raise ImportError("structured_helpers.py not found next to this script")

    import numpy as np
    names_all, seqs_all, n_taxa, n_sites = read_phylip(phy_path)

    # Remove outgroup
    mask = [i for i, nm in enumerate(names_all) if nm != strip_outgroup]
    seqs_tumor = seqs_all[mask]
    names_tumor = [names_all[i] for i in mask]

    # Split into C1 and C2 by label
    c1_idx = [i for i, nm in enumerate(names_tumor) if n0_tag in nm]
    c2_idx = [i for i, nm in enumerate(names_tumor) if n0_tag not in nm]
    if not c1_idx or not c2_idx:
        # Fallback: can't split by label → build ordinary UPGMA
        print(f"  [k2-tree] Cannot find '{n0_tag}' labels → using standard UPGMA")
        upgma_path, tmrca_c1_fb, root_h_fb = _build_upgma_newick(phy_path, strip_outgroup, output_path)
        return upgma_path, tmrca_c1_fb, root_h_fb

    def _upgma_subtree(seqs_sub, names_sub, scale):
        """Build a UPGMA subtree and return (newick_str, root_height)."""
        n = len(seqs_sub)
        if n == 1:
            return names_sub[0], 0.0
        D = jc16_distance_matrix(seqs_sub).astype(np.float64)
        np.fill_diagonal(D, np.inf)
        sizes = np.ones(n, dtype=int)
        active = list(range(n))
        clnw = list(names_sub)
        heights = {i: 0.0 for i in range(n)}
        while len(active) > 1:
            arr = np.array(active)
            sub = D[np.ix_(arr, arr)].copy(); np.fill_diagonal(sub, np.inf)
            iloc, jloc = np.unravel_index(sub.argmin(), sub.shape)
            i, j = arr[iloc], arr[jloc]
            h = D[i, j] / 2.0 * scale
            bl_i, bl_j = h - heights[i], h - heights[j]
            clnw[i] = f'({clnw[i]}:{bl_i:.6f},{clnw[j]}:{bl_j:.6f})'
            heights[i] = h
            ni, nj = sizes[i], sizes[j]
            nr = np.full(n, np.inf)
            for k in active:
                if k not in (i, j): nr[k] = (ni*D[i,k]+nj*D[j,k])/(ni+nj)
            D[i,:] = nr; D[:,i] = nr; D[i,i] = np.inf
            sizes[i] = ni + nj
            active.remove(j)
        return clnw[active[0]], heights[active[0]]

    # Global scale from all-cell UPGMA (calibrated to subs/site)
    D_all = jc16_distance_matrix(seqs_tumor)
    ct_all = upgma_coalescent_times(D_all)
    mean_ct = ct_all.mean()
    mean_jc = D_all[D_all > 0].mean() / 2.0 if (D_all > 0).any() else 1e-4
    scale = mean_jc / mean_ct if mean_ct > 1e-12 else 1.0

    # Build C1 and C2 subtrees
    c1_nw, tmrca_c1 = _upgma_subtree(seqs_tumor[c1_idx],
                                      [names_tumor[i] for i in c1_idx], scale)
    c2_nw, tmrca_c2 = _upgma_subtree(seqs_tumor[c2_idx],
                                      [names_tumor[i] for i in c2_idx], scale)

    # Root height: slightly above max(TMRCA_C1, TMRCA_C2)
    # Use the between-group JC16 distance as the between-clade branch length
    D_between = np.mean([D_all[i, j] for i in c1_idx for j in c2_idx]) * scale / 2.0
    root_h = max(D_between, max(tmrca_c1, tmrca_c2) * 1.05)
    bl_c1 = root_h - tmrca_c1
    bl_c2 = root_h - tmrca_c2
    newick = f'({c1_nw}:{bl_c1:.6f},{c2_nw}:{bl_c2:.6f});'

    tree_dir = str(Path(output_path).parent / 'upgma_trees')
    Path(tree_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(phy_path).stem
    tree_path = str(Path(tree_dir) / f'{stem}_k2compat.nwk')
    with open(tree_path, 'w') as f:
        f.write(newick)
    print(f"  K=2-compatible tree: C1({len(c1_idx)}) | C2({len(c2_idx)}) "
          f"TMRCA_C1={tmrca_c1:.4f} TMRCA_C2={tmrca_c2:.4f} root={root_h:.4f} "
          f"-> {Path(tree_path).name}")
    return tree_path, tmrca_c1, tmrca_c2

def _build_upgma_newick(phy_path: str, strip_outgroup: str, output_path: str,
                        n0_tag: str = '_C1_') -> tuple:
    """
    Build an approximately ultrametric tree using UPGMA + JC16 calibration.

    This is the same approach as the Snyder K=2 filter.  UPGMA trees have
    TMRCA ≈ T_phys_true, avoiding the 7-8× branch-length inflation that
    CellPhy GT16 ML trees show relative to LBD coalescent time expectations.

    Also detects the C1 MRCA height (height of the MRCA of all n0_tag cells)
    for T_init calibration in RJMCMC.

    Returns (tree_path, tmrca_c1, root_height) where:
      tmrca_c1   = height of MRCA of all n0_tag cells (or root_height if not found)
      root_height = height of the full tree root
    """
    try:
        from structured_helpers import (read_phylip, jc16_distance_matrix,
                                        upgma_coalescent_times)
    except ImportError:
        raise ImportError("structured_helpers.py not found next to this script: "
                          "cannot build UPGMA tree")

    names, seqs, n_taxa, n_sites = read_phylip(phy_path)
    # Remove outgroup
    hc = [i for i, nm in enumerate(names) if nm == strip_outgroup]
    if hc:
        mask = [i for i in range(n_taxa) if i not in hc]
        seqs = seqs[mask]
        names_tumor = [names[i] for i in mask]
    else:
        names_tumor = [n for n in names]

    # Build calibrated UPGMA tree
    D_jc = jc16_distance_matrix(seqs)
    ct_raw = upgma_coalescent_times(D_jc)
    mean_ct = ct_raw.mean()
    mean_jc = D_jc[D_jc > 0].mean() / 2.0 if (D_jc > 0).any() else 1e-4
    scale = mean_jc / mean_ct if mean_ct > 1e-12 else 1.0
    coal_times = ct_raw * scale   # calibrated coalescent times in subs/site

    # Reconstruct a Newick string from UPGMA merge history
    # Re-run UPGMA step-by-step to get the tree topology + branch lengths
    import numpy as np
    n = len(seqs)
    D = D_jc.copy().astype(np.float64)
    np.fill_diagonal(D, np.inf)
    sizes = np.ones(n, dtype=int)
    active = list(range(n))
    # Each cluster is a newick string
    cluster_newick = [nm for nm in names_tumor]
    # Heights of each cluster node (for ultrametric branch lengths)
    heights = {i: 0.0 for i in range(n)}
    # Track which leaf indices each cluster contains (for C1 MRCA detection)
    cluster_leaves = [{i} for i in range(n)]
    # C1 leaf indices
    c1_leaf_idx = {i for i, nm in enumerate(names_tumor) if n0_tag in nm}

    tmrca_c1 = 0.0  # height of C1 MRCA (detected during merge)
    root_height = 0.0

    while len(active) > 1:
        active_arr = np.array(active)
        sub = D[np.ix_(active_arr, active_arr)].copy()
        np.fill_diagonal(sub, np.inf)
        idx = np.unravel_index(sub.argmin(), sub.shape)
        i_loc, j_loc = idx
        i, j = active_arr[i_loc], active_arr[j_loc]
        height = D[i, j] / 2.0 * scale   # calibrated height
        # Build newick
        bl_i = height - heights[i]
        bl_j = height - heights[j]
        merged = f'({cluster_newick[i]}:{bl_i:.6f},{cluster_newick[j]}:{bl_j:.6f})'
        heights[i] = height
        cluster_newick[i] = merged
        # Track leaf membership for C1 MRCA detection
        merged_leaves = cluster_leaves[i] | cluster_leaves[j]
        cluster_leaves[i] = merged_leaves
        # C1 MRCA: first merge that contains ALL c1 leaf indices
        if c1_leaf_idx and c1_leaf_idx.issubset(merged_leaves) and tmrca_c1 == 0.0:
            tmrca_c1 = height
        root_height = height
        # UPGMA update
        ni, nj = sizes[i], sizes[j]
        new_row = np.full(n, np.inf)
        for k in active:
            if k in (i, j): continue
            new_row[k] = (ni * D[i, k] + nj * D[j, k]) / (ni + nj)
        D[i, :] = new_row; D[:, i] = new_row; D[i, i] = np.inf
        sizes[i] = ni + nj
        active.remove(j)

    newick = cluster_newick[active[0]] + ';'
    if tmrca_c1 == 0.0:
        tmrca_c1 = root_height  # fallback: C1 cells weren't found → use root

    # Save to file
    tree_dir = str(Path(output_path).parent / 'upgma_trees')
    Path(tree_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(phy_path).stem
    tree_path = str(Path(tree_dir) / f'{stem}_upgma.nwk')
    with open(tree_path, 'w') as f:
        f.write(newick)

    print(f"  UPGMA tree (calibrated, ultrametric): "
          f"TMRCA_C1={tmrca_c1:.4f} root={root_height:.4f} -> {Path(tree_path).name}")
    return tree_path, tmrca_c1, root_height

def run_cellphy_for_phy(phy_path: str, cellphy_dir: str = None,
                         tree_out_dir: str = None, threads: int = 2,
                         seed: int = 1, verbose: bool = True,
                         model: str = 'GT16JC+FE+ASC_LEWIS') -> str:
    """
    Run CellPhy on a PHYLIP file and return the path to the bestTree.

    The CellPhy ML tree is used as:
      1. FIXED topology in BEAST2 RJMCMC (no topology operators)
      2. Initial branch lengths (substitution units = physical time axis)

    Parameters
    ----------
    phy_path    : path to the .phy alignment
    cellphy_dir : directory containing the raxml-ng-cellphy binary (optional)
    tree_out_dir: where to write the CellPhy output (default: same dir as phy_path)
    threads     : CPU threads (default 2)
    seed        : random seed for parsimony starting tree

    Returns
    -------
    Path to bestTree file (str).  Raises RuntimeError if CellPhy fails or is not found.
    """
    if not _CELLPHY_AVAILABLE:
        raise RuntimeError("structured_helpers.py not found next to this script.")

    binary, gt16_map = find_cellphy(cellphy_dir)
    if binary is None:
        raise RuntimeError(
            "CellPhy binary not found.  Set CELLPHY_DIR env var, "
            "pass --cellphy-dir, or add raxml-ng-cellphy to PATH.")

    out_dir = tree_out_dir or str(Path(phy_path).parent / 'cellphy_trees')
    tree_path = run_cellphy(binary, gt16_map, phy_path, out_dir,
                             outgroup='healthycell',
                             threads=threads, verbose=verbose, seed=seed,
                             model=model)
    if tree_path is None:
        raise RuntimeError(f"CellPhy failed for {phy_path}")
    if verbose:
        print(f"  CellPhy bestTree → {tree_path}")
    return tree_path

# ── Helpers ─────────────────────────────────────────────────────────────────────

def read_phylip_names(phy_path: str) -> list:
    """Return taxon names from a PHYLIP file."""
    names = []
    with open(phy_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])
    for line in lines[1:n_taxa + 1]:
        parts = line.split()
        names.append(parts[0])
    return names

def _rescale_newick_branches(newick: str, scale_factor: float) -> str:
    """Multiply all branch lengths in a Newick string by scale_factor.

    Used to rescale CellPhy ML tree (inflated ~7-32×) to the LBD physical-time
    scale estimated by UPGMA.  Keeps CellPhy topology intact while correcting
    branch length magnitudes so the LBD model can fit the tree.

    scale_factor = TMRCA_UPGMA / TMRCA_CellPhy  (< 1 for CellPhy inflation).
    """
    import re as _re
    def _replace_bl(m):
        bl = float(m.group(1))
        return f':{bl * scale_factor:.8g}'
    return _re.sub(r':([0-9.eE+\-]+)', _replace_bl, newick)

def _compute_newick_tmrca(newick: str) -> float:
    """Return the root-to-tip (TMRCA) of an ultrametric Newick tree.

    Computes the sum of branch lengths from the root to any tip by traversing
    the Newick string left-to-right and accumulating branch lengths at each
    depth level.  Works for exactly ultrametric trees (UPGMA output).
    """
    depth = 0
    depth_bl = {}   # depth → list of branch lengths at that depth
    current_bl = ''
    for i, c in enumerate(newick):
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == ':':
            current_bl = ''
            j = i + 1
            while j < len(newick) and (newick[j] in '0123456789.eE+-'):
                current_bl += newick[j]; j += 1
            if current_bl:
                bl = float(current_bl)
                depth_bl.setdefault(depth, []).append(bl)
    # Sum the deepest branches from root to a tip (one path)
    if not depth_bl:
        return 0.0
    # Walk a single path: at each depth choose first branch length
    total = 0.0
    for d in sorted(depth_bl.keys(), reverse=True):
        total += depth_bl[d][0]
        if total > 0 and d == min(depth_bl.keys()):
            break
    return total

def read_newick(tree_path: str, strip_outgroup: str = 'healthycell',
                upgma_newick: str = None) -> str:
    """Read and preprocess a CellPhy bestTree Newick file.

    If upgma_newick is provided (a calibrated UPGMA Newick string), rescales
    the CellPhy tree branches so that its TMRCA matches the UPGMA TMRCA.
    This gives CellPhy topology (C1/C2 monophyletic) + UPGMA branch-length
    scale (consistent with the LBD physical-time axis), solving the branch-
    inflation problem that prevents K=2 splits from being accepted.
    """
    with open(tree_path) as f:
        for line in f:
            newick = line.strip()
            if newick:
                break

    # Strip CellPhy branch metadata {…}
    newick = re.sub(r'\{[^}]*\}', '', newick)
    # Strip bootstrap values after )
    newick = re.sub(r'\)(\d+\.?\d*):', '):', newick)

    # Remove outgroup leaf at root level
    if strip_outgroup:
        og = re.escape(strip_outgroup)
        n1 = re.sub(r',\s*' + og + r':[0-9.eE+\-]+(:[0-9.eE+\-]+)?\)', ')', newick)
        if n1 != newick:
            newick = n1
        else:
            newick = re.sub(r'\(\s*' + og + r':[0-9.eE+\-]+(:[0-9.eE+\-]+)?,\s*', '(', newick)

    if not newick.endswith(';'):
        newick += ';'

    # After healthycell removal, CellPhy's root becomes a single-child node:
    #   (tumour_tree:0.000001);
    # BEAST2 creates an extra internal node with no taxon → null in setPartials().
    # Strip ONLY if it is a genuine single-child wrapper, i.e. the content has no
    # top-level comma (depth-0 comma). A binary root (A:x,B:y) must NOT be stripped.
    import re as _re
    m = _re.match(r'^\((.+):[0-9.eE+\-]+\);$', newick)
    if m:
        content = m.group(1)
        depth = 0
        has_top_comma = False
        for c in content:
            if c == '(':   depth += 1
            elif c == ')': depth -= 1
            elif c == ',' and depth == 0:
                has_top_comma = True; break
        if not has_top_comma:
            newick = content + ';'

    # Rescale CellPhy branch lengths to UPGMA scale if reference UPGMA tree provided.
    # CellPhy GT16 branch lengths are typically inflated 7-32× relative to the LBD
    # physical time axis.  Rescaling gives CellPhy topology + correct LBD scale:
    #   scale = TMRCA_UPGMA / TMRCA_CellPhy
    if upgma_newick is not None:
        import re as _re2
        # Extract all branch lengths from CellPhy newick to estimate its TMRCA
        # (= total root-to-tip path length in an ultrametric tree)
        def _path_length(nwk: str) -> float:
            """Sum branch lengths along any root-to-tip path (ultrametric tree)."""
            # Walk first leaf: accumulate branch lengths from inside-out
            total = 0.0
            for bl_match in _re2.finditer(r':([0-9.eE+\-]+)', nwk):
                bl = float(bl_match.group(1))
                # Count opening parens before this colon to estimate depth
                pos = bl_match.start()
                opens = nwk[:pos].count('(')
                closes = nwk[:pos].count(')')
                if opens > closes:   # we're inside the first clade
                    total += bl
                else:
                    break
            # Simpler: just sum ALL branch lengths and divide by n_leaves
            all_bls = [float(x) for x in _re2.findall(r':([0-9.eE+\-]+)', nwk)]
            if not all_bls:
                return 0.0
            # TMRCA ≈ average pairwise distance / 2 ≈ sum(branch_lengths) / n_leaves
            # For a binary tree: n_internal = n_leaves - 1, n_branches = 2*n_leaves - 2
            # TMRCA = sum / (2*(n_leaves-1) / n_leaves) ... use simpler: max branch sum
            n_leaves_est = len(_re2.findall(r'[A-Za-z0-9_]+:[0-9.eE+\-]+', nwk))
            if n_leaves_est < 2:
                return sum(all_bls)
            # For ultrametric tree: TMRCA = total_branch_sum / n_leaves
            return sum(all_bls) / n_leaves_est * 2.0

        tmrca_cellphy = _path_length(newick)
        tmrca_upgma   = _path_length(upgma_newick)
        if tmrca_cellphy > 1e-10 and tmrca_upgma > 1e-10:
            scale = tmrca_upgma / tmrca_cellphy
            newick = _rescale_newick_branches(newick, scale)
            print(f"  CellPhy branch rescale: {1/scale:.1f}× inflation corrected "
                  f"(TMRCA: {tmrca_cellphy:.4f} → {tmrca_upgma:.4f} subs/site)")

    return newick

def extract_leaf_labels(newick: str) -> list:
    """Extract leaf labels from a Newick string in traversal order."""
    return re.findall(r'([A-Za-z0-9_.@\-]+):[0-9.eE+\-]+', newick)

def parse_true_params(filename: str) -> dict:
    """Extract true parameters from filename like G0=50_G1=10_T0=0.05_T1=0.15_x0=0.4_x1=0.6..."""
    p = {}
    for key in ('G0', 'G1', 'T0', 'T1', 'x0', 'x1', 'theta', 'n0', 'n1'):
        m = re.search(rf'{key}=([0-9.]+)', filename)
        if m:
            p[key] = float(m.group(1))
    # Backward compat: if x0/x1 not in filename, default to 0.5
    p.setdefault('x0', 0.5)
    p.setdefault('x1', 0.5)
    return p

def extract_n_inv(phy_path: str, n_sites_config: int = 1000) -> int:
    """
    Extract the number of invariant sites for ASC correction.

    Two filename conventions used in this project:
      - nInv=NNN  (single-pop datasets, Python K=2 datasets)
                  → nInv is explicit; invariant sites ARE NOT in the file
      - nS=NNN    (R-simulated K=2 datasets in true_haplotypes_dir)
                  → nS = variable sites; the file contains ALL n_sites_config
                    sites (variable + invariant); nInv = n_sites_config − nS

    Falls back to reading the PHYLIP header to count total sites if neither
    pattern is found.
    """
    stem = Path(phy_path).stem

    # Pattern 0: nInvobs=NNN (data with genotype errors): the OBSERVED invariant
    # sites. The true nInv is not observable and must not be used.
    m = re.search(r'nInvobs=(\d+)', stem)
    if m:
        return int(m.group(1))

    # Pattern 1: nInv=NNN is explicitly in the filename (Python simulator datasets)
    m = re.search(r'nInv=(\d+)', stem)
    if m:
        return int(m.group(1))

    # Pattern 2: nS=NNN is in the filename (R simulator true_haplotypes_dir)
    # The file contains all n_sites_config columns → nInv = n_total − nS
    m_ns = re.search(r'nS=(\d+)', stem)
    if m_ns:
        n_var = int(m_ns.group(1))
        # Read PHYLIP header to get actual total sites in the file
        with open(phy_path) as f:
            header = f.readline().split()
        n_total = int(header[1]) if len(header) >= 2 else n_sites_config
        return max(0, n_total - n_var)

    # Fallback: read the header; assume all sites are variable → nInv = 0
    return 0

# ── XML generation ─────────────────────────────────────────────────────────────

def xml_taxon_set(names: list, healthy: str = 'healthycell') -> str:
    """Generate a TaxonSet excluding the outgroup."""
    taxon_names = [n for n in names if n != healthy]
    lines = ['    <taxonset id="taxonSet" spec="beast.base.evolution.alignment.TaxonSet">']
    for name in taxon_names:
        lines.append(f'        <taxon id="{name}" spec="beast.base.evolution.alignment.Taxon"/>')
    lines.append('    </taxonset>')
    return '\n'.join(lines)

# NucleotideDiploid16 hex encoding for phased diploid states:
#   0=AA, 1=AC, 2=AG, 3=AT, 4=CA, 5=CC, 6=CG, 7=CT,
#   8=GA, 9=GC, A=GG, B=GT, C=TA, D=TC, E=TG, F=TT
#   R=AG/GA, M=AC/CA, W=AT/TA, S=CG/GC, Y=CT/TC, K=GT/TG, -=gap, ?=missing
#
# Some simulators output standard IUPAC single letters for homozygous states
# (A=AA, C=CC, G=GG, T=TT) rather than the hex codes above.  The chars G, C, T
# are NOT in the hex codeMap, so their presence detects IUPAC encoding.
# str.translate applies ALL substitutions simultaneously (one-pass), so there
# is no conflict between G→A and the original A→0.
_IUPAC_TO_GT16HEX = str.maketrans({
    'A': '0',   # IUPAC AA → hex 0
    'C': '5',   # IUPAC CC → hex 5
    'G': 'A',   # IUPAC GG → hex A (position 10)
    'T': 'F',   # IUPAC TT → hex F (position 15)
    # R, M, W, S, Y, K, -, ? are shared between IUPAC and hex → no change needed
})

def _convert_gt16_sequence(seq: str) -> str:
    """Convert a GT16 sequence to NucleotideDiploid16 hex encoding if needed.

    Two encodings exist:
    - Hex (devspace):  A=GG, 0=AA, 5=CC, F=TT, R=AG/GA, ...
    - IUPAC (CellPhy): A=AA, G=GG, C=CC, T=TT, R=AG, Y=CT, ...

    Detect by presence of 'G', 'C', or 'T' (not valid in hex encoding).
    str.translate is one-pass so G→A and A→0 don't conflict.
    """
    # FIX (v2): decide by the presence of hex DIGITS, not of G/C/T. A cell whose
    # sequence holds only AA and heterozygous codes (no CC/GG/TT) has no G/C/T,
    # so it was left untranslated and every 'A' (AA) was read as hex 'A' = GG.
    # IUPAC sequences never contain digits; hex sequences almost always contain
    # '0' (AA).
    # 'N' (missing genotype in CellPhy / RAxML files) is not a NucleotideDiploid16
    # code: map it to '?' (all 16 states)
    seq = seq.replace('N', '?').replace('n', '?')
    if any(c.isdigit() for c in seq):
        return seq   # already hex encoding
    return seq.translate(_IUPAC_TO_GT16HEX)

def _tree_height_exact(newick: str) -> float:
    """Max root-to-tip distance, by recursive descent."""
    s = newick.strip().rstrip(';')
    pos = 0

    def node(depth_above):
        nonlocal pos
        best = 0.0
        if s[pos] == '(':
            pos += 1
            kids = []
            while True:
                kids.append(node(None))
                if s[pos] == ',':
                    pos += 1
                    continue
                if s[pos] == ')':
                    pos += 1
                    break
            while pos < len(s) and s[pos] not in ':,)':
                pos += 1                       # internal label
            best = max(kids)
        else:
            while pos < len(s) and s[pos] not in ':,)':
                pos += 1                       # tip label
        bl = 0.0
        if pos < len(s) and s[pos] == ':':
            j = pos + 1
            while j < len(s) and s[j] not in ',)':
                j += 1
            bl = float(s[pos + 1:j]); pos = j
        return best + bl

    return node(None)


def _rescale_newick_to_height(newick: str, target: float):
    """Multiply every branch length so the root height is `target`.
    Returns (rescaled newick, factor) with factor = old height / target."""
    h = _tree_height_exact(newick)
    if h <= 0:
        return newick, 1.0
    f = target / h
    out = re.sub(r':([0-9.eE+\-]+)', lambda m: ':%.10g' % (float(m.group(1)) * f), newick)
    return out, h / target


def _add_clock_estimation(xml: str, clock_init: float) -> str:
    """Estimated strict clock rate (real data); see generate_xml(estimate_clock)."""
    xml, n = re.subn(r'clock\.rate="1\.0"', 'clock.rate="@clockRate"', xml, count=1)
    if n == 0:
        raise ValueError("estimate-clock: StrictClockModel clock.rate=\"1.0\" not found")
    state_p = f'''
        <!-- strict clock rate (subs/site per coalescent time unit), estimated -->
        <parameter id="clockRate" name="stateNode"
                   spec="beast.base.inference.parameter.RealParameter"
                   value="{clock_init:.6g}" lower="0.0"/>
'''
    m = re.search(r'[ \t]*</state>', xml)
    xml = xml[:m.start()] + state_p + xml[m.start():]
    prior = '''

    <!-- scale-invariant 1/x prior on the clock rate -->
    <distribution id="clockRatePrior" spec="beast.base.inference.distribution.Prior"
                  x="@clockRate">
        <distr spec="beast.base.inference.distribution.OneOnX"/>
    </distribution>'''
    m = re.search(r'<distribution id="prior"[^>]*>', xml, flags=re.S)
    xml = xml[:m.end()] + prior + xml[m.end():]
    ops = '''<!-- clock rate (real data): scale move, and an UpDown move that keeps
     rate x tree height and Delta x T unchanged -->
<operator id="clockRateScaler" spec="beast.base.evolution.operator.ScaleOperator"
          parameter="@clockRate" scaleFactor="0.75" weight="3.0"/>
<operator id="clockTreeUpDown" spec="beast.base.inference.operator.UpDownOperator"
          scaleFactor="0.9" weight="5.0">
    <up idref="clockRate"/>
    <up idref="deltaParams"/>
    <down idref="tree"/>
    <down idref="TParams"/>
</operator>

'''
    m = re.search(r'[ \t]*(?:<!-- Loggers -->|<logger id="tracelog")', xml)
    xml = xml[:m.start()] + ops + xml[m.start():]
    m = re.search(r'<run id="mcmc".*?<distribution idref="posterior"/>', xml, flags=re.S)
    xml = (xml[:m.end()] + '\n        <operator idref="clockRateScaler"/>'
           '\n        <operator idref="clockTreeUpDown"/>' + xml[m.end():])
    m = re.search(r'<logger id="tracelog".*?<log idref="posterior"/>', xml, flags=re.S)
    xml = xml[:m.end()] + '\n        <log idref="clockRate"/>' + xml[m.end():]
    return xml


def xml_alignment(phy_path: str, healthy: str = 'healthycell') -> str:
    """Read PHYLIP and generate BEAST2 <data> block with GT16 diploid data."""
    with open(phy_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])

    seqs = {}
    for line in lines[1:n_taxa + 1]:
        parts = line.split(None, 1)
        name, seq = parts[0], parts[1].strip() if len(parts) > 1 else ''
        if name != healthy:
            seqs[name] = _convert_gt16_sequence(seq)

    # Custom data type must be a child <userDataType> element, not dataType= attribute.
    # dataType= only accepts built-in strings; custom types use userDataType.
    parts = [
        '    <data id="alignment" spec="beast.base.evolution.alignment.Alignment">',
        '        <userDataType id="nucDip16" spec="lbdcoala.beast.evolution.datatype.NucleotideDiploid16"/>',
    ]
    for name, seq in seqs.items():
        parts.append(f'        <sequence taxon="{name}" totalcount="16" value="{seq}"/>')
    parts.append('    </data>')
    return '\n'.join(parts)


# FIXES (v2)
#  1. Clock and coalescent scale are separate. The strict clock is fixed at 1.0
#     (GT16 is normalised to one genotype change per unit time; CellPhy trees
#     from GT16JC+FE are in model time), and theta enters only the LBD
#     intensity, fixed at 0.5 so that Lambda(t) = (2/K) log(...) as in the
#     simulator, Stan, SMC^2 and the Snyder filter. Previously one parameter was
#     both clock rate and coalescent scale and was moved by an UpDown operator,
#     which left the tree scale, x_k and T_k unidentified.
#  2. Priors on Delta_k, T_k and x_k are evaluated for ACTIVE clones only
#     (ActiveClonePrior). The previous Prior elements on the whole pre-allocated
#     vectors also evaluated the inactive slots at value 0, which gave every
#     split move an extra factor 1/rate (x20 for Delta, x3.3 for T) and pushed
#     K up. T_k now has the LBD marginal prior f(T | Delta_k) (it had an
#     Exponential with a data-derived mean), and x_k a Dirichlet(1) prior (it
#     had none).
#  3. The DeltaExchange operator on x_k is removed: its weight vector was fixed
#     at K_init and moved mass into inactive slots once K changed.
#     XkTmodelDeltaOperator and the split/merge moves update x_k.
#  4. constantSiteWeights puts all n_inv invariant sites in state AA (index 0).
#  5. --cold-start: start at K = 1 with all cells in one clone, Delta = 10,
#     x = 1, instead of the true Delta, x and clone labels.
#  6. Sequence encoding: IUPAC vs hex is decided by the presence of digits.
#     Cells with only AA and heterozygous genotypes contain no G/C/T, were
#     left in IUPAC, and every AA site was read as GG.
#  7. adjustTipHeights="true": the CellPhy tree is not ultrametric; with
#     "false" BEAST kept tips at non-zero heights (as if sampled at different
#     times) and the tree scaler could never be accepted.
#  8. UpDown operator scaling tree and T up with Delta down; treeScaler
#     scaleFactor 0.98; CloneCladeRelocate weight 2 (acceptance was < 1%).
COLD_START = False

def xml_filtered_alignment(n_inv: int) -> str:
    """
    ASC correction: FilteredAlignment that conditions on variable sites only.

    For GT16 (16 diploid genotype states), constantSiteWeights must be a
    space-separated list of 16 values — one weight per state.
    We distribute n_inv invariant sites equally across all 16 homozygous states:
      each = n_inv / 16 (floored).  The 4 homozygous states (AA,CC,GG,TT)
    dominate; the remaining 12 heterozygous constant patterns are 0.
    For simplicity we use n_inv/16 for all 16 (matches the single-clone XML).
    """
    if n_inv == 0:
        return '    <!-- n_inv=0: no ASC correction needed -->'
    # All invariant sites are AA (state 0 of NucleotideDiploid16) in the simulations
    weights = ' '.join([str(n_inv)] + ['0'] * 15)
    return dedent(f"""\
        <data id="filteredAlignment"
              spec="beast.base.evolution.alignment.FilteredAlignment"
              data="@alignment"
              filter="-"
              constantSiteWeights="{weights}"/>""")

def xml_state(K: int, K_max: int, delta_init: list, T_init: list,
              theta_init: float, n_cells: int, rjmcmc: bool,
              n0_cells: int = None, x_init_vals: list = None) -> str:
    """Generate the <state> block. x_init_vals: true Ne proportions from filename."""
    max_k = K_max if rjmcmc else K

    # When RJMCMC is enabled, start with K=1 (all cells in clone 0).
    # Starting at K=2 with the UPGMA tree often gives a non-monophyletic
    # initial assignment (derived C1 cells interleave with C2 in UPGMA topology)
    # → StructuredLBDCoalescentTreePrior returns -Inf → BEAST2 fails to initialise.
    # K=1 is always valid (all cells in one clone is always monophyletic).
    # The RJMCMC will discover K=2 through split moves.
    # K_init strategy for RJMCMC:
    # - K_init=1 (old approach): causes degenerate K=1 posterior (Δ→0, T→∞) which
    #   inflates the tree and makes K=2 proposals impossible (T_phys >> TMRCA).
    # - K_init=K (new approach): start at the desired K so the chain doesn't drift
    #   into the degenerate K=1 region. Works only when the starting tree has C1/C2
    #   monophyletic (which _build_k2_compatible_tree guarantees).
    K_init = K if rjmcmc else K
    if COLD_START:
        K_init = 1
        delta_init = [10.0]
        x_init_vals = [1.0]

    # n0_cells: used only for non-RJMCMC K=2 initial assignment (ignored when K_init=1)
    if n0_cells is None:
        n0_cells = n_cells // K
    n0_cells = max(1, min(n0_cells, n_cells - 1))

    delta_str = ' '.join([str(d) for d in delta_init[:K_init]] + ['0.0'] * (max_k - K_init))
    T_str     = ' '.join([str(t) for t in T_init[:K_init]]     + ['0.0'] * (max_k - K_init))
    # x_init: use true x values from filename (x0, x1) if available, else equal 1/K.
    # These come from the Dirichlet(n1,...) prior — important for correct T_model scale.
    _x_init_vals = [x_init_vals[i] if x_init_vals and i < len(x_init_vals) else 1.0/K_init
                    for i in range(K_init)]
    x_str = ' '.join([f'{v:.4f}' for v in _x_init_vals] + ['0.0'] * (max_k - K_init))

    active_k = f'    <stateNode id="activeKParam"\n' \
               f'               spec="beast.base.inference.parameter.IntegerParameter"\n' \
               f'               value="{K_init}" lower="1" upper="{max_k}"/>\n'

    # All cells start in clone 0 for K_init=1; use n0/n1 split for fixed K=2
    if K_init == 1:
        assign_vals = ' '.join(['0'] * n_cells)
    else:
        assign_vals = ' '.join(['0'] * n0_cells + ['1'] * (n_cells - n0_cells))

    return dedent(f"""\
        <state id="state" spec="beast.base.inference.State" storeEvery="5000">
            <!-- CellPhy ML tree: topology fixed, only branch lengths sampled -->
            <stateNode idref="tree"/>

            <!-- Cell-to-clone assignments: {n_cells} cells, K_init={K_init} clone(s).
                 RJMCMC starts at K=1 (all cells in clone 0) to ensure a valid initial
                 state. K=1 is always monophyletic; non-monophyletic K=2 assignments
                 cause StructuredLBDCoalescentTreePrior → -Inf → MCMC never starts. -->
            <stateNode id="cloneAssignment"
                       spec="lbdcoala.beast.structured.CloneAssignment"
                       nCells="{n_cells}" nClones="{K_init}" initMode="sequential"
                       value="{assign_vals}"
                       dimension="{n_cells}" lower="0" upper="{max_k-1}"/>

            <!-- Shared theta — name="stateNode" routes to State.stateNode input -->
            <!-- upper=50: prevents theta→∞ via UpDownOperator which causes
                 logInstantRate = -log(theta) - logH to overflow when theta is extreme.
                 lower=0.01: prevents theta→0 causing -log(theta)≫0 overflow.
                 Both are enforced in StructuredLBDCoalescentTreePrior as well. -->
            <parameter id="theta" name="stateNode"
                       spec="beast.base.inference.parameter.RealParameter"
                       value="{theta_init:.4f}" lower="0.01" upper="50.0"/>

            <!-- Per-clone Δ (LBD model time), pre-allocated to maxClones={max_k} slots -->
            <parameter id="deltaParams" name="stateNode"
                       spec="beast.base.inference.parameter.RealParameter"
                       value="{delta_str}" lower="0.0" dimension="{max_k}"/>

            <!-- Per-clone T_origin (LBD model time), pre-allocated -->
            <parameter id="TParams" name="stateNode"
                       spec="beast.base.inference.parameter.RealParameter"
                       value="{T_str}" lower="0.0" dimension="{max_k}"/>

            <!-- Ne-scaling simplex x_k (physical = model × x_k), pre-allocated -->
            <parameter id="xParams" name="stateNode"
                       spec="beast.base.inference.parameter.RealParameter"
                       value="{x_str}" lower="0.0" upper="1.0" dimension="{max_k}"/>

            <!-- Parent clone index for each clone (for K>2 RJMCMC correctness) -->
            <parameter id="parentClone" name="stateNode"
                       spec="beast.base.inference.parameter.IntegerParameter"
                       value="{' '.join(['-1'] * max_k)}"
                       lower="-1" upper="{max_k - 1}" dimension="{max_k}"/>

{active_k}        </state>""")

def xml_priors(K: int, K_max: int, rjmcmc: bool, use_asc: bool,
               t_prior_mean: float = 5.0) -> str:
    """Generate the <prior> distribution block."""
    bd_priors = '\n'.join([
        f'            <distribution id="bdPrior_{k}"'
        f' spec="lbdcoala.beast.evolution.treeprior.BirthDeathCoalescentTreePrior"'
        f' scaledGrowthRate="@deltaParam{k}" timeOrigin="@TParam{k}"/>'
        for k in range(K)
    ])

    return dedent(f"""\
            <distribution id="prior" name="distribution"
                          spec="beast.base.inference.CompoundDistribution">

                <!-- Structured LBD coalescent tree prior (all K clones, shared theta) -->
                <distribution id="treePrior"
                              spec="lbdcoala.beast.structured.StructuredLBDCoalescentTreePrior"
                              tree="@tree"
                              cloneAssignment="@cloneAssignment"
                              scaledGrowthRates="@deltaParams"
                              timeOrigins="@TParams"
                              popSizeProportions="@xParams"
                              theta="@theta"
                              activeK="@activeKParam"
                              K_approx="0.8"/>

                <!-- Prior on K -->
                <distribution id="cloneCountPrior"
                              spec="lbdcoala.beast.structured.CloneCountPrior"
                              activeK="@activeKParam"
                              priorFamily="{'poisson' if rjmcmc else 'uniform'}"
                              poissonMean="2.0"
                              maxClones="{K_max}"/>

                <!-- Priors on Delta_k ~ Exp(0.05), T_k ~ f(T | Delta_k) (LBD marginal)
                     and x ~ Dirichlet(1) for the ACTIVE clones only (v2). -->
                <distribution id="activeClonePrior"
                              spec="lbdcoala.beast.structured.ActiveClonePrior"
                              activeK="@activeKParam"
                              scaledGrowthRates="@deltaParams"
                              timeOrigins="@TParams"
                              popSizeProportions="@xParams"
                              deltaRate="0.05" originPrior="lbd" dirichletAlpha="1.0"/>

                <!-- theta (LBD coalescent scale) is fixed at its initial value
                     (0.5 = Lambda (2/K) log(...) convention); no prior needed. -->

            </distribution>""")

def xml_operators(K: int, K_max: int, rjmcmc: bool, fix_topology: bool = False,
                  t_rate: float = 0.2, K_init: int = None) -> str:
    """
    fix_topology=True:  only branch lengths sampled (Stan-model approach)
    fix_topology=False: topology co-sampled with LBD params (full joint inference)
    Joint topology sampling is strongly recommended: it removes the dependence on
    the starting tree and avoids the 7.8× branch-length inflation of CellPhy GT16
    trees that makes K>1 models impossible with a fixed ML tree.
    """
    rjmcmc_ops = ''
    if rjmcmc:
        _tr = f'{t_rate:.4f}'
        rjmcmc_ops = f"""

    <!-- RJMCMC: topology-aware split (K → K+1).
         Proposes monophyletic bipartitions of the CellPhy tree so both
         daughter clones have valid coalescent event counts. -->
    <operator id="splitClone"
              spec="lbdcoala.beast.structured.SplitCloneOperator"
              tree="@tree"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              scaledGrowthRates="@deltaParams"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              parentClone="@parentClone"
              deltaRate="0.05"
              sigmaDelta="0.0"
              tRate="{_tr}"
              minCellsPerClone="2" weight="1.0"/>

    <!-- RJMCMC: merge two clones into one (K+1 → K) -->
    <operator id="mergeClone"
              spec="lbdcoala.beast.structured.MergeCloneOperator"
              tree="@tree"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              scaledGrowthRates="@deltaParams"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              parentClone="@parentClone"
              deltaRate="0.05"
              sigmaDelta="0.0"
              tRate="{_tr}"
              minCellsPerClone="2" weight="1.0"/>"""

    # Topology operators — only included when fix_topology=False
    topo_ops = '' if fix_topology else dedent("""\

    <!-- Topology operators: co-sample topology with LBD parameters.
         These remove dependence on the fixed starting tree and allow the chain
         to escape poor topologies from the UPGMA/CellPhy initial tree.
         Crucial for K>1 inference: bad initial topology causes permanent K=1.  -->
    <operator id="narrowExchange" spec="beast.base.evolution.operator.Exchange"
              tree="@tree" isNarrow="true" weight="10.0"/>
    <operator id="wideExchange" spec="beast.base.evolution.operator.Exchange"
              tree="@tree" isNarrow="false" weight="1.0"/>
    <operator id="subtreeSlide" spec="beast.base.evolution.operator.SubtreeSlide"
              tree="@tree" size="0.05" weight="10.0"/>
    <operator id="wilsonBalding" spec="beast.base.evolution.operator.WilsonBalding"
              tree="@tree" weight="2.0"/>
    <!-- CloneAwareSPR: moves child clone's entire monophyletic clade to a new position.
         This is the KEY operator for transitioning from the k2compat starting topology
         (C1 and C2 on separate root branches) to the true topology (C1 nested in C2).
         Unlike WilsonBalding (0.3% acceptance), this operator preserves C1 monophylety
         throughout the move, targeting ~20-30% acceptance. -->
    <operator id="cloneCladeRelocate"
              spec="lbdcoala.beast.structured.CloneCladeRelocateOperator"
              tree="@tree"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              weight="2.0"/>""")

    # DeltaExchange weightvector: 1 for active clones, 0 for inactive slots.
    # Prevents x_k mass leaking to inactive slots (which corrupts T_model = T_phys/x_k).
    _k_active = K_init if K_init is not None else K
    _max_k = K_max if rjmcmc else K
    weightvector = ' '.join(['1'] * _k_active + ['0'] * (_max_k - _k_active))

    return dedent(f"""\
    <!-- Branch lengths (physical time scale) -->
    <operator id="treeScaler" spec="beast.base.evolution.operator.ScaleOperator"
              tree="@tree" scaleFactor="0.98" weight="1.0"/>

    <!-- (v2) scale tree and clone origins together, Delta in the opposite
         direction (keeps T_phys >= clade heights and Delta*T roughly fixed) -->
    <operator id="treeTDeltaScale" spec="beast.base.inference.operator.UpDownOperator"
              scaleFactor="0.95" weight="3.0">
        <up idref="tree"/>
        <up idref="TParams"/>
        <down idref="deltaParams"/>
    </operator>

    <!-- (v2) no UpDown tree/theta operator: the clock is fixed at 1.0 and theta
         (LBD scale) is fixed, so the tree scale is identified. -->""") + topo_ops + dedent(f"""

    <!-- Per-clone parameters -->
    <operator id="deltaScaler" spec="beast.base.evolution.operator.ScaleOperator"
              parameter="@deltaParams" scaleFactor="0.85" weight="3.0"/>
    <operator id="TScaler"     spec="beast.base.evolution.operator.ScaleOperator"
              parameter="@TParams"     scaleFactor="0.85" weight="3.0"/>

    <!-- (v2) theta fixed; x_k is updated by XkTmodelDeltaOperator and split/merge. -->

    <!-- XkTmodelDelta: Joint (x_k, T_model_k, Δ_k) rescaling operator.
         KEY FIX for x_k inversion problem: moving x_k alone is ineffective because
         the LBD density is approximately invariant to x_k (coal/T ratio stays fixed).
         This operator simultaneously rescales x_k × s, T_model / s, Δ × s, keeping
         T_phys = T_model × x_k constant (GT16 likelihood unchanged) and approximately
         preserving the LBD density shape (Δ×T ≈ constant).
         The Dirichlet prior on x_k provides the restoring force toward n_k/(Σn_k).
         scaleFactor=0.5: s in [0.78, 1.28].  weight=5 per clone. -->
    <operator id="xkJoint"
              spec="lbdcoala.beast.structured.XkTmodelDeltaOperator"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              popSizeProportions="@xParams"
              timeOrigins="@TParams"
              scaledGrowthRates="@deltaParams"
              scaleFactor="0.5" weight="5.0"
              tRate="{t_rate:.4f}"
              deltaRate="0.05"/>

    <!-- SubtreeScale C1 (child clone): scale internal branches toward star-like.
         scaleFactor=0.5 → s in [exp(-0.25), exp(0.25)] ≈ [0.78, 1.28] per proposal.
         Targets 20-27% acceptance (optimal for random-walk proposals). weight=10. -->
    <operator id="subtreeScale"
              spec="lbdcoala.beast.structured.SubtreeScaleOperator"
              tree="@tree"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              scaleFactor="0.5" weight="10.0"/>

    <!-- Second SubtreeScale instance: when label switching occurs (clone 1↔2 swap),
         this second instance ensures both clones get scaled independently over the run.
         The Java operator always targets the "child" (smallest T_phys clone), so with
         label switching both clones are covered across samples. weight=5. -->
    <operator id="subtreeScaleAlt"
              spec="lbdcoala.beast.structured.SubtreeScaleOperator"
              tree="@tree"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              scaleFactor="0.5" weight="5.0"/>

    <!-- Gibbs resample cell-to-clone assignments -->
    <operator id="gibbsClone"
              spec="lbdcoala.beast.structured.GibbsCloneAssignmentOperator"
              tree="@tree"
              cloneAssignment="@cloneAssignment"
              scaledGrowthRates="@deltaParams"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              theta="@theta"
              activeK="@activeKParam"
              concentration="1.0" weight="5.0"/>

    <!-- Move 4 (struct_coal_lbd.pdf): slide clone origin to neighbouring branch.
         Moves T_i of each active clone to a randomly-selected neighbour branch
         (proportional to branch length), placing T_new uniformly on that branch.
         HR = L_n1/L_n2 (total weight of current vs new neighbourhood).
         This is the KEY fixed-K move for efficiently finding optimal T positions. -->
    <operator id="moveCloneOrigin"
              spec="lbdcoala.beast.structured.MoveCloneOriginOperator"
              tree="@tree"
              activeK="@activeKParam"
              cloneAssignment="@cloneAssignment"
              timeOrigins="@TParams"
              popSizeProportions="@xParams"
              weight="5.0"/>{rjmcmc_ops}""")

def generate_xml(phy_path: str, tree_path: str | None, n_inv: int | None, K: int, K_max: int,
                 delta_init: list, T_init: list, theta_init: float,
                 chain_length: int, log_every: int,
                 rjmcmc: bool, output_path: str,
                 strip_outgroup: str = 'healthycell',
                 run_cellphy: bool = False,
                 cellphy_dir: str = None,
                 cellphy_threads: int = 2,
                 cellphy_seed: int = 1,
                 fix_topology: bool = False,
                 error_model: str = 'auto',
                 error_opts: dict | None = None,
                 estimate_clock: bool = False,
                 height_target: float = 0.2) -> None:
    """
    Generate a BEAST2 XML for the structured LBD coalescent.

    estimate_clock: for REAL data. The simulations fix theta = 0.5 and the clock
    rate at 1, so tree heights are in substitutions/site of the simulation. On an
    exome (millions of invariant sites, a few hundred mutations) branch lengths
    are ~1e-5 subs/site. With estimate_clock the starting tree is rescaled to a
    root height of height_target (coalescent time units, as in the simulations),
    the strict clock rate becomes a parameter (start value = the scale factor,
    1/x prior), and two operators are added: a scale move on the rate and an
    UpDown move (rate up; tree and T down; Delta up) that leaves Delta*T and
    the expected branch lengths in substitutions unchanged.

    error_model: 'on' adds the lbdcoala GT16 genotype error model
    (TreeLikelihoodWithError + GT16ErrorModel, see error_model_xml.py);
    'auto' adds it when the file name marks a data set with errors
    (nInvobs=, nSobs=, fADO= or mSeqE=); 'off' never adds it.

    If tree_path is None and run_cellphy=True, CellPhy is run first on the
    PHYLIP file to produce the ML tree, which serves as:
      - The FIXED topology for BEAST2 RJMCMC (no topology operators)
      - The initial branch lengths (substitution units = physical time)
    """

    # ── Auto-detect nInv if not explicitly provided ──────────────────────────
    if n_inv is None:
        n_inv = extract_n_inv(phy_path)
        print(f"  nInv={n_inv} (auto-detected from filename/header)")

    # ── Build tree if not provided ─────────────────────────────────────────────
    # TWO options:
    #   1. --run-cellphy: GT16 ML tree (accurate topology, inflated branch lengths)
    #   2. Default (no --run-cellphy, no --tree): UPGMA from JC16 distances
    #      UPGMA produces an approximately ultrametric tree where TMRCA ≈ T_phys_true,
    #      matching LBD model expectations. CellPhy GT16 branches inflate subtree TMRCAs
    #      by up to 8× relative to true LBD times, making K>1 models impossible to fit.
    # Always build UPGMA for branch-length calibration (fast, scale reference).
    # Also returns (tmrca_c1, root_height) for T_init calibration.
    upgma_tree_path, _upgma_tmrca_c1, _upgma_root_h = _build_upgma_newick(
        phy_path, strip_outgroup, output_path)
    with open(upgma_tree_path) as _f:
        upgma_newick_ref = _f.read().strip()

    if tree_path is None:
        if run_cellphy:
            tree_dir = str(Path(output_path).parent / 'cellphy_trees')
            # data with genotype errors: CellPhy's own error model (+E)
            from error_model_xml import has_errors_in_name as _hen
            _cp_err = (error_model == 'on' or
                       (error_model == 'auto' and _hen(Path(phy_path).name)))
            # CellPhy (RAxML-NG) can abort on small alignments with an assertion in
            # branch-length optimisation, usually when the sites are spread over
            # too many threads. Retry with 1 thread, then without +E; if it still
            # fails, carry on: the starting tree below is the K=2-compatible UPGMA
            # tree in any case.
            _attempts = []
            if _cp_err:
                _attempts += [('GT16JC+FE+E+ASC_LEWIS', cellphy_threads),
                              ('GT16JC+FE+E+ASC_LEWIS', 1)]
            _attempts += [('GT16JC+FE+ASC_LEWIS', cellphy_threads if not _cp_err else 1),
                          ('GT16JC+FE+ASC_LEWIS', 1)]
            _seen = []
            for _model, _thr in _attempts:
                if (_model, _thr) in _seen:
                    continue
                _seen.append((_model, _thr))
                try:
                    tree_path = run_cellphy_for_phy(
                        phy_path, cellphy_dir, tree_dir, _thr, cellphy_seed, model=_model)
                    break
                except RuntimeError as _e:
                    print(f"  WARNING: CellPhy failed ({_model}, {_thr} thread(s)): retrying")
                    tree_path = None
            if tree_path is None:
                print("  WARNING: CellPhy failed on every attempt: continuing without "
                      "the CellPhy tree (UPGMA-based starting tree)")
            # IMPORTANT: CellPhy ML trees have non-monophyletic C1/C2 topology
            # (the ML tree places C1 cells scattered within C2, as biologically
            # correct). The StructuredLBD requires C1 monophyletic in the initial
            # state. Build k2compat for T_init calibration and guaranteed validity.
            # The topology operators (CloneCladeRelocate, narrowExchange, WilsonBalding)
            # will then move the chain toward the CellPhy-optimal topology during MCMC.
            _k2_path, _k2_tmrca_c1, _k2_tmrca_c2 = _build_k2_compatible_tree(
                phy_path, strip_outgroup, output_path)
            # Use k2compat as the STARTING TREE (valid initial state),
            # keeping CellPhy topology as the target the MCMC will explore.
            tree_path = _k2_path
            print(f"  CellPhy topology available but using k2compat as starting tree "
                  f"(CellPhy has non-monophyletic C1; MCMC will find CellPhy topology)")
        elif rjmcmc:
            # For RJMCMC: use the K=2-compatible tree (C1 and C2 monophyletic).
            # The UPGMA tree has mixed leaf ordering (C1 and C2 cells interleaved),
            # which breaks the sequential clone assignment. The k2compat tree puts
            # all C1 cells in the left root branch (leaves 0..n0-1) and C2 cells in
            # the right root branch (leaves n0..n-1), ensuring the sequential
            # cloneAssignment "0..0 1..1" correctly maps leaf indices to clone labels.
            # (UPGMA was tried but caused -Inf initial states due to assignment mismatch.)
            tree_path, _k2_tmrca_c1, _k2_tmrca_c2 = _build_k2_compatible_tree(
                phy_path, strip_outgroup, output_path)
        else:
            # Fixed-K or K=1: use standard UPGMA (correct scale)
            tree_path = upgma_tree_path

    stem = Path(phy_path).stem
    names = read_phylip_names(phy_path)
    true_params_stem = parse_true_params(stem)

    # Pass the UPGMA newick as scale reference for CellPhy trees.
    # For UPGMA trees, upgma_newick_ref == tree_path content → scale=1 (no-op).
    newick = read_newick(tree_path, strip_outgroup,
                         upgma_newick=upgma_newick_ref)
    leaf_labels = extract_leaf_labels(newick)

    clock_init = 1.0
    if estimate_clock:
        newick, clock_init = _rescale_newick_to_height(newick, height_target)
        _k2_scale = 1.0 / clock_init   # clone-subtree TMRCAs for T_init are in the old scale
        print(f"  estimate-clock: starting tree rescaled to root height {height_target} "
              f"(clock rate start = {clock_init:.4g} subs/site per time unit)")

    # ── Calibrate T_init from the actual tree structure ────────────────────────
    # Time convention: the simulated tree branch lengths are in LBD MODEL TIME
    # (= substitution time × 1/theta; for theta=1.0, model time = sub time).
    # T0/T1 in the filename are the TRUE LBD MODEL-TIME origins of each clone.
    #
    # In the BEAST2 model:  T_phys = T_model × x_k  (physical = model × Ne-scale)
    # Tree branch lengths ≈ model time (physical time for the simulation's x_k=0.5
    # is T_phys = model_time × 0.5, but BEAST2 sees the tree in BEAST2 physical time).
    #
    # BEAST2 validity constraint: T_model must exceed max coal_time in model time.
    # Coal times in BEAST2 model time = tree_node_heights / x_k.
    # For x_k = 0.5: coal_time_model = TMRCA_tree / 0.5 = 2 × TMRCA_tree.
    # Therefore: T_model_init must be > 2 × TMRCA_tree.
    #
    # Formula: T_model_init = TMRCA_actual × 1.1 / x_init
    #   = TMRCA × 2.2  (10% safety above coal_time_model_max = TMRCA/x_k = 2×TMRCA)
    # This gives coal times at 91% of T_model → near-origin → high Δ density.
    # The true T_model for BEAST2 = T_true / x_k = T_true × 2 (for x_k=0.5), and
    # TMRCA ≈ T_true → T_model_init ≈ T_true × 2 × 1.1 / x_k × x_k ≈ T_true×2. ✓
    if rjmcmc and K >= 1:
        _x_init = 1.0 / K  # approx x per clone at K_init=K

        # Compute full-tree TMRCA for K=1 (single clone covering ALL cells).
        import re as _re2
        _all_bls = [float(_x) for _x in _re2.findall(r':([0-9.eE+\-]+)', newick)]
        _n_all = max(len(_re2.findall(r'[(,]\s*[^():,;\s]+\s*:', newick)), 1)
        _tmrca_full = sum(_all_bls) / _n_all * 2 if _all_bls else 0.5

        if '_k2_tmrca_c1' in dir():
            # For K=1: clone 0 covers ALL cells → use full tree TMRCA
            # For K=2: clone 0=C1, clone 1=C2 → use respective subtree TMRCAs
            if K == 1:
                _actual_tmrcas = [_tmrca_full] * max(len(T_init), K)
            else:
                _actual_tmrcas = [_k2_tmrca_c1, _k2_tmrca_c2]
                if estimate_clock:      # same scale as the rescaled starting tree
                    _actual_tmrcas = [t * _k2_scale for t in _actual_tmrcas]
        else:
            _actual_tmrcas = None

        if _actual_tmrcas and len(_actual_tmrcas) >= K:
            # T_model_init = TMRCA × 1.1 / x_k  ensures T_model > coal_time_max_model.
            # Use true x_k from filename if available (x0 for C1, x1 for C2),
            # otherwise fall back to equal x_init = 1/K.
            _true_x = [true_params_stem.get('x0', _x_init),
                       true_params_stem.get('x1', _x_init)]
            _T_init_auto = [max(_actual_tmrcas[_pi] * 1.1 /
                                max(_true_x[_pi] if _pi < len(_true_x) else _x_init, 1e-3),
                                0.05)
                            for _pi in range(K)]
            print(f"  T_init (full_TMRCA={_tmrca_full:.4f}, x={[f'{_true_x[i]:.3f}' for i in range(min(K,len(_true_x)))]}): "
                  f"{[f'{t:.4f}' for t in _T_init_auto]}")
        else:
            # Fallback: estimate from newick tree structure
            import re as _re
            _nw = newick.rstrip(';')
            _d=0; _parts=[]; _cur=''
            for _c in _nw:
                if _c=='(': _d+=1
                elif _c==')': _d-=1
                if _c==',' and _d==1: _parts.append(_cur); _cur=''
                else: _cur+=_c
            _parts.append(_cur)
            _T_init_auto = []
            for _pi, _part in enumerate(_parts[:K]):
                _bls = [float(_x) for _x in _re.findall(r':([0-9.eE+\-]+)', _part)]
                _n_p = max(len(_re.findall(r'[(,]\s*[^():,;\s]+\s*:', _part)), 1)
                _tmrca_p = sum(_bls) / _n_p * 2 if _bls else 0.1
                _T_model_init = max(_tmrca_p * 2.0 / _x_init, 0.1)
                _T_init_auto.append(_T_model_init)
                print(f"  Clone {_pi}: TMRCA≈{_tmrca_p:.5f}, T_model_init={_T_model_init:.4f}")

        if len(_T_init_auto) < len(T_init):
            _T_init_auto += [_T_init_auto[-1]] * (len(T_init) - len(_T_init_auto))
        T_init = _T_init_auto
        if estimate_clock:
            # every origin must lie above the whole (rescaled) tree in model time
            _floor = 1.1 * height_target / _x_init
            T_init = [max(t, _floor) for t in T_init]
        print(f"  T_init calibrated: {[f'{t:.4f}' for t in T_init]}")

    # n_cells MUST come from the tree leaf count, not the PHYLIP file.
    # CellPhy may drop taxa (e.g. all-N sequences), so the tree can have
    # fewer leaves than the PHYLIP → mismatch causes initAndValidate() failure.
    n_cells = len(leaf_labels)
    if n_cells == 0:
        raise ValueError(f"No leaf labels found in tree: {tree_path}")
    print(f"  n_cells={n_cells} (from tree leaf labels)")

    # Print leaf ordering for user to verify cloneAssignment
    print(f"Leaf order in tree ({len(leaf_labels)} taxa):")
    for i, lbl in enumerate(leaf_labels):
        print(f"  leaf[{i:2d}] = {lbl}")

    true_params = parse_true_params(Path(phy_path).stem)

    # n0_cells: how many cells belong to clone 0 (C1 cells in two-pop data).
    # Use n0 from filename if available; these cells come FIRST in the alignment
    # (PHYLIP writes C1 before C2) → initial assignment = n0 zeros + n1 ones.
    # Using the correct initial split avoids non-monophyletic clones which cause
    # computeCloneLogLikelihood to return -Inf on every initialisation attempt.
    n0_raw = true_params.get('n0')
    n0_cells = int(n0_raw) if n0_raw else n_cells // K
    n0_cells = min(n0_cells, n_cells - 1)   # ensure at least 1 cell for each clone

    use_asc = n_inv > 0
    data_ref = 'filteredAlignment' if use_asc else 'alignment'

    xml = f'''\
<!-- Generated by generate_structured_beast2_xml.py -->
<!-- Dataset: {stem} -->
<!-- True params: {true_params} -->
<!-- CellPhy tree: {Path(tree_path).name} -->
<!-- n_inv={n_inv}  K_init={K}  K_max={K_max}  rjmcmc={rjmcmc} -->
<!-- theta_init={theta_init} (= theta_Snyder/2; Stan convention: theta_BEAST2 = theta_Snyder/2) -->
<beast version="2.7">

{xml_alignment(phy_path, strip_outgroup)}

{xml_filtered_alignment(n_inv) if use_asc else "    <!-- n_inv=0: no ASC correction -->"}

    <!-- GT16 uniform frequencies (1/16 each, fixed — GTJC16 approximation).
         Declared at beast root so @gt16Freqs can be referenced inside the substModel. -->
    <frequencies id="gt16Freqs" spec="beast.base.evolution.substitutionmodel.Frequencies">
        <parameter id="gt16FreqParam" name="frequencies"
                   spec="beast.base.inference.parameter.RealParameter"
                   value="0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625 0.0625"
                   dimension="16" lower="0.0" upper="1.0" estimate="false"/>
    </frequencies>

    <!-- CellPhy ML tree: topology fixed, branch lengths (physical time) sampled.
         taxa="@alignment": TreeParser.dataInput expects Alignment (not TaxonSet).
         This links tree leaf labels to alignment taxa so TreeLikelihood can match
         alignment patterns to tree nodes. -->
    <tree id="tree" spec="beast.base.evolution.tree.TreeParser"
          newick="{newick}"
          adjustTipHeights="true"
          IsLabelledNewick="true"
          taxa="@alignment"/>

{xml_state(K, K_max, delta_init, T_init, theta_init, n_cells, rjmcmc, n0_cells,
           x_init_vals=[true_params_stem.get('x0', 1.0/K),
                        true_params_stem.get('x1', 1.0/K)])}

    <distribution id="posterior" spec="beast.base.inference.CompoundDistribution">

{xml_priors(K, K_max, rjmcmc, use_asc, t_prior_mean=max(T_init[:K]) * 3)}

        <!-- GT16 sequence likelihood (with ASC correction) -->
        <!-- GT16 model: 6 exchangeability rates (GTJC16: all=1.0) + uniform 1/16 frequencies -->
        <distribution id="likelihood" name="distribution"
                       spec="beast.base.inference.CompoundDistribution">
            <!-- Standard TreeLikelihood for clean data (no sequencing errors).
                 For data WITH errors, replace with TreeLikelihoodWithError and add
                 a GT16ErrorModel child element (fADO, mSeqE parameters). -->
            <distribution id="treeLikelihood"
                          spec="beast.base.evolution.likelihood.TreeLikelihood"
                          data="@{data_ref}"
                          tree="@tree"
                          useAmbiguities="true">
                <siteModel id="siteModel" spec="beast.base.evolution.sitemodel.SiteModel">
                    <substModel id="gt16" spec="lbdcoala.beast.evolution.substitutionmodel.GT16"
                                name="substModel" frequencies="@gt16Freqs">
                        <parameter id="nucRates" name="nucRates"
                                   spec="beast.base.inference.parameter.RealParameter"
                                   keys="AC AG AT CG CT GT"
                                   value="1.0 1.0 1.0 1.0 1.0 1.0"
                                   lower="0.0" dimension="6" estimate="false"/>
                    </substModel>
                    <parameter id="mutRate" name="mutationRate"
                               spec="beast.base.inference.parameter.RealParameter"
                               value="1.0" estimate="false"/>
                </siteModel>
                <branchRateModel id="strictClock"
                                 spec="beast.base.evolution.branchratemodel.StrictClockModel"
                                 clock.rate="1.0"/>
            </distribution>
        </distribution>

    </distribution>  <!-- closes posterior -->

{xml_operators(K, K_max, rjmcmc, fix_topology, t_rate=1.0/max(T_init[:K])/3, K_init=K)}

    <!-- Loggers -->
    <logger id="tracelog" spec="beast.base.inference.Logger"
            fileName="{stem}_structured.log" logEvery="{log_every}">
        <log idref="posterior"/>
        <log idref="likelihood"/>
        <log idref="prior"/>
        <log idref="treePrior"/>
        <log spec="beast.base.inference.util.ESS" arg="@posterior"/>
        <log idref="theta"/>
        <log idref="deltaParams"/>
        <log idref="TParams"/>
        <log idref="xParams"/>
        <log idref="activeKParam"/>
    </logger>

    <logger id="screenlog" spec="beast.base.inference.Logger"
            logEvery="{log_every * 10}">
        <log idref="posterior"/>
        <log idref="theta"/>
        <log idref="deltaParams"/>
        <log idref="TParams"/>
        <log idref="activeKParam"/>
    </logger>

    <logger id="treelog" spec="beast.base.inference.Logger"
            fileName="{stem}_structured.trees" logEvery="{log_every}" mode="tree">
        <log idref="tree"/>
    </logger>

    <run id="mcmc" spec="beast.base.inference.MCMC"
         chainLength="{chain_length}" storeEvery="5000">
        <state  idref="state"/>
        <distribution idref="posterior"/>
        <operator idref="treeScaler"/>
        <operator idref="treeTDeltaScale"/>
        <operator idref="deltaScaler"/>
        <operator idref="TScaler"/>
        <operator idref="xkJoint"/>
        <operator idref="subtreeScale"/>
        <operator idref="subtreeScaleAlt"/>
        <operator idref="gibbsClone"/>
        <operator idref="moveCloneOrigin"/>{"" if not rjmcmc else chr(10) + "        <operator idref='splitClone'/>" + chr(10) + "        <operator idref='mergeClone'/>"}{"" if fix_topology else chr(10) + "        <operator idref='narrowExchange'/>" + chr(10) + "        <operator idref='wideExchange'/>" + chr(10) + "        <operator idref='subtreeSlide'/>" + chr(10) + "        <operator idref='wilsonBalding'/>" + chr(10) + "        <operator idref='cloneCladeRelocate'/>"}
        <logger idref="tracelog"/>
        <logger idref="screenlog"/>
        <logger idref="treelog"/>
    </run>

</beast>
'''

    # v3.3: label-swap move (needed for correct split/merge; see fix_structured_xml.py)
    if rjmcmc:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location(
            "fix_structured_xml", str(Path(__file__).with_name("fix_structured_xml.py")))
        _fx = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_fx)
        xml = _fx.add_swap(xml)

    if estimate_clock:
        # The starting tree comes from distances over the VARIABLE columns only;
        # per site of the full data (columns + invariant sites) the rate is lower
        # by n_cols / (n_cols + n_inv).
        with open(phy_path) as _f:
            _n_cols = int(_f.readline().split()[1])
        if n_inv:
            clock_init *= _n_cols / (_n_cols + n_inv)
        print(f"  estimate-clock: clock rate start = {clock_init:.4g} "
              f"({_n_cols} columns + {n_inv} invariant sites)")
        xml = _add_clock_estimation(xml, clock_init)

    # GT16 genotype error model (same model as the one-population lbdcoala runs)
    sys.path.insert(0, str(Path(__file__).parent))
    from error_model_xml import add_error_model, has_errors_in_name
    use_err = (error_model == 'on' or
               (error_model == 'auto' and has_errors_in_name(Path(phy_path).name)))
    if use_err:
        if not use_asc:
            print("  WARNING: error model without ASC weights (n_inv = 0)")
        xml = add_error_model(xml, **(error_opts or {}))
        print(f"  GT16 error model added (nInv used for ASC = {n_inv})")
    # Root genotype = homozygous reference (healthy ancestor). 'auto' = on for
    # real data (--estimate-clock), off for the simulations (paper setting).
    if DELTA_MIN is not None:
        xml = apply_delta_min(xml, DELTA_MIN)
        print(f"  lower bound on Delta_k: deltaMin = {DELTA_MIN:g}")
    if ROOT_REF == 'on' or (ROOT_REF == 'auto' and estimate_clock):
        from error_model_xml import add_root_reference
        xml = add_root_reference(xml)
        print("  root genotype fixed to homozygous reference (AA)")
    with open(output_path, 'w') as f:
        f.write(xml)
    print(f"\nXML written → {output_path}")

# ── Batch mode ─────────────────────────────────────────────────────────────────

def run_batch(phy_dir: str, tree_dir: str, output_dir: str,
              n_inv: int, K: int, K_max: int,
              theta_init: float, chain_length: int,
              rjmcmc: bool,
              do_cellphy: bool = False,
              cellphy_dir: str = None,
              cellphy_threads: int = 2,
              error_model: str = 'auto',
              error_opts: dict | None = None) -> None:
    """
    Generate one XML per .phy file in phy_dir.

    If do_cellphy=True, CellPhy is run first for each file to produce the ML
    tree (fixed topology + initial branch lengths for BEAST2 RJMCMC).
    Otherwise, looks for matching .bestTree files in tree_dir.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    phy_files = sorted(Path(phy_dir).glob('*.phy'))
    print(f"Generating {len(phy_files)} XML files → {output_dir}")
    if do_cellphy:
        print(f"  CellPhy will run first for each file (threads={cellphy_threads})")

    for phy_path in phy_files:
        stem = phy_path.stem
        out_xml = str(Path(output_dir) / f'{stem}_structured.xml')

        if do_cellphy:
            # CellPhy will be called inside generate_xml
            tree_path = None
        else:
            # Find matching tree (same stem, different extension)
            candidates = list(Path(tree_dir).glob(f'{stem}*.bestTree')) + \
                         list(Path(tree_dir).glob(f'{stem}*.nwk'))
            if not candidates:
                print(f"  SKIP {stem} — no tree found in {tree_dir}")
                continue
            tree_path = str(candidates[0])

        # Extract true params for init
        true = parse_true_params(stem)
        delta_init = [true.get('G0', 25.0), true.get('G1', 10.0)]
        # T_model_init = 5.0 (same conservative default as single-clone run_beast_batch.py).
        # We cannot rely on nMU/x_k — the CellPhy ML tree may inflate per-clone TMRCA
        # above nMU by a small amount (here: nMU=0.411 < TMRCA_C2=0.413092), making
        # T_phys < TMRCA_ML on the FIRST calculateLogP call → treePrior = -Inf →
        # BEAST2 operators are never invoked (they need logP > -Inf to start) →
        # all 10 initialisation attempts fail with unchanged T.
        # 5.0 is always >> any CellPhy ML tree TMRCA; MCMC explores from there.
        T_init = [5.0] * K

        print(f"  {stem[:60]}")
        try:
            # n_inv=None → auto-detect from filename (nInv=NNN or nS=NNN)
            generate_xml(str(phy_path), tree_path, n_inv if n_inv >= 0 else None,
                         K, K_max, delta_init, T_init, theta_init, chain_length,
                         chain_length // 10_000, rjmcmc, out_xml,
                         run_cellphy=do_cellphy,
                         cellphy_dir=cellphy_dir,
                         cellphy_threads=cellphy_threads,
                         error_model=error_model, error_opts=error_opts)
        except Exception as e:
            print(f"  ERROR: {e}")

# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Generate BEAST2 XML for structured LBD coalescent package')

    # Single-file mode
    ap.add_argument('--phy',    help='PHYLIP alignment file')
    ap.add_argument('--tree',   default=None,
                    help='CellPhy bestTree file (omit to run CellPhy automatically)')

    # Batch mode
    ap.add_argument('--phy-dir',  help='Directory of .phy files (batch mode)')
    ap.add_argument('--tree-dir', default=None,
                    help='Directory of .bestTree files (batch mode; ignored if --run-cellphy)')
    ap.add_argument('--output-dir', default='structured_xml_out')

    # CellPhy options
    ap.add_argument('--run-cellphy', action='store_true',
                    help='Run CellPhy first to build the ML tree (fixed topology '
                         'for BEAST2 RJMCMC + initial branch lengths). '
                         'Required when --tree / --tree-dir is not provided.')
    ap.add_argument('--cellphy-dir', default=None,
                    help='Directory containing raxml-ng-cellphy binary '
                         '(or set CELLPHY_DIR env var)')
    ap.add_argument('--cellphy-threads', type=int, default=2,
                    help='CPU threads for CellPhy (default 2)')
    ap.add_argument('--cellphy-seed', type=int, default=1,
                    help='Random seed for CellPhy parsimony starting tree')

    # LBD / BEAST2 parameters
    ap.add_argument('--n-inv',        type=int,   default=-1,
                    help='Invariant sites for ASC correction. '
                         'Default: auto-detect from filename. '
                         'nInv=NNN in name → use that value. '
                         'nS=NNN in name (R-sim) → nInv = file_total_sites − nS. '
                         'Pass 0 to disable ASC correction explicitly.')
    ap.add_argument('--K',            type=int,   default=2,
                    help='Initial number of clones (default 2)')
    ap.add_argument('--K-max',        type=int,   default=4,
                    help='Maximum clones for RJMCMC (default 4, as in the 2-pop runs)')
    ap.add_argument('--delta-init',   default=None,
                    help='Space-separated initial Δ values (e.g. "25.0 10.0")')
    ap.add_argument('--T-init',       default=None,
                    help='Space-separated initial T values (e.g. "0.05 0.15")')
    ap.add_argument('--theta-init',   type=float, default=0.5,
                    help='Initial theta = theta_Snyder/2 (default 0.5)')
    ap.add_argument('--chain-length', type=int,   default=5_000_000)
    ap.add_argument('--log-every',    type=int,   default=1000)
    ap.add_argument('--rjmcmc',       action='store_true',
                    help='Enable RJMCMC split/merge operators for variable K')
    ap.add_argument('--fix-topology', action='store_true',
                    help='Fix tree topology (only sample branch lengths). '
                         'Default: sample topology jointly (recommended for K>1).')
    ap.add_argument('--output',       default=None,
                    help='Output XML path (single-file mode)')
    ap.add_argument('--strip-outgroup', default='healthycell')
    ap.add_argument('--cold-start', action='store_true',
                    help='start at K=1 (all cells in one clone, Delta=10, x=1) '
                         'instead of the true clone labels and parameters')
    # GT16 genotype error model (lbdcoala TreeLikelihoodWithError)
    ap.add_argument('--error-model', choices=['auto', 'on', 'off'], default='auto',
                    help='add the GT16 error model (allelic dropout delta, genotype '
                         'error epsilon). auto (default): on for files whose name has '
                         'nInvobs=, nSobs=, fADO= or mSeqE=')
    ap.add_argument('--ado-init', type=float, default=0.1,
                    help='initial allelic dropout delta (default 0.1)')
    ap.add_argument('--eps-init', type=float, default=0.01,
                    help='initial genotype error epsilon (default 0.01; epsilon ~ 2G)')
    ap.add_argument('--ado-prior', default='1 2', help='Beta(a, b) prior on delta (default "1 2")')
    ap.add_argument('--eps-prior', default='1 2', help='Beta(a, b) prior on epsilon (default "1 2")')
    ap.add_argument('--estimate-clock', action='store_true',
                    help='REAL data: estimate the strict clock rate (rescales the '
                         'starting tree; adds clockRate, a 1/x prior, a scale and an '
                         'UpDown operator). Not for the simulations.')
    ap.add_argument('--delta-min', type=float, default=None,
                    help='lower bound on every clone\'s Delta_k (default: 0.5, the value of '
                         'the simulation study). Use e.g. 0.001 for slowly growing '
                         'populations such as the TNBC data. Needs lbdcoala-structured >= 1.1.0')
    ap.add_argument('--root-ref', choices=['auto', 'on', 'off'], default='auto',
                    help='fix the root genotype to homozygous reference AA '
                         '(auto = on with --estimate-clock, i.e. real data)')
    ap.add_argument('--height-target', type=float, default=0.2,
                    help='with --estimate-clock: root height of the rescaled starting '
                         'tree in coalescent time units (default 0.2)')
    args = ap.parse_args()
    ROOT_REF = args.root_ref
    DELTA_MIN = args.delta_min
    if DELTA_MIN is not None and not DELTA_MIN > 0:
        ap.error('--delta-min must be > 0')
    error_opts = dict(delta_init=args.ado_init, eps_init=args.eps_init,
                      delta_prior=tuple(float(v) for v in args.ado_prior.split()),
                      eps_prior=tuple(float(v) for v in args.eps_prior.split()))
    globals()["COLD_START"] = bool(getattr(args, "cold_start", False))

    if args.phy_dir:
        # Batch mode
        run_batch(args.phy_dir,
                  args.tree_dir or args.phy_dir,
                  args.output_dir,
                  args.n_inv, args.K, args.K_max,
                  args.theta_init, args.chain_length, args.rjmcmc,
                  do_cellphy=args.run_cellphy,
                  cellphy_dir=args.cellphy_dir,
                  cellphy_threads=args.cellphy_threads,
                  error_model=args.error_model, error_opts=error_opts)
    elif args.phy:
        # Single-file mode
        if args.delta_init:
            delta_init = [float(x) for x in args.delta_init.split()]
        else:
            # Auto-detect from filename (G0=NNN_G1=NNN in stem)
            _stem_auto = Path(args.phy).stem
            _true_auto = parse_true_params(_stem_auto)
            if _true_auto.get('G0') and _true_auto.get('G1'):
                delta_init = [float(_true_auto['G0']), float(_true_auto['G1'])]
                print(f"  delta_init auto-detected from filename: {delta_init}")
            else:
                delta_init = [25.0, 10.0]
        # T_model_init = 5.0 (conservative default; MCMC explores from there).
        if args.T_init:
            T_init = [float(x) for x in args.T_init.split()]
        else:
            T_init = [5.0] * args.K
        if len(delta_init) < args.K:
            delta_init += [10.0] * (args.K - len(delta_init))
        if len(T_init) < args.K:
            T_init += [T_init[-1] if T_init else 5.0] * (args.K - len(T_init))
        out = args.output or Path(args.phy).stem + '_structured.xml'
        n_inv_arg = None if args.n_inv < 0 else args.n_inv
        generate_xml(args.phy, args.tree, n_inv_arg, args.K, args.K_max,
                     delta_init, T_init, args.theta_init,
                     args.chain_length, args.log_every, args.rjmcmc, out,
                     args.strip_outgroup,
                     run_cellphy=args.run_cellphy,
                     cellphy_dir=args.cellphy_dir,
                     cellphy_threads=args.cellphy_threads,
                     cellphy_seed=args.cellphy_seed,
                     fix_topology=args.fix_topology,
                     error_model=args.error_model, error_opts=error_opts,
                     estimate_clock=args.estimate_clock,
                     height_target=args.height_target)
    else:
        ap.print_help()
        sys.exit(1)
