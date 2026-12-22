"""
structured_helpers.py: the few helpers generate_structured_beast2_xml.py needs,
copied from the lbdcoal library (lbdcoal.inference.snyder_core and
lbdcoal.inference.cellphy) so the structured scripts run without installing
lbdcoal. Needs only numpy.

  read_phylip, jc16_distance_matrix, upgma_coalescent_times   UPGMA starting tree
  find_cellphy, run_cellphy                                    CellPhy starting tree
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── IUPAC / phylip reader ─────────────────────────────────────────────────────

IUPAC_MAP = {'A':1,'C':2,'G':3,'T':4,'M':5,'R':6,'W':7,'S':8,'Y':9,'K':10,
             'N':0,'-':0,'?':0}

def read_phylip(path: str):
    lines = [l.strip() for l in open(path) if l.strip()]
    n_taxa, n_sites = map(int, lines[0].split()[:2])
    names, seqs = [], []
    for l in lines[1:n_taxa+1]:
        p = l.split(None, 1)
        names.append(p[0])
        seqs.append(p[1].replace(' ', ''))
    seqs_int = np.array([[IUPAC_MAP.get(c, 0) for c in s] for s in seqs],
                        dtype=np.int32)
    return names, seqs_int, n_taxa, n_sites

# ── Pairwise Hamming distance ─────────────────────────────────────────────────

def hamming_distance_matrix(seqs_int: np.ndarray) -> np.ndarray:
    """
    (n_taxa, n_sites) int32 → (n_taxa, n_taxa) float64 Hamming distance matrix.
    Missing sites (code 0) skipped.  Heterozygous codes (5-10: M,R,W,S,Y,K)
    use partial distance: sharing one allele → 0.5 distance (one allele differs).
    """
    n = seqs_int.shape[0]
    # Allele sets for heterozygous IUPAC codes (A=1,C=2,G=3,T=4)
    HET = {5:{1,2}, 6:{1,3}, 7:{1,4}, 8:{2,3}, 9:{2,4}, 10:{3,4}}
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i+1, n):
            si, sj = seqs_int[i], seqs_int[j]
            valid  = (si > 0) & (sj > 0)
            n_v    = int(valid.sum())
            if n_v == 0:
                continue
            a, b   = si[valid], sj[valid]
            # Vectorised: same code = 0, both homozygous different = 1
            # heterozygous cases handled site-by-site (rare codes)
            basic = np.where(a == b, 0.0,
                    np.where((a <= 4) & (b <= 4), 1.0, 0.5))
            D[i, j] = D[j, i] = basic.sum() / n_v
    return D

def jc16_distance_matrix(seqs_int: np.ndarray) -> np.ndarray:
    """
    Jukes-Cantor corrected distance for the 16-state GTJC16 diploid model.

    d_JC = -(15/16) × ln(1 − (16/15) × p_hamming)

    Converts observed fraction of different sites to expected branch length in
    GTJC16 model-time units (theta=1), correcting for multiple substitutions.
    This is the primary fix for the UPGMA TMRCA inflation problem:

    With raw Hamming → UPGMA TMRCA ≈ 1.6 × true T  (poor Snyder results)
    With JC-16 correction → mean(D_JC/2) ≈ true T  (much better input for Snyder)
    """
    D_raw = hamming_distance_matrix(seqs_int)
    max_p = 15.0 / 16.0 - 1e-6
    p     = np.minimum(D_raw, max_p)
    D_jc  = np.where(p > 0,
                     -(15.0/16.0) * np.log(1.0 - (16.0/15.0) * p),
                     0.0)
    return D_jc

# ── UPGMA clustering → ultrametric coalescent times ──────────────────────────

# ── ML tree → coalescent times (pure Python Newick parser) ────────────────────

def upgma_coalescent_times(D: np.ndarray):
    """
    UPGMA hierarchical clustering from n×n distance matrix.
    Returns coal_times: (n-1,) merge heights in ascending order
            (= coalescent event times for Snyder filter).
    """
    n = len(D)
    D = D.copy().astype(np.float64)
    np.fill_diagonal(D, np.inf)

    # Track cluster sizes and which original taxa are in each cluster
    sizes  = np.ones(n, dtype=int)
    active = list(range(n))
    coal_times = []

    while len(active) > 1:
        # Find minimum distance among active clusters
        active_arr = np.array(active)
        sub = D[np.ix_(active_arr, active_arr)]
        np.fill_diagonal(sub, np.inf)
        idx = np.unravel_index(sub.argmin(), sub.shape)
        i_local, j_local = idx
        i, j = active_arr[i_local], active_arr[j_local]

        # Merge height = D[i,j] / 2
        height = D[i, j] / 2.0
        coal_times.append(height)

        # UPGMA update: weighted average distances to new cluster
        ni, nj = sizes[i], sizes[j]
        new_row = np.full(n, np.inf)
        for k in active:
            if k in (i, j):
                continue
            new_row[k] = (ni * D[i, k] + nj * D[j, k]) / (ni + nj)

        # Replace cluster i with merged, remove j
        D[i, :] = new_row
        D[:, i] = new_row
        D[i, i] = np.inf
        sizes[i] = ni + nj
        active.remove(j)

    coal_times = np.array(coal_times)
    coal_times = np.sort(coal_times)     # ascending: most recent first
    return coal_times




# ── Binary discovery ──────────────────────────────────────────────────────────

_BINARY_NAMES = [
    'raxml-ng-cellphy',
    'raxml-ng-cellphy-osx',
    'raxml-ng-cellphy-linux',
    'raxml-ng-cellphy-win',
    'raxml-ng-cellphy-static',
]

_SEARCH_DIRS = [
    '~/cellphy-master/bin',
    '~/Downloads/cellphy-master/bin',
    '~/tools/cellphy/bin',
    '~/opt/cellphy/bin',
]


def find_cellphy(cellphy_dir: str = None) -> tuple:
    """
    Locate the CellPhy (raxml-ng-cellphy) binary and GT16.map file.

    Parameters
    ----------
    cellphy_dir : optional path to CellPhy installation directory.
                  Overrides the CELLPHY_DIR environment variable.

    Returns
    -------
    (binary_path, gt16_map_path) — both None if not found.
    binary_path  : str path to executable, or None
    gt16_map_path: str path to GT16.map, or None (model still works without it)
    """
    # Priority 1: explicit CELLPHY_BIN env var (exact path to binary)
    env_bin = os.environ.get('CELLPHY_BIN', '')
    if env_bin and Path(env_bin).is_file():
        return _verify_binary(env_bin)

    # Priority 2: cellphy_dir argument or CELLPHY_DIR env var
    cdir = cellphy_dir or os.environ.get('CELLPHY_DIR', '')
    if cdir:
        result = _search_in_dir(Path(cdir).expanduser())
        if result[0]:
            return result

    # Priority 3: well-known install paths
    for d in _SEARCH_DIRS:
        result = _search_in_dir(Path(d).expanduser())
        if result[0]:
            return result

    # Priority 4: PATH
    for name in _BINARY_NAMES:
        found = shutil.which(name)
        if found:
            return _verify_binary(found)

    return None, None


def _search_in_dir(d: Path) -> tuple:
    """Search for CellPhy binary inside a directory."""
    if not d.is_dir():
        return None, None
    for name in _BINARY_NAMES:
        candidate = d / name
        if candidate.is_file():
            return _verify_binary(str(candidate))
    return None, None


def _verify_binary(path: str) -> tuple:
    """Verify binary is executable and find sibling GT16.map."""
    p = Path(path)
    if not p.is_file():
        return None, None
    # Make executable if needed
    if not os.access(str(p), os.X_OK):
        try:
            p.chmod(p.stat().st_mode | 0o111)
        except Exception:
            pass
    # Quick probe: --version
    try:
        rc = subprocess.run([str(p), '--version'],
                            capture_output=True, timeout=10).returncode
        if rc != 0:
            return None, None
    except Exception:
        return None, None
    # GT16.map sibling
    gt16_map = None
    for cand in [p.parent / 'GT16.map', p.parent.parent / 'GT16.map']:
        if cand.is_file():
            gt16_map = str(cand)
            break
    return str(p), gt16_map


# ── Run CellPhy ───────────────────────────────────────────────────────────────

def run_cellphy(binary: str,
                gt16_map: str,
                phy_path: str,
                out_dir: str,
                outgroup: str = 'healthycell',
                threads: int = 2,
                verbose: bool = True,
                seed: int = 1,
                model: str = 'GT16JC+FE+ASC_LEWIS') -> str | None:
    """
    Run CellPhy ML tree search on a PHYLIP alignment.

    Settings:
      model    `model` (default GT16JC+FE+ASC_LEWIS; +M{GT16.map} is appended
               when a map file is available). Use GT16JC+FE with an ascertainment
               correction for variable-only alignments: the default GT16+FO
               inflates node heights with depth. For data with genotyping errors
               use GT16JC+FE+E+ASC_STAM{...} (see lbdcoal.batch.cellphy); the +E
               error model cannot be combined with ASC_LEWIS.
      tree     pars{1}    (parsimony starting tree)
      blopt    nr_safe    (numerical safety for GT16)
      outgroup healthycell

    Parameters
    ----------
    binary    : path to raxml-ng-cellphy executable
    gt16_map  : path to GT16.map, or None
    phy_path  : path to .phy alignment file
    out_dir   : directory for output files
    outgroup  : outgroup taxon name (default 'healthycell')
    threads   : number of CPU threads (default 2)
    verbose   : print progress
    seed      : random seed for parsimony starting tree
    model     : RAxML-NG/CellPhy model string without the +M{map} part

    Returns
    -------
    Path to the bestTree file (str), or None if CellPhy failed.
    """
    phy_path = Path(phy_path)
    out_dir  = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem      = phy_path.stem
    prefix    = str(out_dir / stem)
    tree_out  = Path(f'{prefix}.raxml.bestTree')

    # Build model string
    model = str(model)
    if gt16_map and Path(gt16_map).is_file():
        model += f'+M{{{gt16_map}}}'

    cmd = [
        binary,
        '--search',
        '--msa',        str(phy_path),
        '--model',      model,
        '--msa-format', 'auto',
        '--prefix',     prefix,
        '--tree',       'pars{1}',        # 1 parsimony starting tree (matches R script)
        '--blopt',      'nr_safe',        # numerical safety for GT16 (matches R script)
        '--force',      'perf_threads',   # allow multi-threaded execution
        '--seed',       str(seed),
        '--redo',
    ]

    # Add outgroup only if it's likely in the alignment
    # (skip for files where healthycell was already removed)
    cmd += ['--outgroup', outgroup]

    # CellPhy (raxml-ng fork) uses --force perf_threads for multi-threading,
    # NOT --workers (which is standard raxml-ng but not supported by CellPhy).
    # Thread count is controlled via the OS scheduler — no explicit thread flag needed.

    log_file = f'{prefix}.raxml.log'
    if verbose:
        print(f'  CellPhy: {phy_path.name}  model={model}')

    try:
        import time as _time
        t0 = _time.time()
        result = subprocess.run(
            cmd,
            stdout=open(log_file, 'w'),
            stderr=subprocess.STDOUT,
            timeout=3600          # 1-hour timeout per file
        )
        elapsed = _time.time() - t0

        if result.returncode == 0 and tree_out.exists():
            if verbose:
                # Show any estimated error params from log
                try:
                    with open(log_file) as f:
                        for line in f:
                            if 'SEQ_ERROR' in line or 'ADO_RATE' in line:
                                print(f'    {line.strip()}')
                                break
                except Exception:
                    pass
                print(f'    ✓ ML tree in {elapsed:.1f}s → {tree_out.name}')
            return str(tree_out)
        else:
            if verbose:
                print(f'    ✗ CellPhy failed (rc={result.returncode})  '
                      f'log: {log_file}')
                try:
                    with open(log_file) as f:
                        lines = f.readlines()
                    for line in lines[-10:]:
                        if line.strip():
                            print(f'      {line.rstrip()}')
                except Exception:
                    pass
            return None

    except subprocess.TimeoutExpired:
        if verbose:
            print(f'    ✗ CellPhy timed out after 3600s')
        return None
    except FileNotFoundError:
        if verbose:
            print(f'    ✗ CellPhy binary not found: {binary}')
        return None
    except Exception as e:
        if verbose:
            print(f'    ✗ CellPhy error: {e}')
        return None


# ── CLI helper ────────────────────────────────────────────────────────────────

