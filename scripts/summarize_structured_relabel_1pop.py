#!/usr/bin/env python3
"""
summarize_structured_relabel_1pop.py

Summaries of structured-LBD BEAST2 runs (lbdcoala-structured v3.3) on
ONE-POPULATION datasets (true K = 1), used as the false-positive control for
the two-population runs.

Ground truth comes from the simulator file names
    true_hap_Delta=<D>_T=<T>_theta=..._n=<n>_nS=..._nInv=..._<idx>_structured*.log
T is the model-time origin; with one population x = 1, so T_phys = T.

Reported per dataset
--------------------
* P(K = k | data), k = 1..K_max, and the Bayes factor
      BF_21 = [P(K=2|D) / P(K=1|D)] / [p(K=2) / p(K=1)]
  (prior Poisson(lambda) truncated to 1..K_max; p(2)/p(1) = lambda/2 = 1 for
  lambda = 2). For a one-population dataset BF_21 <= 1 is the correct answer.
* Delta and T conditional on K = 1 (mean, median, 95% HPD, ESS, coverage).
* Founder origin over ALL samples: the clone with the largest physical origin
  T_phys = T_k * x_k, which is the population origin whatever K is
  (95% HPD and coverage against the true T). Delta of the founder is not
  comparable to the truth when K > 1 (it is in the founder's own model time,
  scaled by x < 1), so it is reported only for K = 1.

* K = 2 samples, relabelled by physical origin (C2 = founder = larger T_phys,
  C1 = extra clone): Delta, x and T_phys of both, and the ratio
  T_phys,C1 / T_phys,C2. For a one-population dataset a spurious extra clone
  typically has a small x, a Delta close to the founder's and/or a recent origin.

With SwapCloneLabelsOperator the clone slots are permuted, so the founder is
identified in every sample by its physical origin, never by slot index
(same relabelling as summarize_structured_relabel.py for the 2-pop runs).

Usage
-----
  python3 analyze_structured_beast_1pop.py --log-dir DIR [--pattern '*_structured*.log']
         [--burnin 0.2] [--kmax 4] [--lam 2] [--csv out.csv] [--pdf out.pdf]
"""
import argparse, glob, math, os, re, sys
import numpy as np


# ── helpers ──────────────────────────────────────────────────────────────────
def hpd(x, mass=0.95):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n < 3: return (float('nan'), float('nan'))
    m = max(1, int(math.floor(mass * n)))
    w = x[m:] - x[:n - m]; i = int(np.argmin(w))
    return float(x[i]), float(x[i + m])


def ess(x):
    x = np.asarray(x, float); n = len(x)
    if n < 10 or np.var(x) == 0: return float('nan')
    x = x - x.mean(); f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    s = 0.0
    for k in range(1, n):
        if ac[k] < 0.05: break
        s += ac[k]
    return n / (1 + 2 * s)


def truth(fname):
    out = {}
    for key, pat in (('Delta', r'(?<![A-Za-z])Delta=([0-9.]+)'), ('T', r'_T=([0-9.]+)'),
                     ('n', r'_n=(\d+)'), ('nS', r'_nS=(\d+)'), ('nInv', r'_nInv=(\d+)')):
        m = re.search(pat, fname)
        if m: out[key] = float(m.group(1).rstrip('.'))
    return out if 'Delta' in out and 'T' in out else None


def read_log(path):
    rows = [l.rstrip('\n').split('\t') for l in open(path)
            if l.strip() and not l.startswith('#')]
    hdr = rows[0]
    data = np.array([[float(c) if c not in ('N', 'NaN', '') else np.nan for c in r]
                     for r in rows[1:] if len(r) == len(hdr)])
    return hdr, data


def cols(hdr, prefix):
    return [i for i, h in enumerate(hdr) if re.fullmatch(prefix + r'\.\d+', h)]


def poisson_prior(lam, kmax):
    p = np.array([lam ** k / math.factorial(k) for k in range(1, kmax + 1)])
    return p / p.sum()


def summ(prefix, v, true_val, out):
    lo, hi = hpd(v)
    out[prefix + '_mean'] = float(np.mean(v)); out[prefix + '_median'] = float(np.median(v))
    out[prefix + '_lo'] = lo; out[prefix + '_hi'] = hi; out[prefix + '_ess'] = ess(v)
    if true_val is not None:
        out[prefix + '_in'] = int(lo <= true_val <= hi)
        out[prefix + '_relerr_pct'] = 100.0 * (np.median(v) - true_val) / true_val


# ── per log ──────────────────────────────────────────────────────────────────
def summarize(path, burnin, prior):
    hdr, D = read_log(path)
    D = D[int(len(D) * burnin):]
    kcol = [i for i, h in enumerate(hdr) if 'activeK' in h]
    if not kcol: raise ValueError('no activeK column')
    iK = kcol[0]
    iD, iT, iX = cols(hdr, 'deltaParams'), cols(hdr, 'TParams'), cols(hdr, 'xParams')
    K = D[:, iK].astype(int)
    kmax = len(prior)
    out = {'file': os.path.basename(path), 'n_samples': len(K)}
    for k in range(1, kmax + 1):
        out['P(K=%d)' % k] = float(np.mean(K == k))
    p1, p2 = out['P(K=1)'], out['P(K=2)']
    prior_ratio = prior[1] / prior[0]
    out['BF21'] = (p2 / p1) / prior_ratio if p1 > 0 else float('inf')
    out['K_mode'] = int(np.bincount(K, minlength=kmax + 1)[1:].argmax() + 1)
    # GT16 error model parameters (logs from XMLs with the error model)
    for col, key in (('error.delta', 'ado'), ('error.epsilon', 'eps'), ('clockRate', 'clock')):
        if col in hdr:
            v = D[:, hdr.index(col)]
            lo, hi = hpd(v)
            out[key + '_mean'] = float(np.mean(v))
            out[key + '_lo'] = lo; out[key + '_hi'] = hi
    m_ado = re.search(r'_fADO=([0-9.]+)', path)
    m_g = re.search(r'_mSeqE=([0-9.]+)', path)
    if m_ado: out['true_ado'] = float(m_ado.group(1))
    if m_g: out['true_eps'] = 2.0 * float(m_g.group(1))   # epsilon ~ 2 G per allele
    for key in ('ado', 'eps'):
        if key + '_lo' in out and 'true_' + key in out:
            out[key + '_in'] = int(out[key + '_lo'] <= out['true_' + key] <= out[key + '_hi'])
    tr = truth(path)
    if tr:
        for k_, v_ in tr.items(): out['true_' + k_] = v_
    tD = tr['Delta'] if tr else None
    tT = tr['T'] if tr else None

    # (a) conditional on K = 1: the single active clone (slot 0)
    S1 = D[K == 1]
    out['n_K1'] = len(S1)
    if len(S1) >= 20:
        summ('D_K1', S1[:, iD[0]], tD, out)
        summ('T_K1', S1[:, iT[0]] * S1[:, iX[0]], tT, out)   # x = 1 at K = 1

    # (b) founder origin over all samples: largest T_phys among active clones
    T = D[:, iT]; X = D[:, iX]
    act = np.arange(T.shape[1])[None, :] < K[:, None]
    Tp = np.where(act, T * X, -np.inf)
    founder_Tp = Tp.max(axis=1)
    summ('Tfounder_all', founder_Tp, tT, out)

    # (c) K = 2 samples relabelled by T_phys: C1 = extra (younger), C2 = founder
    S2 = D[K == 2]
    out['n_K2'] = len(S2)
    if len(S2) >= 20:
        d = S2[:, iD[:2]]; t = S2[:, iT[:2]]; x = S2[:, iX[:2]]; tp = t * x
        c1 = np.argmin(tp, axis=1); c2 = 1 - c1; r = np.arange(len(S2))
        summ('K2_D_C1', d[r, c1], None, out); summ('K2_D_C2', d[r, c2], None, out)
        summ('K2_x_C1', x[r, c1], None, out)
        summ('K2_Tp_C1', tp[r, c1], None, out); summ('K2_Tp_C2', tp[r, c2], tT, out)
        summ('K2_Tratio', tp[r, c1] / tp[r, c2], None, out)
    return out


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--log-dir', required=True)
    ap.add_argument('--pattern', default='*_structured*.log')
    ap.add_argument('--burnin', type=float, default=0.2)
    ap.add_argument('--kmax', type=int, default=4, help='K_max of the runs (default 4)')
    ap.add_argument('--lam', type=float, default=2.0, help='Poisson lambda of the K prior (default 2)')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--pdf', default=None)
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(a.log_dir, a.pattern))
                   if 'prior' not in os.path.basename(f))
    if not files: sys.exit('no logs match %s in %s' % (a.pattern, a.log_dir))
    prior = poisson_prior(a.lam, a.kmax)
    res = []
    for f in files:
        try:
            res.append(summarize(f, a.burnin, prior))
        except Exception as e:
            print('  skipped %s (%s)' % (os.path.basename(f), e))
    if not res: sys.exit('no usable logs')
    real = not any('true_Delta' in r for r in res)     # real data: no truth in the names
    if real:
        print('Real data (no Delta=/T= in the file names): truth columns and the '
              'false-positive summary are omitted.')
    elif any('true_Delta' not in r for r in res):
        print('WARNING: some file names have no Delta=/T= (not 1-pop simulator names?)')
    res.sort(key=lambda r: (r.get('true_Delta', 0), r['file']))

    def label(r):
        """short run label for real data: seed prefix + nInvobs."""
        f = r['file']
        sd = re.match(r'(seed\d+)_', f)
        ni = re.search(r'nInvobs=(\d+)', f)
        if sd or ni:
            return ((sd.group(1) + ' ') if sd else '') + \
                   (('nInv=%.3gM' % (int(ni.group(1)) / 1e6)) if ni else '')
        return f[:20]

    print('Prior on K (Poisson(%g), K<=%d): %s' % (a.lam, a.kmax,
          ' '.join('%d:%.3f' % (k + 1, p) for k, p in enumerate(prior))))
    head3 = ('%-18s' % 'run') if real else ('%-7s %-6s %-3s' % ('Delta', 'T', 'n'))
    print('\n%s | %s | %-6s | %-22s %-24s | %-24s'
          % (head3, ' '.join('P%d  ' % k for k in range(1, a.kmax + 1)), 'BF21',
             'Delta|K=1 med[HPD]', 'T|K=1 med[HPD]', 'T founder (all K) med[HPD]'))
    def fmt(r, k, p):
        if k + '_median' not in r: return '-'
        return '%.*f[%.*f,%.*f]%s' % (p, r[k + '_median'], p, r[k + '_lo'], p, r[k + '_hi'],
                                     '' if r.get(k + '_in', 1) else '*')
    for r in res:
        lead = ('%-18s' % label(r)) if real else ('%-7.3f %-6.3f %-3.0f' % (
            r.get('true_Delta', np.nan), r.get('true_T', np.nan), r.get('true_n', np.nan)))
        print('%s | %s | %-6.2f | %-22s %-24s | %-24s'
              % (lead, ' '.join('%.2f' % r['P(K=%d)' % k] for k in range(1, a.kmax + 1)), r['BF21'],
                 fmt(r, 'D_K1', 1), fmt(r, 'T_K1', 3), fmt(r, 'Tfounder_all', 3)))
    if not real:
        print('(* = truth outside the 95% HPD)')

    print('\nK = 2 samples, relabelled by T_phys (C2 = founder, C1 = extra clone)')
    print('%-20s | %-18s %-18s %-16s %-16s %-14s'
          % (('run, nK2' if real else 'Delta  T      nK2'), 'Delta C1 med[HPD]', 'Delta C2 med[HPD]', 'x C1 med[HPD]',
             ('Tp C2' if real else 'Tp C2 (true T)'), 'Tp C1/Tp C2'))
    for r in res:
        lead = ('%-14s %-5d' % (label(r), r['n_K2'])) if real else ('%-7.3f %-6.3f %-5d' % (
            r.get('true_Delta', np.nan), r.get('true_T', np.nan), r['n_K2']))
        if 'K2_D_C1_median' not in r:
            print('%-20s | (fewer than 20 K=2 samples)' % lead); continue
        tp = ('%.3f' % r['K2_Tp_C2_median']) if real else \
             ('%.3f(%.3f)' % (r['K2_Tp_C2_median'], r.get('true_T', np.nan)))
        print('%-20s | %-18s %-18s %-16s %-16s %-14s'
              % (lead, fmt(r, 'K2_D_C1', 1), fmt(r, 'K2_D_C2', 1), fmt(r, 'K2_x_C1', 2),
                 tp, '%.2f' % r['K2_Tratio_median']))

    n = len(res)
    if real:
        print('\nPosterior on K per run (prior %s):' % ' '.join('%.2f' % p for p in prior))
        for r in res:
            print('  %-18s K mode %d   P(K=1) %.2f  P(K=2) %.2f   BF21 %.2f   (%d samples)'
                  % (label(r), r['K_mode'], r['P(K=1)'], r['P(K=2)'], r['BF21'], r['n_samples']))
    if not real:
      print('\nFalse-positive summary (true K = 1, %d datasets)' % n)
      print('  K mode = 1            : %d/%d' % (sum(r['K_mode'] == 1 for r in res), n))
      print('  BF21 <= 1 (favours K=1): %d/%d' % (sum(r['BF21'] <= 1 for r in res), n))
      print('  BF21 > 3 (false +)     : %d/%d' % (sum(r['BF21'] > 3 for r in res), n))
      print('  mean P(K=1) = %.2f (prior %.2f), mean P(K=2) = %.2f (prior %.2f)'
            % (np.mean([r['P(K=1)'] for r in res]), prior[0],
               np.mean([r['P(K=2)'] for r in res]), prior[1]))
    for k, lab in (('D_K1', 'Delta | K=1'), ('T_K1', 'T | K=1'), ('Tfounder_all', 'T founder, all K')):
        v = [r[k + '_in'] for r in res if k + '_in' in r]
        if v: print('  coverage %-17s %d/%d' % (lab, sum(v), len(v)))
    if any('clock_mean' in r for r in res):
        print('\nEstimated clock rate (real data; subs/site per coalescent time unit):')
        for r in res:
            if 'clock_mean' in r:
                print('  %-40s %.3g [%.3g, %.3g]' % ((label(r) if real else r['file'][:40]), r['clock_mean'],
                                                    r['clock_lo'], r['clock_hi']))
    if any('ado_mean' in r for r in res):
        print('\nGT16 error model (true epsilon = 2 x mSeqE):')
        for r in res:
            if 'ado_mean' not in r: continue
            print('  %-18s delta %.3f [%.3f, %.3f] (true %s)   epsilon %.3g [%.3g, %.3g] (true %s)'
                  % ((label(r) if real else 'Delta=%s' % (('%.3f' % r['true_Delta']) if 'true_Delta' in r else '-')),
                     r['ado_mean'], r['ado_lo'], r['ado_hi'],
                     ('%.3f' % r['true_ado']) if 'true_ado' in r else '-',
                     r['eps_mean'], r['eps_lo'], r['eps_hi'],
                     ('%.4f' % r['true_eps']) if 'true_eps' in r else '-'))
        for key, lab in (('ado', 'delta'), ('eps', 'epsilon')):
            ins = [r[key + '_in'] for r in res if key + '_in' in r]
            if ins: print('  coverage %-17s %d/%d' % (lab, sum(ins), len(ins)))

    if a.csv:
        import csv
        keys = sorted({k for r in res for k in r})
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(res)
        print('CSV ->', a.csv)

    if a.pdf:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(17, 9))
        lab = ['Δ=%.1f T=%.2f' % (r.get('true_Delta', 0), r.get('true_T', 0)) for r in res]
        y = np.arange(n)
        # P(K)
        a_ = ax[0, 0]; left = np.zeros(n)
        colors = ['#2f6fa8', '#e08a5a', '#8fb8de', '#cccccc', '#999999', '#666666']
        for k in range(1, a.kmax + 1):
            v = np.array([r['P(K=%d)' % k] for r in res])
            a_.barh(y, v, left=left, color=colors[(k - 1) % len(colors)], label='K=%d' % k); left += v
        a_.axvline(prior[0], color='k', ls=':', lw=0.8)
        a_.set_yticks(y); a_.set_yticklabels(lab, fontsize=7)
        a_.set_title('Posterior P(K) — true K = 1 (dotted: prior P(K=1))', fontsize=9)
        a_.legend(fontsize=7, loc='lower right')
        # BF21
        a_ = ax[0, 1]
        bf = np.array([r['BF21'] for r in res])
        a_.barh(y, bf, color=['#2a7a3b' if b <= 1 else ('#c0392b' if b > 3 else '#e0a050') for b in bf])
        a_.axvline(1, color='k', lw=0.8); a_.axvline(3, color='k', ls='--', lw=0.8)
        a_.set_xscale('log'); a_.set_yticks(y); a_.set_yticklabels(lab, fontsize=7)
        a_.set_title('BF(K=2 vs K=1): green ≤1 (correct), red >3', fontsize=9)
        ax[0, 2].axis('off')
        txt = ['False-positive control (true K = 1)', '',
               'K mode = 1: %d/%d' % (sum(r['K_mode'] == 1 for r in res), n),
               'BF21 ≤ 1: %d/%d' % (sum(r['BF21'] <= 1 for r in res), n),
               'BF21 > 3: %d/%d' % (sum(r['BF21'] > 3 for r in res), n),
               'mean P(K=1) = %.2f (prior %.2f)' % (np.mean([r['P(K=1)'] for r in res]), prior[0])]
        ax[0, 2].text(0.02, 0.95, '\n'.join(txt), va='top', fontsize=11, family='monospace')
        # estimates vs truth
        for a_, (k, t, title) in zip(ax[1], (('D_K1', 'true_Delta', 'Δ | K=1'),
                                            ('T_K1', 'true_T', 'T | K=1'),
                                            ('Tfounder_all', 'true_T', 'T founder (all K)'))):
            R = [r for r in res if k + '_median' in r and t in r]
            for r in R:
                m = r[k + '_median']; c = '#2a7a3b' if r.get(k + '_in') else '#c0392b'
                a_.errorbar(r[t], m, yerr=[[m - r[k + '_lo']], [r[k + '_hi'] - m]],
                            fmt='o', color=c, capsize=3)
            if R:
                mx = max(max(r[t] for r in R), max(r[k + '_hi'] for r in R)) * 1.05
                a_.plot([0, mx], [0, mx], 'k--', lw=0.8)
            a_.set_title('%s  %d/%d in 95%% HPD' % (title, sum(r.get(k + '_in', 0) for r in R), len(R)),
                         fontsize=9)
            a_.set_xlabel('true'); a_.set_ylabel('posterior median ± 95% HPD')
        fig.tight_layout(); fig.savefig(a.pdf); print('PDF ->', a.pdf)


if __name__ == '__main__':
    main()
