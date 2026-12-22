#!/usr/bin/env python3
"""
summarize_structured_relabel.py  (structured LBD, BEAST2 v3.3)

Summaries of the structured-LBD logs that are valid with the v3.3 operators.

Why a new summary is needed
---------------------------
* SwapCloneLabelsOperator (v3.3) permutes the clone slots at every step, so
  slot 1 of deltaParams/TParams/xParams is NOT a fixed clone. Per-slot means
  mix the derived clone and the founder. Each sample is relabelled here by
  physical origin T_phys = T_model * x: C1 = derived (smaller T_phys),
  C2 = founder (larger T_phys).
* Parameter summaries use only samples with K = 2. Samples with K = 1 have the
  inactive slot at 0 (Delta = T = x = 0), and pooling them pulls the C2
  estimates towards 0 and stretches the HPDs down to 0.
* Truth: the T0/T1 in the simulator file names are MODEL times. The true
  physical origins are T_phys,C1 = x0*T0 and T_phys,C2 = x1*T1
  (simulate_lbd_sequences.R builds the tree in physical time t = x_k * t_model).
* K: posterior P(K), and the Bayes factor BF_21 = [P(K=2|D)/P(K=1|D)] /
  [p(K=2)/p(K=1)]; for the Poisson(2) prior p(2)/p(1) = 1.

Usage
-----
  python3 summarize_structured_relabel.py --log-dir DIR [--burnin 0.2]
  (two-population datasets; for one-population datasets use
   summarize_structured_relabel_1pop.py)
         [--pattern '*_structured*.log'] [--csv out.csv] [--pdf out.pdf]
"""
import argparse, glob, math, os, re, sys
import numpy as np

def hpd(x, mass=0.95):
    x = np.sort(np.asarray(x)); n = len(x)
    if n < 3: return (float('nan'), float('nan'))
    m = max(1, int(math.floor(mass * n)))
    w = x[m:] - x[:n - m]
    i = int(np.argmin(w))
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
    g = lambda k: re.search(r'_%s=([0-9.]+)' % k, fname)
    keys = ['G0', 'G1', 'T0', 'T1', 'x0', 'x1', 'n0', 'n1']
    if not all(g(k) for k in keys): return None
    v = {k: float(g(k).group(1)) for k in keys}
    return dict(D1=v['G0'], D2=v['G1'], Tp1=v['x0'] * v['T0'], Tp2=v['x1'] * v['T1'],
                Tm1=v['T0'], Tm2=v['T1'], x1=v['x0'], x2=v['x1'], n1=v['n0'], n2=v['n1'])

def read_log(path):
    rows = [l.rstrip('\n').split('\t') for l in open(path) if l.strip() and not l.startswith('#')]
    hdr = rows[0]
    data = np.array([[float(c) if c not in ('N', 'NaN', '') else np.nan for c in r]
                     for r in rows[1:] if len(r) == len(hdr)])
    return hdr, data

def cols(hdr, prefix):
    return [i for i, h in enumerate(hdr) if re.fullmatch(prefix + r'\.\d+', h)]

def summarize(path, burnin):
    hdr, D = read_log(path)
    D = D[int(len(D) * burnin):]
    iK = [i for i, h in enumerate(hdr) if 'activeK' in h][0]
    iD, iT, iX = cols(hdr, 'deltaParams'), cols(hdr, 'TParams'), cols(hdr, 'xParams')
    K = D[:, iK].astype(int)
    out = {'file': os.path.basename(path), 'n': len(K)}
    for k in range(1, 5):
        out['P(K=%d)' % k] = float(np.mean(K == k))
    p1, p2 = out['P(K=1)'], out['P(K=2)']
    out['BF21'] = p2 / p1 if p1 > 0 else float('inf')
    S = D[K == 2]
    out['n_K2'] = len(S)
    if len(S) >= 20:
        d = S[:, iD[:2]]; t = S[:, iT[:2]]; x = S[:, iX[:2]]
        tp = t * x
        c1 = np.argmin(tp, axis=1); c2 = 1 - c1; r = np.arange(len(S))
        est = {'D1': d[r, c1], 'D2': d[r, c2], 'Tp1': tp[r, c1], 'Tp2': tp[r, c2],
               'x1': x[r, c1], 'x2': x[r, c2]}
        for k, v in est.items():
            lo, hi = hpd(v)
            out[k + '_mean'] = float(np.mean(v)); out[k + '_median'] = float(np.median(v))
            out[k + '_lo'] = lo; out[k + '_hi'] = hi; out[k + '_ess'] = ess(v)
    # GT16 error model parameters (logs from XMLs with the error model)
    for col, key in (('error.delta', 'ado'), ('error.epsilon', 'eps'), ('clockRate', 'clock')):
        if col in hdr:
            v = D[:, hdr.index(col)]
            lo, hi = hpd(v)
            out[key + '_mean'] = float(np.mean(v)); out[key + '_median'] = float(np.median(v))
            out[key + '_lo'] = lo; out[key + '_hi'] = hi; out[key + '_ess'] = ess(v)
    m_ado = re.search(r'_fADO=([0-9.]+)', path)
    m_g = re.search(r'_mSeqE=([0-9.]+)', path)
    if m_ado: out['true_ado'] = float(m_ado.group(1))
    if m_g: out['true_eps'] = 2.0 * float(m_g.group(1))   # epsilon ~ 2 G per allele
    for key in ('ado', 'eps'):
        if key + '_lo' in out and 'true_' + key in out:
            out[key + '_in'] = int(out[key + '_lo'] <= out['true_' + key] <= out[key + '_hi'])
    tr = truth(path)
    if tr:
        for k, v in tr.items(): out['true_' + k] = v
        for k in ('D1', 'D2', 'Tp1', 'Tp2', 'x1', 'x2'):
            if k + '_lo' in out:
                out[k + '_in'] = int(out[k + '_lo'] <= tr[k] <= out[k + '_hi'])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log-dir', required=True)
    ap.add_argument('--pattern', default='*_structured*.log')
    ap.add_argument('--burnin', type=float, default=0.2)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--pdf', default=None)
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.log_dir, a.pattern)) if 'prior' not in os.path.basename(f))
    if not files: sys.exit('no logs match %s' % a.pattern)
    # One-population datasets (true K = 1) have no G0/G1/x0/x1 in their names:
    # their ground truth is Delta/T of one population, so use the 1-pop summary.
    n2 = sum(1 for f in files if truth(f) is not None)
    n1 = sum(1 for f in files if truth(f) is None and re.search(r'(?<![A-Za-z])Delta=[0-9.]+_T=', f))
    if n2 == 0 and n1 > 0:
        sys.exit('These are one-population datasets (true K = 1). Use\n'
                 '  python3 summarize_structured_relabel_1pop.py --log-dir %s --pattern %r'
                 % (a.log_dir, a.pattern))
    if n1 > 0:
        print('WARNING: %d one-population log(s) in this folder are ignored for coverage; '
              'summarise them with summarize_structured_relabel_1pop.py' % n1)
    res = [summarize(f, a.burnin) for f in files]
    res.sort(key=lambda r: r.get('true_D1', 0))
    print('%-6s %-5s %-5s | %-5s %-5s %-5s %-5s %-5s | %-17s %-17s %-19s %-19s %-13s'
          % ('D1', 'D2', 'nK2', 'P1', 'P2', 'P3', 'P4', 'BF21',
             'D_C1 mean[HPD]', 'D_C2 mean[HPD]', 'Tp_C1 (true)', 'Tp_C2 (true)', 'x_C1 (true)'))
    for r in res:
        f = lambda k, p=1: ('%.*f[%.*f,%.*f]%s' % (p, r[k + '_mean'], p, r[k + '_lo'], p, r[k + '_hi'],
                            '' if r.get(k + '_in', 1) else '*')) if k + '_mean' in r else '-'
        print('%-6.0f %-5.0f %-5d | %.2f  %.2f  %.2f  %.2f  %-5.2f | %-17s %-17s %-12s(%.3f) %-12s(%.3f) %-8s(%.2f)'
              % (r.get('true_D1', np.nan), r.get('true_D2', np.nan), r['n_K2'],
                 r['P(K=1)'], r['P(K=2)'], r['P(K=3)'], r['P(K=4)'], r['BF21'],
                 f('D1', 0), f('D2', 0),
                 ('%.3f' % r['Tp1_median']) if 'Tp1_median' in r else '-', r.get('true_Tp1', np.nan),
                 ('%.3f' % r['Tp2_median']) if 'Tp2_median' in r else '-', r.get('true_Tp2', np.nan),
                 ('%.2f' % r['x1_median']) if 'x1_median' in r else '-', r.get('true_x1', np.nan)))
    if any('clock_mean' in r for r in res):
        print('\nEstimated clock rate (real data; subs/site per coalescent time unit):')
        for r in res:
            if 'clock_mean' in r:
                print('  %-40s %.3g [%.3g, %.3g]' % (r['file'][:40], r['clock_mean'],
                                                    r['clock_lo'], r['clock_hi']))
    if any('ado_mean' in r for r in res):
        print('\nGT16 error model (true epsilon = 2 x mSeqE):')
        for r in res:
            if 'ado_mean' not in r: continue
            print('  %-40s delta %.3f [%.3f, %.3f] (true %s)   epsilon %.3g [%.3g, %.3g] (true %s)'
                  % (r['file'][:40], r['ado_mean'], r['ado_lo'], r['ado_hi'],
                     ('%.3f' % r['true_ado']) if 'true_ado' in r else '-',
                     r['eps_mean'], r['eps_lo'], r['eps_hi'],
                     ('%.4f' % r['true_eps']) if 'true_eps' in r else '-'))
        for key, lab in (('ado', 'delta'), ('eps', 'epsilon')):
            ins = [r[key + '_in'] for r in res if key + '_in' in r]
            if ins: print('  %s in 95%% HPD: %d/%d' % (lab, sum(ins), len(ins)))
    print('\n(* = truth outside the 95% HPD; parameters from K = 2 samples, clones relabelled by T_phys)')
    n = len(res)
    print('K mode = 2: %d/%d   BF21 > 1: %d/%d   BF21 > 3: %d/%d   mean P(K=2) = %.2f (prior 0.33)'
          % (sum(max(range(1, 5), key=lambda k: r['P(K=%d)' % k]) == 2 for r in res), n,
             sum(r['BF21'] > 1 for r in res), n, sum(r['BF21'] > 3 for r in res), n,
             np.mean([r['P(K=2)'] for r in res])))
    for k, lab in (('D1', 'Delta_C1'), ('D2', 'Delta_C2'), ('Tp1', 'T_phys,C1'), ('Tp2', 'T_phys,C2'),
                   ('x1', 'x_C1'), ('x2', 'x_C2')):
        v = [r[k + '_in'] for r in res if k + '_in' in r]
        if v: print('  coverage %-10s %d/%d' % (lab, sum(v), len(v)))
    if a.csv:
        import csv
        keys = sorted({k for r in res for k in r})
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(res)
        print('CSV ->', a.csv)
    if a.pdf:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 4, figsize=(18, 8.5))
        panels = [('D1', 'Δ derived clone (C1)'), ('D2', 'Δ founder (C2)'),
                  ('Tp1', 'T_phys derived (C1)'), ('Tp2', 'T_phys founder (C2)'),
                  ('x1', 'x derived (C1)'), ('x2', 'x founder (C2)')]
        for a_, (k, t) in zip(ax.flat, panels):
            R = [r for r in res if k + '_mean' in r and 'true_' + k in r]
            tv = np.array([r['true_' + k] for r in R]); m = np.array([r[k + '_median'] for r in R])
            lo = np.array([r[k + '_lo'] for r in R]); hi = np.array([r[k + '_hi'] for r in R])
            col = ['#2a7a3b' if r[k + '_in'] else '#c0392b' for r in R]
            for i in range(len(R)):
                a_.errorbar(tv[i], m[i], yerr=[[m[i] - lo[i]], [hi[i] - m[i]]], fmt='o', color=col[i], capsize=3)
            if len(tv):
                lim = [0, max(tv.max(), hi.max()) * 1.05]; a_.plot(lim, lim, 'k--', lw=0.8)
            a_.set_title('%s  %d/%d' % (t, sum(r[k + '_in'] for r in R), len(R)))
            a_.set_xlabel('true'); a_.set_ylabel('posterior median ± 95% HPD (K=2)')
        a_ = ax.flat[6]
        y = np.arange(len(res)); left = np.zeros(len(res))
        for k, c in zip(range(1, 5), ['#e08a5a', '#2f6fa8', '#8fb8de', '#cccccc']):
            v = np.array([r['P(K=%d)' % k] for r in res])
            a_.barh(y, v, left=left, color=c, label='K=%d' % k); left += v
        a_.set_yticks(y); a_.set_yticklabels(['Δ=%.0f/%.0f' % (r.get('true_D1', 0), r.get('true_D2', 0)) for r in res], fontsize=8)
        a_.axvline(1 / 3, color='k', ls=':', lw=0.8); a_.set_title('Posterior P(K)  (prior 0.33/0.33/0.22/0.11)')
        a_.legend(fontsize=7, loc='lower right')
        a_ = ax.flat[7]
        a_.bar(y, [r['BF21'] for r in res], color='#2f6fa8')
        a_.axhline(1, color='k', lw=0.8); a_.axhline(3, color='k', ls='--', lw=0.8)
        a_.set_yscale('log'); a_.set_xticks(y)
        a_.set_xticklabels(['%.0f' % r.get('true_D1', 0) for r in res], fontsize=8)
        a_.set_xlabel('true Δ derived clone'); a_.set_title('Bayes factor K=2 vs K=1')
        fig.tight_layout(); fig.savefig(a.pdf); print('PDF ->', a.pdf)

if __name__ == '__main__':
    main()
