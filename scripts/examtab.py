"""paired exam table from a rows csv: python scripts/examtab.py FILE"""
import csv, sys, torch
R = list(csv.DictReader(open(sys.argv[1]))); M = list(dict.fromkeys(r['method'] for r in R)); Y = sorted({r['year'] for r in R})
g = lambda m, y, ps: sum(float(r['settled_usd_t']) for r in R if r['method'] == m and r['year'] == y and int(r['plant']) in ps) / len(ps)
for i, j in ((0, 3), (0, 2), (1, 0), (1, 3), (1, 2)):
    print(M[i], 'minus', M[j], end=': ')
    for ps in ((0, 3, 9, 15, 24), (0, 3, 24), (9, 15)): d = torch.tensor([g(M[i], y, ps) - g(M[j], y, ps) for y in Y]); print(f'{ps} {d.mean():+.2f} +- {d.std() / len(Y) ** .5:.2f} ({int((d < 0).sum())}/{len(Y)})', end=' | ')
    print()
for m in M: print(m, {k: round(sum(float(r[k]) for r in R if r['method'] == m) / 70, 2) for k in ('settled_usd_t', 'shortage_usd_t', 'unserved_usd_t', 'coldstart_usd_t')})
