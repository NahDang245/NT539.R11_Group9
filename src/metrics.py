import re
import pandas as pd


def norm(s):
    toks = ['<*>' if '<*>' in t else t for t in str(s).split()]
    out = []
    for t in toks:
        if not (t == '<*>' and out and out[-1] == '<*>'):
            out.append(t)
    return ' '.join(out)


def pa(gt, pred):
    return sum(norm(a) == norm(b) for a, b in zip(gt, pred)) / len(gt)


def ga(gt, pred):
    d = pd.DataFrame({'gt': [norm(x) for x in gt], 'pr': [norm(x) for x in pred]})
    sizes = d['pr'].value_counts()
    ok = 0
    for _, g in d.groupby('gt'):
        u = g['pr'].unique()
        if len(u) == 1 and sizes[u[0]] == len(g):
            ok += len(g)
    return ok / len(d)