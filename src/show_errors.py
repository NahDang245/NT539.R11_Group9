import sys
import pandas as pd
from metrics import norm

path = sys.argv[1] if len(sys.argv) > 1 else 'results/bgl_2k_drain.csv'
d = pd.read_csv(path, keep_default_na=False)
bad = d[d['gt'].map(norm) != d['pred'].map(norm)].copy()
print(path)
print('So dong sai:', len(bad), 'tren', len(d))


def kind(r):
    a, b = norm(r['gt']).count('<*>'), norm(r['pred']).count('<*>')
    return 'qua chung' if b > a else 'qua rieng' if b < a else 'nhan sai bien'


bad['loai'] = bad.apply(kind, axis=1)
print(bad['loai'].value_counts())
pd.set_option('display.max_colwidth', 110)
pd.set_option('display.width', 250)
print(bad[['gt', 'pred', 'loai']].drop_duplicates(subset=['gt', 'pred']).head(15).to_string())