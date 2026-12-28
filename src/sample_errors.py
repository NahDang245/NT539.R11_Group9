import sys
import pandas as pd
from metrics import norm

path = sys.argv[1]                       # vi du: results/bgl_2k_l3s_cache.csv
d = pd.read_csv(path, keep_default_na=False)
bad = d[d['gt'].map(norm) != d['pred'].map(norm)].copy()


def kind(r):
    a, b = norm(r['gt']).count('<*>'), norm(r['pred']).count('<*>')
    return 'qua chung' if b > a else 'qua rieng' if b < a else 'nhan sai bien'


bad['loai'] = bad.apply(kind, axis=1)
print(path, ': so dong sai', len(bad), 'tren', len(d))
print(bad['loai'].value_counts())
uniq = bad.drop_duplicates(subset=['gt', 'pred'])
out = path.replace('.csv', '_err30.csv')
uniq.sample(min(30, len(uniq)), random_state=0)[['content', 'gt', 'pred', 'loai']].to_csv(out, index=False)
print('Da luu', min(30, len(uniq)), 'dong (moi cap gt/pred khac nhau mot dong) de phan loai tay:', out)