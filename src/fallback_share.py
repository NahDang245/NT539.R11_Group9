import re
import sys
import pandas as pd
from metrics import norm

# Uoc luong: bao nhieu dong sai den tu template cua phuong an du phong (chi thay so bang <*>).
# Template du phong cua mot dong = chinh dong do voi moi so thay bang <*>.
path = sys.argv[1]                       # vi du: results/bgl_2k_l3s_cache.csv
d = pd.read_csv(path, keep_default_na=False)
masked = d['content'].map(lambda s: re.sub('[0-9]+', '<*>', s))
fallback_templates = set(d.loc[d['pred'] == masked, 'pred'])
d['sai'] = d['gt'].map(norm) != d['pred'].map(norm)
d['du_phong'] = d['pred'].isin(fallback_templates)
print(path)
print(pd.crosstab(d['sai'], d['du_phong'], rownames=['sai'], colnames=['template giong du phong'], margins=True))
n_sai = int(d['sai'].sum())
n_fb = int((d['sai'] & d['du_phong']).sum())
print('Trong %d dong sai, %d dong (%.1f%%) mang template giong kieu du phong (uoc luong)' % (n_sai, n_fb, 100 * n_fb / max(n_sai, 1)))